from collections.abc import Callable
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from tests.fast.fixtures.args_fixtures import replace_config_values
from tests.fast.fixtures.inkling_provider_fixtures import inkling_adapter_model, inkling_provider_env

from miles.backends.megatron_utils.update_weight import hf_weight_iterator_direct as direct_module
from miles.backends.megatron_utils.update_weight.hf_weight_iterator_direct import HfWeightIteratorDirect
from miles.backends.training_utils.weight_update.hf_weight_iterator import WeightUpdatePlacement
from miles.utils.args.custom_function import CustomFunctionConfig

_ = inkling_adapter_model, inkling_provider_env


class TestNativeInklingExport:
    def test_typed_provider_exports_actual_adapter_tensors(
        self, inkling_provider_env: SimpleNamespace, inkling_adapter_model: torch.nn.Module
    ) -> None:
        """Typed Inkling providers export HF-named tensors through the native adapter exporter."""
        from miles.backends.megatron_utils.update_weight.hf_weight_iterator_direct import HfWeightIteratorDirect

        iterator = object.__new__(HfWeightIteratorDirect)
        iterator.args = inkling_provider_env.args
        iterator.model = [inkling_adapter_model]
        iterator.model_name = "inkling"
        adapter = inkling_adapter_model.lora_lm_head_adapter

        named = dict(pair for chunk in iterator._iter_pp_local_lora(adapter=None) for pair in chunk)

        assert set(named) == {"language_model.lm_head.lora_A.weight", "language_model.lm_head.lora_B.weight"}
        torch.testing.assert_close(named["language_model.lm_head.lora_A.weight"], adapter.head_A.to(torch.bfloat16))
        torch.testing.assert_close(named["language_model.lm_head.lora_B.weight"], adapter.head_B.to(torch.bfloat16))

    @pytest.mark.parametrize("provider", [None, CustomFunctionConfig(path="models.other.provider")])
    def test_raw_adapter_export_does_not_depend_on_custom_provider(
        self,
        inkling_provider_env: SimpleNamespace,
        inkling_adapter_model: torch.nn.Module,
        provider: CustomFunctionConfig | None,
    ) -> None:
        """The attached adapter determines exported tensors independently of provider selection."""
        from miles.backends.megatron_utils.update_weight.hf_weight_iterator_direct import HfWeightIteratorDirect

        iterator = object.__new__(HfWeightIteratorDirect)
        iterator.args = replace_config_values(inkling_provider_env.args, custom_model_provider_path=provider)
        iterator.model = [inkling_adapter_model]
        iterator.model_name = "other"

        named = dict(pair for chunk in iterator._iter_pp_local_lora(adapter=None) for pair in chunk)

        assert set(named) == {"language_model.lm_head.lora_A.weight", "language_model.lm_head.lora_B.weight"}
        adapter = inkling_adapter_model.lora_lm_head_adapter
        torch.testing.assert_close(named["language_model.lm_head.lora_A.weight"], adapter.head_A.to(torch.bfloat16))
        torch.testing.assert_close(named["language_model.lm_head.lora_B.weight"], adapter.head_B.to(torch.bfloat16))


class TestExpertOwnerPartition:
    @pytest.mark.parametrize("edp_rank,expert_ids", [(0, [0, 1]), (1, [2])])
    def test_typed_backend_expert_count_assigns_each_expert_to_one_replica(
        self,
        expert_owner_iterator: Callable[[int], HfWeightIteratorDirect],
        edp_rank: int,
        expert_ids: list[int],
    ) -> None:
        """An uneven expert count partitions converted expert work without duplication or omission."""
        iterator = expert_owner_iterator(edp_rank)

        names = [info.name for batch in iterator._expert_batches for info in batch.param_infos]

        assert names == [f"decoder.layers.0.mlp.experts.linear_fc1.weight{i}" for i in expert_ids]


class TestLocalExpertPlacement:
    def _expert_units(self, iterator: HfWeightIteratorDirect, monkeypatch: pytest.MonkeyPatch, *, materialize: bool):
        """The units one rank yields for its expert batches, with the conversion and the gather stubbed."""
        gathered_from_peers = [("peer.expert.weight", torch.zeros(1))]
        monkeypatch.setattr(
            iterator, "_convert_to_hf_param_units", lambda named_params: [[named] for named in named_params]
        )
        monkeypatch.setattr(
            direct_module.ExpertGather, "__call__", lambda self, units, device: [*units, gathered_from_peers]
        )
        monkeypatch.setattr(direct_module.torch.cuda, "current_device", lambda: "cpu")
        monkeypatch.setattr(direct_module.torch, "device", lambda *args: "cpu")
        weights = {info.name: torch.ones(1) for batch in iterator._expert_batches for info in batch.param_infos}
        iterator._non_expert_batches = []
        monkeypatch.setattr(direct_module, "_iter_mm_tower_units", lambda args, materialize: iter(()))
        return [name for unit in iterator._iter_hf_param_units(weights, materialize=materialize) for name, _ in unit]

    @pytest.mark.parametrize("edp_rank,expert_ids", [(0, [0, 1]), (1, [2])])
    @pytest.mark.parametrize("materialize", [True, False])
    def test_without_the_ep_gather_a_rank_yields_exactly_its_own_experts(
        self,
        expert_owner_iterator: Callable[..., HfWeightIteratorDirect],
        monkeypatch: pytest.MonkeyPatch,
        edp_rank: int,
        expert_ids: list[int],
        materialize: bool,
    ) -> None:
        """Nobody else holds these experts, so they are yielded even on a rank that takes no gathered tensor."""
        iterator = expert_owner_iterator(edp_rank, gather_ep=False)

        assert all(batch.gathers == () for batch in iterator._expert_batches)
        assert self._expert_units(iterator, monkeypatch, materialize=materialize) == [
            f"decoder.layers.0.mlp.experts.linear_fc1.weight{i}" for i in expert_ids
        ]

    @pytest.mark.parametrize("materialize,yields", [(True, True), (False, False)])
    def test_with_the_ep_gather_only_a_materializing_rank_yields(
        self,
        expert_owner_iterator: Callable[..., HfWeightIteratorDirect],
        monkeypatch: pytest.MonkeyPatch,
        materialize: bool,
        yields: bool,
    ) -> None:
        iterator = expert_owner_iterator(0)

        names = self._expert_units(iterator, monkeypatch, materialize=materialize)

        assert ("peer.expert.weight" in names) is yields
        assert bool(names) is yields

    @pytest.mark.parametrize("etp_size,gather_ep", [(1, False), (2, True)])
    def test_experts_split_over_etp_are_still_gathered_across_ep(
        self, monkeypatch: pytest.MonkeyPatch, etp_size: int, gather_ep: bool
    ) -> None:
        """An expert sharded over ETP is whole only after a gather, on several ranks at once."""
        monkeypatch.setattr(
            direct_module, "get_parallel_state", lambda: SimpleNamespace(etp=SimpleNamespace(size=etp_size))
        )
        captured = {}
        monkeypatch.setattr(
            HfWeightIteratorDirect, "__init__", lambda self, *args, placement, **kwargs: captured.update(p=placement)
        )

        HfWeightIteratorDirect.build(
            None,
            None,
            required_placement=WeightUpdatePlacement(gather_pp=False, gather_ep=False),
            model_name="m",
            quantization_config=None,
        )

        assert captured["p"] == WeightUpdatePlacement(gather_pp=False, gather_ep=gather_ep)

    @pytest.mark.parametrize("pp_size,gather_ep", [(1, False), (2, True)])
    def test_experts_gathered_across_pp_are_gathered_across_ep_too(
        self, monkeypatch: pytest.MonkeyPatch, pp_size: int, gather_ep: bool
    ) -> None:
        """After a PP gather every rank of a PP group holds every stage's experts, so each would yield them all."""
        monkeypatch.setattr(
            direct_module,
            "get_parallel_state",
            lambda: SimpleNamespace(etp=SimpleNamespace(size=1), pp=SimpleNamespace(size=pp_size)),
        )
        captured = {}
        monkeypatch.setattr(
            HfWeightIteratorDirect, "__init__", lambda self, *args, placement, **kwargs: captured.update(p=placement)
        )

        HfWeightIteratorDirect.build(
            SimpleNamespace(update_weight_transfer_mode="custom"),
            None,
            required_placement=WeightUpdatePlacement(gather_pp=True, gather_ep=False),
            model_name="m",
            quantization_config=None,
        )

        assert captured["p"] == WeightUpdatePlacement(gather_pp=True, gather_ep=gather_ep)

    @pytest.mark.parametrize("etp_size,gather_ep", [(1, False), (1, True), (2, False)])
    def test_a_spread_placement_survives_whatever_happens_to_the_experts(
        self, monkeypatch: pytest.MonkeyPatch, etp_size: int, gather_ep: bool
    ) -> None:
        """Gathered experts are spread like any gathered tensor, so gathering them does not turn the spread off:
        a model without routed experts at TP > 1 has ETP > 1 as well."""
        monkeypatch.setattr(
            direct_module, "get_parallel_state", lambda: SimpleNamespace(etp=SimpleNamespace(size=etp_size))
        )
        captured = {}
        monkeypatch.setattr(
            HfWeightIteratorDirect, "__init__", lambda self, *args, placement, **kwargs: captured.update(p=placement)
        )

        HfWeightIteratorDirect.build(
            None,
            None,
            required_placement=WeightUpdatePlacement(
                gather_pp=False, gather_ep=gather_ep, spread_across_replicas=True
            ),
            model_name="m",
            quantization_config=None,
        )

        assert captured["p"].spread_across_replicas


def _shared_w2_converter():
    """Converts like Inkling's accumulator: a shared expert's fc2 yields nothing until both have arrived."""
    pending: dict[str, torch.Tensor] = {}

    def convert(named_params):
        for name, param in named_params:
            if name == "big":
                yield [("hf.big", param)]
                continue
            pending[name] = param
            if len(pending) < 2:
                yield []
                continue
            yield [("hf.shared_w2", torch.cat(list(pending.values())))]
            pending.clear()

    return convert


class TestSpreadAcrossReplicas:
    _SIZES = {"a": 8, "b": 2, "c": 2, "d": 2, "e": 4}

    def _replica(self, monkeypatch: pytest.MonkeyPatch, replica_rank: int, *, towers: list, converted: list):
        iterator = object.__new__(HfWeightIteratorDirect)
        iterator.args = None
        iterator.placement = WeightUpdatePlacement(gather_pp=False, gather_ep=False, spread_across_replicas=True)
        iterator._non_expert_batches = [
            [SimpleNamespace(name=name) for name in batch] for batch in (["a", "b"], ["c", "d", "e"])
        ]
        iterator._expert_batches = []
        iterator._replica_rank = replica_rank
        iterator._replica_spread = direct_module.ReplicaSpread(2, [])
        iterator._replica_of_param = {}
        iterator._pending_pieces = {}
        # one TP group holds both replicas, on global ranks 10 and 11
        iterator._rank_of_tp_replica = {0: 10, 1: 11}
        self.gathered_to = gathered_to = []

        def convert(named_params):
            for name, param in named_params:
                converted.append((replica_rank, name))
                yield [(f"hf.{name}", param)]

        monkeypatch.setattr(iterator, "_convert_to_hf_param_units", convert)
        monkeypatch.setattr(
            direct_module,
            "_materialize_non_expert_batch",
            lambda args, infos, weights, gather_pp: [
                (info.name, torch.zeros(self._SIZES[info.name], dtype=torch.uint8)) for info in infos
            ],
        )

        def gather_to_ranks(args, infos, weights, yielding_ranks):
            gathered_to.extend(zip([info.name for info in infos], yielding_ranks, strict=True))
            return [
                (info.name, torch.zeros(self._SIZES[info.name], dtype=torch.uint8))
                for info, rank in zip(infos, yielding_ranks, strict=True)
                if rank == 10 + replica_rank
            ]

        monkeypatch.setattr(direct_module, "_gather_non_expert_batch_to_ranks", gather_to_ranks)
        monkeypatch.setattr(direct_module.dist, "get_rank", lambda: replica_rank)
        monkeypatch.setattr(
            direct_module,
            "_iter_mm_tower_units",
            lambda args, materialize: towers.append((replica_rank, materialize)) or iter(()),
        )
        return iterator

    def _names(self, iterator: HfWeightIteratorDirect) -> list[str]:
        return [name for unit in iterator._iter_hf_param_units(None, materialize=True) for name, _ in unit]

    def test_every_gathered_tensor_is_yielded_by_one_replica_on_every_pass(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        towers: list = []
        converted: list = []
        yielded = {}
        for replica_rank in (0, 1):
            iterator = self._replica(monkeypatch, replica_rank, towers=towers, converted=converted)
            first_pass = self._names(iterator)
            converted.clear()
            assert self._names(iterator) == first_pass
            # from the second pass on a replica converts only what it yields
            assert converted == [(replica_rank, name.removeprefix("hf.")) for name in first_pass]
            # and every tensor is gathered to the rank of the replica that yields it, the same on both replicas
            assert self.gathered_to == [("a", 10), ("b", 11), ("c", 11), ("d", 11), ("e", 11)]
            yielded[replica_rank] = first_pass

        assert yielded == {0: ["hf.a"], 1: ["hf.b", "hf.c", "hf.d", "hf.e"]}
        assert set(towers) == {(0, True), (1, False)}

    def test_the_pieces_of_one_hf_tensor_are_converted_by_one_replica(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Inkling builds shared_w2 from every shared expert's fc2: a replica holding only some of them never
        builds it, and from the second pass on the engines would keep the first pass's tensor."""
        piece = "module.module.decoder.layers.0.mlp.shared_experts.experts.{}.linear_fc2.weight".format
        self._SIZES = {piece(0): 2, "big": 8, piece(1): 2}
        yielded = {}
        for replica_rank in (0, 1):
            iterator = self._replica(monkeypatch, replica_rank, towers=[], converted=[])
            iterator._non_expert_batches = [
                [SimpleNamespace(name=name) for name in batch] for batch in ([piece(0), "big"], [piece(1)])
            ]
            monkeypatch.setattr(iterator, "_convert_to_hf_param_units", _shared_w2_converter())
            self._names(iterator)
            yielded[replica_rank] = self._names(iterator)

        assert yielded == {0: ["hf.big"], 1: ["hf.shared_w2"]}

    def test_experts_gathered_after_conversion_are_spread_by_hf_unit(self, monkeypatch: pytest.MonkeyPatch) -> None:
        units = [
            [(f"experts.{i}.weight", torch.zeros(size, dtype=torch.uint8))] for i, size in enumerate([8, 2, 2, 4])
        ]
        yielded = {}
        for replica_rank in (0, 1):
            iterator = self._replica(monkeypatch, replica_rank, towers=[], converted=[])
            first_pass = [unit[0][0] for unit in iterator._gathered_units_of_this_replica(units)]
            assert [unit[0][0] for unit in iterator._gathered_units_of_this_replica(units)] == first_pass
            yielded[replica_rank] = first_pass

        assert yielded == {0: ["experts.0.weight"], 1: ["experts.1.weight", "experts.2.weight", "experts.3.weight"]}

    def test_a_rank_that_does_not_materialize_would_drop_its_share(self, monkeypatch: pytest.MonkeyPatch) -> None:
        iterator = self._replica(monkeypatch, 0, towers=[], converted=[])

        with pytest.raises(AssertionError, match="every rank yields its share"):
            list(iterator._iter_hf_param_units(None, materialize=False))


class TestGatherToTheYieldingRank:
    """Two ranks of one TP group, global ranks 10 and 11; each holds half of every sharded param."""

    _SHARDED = {"tensor_model_parallel": True, "parallel_mode": None, "partition_dim": 0, "partition_stride": 1}
    _UNSHARDED = {"tensor_model_parallel": False, "parallel_mode": None, "partition_dim": -1, "partition_stride": 1}

    def _infos(self):
        return [
            SimpleNamespace(name="decoder.layers.0.self_attention.linear_qkv.weight", attrs=self._SHARDED),
            SimpleNamespace(name="decoder.layers.0.self_attention.linear_proj.weight", attrs=self._SHARDED),
            SimpleNamespace(name="decoder.final_layernorm.weight", attrs=self._UNSHARDED),
            SimpleNamespace(name="decoder.layers.1.self_attention.linear_qkv.weight", attrs=self._SHARDED),
        ]

    def _run(self, monkeypatch: pytest.MonkeyPatch, rank: int, yielding_ranks: list):
        """What ``rank`` returns, the params it loaded, and the gathers it joined as (dst, receives)."""
        loaded: list[str] = []
        gathers: list[tuple[int, bool]] = []

        class _Weights:
            def __getitem__(self, name):
                loaded.append(name)
                return torch.full((1, 2), float(rank))

        def gather(tensor, gather_list, dst, group, async_op):
            assert group == "tp" and async_op
            gathers.append((dst, gather_list is not None))
            if gather_list is not None:
                for peer, partition in enumerate(gather_list):
                    partition.fill_(10.0 + peer)
            return SimpleNamespace(wait=lambda: None)

        monkeypatch.setattr(direct_module, "monkey_patch_torch_reductions", lambda: None)
        monkeypatch.setattr(direct_module, "reach_fault_hook", lambda _name: None)
        monkeypatch.setattr(
            direct_module, "get_parallel_state", lambda: SimpleNamespace(tp=SimpleNamespace(size=2, group="tp"))
        )
        monkeypatch.setattr(direct_module.torch.cuda, "current_device", lambda: "cpu")
        monkeypatch.setattr(direct_module.torch.cuda, "synchronize", lambda: None)
        monkeypatch.setattr(direct_module.dist, "get_rank", lambda: rank)
        monkeypatch.setattr(direct_module.dist, "gather", gather)

        named_params = direct_module._gather_non_expert_batch_to_ranks(None, self._infos(), _Weights(), yielding_ranks)
        return named_params, loaded, gathers

    def test_only_the_yielding_rank_receives_and_returns_a_param(self, monkeypatch: pytest.MonkeyPatch) -> None:
        qkv0, proj0, norm, qkv1 = (info.name for info in self._infos())
        # the last param is yielded by a replica outside this TP group
        yielding_ranks = [10, 11, 11, None]

        on_10, loaded_10, gathers_10 = self._run(monkeypatch, 10, yielding_ranks)
        on_11, loaded_11, gathers_11 = self._run(monkeypatch, 11, yielding_ranks)

        assert [name for name, _ in on_10] == [qkv0]
        assert [name for name, _ in on_11] == [proj0, norm]
        # the shards are joined in TP order along the partition dim
        assert on_10[0][1].tolist() == [[10.0, 10.0], [11.0, 11.0]]
        # an unsharded param is the yielding rank's own copy
        assert on_11[1][1].tolist() == [[11.0, 11.0]]
        # both ranks join the same gathers in the same order; only the destination allocates
        assert gathers_10 == [(10, True), (11, False)]
        assert gathers_11 == [(10, False), (11, True)]
        # a rank loads its shard of what the group gathers, and an unsharded param only where it is yielded
        assert loaded_10 == [qkv0, proj0]
        assert loaded_11 == [qkv0, proj0, norm]

    def test_a_batch_yielded_outside_the_tp_group_costs_it_nothing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        named_params, loaded, gathers = self._run(monkeypatch, 10, [None, None, None, None])

        assert (named_params, loaded, gathers) == ([], [], [])


class TestAlignedExpertIPC:
    @pytest.fixture
    def build(self, monkeypatch):
        from tests.fast.fixtures.args_fixtures import make_trainer_config
        from miles.backends.megatron_utils.update_weight import hf_weight_iterator
        from miles.utils.types import ParamInfo

        def make(owner, *, corrupt=None):
            # Two pipeline stages, two ranks per engine. Include expert 10 to exercise numeric ordering.
            pp = SimpleNamespace(size=2, group=object())
            ep = SimpleNamespace(size=2, rank=owner, group=object())
            parallel = SimpleNamespace(
                ep=ep, pp=pp, etp=SimpleNamespace(size=1), edp=SimpleNamespace(size=1, rank=0), tp_dp_cp=ep
            )
            monkeypatch.setattr(direct_module, "get_parallel_state", lambda: parallel)
            monkeypatch.setattr(direct_module.dist, "get_rank", lambda: owner)
            monkeypatch.setattr(direct_module.dist, "get_world_size", lambda: 4)
            monkeypatch.setattr(direct_module.dist, "get_process_group_ranks", lambda group: [owner, owner + 2])
            monkeypatch.setattr(direct_module, "get_gloo_group", lambda: None)

            def gather(out, obj, group):
                out[:] = [obj] * 4
                if corrupt == "peer":
                    out[-1] = "rejected"

            monkeypatch.setattr(direct_module.dist, "all_gather_object", gather)
            infos = []
            packed = set()
            for layer in (1, 2):
                for expert in range(owner * 6, owner * 6 + 6):
                    for fc in (1, 2):
                        name = f"module.module.decoder.layers.{layer}.mlp.experts.linear_fc{fc}.weight{expert}"
                        shape = torch.Size((64 if fc == 1 else 32, 32))
                        infos.append(
                            ParamInfo(name, torch.bfloat16, shape, {}, shape.numel() * 2, owner + 2 * (layer - 1))
                        )
                    for i in (1, 2, 3):
                        packed.add(f"language_model.model.layers.{layer}.block_sparse_moe.experts.{expert}.w{i}")
            if corrupt == "missing":
                infos.pop()
            if corrupt == "duplicate":
                infos.append(infos[0])
            if corrupt == "route":
                infos[0] = replace(infos[0], src_rank=1 - owner)
            if corrupt == "unpacked":
                packed.pop()
            if corrupt == "column":
                monkeypatch.setattr(direct_module.dist, "get_process_group_ranks", lambda group: [0, 1])
            monkeypatch.setattr(hf_weight_iterator, "get_packed_weight_basenames", lambda path: packed)
            monkeypatch.setattr(
                direct_module, "_get_megatron_local_param_infos", lambda *a, **kw: ([], list(reversed(infos)))
            )
            args = make_trainer_config(
                vocab_size=32,
                num_experts=12,
                num_layers=3,
                update_weight_buffer_size=8192,
                update_weight_transfer_mode="ipc-ep-local",
            )
            quant = {
                "quant_method": "compressed-tensors",
                "format": "mxfp4-pack-quantized",
                "config_groups": {
                    "group_0": {
                        "weights": {
                            "group_size": 32,
                            "type": "float",
                            "num_bits": 4,
                            "scale_dtype": "torch.uint8",
                            "symmetric": True,
                        }
                    }
                },
            }
            return (
                HfWeightIteratorDirect.build(
                    args,
                    [],
                    required_placement=WeightUpdatePlacement(gather_pp=True, gather_ep=False),
                    model_name="kimi_k31",
                    quantization_config=quant,
                ),
                pp.group,
            )

        return make

    def test_pp_only_gather_preserves_packed_weights_and_scales(self, build):
        from miles.utils.mxfp4 import quantize_mxfp4

        seen = set()
        sizes = []
        for owner in (0, 1):
            iterator, pp = build(owner)
            assert not iterator.placement.gather_ep
            assert all([g._group for g in batch.gathers] == [pp] for batch in iterator._expert_batches)
            sizes.append([len(batch.param_infos) for batch in iterator._expert_batches])
            infos = [i for batch in iterator._expert_batches for i in batch.param_infos]
            assert [int(i.name.split(".weight")[-1]) for i in infos[:12:2]] == list(range(6 * owner, 6 * owner + 6))
            weights = [(i.name, torch.arange(i.shape.numel()).reshape(i.shape).to(torch.bfloat16)) for i in infos]
            tensors = dict(pair for unit in iterator._convert_to_hf_param_units(weights) for pair in unit)
            assert len(tensors) == 2 * 6 * 3 * 2
            assert seen.isdisjoint(tensors)
            seen.update(tensors)
            for name, tensor in weights:
                layer = name.split(".")[4]
                expert = name.split(".weight")[-1]
                projections = zip((1, 3), tensor.chunk(2), strict=True) if "fc1" in name else [(2, tensor)]
                for i, value in projections:
                    prefix = f"language_model.model.layers.{layer}.block_sparse_moe.experts.{expert}.w{i}"
                    packed, scale = quantize_mxfp4(value, 32)
                    assert torch.equal(tensors[f"{prefix}.weight_packed"], packed)
                    assert torch.equal(tensors[f"{prefix}.weight_scale"], scale)
        assert sizes[0] == sizes[1]

    @pytest.mark.parametrize("corrupt", ["missing", "duplicate", "route", "unpacked", "column", "peer"])
    def test_rejects_invalid_roster_before_publication(self, build, corrupt):
        with pytest.raises(ValueError, match="EP-local IPC"):
            build(0, corrupt=corrupt)
