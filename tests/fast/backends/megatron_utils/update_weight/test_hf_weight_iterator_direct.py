from collections.abc import Callable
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
            None,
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
        iterator._non_expert_batches = [["a", "b"], ["c", "d", "e"]]
        iterator._expert_batches = []
        iterator._replica_rank = replica_rank
        iterator._replica_spread = direct_module.ReplicaSpread(2, [])
        iterator._replica_of_param = {}
        iterator._pending_pieces = {}

        def convert(named_params):
            for name, param in named_params:
                converted.append((replica_rank, name))
                yield [(f"hf.{name}", param)]

        monkeypatch.setattr(iterator, "_convert_to_hf_param_units", convert)
        monkeypatch.setattr(
            direct_module,
            "_materialize_non_expert_batch",
            lambda args, names, weights, gather_pp: [
                (name, torch.zeros(self._SIZES[name], dtype=torch.uint8)) for name in names
            ],
        )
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
            yielded[replica_rank] = first_pass

        assert yielded == {0: ["hf.a"], 1: ["hf.b", "hf.c", "hf.d", "hf.e"]}
        assert set(towers) == {(0, True), (1, False)}

    def test_the_pieces_of_one_hf_tensor_are_converted_by_one_replica(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Inkling builds shared_w2 from every shared expert's fc2: a replica holding only some of them never
        builds it, and from the second pass on the engines would keep the first pass's tensor."""
        piece = "module.module.decoder.layers.0.mlp.shared_experts.experts.{}.linear_fc2.weight".format
        sizes = {piece(0): 2, "big": 8, piece(1): 2}
        yielded = {}
        for replica_rank in (0, 1):
            iterator = self._replica(monkeypatch, replica_rank, towers=[], converted=[])
            iterator._non_expert_batches = [[piece(0), "big"], [piece(1)]]
            monkeypatch.setattr(iterator, "_convert_to_hf_param_units", _shared_w2_converter())
            monkeypatch.setattr(
                direct_module,
                "_materialize_non_expert_batch",
                lambda args, names, weights, gather_pp: [
                    (name, torch.zeros(sizes[name], dtype=torch.uint8)) for name in names
                ],
            )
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
