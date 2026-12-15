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
