from argparse import Namespace
from contextlib import nullcontext

import pytest
import torch

from tests.fast.backends.megatron_utils.update_weight.export_owner_fixtures import duplicate_param_model

from miles.backends.megatron_utils.update_weight.hf_weight_iterator_direct import (
    HfWeightIteratorDirect,
    _check_and_fix_partition,
    _get_megatron_local_param_infos,
)
from miles.backends.training_utils.weight_update.hf_weight_iterator import WeightUpdatePlacement
from miles.backends.training_utils.weight_update.hf_weight_iterator.bucketing import assemble_atomic_update_groups


__all__ = ["duplicate_param_model"]


class TestExportBackendOptions:
    @pytest.mark.parametrize("rank,expected", [(None, []), (128, ["q_lora_a_proj"])])
    def test_atomic_export_groups_use_the_backend_query_adapter_rank(
        self, rank: int | None, expected: list[str]
    ) -> None:
        """The exporter keeps fused query and KV adapter projections atomic when backend Q-LoRA is enabled."""
        iterator = object.__new__(HfWeightIteratorDirect)
        iterator.args = Namespace(backend=Namespace(q_lora_rank=rank))
        iterator.model_name = "deepseekv3"
        iterator.placement = WeightUpdatePlacement(gather_pp=True)

        groups = iterator._hf_atomic_update_groups()

        assert [group.key for group in groups] == expected
        if rank is not None:
            assert groups[0].suffixes == (
                ".self_attn.q_a_proj.weight",
                ".self_attn.kv_a_proj_with_mqa.weight",
            )

    @pytest.mark.parametrize("gather_pp", [True, False])
    def test_only_a_stage_local_stream_may_hold_none_of_an_atomic_group(self, gather_pp: bool) -> None:
        """A pipeline stage without decoder layers has no query and KV pair; the gathered model always has one."""
        iterator = object.__new__(HfWeightIteratorDirect)
        iterator.args = Namespace(backend=Namespace(q_lora_rank=128))
        iterator.model_name = "deepseekv3"
        iterator.placement = WeightUpdatePlacement(gather_pp=gather_pp)
        embedding = [("model.embed_tokens.weight", torch.zeros(1))]
        half_a_pair = [("model.layers.0.self_attn.q_a_proj.weight", torch.zeros(1))]

        groups = iterator._hf_atomic_update_groups()

        with nullcontext() if not gather_pp else pytest.raises(AssertionError, match="matched no params"):
            assert list(assemble_atomic_update_groups([embedding], groups)) == [embedding]
        with pytest.raises(AssertionError, match="Incomplete atomic update groups"):
            list(assemble_atomic_update_groups([half_a_pair], groups))

    @pytest.mark.parametrize(
        "swiglu,quick_geglu,name,stride,dimension,expected",
        [
            (True, False, "linear_fc1.weight", 1, -1, (2, 0)),
            (True, False, "linear_fc1.weight", 2, 1, (2, 1)),
            (False, True, "linear_fc1.weight", 1, -1, (2, 0)),
            (False, False, "linear_fc1.weight", 1, -1, (1, -1)),
            (True, False, "linear_fc2.weight", 1, 0, (1, 1)),
        ],
    )
    def test_export_partition_metadata_follows_the_gated_activation_without_rewriting_valid_dimensions(
        self, swiglu: bool, quick_geglu: bool, name: str, stride: int, dimension: int, expected: tuple[int, int]
    ) -> None:
        """A gated FC1 (SwiGLU or quick-GeGLU) fixes missing grouped-FC1 metadata but keeps an explicit dimension."""
        assert (
            _check_and_fix_partition(
                args=Namespace(backend=Namespace(swiglu=swiglu, quick_geglu=quick_geglu)),
                name=name,
                partition_stride=stride,
                partition_dim=dimension,
            )
            == expected
        )


class TestBackendMtpMetadata:
    @pytest.mark.parametrize("layers", [None, 1])
    def test_duplicate_pipeline_metadata_requires_backend_mtp_and_selects_the_lowest_owner(
        self, duplicate_param_model: object, layers: int | None
    ) -> None:
        """Duplicate PP metadata is legal only for MTP and resolves to one deterministic source rank."""
        args = Namespace(backend=Namespace(num_experts=None, mtp_num_layers=layers))
        if layers is None:
            with pytest.raises(AssertionError):
                _get_megatron_local_param_infos(args=args, model=[duplicate_param_model], gather_pp=True)
        else:
            infos, expert_infos = _get_megatron_local_param_infos(
                args=args, model=[duplicate_param_model], gather_pp=True
            )
            assert expert_infos == []
            assert len(infos) == 1
            assert infos[0].src_rank == 0
            assert tuple(infos[0].shape) == (2, 2)
