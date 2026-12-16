import json
import re
from types import SimpleNamespace

import pytest

from miles_plugins.models.deepseek_v4_1.arguments import validate_image_routing_args


def _hf_config(*, vision_n_layers=2, num_hidden_layers=2):
    return SimpleNamespace(
        model_type="deepseek_v41", vision_n_layers=vision_n_layers, num_hidden_layers=num_hidden_layers
    )


def _routing_args(**overrides):
    args = dict(
        freeze_e_score_correction_bias=True,
        moe_router_fusion=False,
        cuda_graph_impl="none",
        overlap_moe_expert_parallel_comm=False,
    )
    return SimpleNamespace(**(args | overrides))


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"freeze_e_score_correction_bias": False}, "--freeze-e-score-correction-bias"),
        ({"moe_router_fusion": True}, "--moe-router-fusion"),
        ({"cuda_graph_impl": "local"}, "--cuda-graph-impl"),
        ({"overlap_moe_expert_parallel_comm": True}, "--overlap-moe-expert-parallel-comm"),
    ],
)
def test_vision_checkpoint_rejects_what_its_image_routing_cannot_run_under(override, message):
    # Each of these would route image tokens with the text bias or crash on the first step.
    validate_image_routing_args(_routing_args(), _hf_config())
    with pytest.raises(ValueError, match=re.escape(message)):
        validate_image_routing_args(_routing_args(**override), _hf_config())


@pytest.mark.parametrize("flag", ["enable_cuda_graph", "external_cuda_graph"])
def test_the_deprecated_cuda_graph_flags_are_rejected_too(flag):
    # This runs before Megatron's validate_args folds them into cuda_graph_impl.
    with pytest.raises(ValueError, match=re.escape("--cuda-graph-impl")):
        validate_image_routing_args(_routing_args(**{flag: True}), _hf_config())


def test_text_only_checkpoint_skips_the_image_routing_checks():
    # A checkpoint without a vision tower keeps Megatron's router, so none of its settings are restricted.
    args = _routing_args(moe_router_fusion=True, cuda_graph_impl="local")
    validate_image_routing_args(args, _hf_config(vision_n_layers=0))


def test_other_deepseek_models_are_untouched():
    validate_image_routing_args(_routing_args(moe_router_fusion=True), SimpleNamespace(model_type="deepseek_v4"))
