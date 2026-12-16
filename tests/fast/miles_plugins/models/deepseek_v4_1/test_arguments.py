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


def _mm_checkpoint(tmp_path, *, routing_biases=2, index=True):
    config = {
        "model_type": "deepseek_v41",
        "architectures": ["DeepseekV41ForCausalLM"],
        "image_token_id": 9,
        "text_config": {"model_type": "deepseek_v4", "num_hidden_layers": 2},
        "vision_config": {"model_type": "deepseek_v41_vision", "num_hidden_layers": 2},
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    keys = ["layers.0.attn.wq_a.weight", "vision.blocks.0.attn.wqkv.weight", "image_start"]
    keys += [f"layers.{i}.ffn.gate.bias_vl" for i in range(routing_biases)]
    if index:
        (tmp_path / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": dict.fromkeys(keys, "a.safetensors")})
        )
    else:
        import torch
        from safetensors.torch import save_file

        save_file({key: torch.zeros(1) for key in keys}, tmp_path / "model.safetensors")
    return str(tmp_path)


def _mm_args(hf_checkpoint, *, context_parallel_size=1, mtp_num_layers=None, **overrides):
    args = dict(
        hf_checkpoint=hf_checkpoint,
        multimodal_token_space_processing=True,
        qkv_format="thd",
        megatron_to_hf_mode="raw",
        enable_witness=False,
        backend=SimpleNamespace(context_parallel_size=context_parallel_size, mtp_num_layers=mtp_num_layers),
    )
    return SimpleNamespace(**(args | overrides))


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"multimodal_token_space_processing": False}, "--multimodal-token-space-processing"),
        ({"qkv_format": "bshd"}, "--qkv-format thd"),
        ({"context_parallel_size": 2}, "--context-parallel-size 1"),
        ({"megatron_to_hf_mode": "bridge"}, "--megatron-to-hf-mode raw"),
        ({"mtp_num_layers": 1}, "MTP re-embeds"),
        ({"enable_witness": True}, "witness"),
    ],
)
def test_images_reject_what_the_vision_tower_cannot_run_under(tmp_path, override, message):
    # Each of these would misplace the image rows or crash on the first batch.
    from miles_plugins.models.deepseek_v4_1.mm_towers import check_multimodal_setup

    checkpoint = _mm_checkpoint(tmp_path)
    check_multimodal_setup(_mm_args(checkpoint))
    with pytest.raises(ValueError, match=re.escape(message)):
        check_multimodal_setup(_mm_args(checkpoint, **override))


def test_images_accept_a_checkpoint_without_an_index(tmp_path):
    # A single-file checkpoint has no index; the biases are counted from the safetensors headers instead.
    from miles_plugins.models.deepseek_v4_1.mm_towers import check_multimodal_setup

    check_multimodal_setup(_mm_args(_mm_checkpoint(tmp_path, index=False)))


def test_images_need_the_vision_tensors(tmp_path):
    # SGLang only warns about missing weights, so a checkpoint cast without them would serve garbage biases.
    from miles_plugins.models.deepseek_v4_1.mm_towers import check_multimodal_setup

    checkpoint = _mm_checkpoint(tmp_path, routing_biases=1)
    with pytest.raises(ValueError, match="1 of 2"):
        check_multimodal_setup(_mm_args(checkpoint))
