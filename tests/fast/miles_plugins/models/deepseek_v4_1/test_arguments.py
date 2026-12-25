import json
import re
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from miles.backends.training_utils.weight_update.hf_weight_iterator.checkpoint_towers import checkpoint_weight_map
from miles_plugins.models.deepseek_v4_1.mm_towers import _load_image_routing_biases, check_multimodal_setup
from miles_plugins.models.deepseek_v4_1.vision import DeepSeekV41VisionTower, load_vision_tower


def _mm_checkpoint(
    tmp_path,
    *,
    bias_layers=(0, 1),
    include_vision=True,
    vision_n_layers=2,
    model_type="deepseek_v41",
    index=True,
):
    config = {
        "model_type": model_type,
        "architectures": ["DeepseekV41ForCausalLM"],
        "image_token_id": 9,
        "text_config": {"model_type": "deepseek_v4", "num_hidden_layers": 2},
    }
    if vision_n_layers > 0:
        config["vision_config"] = {"model_type": "deepseek_v41_vision", "num_hidden_layers": vision_n_layers}
    (tmp_path / "config.json").write_text(json.dumps(config))
    keys = ["layers.0.attn.wq_a.weight"]
    if include_vision:
        keys += ["vision.blocks.0.attn.wqkv.weight", "image_start"]
    keys += [f"layers.{i}.ffn.gate.bias_vl" for i in bias_layers]
    if index:
        (tmp_path / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": dict.fromkeys(keys, "a.safetensors")})
        )
    else:
        save_file({key: torch.zeros(1) for key in keys}, tmp_path / "model.safetensors")
    return str(tmp_path)


def _mm_args(hf_checkpoint, *, backend_overrides=None, **overrides):
    backend = dict(
        context_parallel_size=1,
        mtp_num_layers=None,
        fp8_param_gather=False,
        moe_router_enable_expert_bias=True,
        freeze_e_score_correction_bias=True,
        moe_router_load_balancing_type="none",
        moe_n_hash_layers=0,
        moe_router_fusion=False,
        cuda_graph_impl="none",
        overlap_moe_expert_parallel_comm=False,
    )
    if backend_overrides:
        backend.update(backend_overrides)
    args = dict(
        hf_checkpoint=hf_checkpoint,
        multimodal_token_space_processing=True,
        qkv_format="thd",
        megatron_to_hf_mode="raw",
        enable_witness=False,
        allgather_cp=False,
        backend=SimpleNamespace(**backend),
    )
    return SimpleNamespace(**(args | overrides))


@pytest.mark.parametrize(
    ("override", "backend_overrides", "message"),
    [
        ({"multimodal_token_space_processing": False}, None, "--multimodal-token-space-processing"),
        ({"qkv_format": "bshd"}, None, "--qkv-format thd"),
        ({"megatron_to_hf_mode": "bridge"}, None, "--megatron-to-hf-mode raw"),
        ({}, {"mtp_num_layers": 1}, "MTP re-embeds"),
        ({"enable_witness": True}, None, "witness"),
        ({}, {"fp8_param_gather": True}, "--fp8-param-gather"),
        ({}, {"init_model_with_meta_device": True}, "--init-model-with-meta-device"),
        ({}, {"moe_router_enable_expert_bias": False}, "--moe-router-enable-expert-bias"),
        ({}, {"freeze_e_score_correction_bias": False}, "--freeze-e-score-correction-bias"),
        ({}, {"moe_router_load_balancing_type": "sinkhorn"}, "--moe-router-load-balancing-type sinkhorn"),
        ({}, {"moe_n_hash_layers": 1}, "--moe-n-hash-layers 0"),
        ({}, {"moe_router_fusion": True}, "--moe-router-fusion"),
        ({}, {"cuda_graph_impl": "local"}, "--cuda-graph-impl"),
        ({}, {"enable_cuda_graph": True}, "--cuda-graph-impl"),
        ({}, {"external_cuda_graph": True}, "--cuda-graph-impl"),
        ({}, {"overlap_moe_expert_parallel_comm": True}, "--overlap-moe-expert-parallel-comm"),
    ],
)
def test_multimodal_provider_rejects_unsupported_settings(tmp_path, override, backend_overrides, message):
    # Each of these would misplace image rows, route image tokens with the text bias, or crash on the first step.
    checkpoint = _mm_checkpoint(tmp_path)
    check_multimodal_setup(_mm_args(checkpoint))
    with pytest.raises(ValueError, match=re.escape(message)):
        check_multimodal_setup(_mm_args(checkpoint, backend_overrides=backend_overrides, **override))


def test_images_with_context_parallel_need_allgather_cp(tmp_path):
    # allgather CP gives each rank one contiguous chunk, which the image rows are placed into; zigzag does not.
    checkpoint = _mm_checkpoint(tmp_path)
    check_multimodal_setup(_mm_args(checkpoint, backend_overrides={"context_parallel_size": 2}, allgather_cp=True))
    with pytest.raises(ValueError, match="--allgather-cp"):
        check_multimodal_setup(_mm_args(checkpoint, backend_overrides={"context_parallel_size": 2}))


def test_images_accept_a_checkpoint_without_an_index(tmp_path):
    # A single-file checkpoint has no index; tensor names are read from the safetensors headers instead.
    ckpt = _mm_checkpoint(tmp_path, index=False)
    check_multimodal_setup(_mm_args(ckpt))
    assert checkpoint_weight_map(ckpt)["layers.0.ffn.gate.bias_vl"] == "model.safetensors"


def test_images_reject_text_only_checkpoint(tmp_path):
    checkpoint = _mm_checkpoint(tmp_path, vision_n_layers=0)
    with pytest.raises(ValueError, match="not a DeepSeek-V4.1 multimodal checkpoint"):
        check_multimodal_setup(_mm_args(checkpoint))


def test_images_need_the_vision_tensors_and_exact_routing_biases(tmp_path):
    # Missing a layer, carrying the wrong layer index set, or dropping vision.* while keeping bias_vl must all fail.
    missing_one = tmp_path / "missing_one"
    missing_one.mkdir()
    with pytest.raises(ValueError, match="missing 1 of 2"):
        check_multimodal_setup(_mm_args(_mm_checkpoint(missing_one, bias_layers=(0,))))

    wrong_indices = tmp_path / "wrong_indices"
    wrong_indices.mkdir()
    with pytest.raises(ValueError, match="layers.1.ffn.gate.bias_vl"):
        check_multimodal_setup(_mm_args(_mm_checkpoint(wrong_indices, bias_layers=(0, 2))))

    no_vision = tmp_path / "no_vision"
    no_vision.mkdir()
    with pytest.raises(ValueError, match="has_vision_tensors=False"):
        check_multimodal_setup(_mm_args(_mm_checkpoint(no_vision, include_vision=False)))


def test_load_vision_tower_ignores_image_routing_biases_and_keeps_fp32_norms(tmp_path):
    # checkpoint_towers streams bias_vl alongside vision.*; load_vision_tower must filter it out under strict=True.
    hf_config = SimpleNamespace(
        vision_n_layers=1,
        vision_dim=16,
        vision_n_heads=2,
        vision_inter_dim=24,
        vision_patch_size=14,
        vision_rope_theta=10000,
        vision_downsample_ratio=3,
        hidden_size=32,
    )
    tower = DeepSeekV41VisionTower(hf_config)
    fp32_norm = torch.linspace(0.5, 1.5, hf_config.vision_dim, dtype=torch.float32)
    assert not torch.equal(fp32_norm.bfloat16().float(), fp32_norm)
    state = {
        k: (fp32_norm if k == "vision.blocks.0.norm1.weight" else v.bfloat16()) for k, v in tower.state_dict().items()
    }
    state["layers.0.ffn.gate.bias_vl"] = torch.ones(8, dtype=torch.float32)
    save_file(state, str(tmp_path / "model.safetensors"))

    loaded = load_vision_tower(str(tmp_path), hf_config, device=torch.device("cpu"), dtype=torch.bfloat16)
    assert loaded.vision.blocks[0].norm1.weight.dtype == torch.float32
    assert torch.equal(loaded.vision.blocks[0].norm1.weight, fp32_norm)
    assert loaded.vision.patch_embed.proj.weight.dtype == torch.bfloat16


def test_load_image_routing_biases_loads_fp32_non_persistent_buffer_on_any_stage(tmp_path, monkeypatch):
    # Non-first pipeline stages still own DeepSeekV41Router layers and must load their exact layer_number - 1 bias_vl.
    class FakeRouter(torch.nn.Module):
        def __init__(self, num_experts: int):
            super().__init__()
            self.register_buffer("_vl_routing_bias", torch.zeros(num_experts, dtype=torch.float32), persistent=False)

    def _mark_keep_in_fp32(tensor):
        tensor.keep_in_fp32 = True
        return tensor

    fake_mcore_mod = ModuleType("megatron.core.transformer.module")
    fake_mcore_mod.mark_keep_in_fp32 = _mark_keep_in_fp32
    fake_dsv41_mod = ModuleType("miles_plugins.models.deepseek_v4_1.deepseek_v4_1")
    fake_dsv41_mod.DeepSeekV41Router = FakeRouter

    for mod_name in ("megatron", "megatron.core", "megatron.core.transformer"):
        if mod_name not in sys.modules:
            monkeypatch.setitem(sys.modules, mod_name, ModuleType(mod_name))
    monkeypatch.setitem(sys.modules, "megatron.core.transformer.module", fake_mcore_mod)
    monkeypatch.setitem(sys.modules, "miles_plugins.models.deepseek_v4_1.deepseek_v4_1", fake_dsv41_mod)

    expected_bias = torch.linspace(-0.5, 0.5, 8, dtype=torch.float32)
    assert not torch.equal(expected_bias.bfloat16().float(), expected_bias)
    save_file(
        {
            "layers.0.ffn.gate.bias_vl": torch.zeros(8, dtype=torch.float32),
            "layers.1.ffn.gate.bias_vl": expected_bias,
        },
        str(tmp_path / "model.safetensors"),
    )

    router = FakeRouter(8)
    stage_model = SimpleNamespace(
        decoder=SimpleNamespace(layers=[SimpleNamespace(layer_number=2, mlp=SimpleNamespace(router=router))])
    )
    _load_image_routing_biases(stage_model, str(tmp_path), torch.device("cpu"))

    assert router._vl_routing_bias.dtype == torch.float32
    assert getattr(router._vl_routing_bias, "keep_in_fp32", False) is True
    assert "_vl_routing_bias" not in router.state_dict()
    assert torch.equal(router._vl_routing_bias, expected_bias)
