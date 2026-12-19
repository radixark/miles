"""Exercise checkpoint scope on CPU; numerical NVFP4 kernels are covered by GPU tests."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import safetensors.torch
import torch
from tools import convert_hf_to_nvfp4 as converter

LAYER_ROOTS = (
    "model.layers",
    "language_model.model.layers",
    "model.language_model.layers",
    "language_model.layers",
    "layers",
)
EXPERT = ".mlp.experts.0."


@pytest.fixture
def fake_quantizers(monkeypatch):
    calls = []

    def output(weight):
        rows, cols = weight.shape
        return (
            torch.zeros((rows, cols // 2), dtype=torch.uint8),
            torch.ones((rows, cols // 16)).to(torch.float8_e4m3fn),
            torch.tensor(1.0),
        )

    def single(weight):
        calls.append("single")
        return output(weight)

    def pair(gate, up):
        calls.append("pair")
        return output(gate), output(up)

    monkeypatch.setattr(converter, "quantize_nvfp4", single)
    monkeypatch.setattr(converter, "nvfp4_quantize_1d_pair", pair)
    return calls


def _convert(tmp_path, config, shards, **kwargs):
    source, target = tmp_path / "source", tmp_path / "converted"
    source.mkdir()
    (source / "config.json").write_text(json.dumps(config))
    for filename, tensors in shards.items():
        safetensors.torch.save_file(tensors, source / filename)
    converter.convert_nvfp4(str(source), str(target), "cpu", **kwargs)
    index = json.loads((target / "model.safetensors.index.json").read_text())
    actual = {}
    for filename in set(index["weight_map"].values()):
        tensors = safetensors.torch.load_file(target / filename)
        assert all(index["weight_map"][name] == filename for name in tensors)
        actual.update(tensors)
    assert set(index["weight_map"]) == set(actual)
    assert index["metadata"]["total_size"] == sum(t.numel() * t.element_size() for t in actual.values())
    cfg = json.loads((target / "config.json").read_text())
    quant_cfg = json.loads((target / "hf_quant_config.json").read_text())
    ignore = cfg["quantization_config"]["ignore"]
    assert ignore == quant_cfg["quantization"]["exclude_modules"]
    return actual, ignore, cfg


def _assert_unchanged(actual, name, original, ignore):
    assert actual[name].dtype == original.dtype
    assert torch.equal(actual[name], original)
    module = name.removesuffix(".weight")
    assert not any(f"{module}.{suffix}" in actual for suffix in ("weight_scale", "weight_scale_2", "input_scale"))
    assert any(module == rule or module.startswith(rule.rstrip(".") + ".") for rule in ignore)


@pytest.mark.parametrize("root", LAYER_ROOTS)
def test_selector_is_bounded_to_language_decoder(root):
    weight = torch.ones((2, 16), dtype=torch.bfloat16)
    assert converter.should_quantize(f"{root}.69{EXPERT}down_proj.weight", weight, num_hidden_layers=70)
    assert not converter.should_quantize(f"{root}.70{EXPERT}down_proj.weight", weight, num_hidden_layers=70)
    assert not converter.should_quantize(f"{root}.0.mlp.shared_experts.down_proj.weight", weight)
    assert not converter.should_quantize(f"{root}.0.mlp.shared_expert.experts.0.down_proj.weight", weight)
    assert not converter.should_quantize(f"{root}.0.mlp.down_proj.weight", weight)
    assert not converter.should_quantize(f"{root}.0{EXPERT}down_proj.weight", weight, ("down_proj",))


@pytest.mark.parametrize(
    "root",
    [
        "model.mtp.layers",
        "model.mtp_layers",
        "mtp.layers",
        "visual.layers",
        "audio_encoder.layers",
        "speech_embeddings.layers",
        "vision.model.layers",
        "model.visual.layers",
    ],
)
def test_non_language_experts_are_not_candidates(root):
    # An unsupported shape in an excluded tower must never reach quantizer validation.
    assert not converter.should_quantize(f"{root}.0{EXPERT}gate_proj.weight", torch.ones((2, 7)))


def test_mimo_multimodal_checkpoint_scope_and_cross_shard_pair(tmp_path, fake_quantizers):
    # MiMo-V2.6-Pro-RL uses a flat 70-layer text config and a separate model.mtp namespace.
    config = {
        "model_type": "mimo_v2",
        "num_hidden_layers": 70,
        "num_nextn_predict_layers": 1,
        "vision_config": {},
        "audio_config": {},
    }
    main = f"model.layers.69{EXPERT}"
    gate, up, down = (main + suffix + ".weight" for suffix in ("gate_proj", "up_proj", "down_proj"))
    excluded = [
        f"model.mtp.layers.0{EXPERT}gate_proj.weight",
        f"model.layers.70{EXPERT}gate_proj.weight",
        f"visual.layers.0{EXPERT}gate_proj.weight",
        f"audio_encoder.layers.0{EXPERT}gate_proj.weight",
        f"speech_embeddings.layers.0{EXPERT}gate_proj.weight",
        "model.mtp.layers.0.block_sparse_moe.experts.0.w1.weight",
        "audio_encoder.layers.0.moe.experts.0.w2.weight",
        "model.mtp.layers.0.mlp.experts.gate_up_proj.weight",
        "model.layers.69.mlp.shared_experts.gate_proj.weight",
        "model.layers.69.self_attn.q_proj.weight",
        "lm_head.weight",
    ]
    preserved = {name: torch.full((2, 16), idx + 1, dtype=torch.bfloat16) for idx, name in enumerate(excluded)}
    bank_name = "model.mtp.layers.0.mlp.experts.gate_up_proj.weight"
    preserved[bank_name] = torch.ones((2, 2, 16), dtype=torch.bfloat16)
    weight = torch.ones((2, 16), dtype=torch.bfloat16)
    actual, ignore, cfg = _convert(
        tmp_path,
        config,
        {"a.safetensors": {gate: weight, down: weight.clone(), **preserved}, "b.safetensors": {up: weight}},
    )
    assert sorted(fake_quantizers) == ["pair", "single"]
    assert cfg["model_type"] == "mimo_v2" and cfg["num_hidden_layers"] == 70
    for name in (gate, up, down):
        module = name.removesuffix(".weight")
        assert actual[name].dtype == torch.uint8 and actual[name].shape == (2, 8)
        assert all(f"{module}.{suffix}" in actual for suffix in ("weight_scale", "weight_scale_2", "input_scale"))
        assert not any(module == rule or module.startswith(rule.rstrip(".") + ".") for rule in ignore)
    for name, original in preserved.items():
        _assert_unchanged(actual, name, original, ignore)
        if ".experts." in name:
            assert name.split(".experts.", 1)[0] + ".experts" in ignore


@pytest.mark.parametrize("root", LAYER_ROOTS[1:])
def test_nested_text_config_controls_layer_bounds_and_bf16_edges(tmp_path, fake_quantizers, root):
    # The outer count deliberately disagrees: language depth must come from text_config.
    config = {
        "num_hidden_layers": 99,
        "text_config": {"num_hidden_layers": 3, "quantization_config": {"quant_method": "fp8"}},
    }
    tensors = {
        f"{root}.{idx}{EXPERT}down_proj.weight": torch.full((2, 16), idx + 1, dtype=torch.bfloat16) for idx in range(4)
    }
    actual, ignore, cfg = _convert(
        tmp_path, config, {"model.safetensors": tensors}, num_layers_at_start_in_bf16=1, num_layers_at_end_in_bf16=1
    )
    assert fake_quantizers == ["single"]
    assert cfg["text_config"]["quantization_config"]["ignore"] == ignore
    assert cfg["text_config"]["quantization_config"]["quant_algo"] == "NVFP4"
    assert cfg["text_config"]["quantization_config"]["quant_method"] == "modelopt"
    for name, original in tensors.items():
        if name == f"{root}.1{EXPERT}down_proj.weight":
            assert actual[name].dtype == torch.uint8
        else:
            _assert_unchanged(actual, name, original, ignore)
    assert {f"{root}.0.", f"{root}.2."}.issubset(ignore)
    assert not any(rule.startswith("model.layers.") for rule in ignore)


def test_fused_3d_routed_experts_unfold_to_per_expert_nvfp4_and_skip_mtp(tmp_path, fake_quantizers):
    config = {"model_type": "qwen4_moe", "text_config": {"num_hidden_layers": 2}}
    gate_up = torch.ones((2, 8, 16), dtype=torch.bfloat16)
    down = torch.ones((2, 16, 16), dtype=torch.bfloat16)
    mtp_gate_up = torch.full((2, 8, 16), 3.0, dtype=torch.bfloat16)
    shared = torch.full((4, 16), 2.0, dtype=torch.bfloat16)
    tensors = {
        "model.language_model.layers.0.mlp.experts.gate_up_proj": gate_up,
        "model.language_model.layers.0.mlp.experts.down_proj": down,
        "model.language_model.layers.1.mlp.experts.gate_up_proj": gate_up.clone(),
        "model.language_model.layers.1.mlp.experts.down_proj": down.clone(),
        "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight": shared,
        "mtp.layers.0.mlp.experts.gate_up_proj": mtp_gate_up,
    }
    actual, ignore, _cfg = _convert(tmp_path, config, {"model.safetensors": tensors}, num_layers_at_end_in_bf16=1)
    assert fake_quantizers.count("pair") == 2
    assert fake_quantizers.count("single") == 2
    assert "model.language_model.layers.0.mlp.experts.gate_up_proj" not in actual
    assert "model.language_model.layers.0.mlp.experts.down_proj" not in actual
    for expert_idx in range(2):
        for proj, expected_shape in (("gate_proj", (4, 8)), ("up_proj", (4, 8)), ("down_proj", (16, 8))):
            stem = f"model.language_model.layers.0.mlp.experts.{expert_idx}.{proj}"
            assert actual[f"{stem}.weight"].dtype == torch.uint8
            assert actual[f"{stem}.weight"].shape == expected_shape
            assert all(f"{stem}.{suffix}" in actual for suffix in ("weight_scale", "weight_scale_2", "input_scale"))
    assert "model.language_model.layers.0.mlp.experts" not in ignore
    assert {
        "model.language_model.layers.1.",
        "model.language_model.layers.1.mlp.experts",
        "model.language_model.layers.0.mlp.shared_expert.gate_proj",
        "mtp.layers.0.mlp.experts",
    }.issubset(ignore)
    assert torch.equal(actual["model.language_model.layers.1.mlp.experts.gate_up_proj"], gate_up)
    assert torch.equal(actual["mtp.layers.0.mlp.experts.gate_up_proj"], mtp_gate_up)


@pytest.mark.parametrize(
    "prefix, eligible",
    [
        ("decoder", True),
        ("module.module.decoder", True),
        ("language_model.decoder", True),
        ("module.language_model.decoder", True),
        ("mtp", False),
        ("module.module.mtp", False),
        ("mtp.decoder", False),
        ("mtp.layers.0.transformer_layer.decoder", False),
        ("vision_model.decoder", False),
        ("audio_encoder.decoder", False),
        ("module.vision_model.decoder", False),
    ],
)
def test_runtime_quantizer_only_dispatches_main_language_decoder(monkeypatch, prefix, eligible):
    # Load this leaf directly so CPU tests need neither Megatron nor other processor backends.
    path = (
        Path(__file__).resolve().parents[2]
        / "miles/backends/megatron_utils/megatron_to_hf/processors/quantizer_nvfp4.py"
    )
    spec = importlib.util.spec_from_file_location("nvfp4_scope_quantizer", path)
    quantizer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(quantizer)
    original, converted = [], [("quantized", torch.zeros(1))]
    monkeypatch.setattr(quantizer, "_quantize_moe_params", lambda *_: converted)
    args = SimpleNamespace(backend=SimpleNamespace(), extra_high_precision_layers_megatron=None)
    actual = quantizer.quantize_params_nvfp4(
        args, f"{prefix}.layers.0.mlp.experts.linear_fc2.weight0", original, {"quant_method": "nvfp4"}
    )
    assert actual is (converted if eligible else original)
