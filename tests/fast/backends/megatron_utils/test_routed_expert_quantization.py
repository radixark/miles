"""Routing of online-update quantization for rollout routed experts."""

from types import SimpleNamespace

import pytest
import torch

from miles.backends.megatron_utils.megatron_to_hf import processors

_EXPERT = "module.module.decoder.layers.3.mlp.experts.linear_fc1.weight7"
_SHARED_EXPERT = "module.module.decoder.layers.3.mlp.shared_experts.linear_fc1.weight"
_FP8_CONFIG = {"quant_method": "fp8", "weight_block_size": [128, 128]}


@pytest.fixture
def quantizers(monkeypatch):
    calls = []
    for name in (
        "quantize_params_fp8",
        "quantize_params_mxfp4",
        "quantize_params_nvfp4",
        "quantize_routed_expert_params_mxfp8",
    ):
        monkeypatch.setattr(processors, name, lambda *args, _name=name: calls.append(_name) or [])
    return calls


@pytest.mark.parametrize(
    ("expert_format", "expected"),
    [
        (None, "quantize_params_fp8"),
        ("mxfp8", "quantize_routed_expert_params_mxfp8"),
        ("mxfp4", "quantize_params_mxfp4"),
    ],
)
def test_routed_experts_follow_the_rollout_format(quantizers, expert_format, expected):
    args = SimpleNamespace(rollout_routed_expert_format=expert_format)

    processors.quantize_params(args, _EXPERT, [], _FP8_CONFIG)

    assert quantizers == [expected]


@pytest.mark.parametrize("expert_format", ["mxfp8", "mxfp4"])
def test_other_weights_stay_block_wise_fp8(quantizers, expert_format):
    args = SimpleNamespace(rollout_routed_expert_format=expert_format)

    processors.quantize_params(args, _SHARED_EXPERT, [], _FP8_CONFIG)

    assert quantizers == ["quantize_params_fp8"]


@pytest.mark.parametrize("expert_format", ["mxfp8", "mxfp4"])
def test_routed_experts_excluded_by_the_checkpoint_stay_on_the_fp8_path(quantizers, expert_format):
    args = SimpleNamespace(rollout_routed_expert_format=expert_format)
    config = _FP8_CONFIG | {"modules_to_not_convert": ["layers.3.ffn.experts"]}

    processors.quantize_params(args, _EXPERT, [("layers.3.ffn.experts.7.w1.weight", None)], config)

    assert quantizers == ["quantize_params_fp8"]


# as nvidia/GLM-5.3-NVFP4 declares it
_MODELOPT_MIXED_CONFIG = {
    "quant_method": "modelopt",
    "quant_algo": "MIXED_PRECISION",
    "ignore": ["model.layers.78*"],
    "quantized_layers": {
        "model.layers.0.mlp.gate_proj": {"quant_algo": "FP8"},
        "model.layers.0.mlp.up_proj": {"quant_algo": "FP8"},
        "model.layers.3.mlp.experts": {"quant_algo": "NVFP4", "group_size": 16},
    },
}


def test_modelopt_mixed_precision_quantizes_each_module_with_its_own_algorithm(quantizers):
    def quantize(megatron_name, *hf_names):
        named = [(name, torch.tensor([[1.0, -2.0]])) for name in hf_names]
        return named, processors.quantize_params(SimpleNamespace(), megatron_name, named, _MODELOPT_MIXED_CONFIG)

    quantize(_EXPERT, "model.layers.3.mlp.experts.7.gate_proj.weight", "model.layers.3.mlp.experts.7.up_proj.weight")
    assert quantizers == ["quantize_params_nvfp4"]

    for megatron_name, hf_name in (
        (_SHARED_EXPERT, "model.layers.3.mlp.shared_experts.gate_proj.weight"),
        (
            "module.module.mtp.layers.0.mlp.experts.linear_fc1.weight7",
            "model.layers.78.mlp.experts.7.gate_proj.weight",
        ),
        ("module.module.decoder.layers.0.self_attention.linear_proj.weight", "model.layers.0.self_attn.o_proj.weight"),
    ):
        named, exported = quantize(megatron_name, hf_name)
        assert exported is named

    dense = ("model.layers.0.mlp.gate_proj", "model.layers.0.mlp.up_proj")
    _, exported = quantize("module.module.decoder.layers.0.mlp.linear_fc1.weight", *(f"{m}.weight" for m in dense))
    assert [name for name, _ in exported] == [f"{m}.{suffix}" for m in dense for suffix in ("weight", "weight_scale")]
    weight, scale = exported[0][1], exported[1][1]
    assert (weight.dtype, scale.shape) == (torch.float8_e4m3fn, ())
    torch.testing.assert_close(weight.float() * scale, torch.tensor([[1.0, -2.0]]), rtol=1 / 16, atol=0)
    assert quantizers == ["quantize_params_nvfp4"]


def test_modelopt_mixed_precision_refuses_an_algorithm_it_cannot_export(quantizers):
    layers = {"model.layers.3.mlp.experts": {"quant_algo": "W4A16_NVFP4"}}
    named = [("model.layers.3.mlp.experts.7.gate_proj.weight", None)]

    with pytest.raises(NotImplementedError, match="W4A16_NVFP4"):
        processors.quantize_params(
            SimpleNamespace(), _EXPERT, named, _MODELOPT_MIXED_CONFIG | {"quantized_layers": layers}
        )
