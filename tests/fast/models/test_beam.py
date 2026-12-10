import math
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="stage-b-cpu", labels=["megatron"])

BeamConfig = pytest.importorskip("sglang.srt.configs.beam").BeamConfig


def test_hf_loader_registers_the_beam_config_in_a_fresh_process(tmp_path):
    BeamConfig().save_pretrained(tmp_path)
    code = """
import sys
from miles.utils.hf_utils.config import load_hf_config
assert load_hf_config(sys.argv[1]).model_type == "beam"
assert "megatron.bridge" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code, str(tmp_path)], check=True, capture_output=True, text=True)


def _residual_case(layer_number, is_attention):
    from miles_plugins.models.beam import BeamResidual

    generator = torch.Generator(device="cpu").manual_seed(layer_number * 2 + is_attention)
    branch = (torch.randn(64, 512, generator=generator) * 3).bfloat16()
    residual = (torch.randn(64, 512, generator=generator) * 8).bfloat16()
    depth = 2 * layer_number + (0 if is_attention else 1)
    scales = (1.0 / math.sqrt(depth), math.sqrt(depth - 1) / math.sqrt(depth))
    return BeamResidual(layer_number, is_attention), branch, residual, scales


@pytest.mark.parametrize("layer_number", [1, 2, 6, 52])
@pytest.mark.parametrize("is_attention", [True, False])
def test_residual_matches_sglang_depth_scaled_residual(layer_number, is_attention):
    depth_scaled_residual = pytest.importorskip("sglang.srt.models.beam").depth_scaled_residual
    module, branch, residual, scales = _residual_case(layer_number, is_attention)
    actual = module(training=False, fused=False)((branch, None), residual, 0.0)
    assert torch.equal(actual, depth_scaled_residual(branch, residual, scales))


def test_residual_gradients_are_the_depth_scales():
    module, branch, residual, scales = _residual_case(3, False)
    branch.requires_grad_()
    residual.requires_grad_()
    module(training=True, fused=False)((branch, None), residual, 0.0).float().sum().backward()
    assert torch.equal(branch.grad, torch.full_like(branch, scales[0]))
    assert torch.equal(residual.grad, torch.full_like(residual, scales[1]))


def test_ssmax_scaling_matches_sglang_apply_ssmax():
    sglang_beam = pytest.importorskip("sglang.srt.models.beam")
    from miles_plugins.models.beam import _apply_ssmax

    generator = torch.Generator(device="cpu").manual_seed(0)
    query = (torch.randn(5120, 1, 6, 16, generator=generator) * 4).bfloat16()
    positions = torch.arange(5120).float()
    expected = sglang_beam.apply_ssmax(query.flatten(1), sglang_beam.compute_ssmax_scale(positions))
    assert torch.equal(_apply_ssmax(query, positions).flatten(1), expected)


def test_output_gate_matches_sglang_attention_gate():
    gate_op = pytest.importorskip("sglang.kernels.ops.elementwise.beam_fused").BeamAttentionGateOp()
    from miles_plugins.models.beam import BeamSelfAttention

    heads, head_dim = 6, 16
    generator = torch.Generator(device="cpu").manual_seed(0)
    x = (torch.randn(64, 2, heads * head_dim, generator=generator) * 3).bfloat16()
    gate = (torch.randn(64, 2, heads * head_dim, generator=generator) * 2).bfloat16()
    bias = torch.randn(heads, generator=generator).bfloat16()
    attention = SimpleNamespace(output_gate_bias=SimpleNamespace(bias=bias))
    actual = BeamSelfAttention._apply_output_gate(attention, x, gate)
    expected = gate_op.forward_native(x.flatten(0, 1), gate.flatten(0, 1), bias, head_dim)
    assert actual.dtype == x.dtype
    assert torch.equal(actual.flatten(0, 1), expected)


def test_lora_targets_cover_every_beam_projection():
    from miles.utils.lora.hf_lora_targets import resolve_hf_lora_targets
    from miles.utils.lora.utils import matches_lora_target

    config = BeamConfig(num_hidden_layers=2, mlp_layer_types=["dense", "sparse"], num_experts=16)
    modules = ["model.embed_tokens", "lm_head"]
    for layer, kind in enumerate(config.mlp_layer_types):
        prefix = f"model.layers.{layer}"
        modules += [f"{prefix}.self_attn.{name}" for name in ("q_proj", "k_proj", "v_proj", "gate_proj", "o_proj")]
        mlps = [f"{prefix}.mlp"]
        if kind == "sparse":
            modules.append(f"{prefix}.mlp.gate")
            mlps = [f"{prefix}.mlp.experts.{expert}" for expert in range(config.num_experts)]
        modules += [f"{mlp}.{name}" for mlp in mlps for name in ("gate_proj", "up_proj", "down_proj")]
    targets = resolve_hf_lora_targets(config.to_dict())
    adapted = {module for module in modules if any(matches_lora_target(module, target) for target in targets)}
    # Every linear projection, including the attention output gate and each routed expert; not the router.
    assert adapted == {module for module in modules if module.endswith("_proj")}
