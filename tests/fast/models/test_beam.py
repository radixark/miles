import math
from types import SimpleNamespace

import pytest
import torch
from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="stage-b-cpu", labels=["megatron"])


@pytest.mark.parametrize("layer_number", [1, 2, 6, 52])
@pytest.mark.parametrize("is_attention", [True, False])
def test_residual_matches_sglang_depth_scaled_residual(layer_number, is_attention):
    depth_scaled_residual = pytest.importorskip("sglang.srt.models.beam").depth_scaled_residual
    from miles_plugins.models.beam import BeamResidual

    generator = torch.Generator(device="cpu").manual_seed(layer_number * 2 + is_attention)
    branch = (torch.randn(64, 512, generator=generator) * 3).bfloat16()
    residual = (torch.randn(64, 512, generator=generator) * 8).bfloat16()
    depth = 2 * layer_number + (0 if is_attention else 1)
    scales = (1.0 / math.sqrt(depth), math.sqrt(depth - 1) / math.sqrt(depth))
    module = BeamResidual(layer_number, is_attention)
    actual = module(training=False, fused=False)((branch, None), residual, 0.0)
    assert torch.equal(actual, depth_scaled_residual(branch, residual, scales))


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
