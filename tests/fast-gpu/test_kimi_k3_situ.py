"""TransformerEngine native SiTU-GLU contract for Kimi K3 / Kimi K3.1."""

import sys

import pytest
import torch
from tests.ci.ci_register import register_cuda_ci

from miles_plugins.models.kimi_k3 import ops as kimi_k3_ops
from miles_plugins.models.kimi_k3.ops import situ_and_mul

register_cuda_ci(
    est_time=30, suite="stage-b-2-gpu-h200", labels=["miles-plugin"], hardware=["hopper", "blackwell"], num_gpus=1
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _reference_situ_and_mul(x: torch.Tensor, beta: float = 4.0, linear_beta: float = 25.0) -> torch.Tensor:
    gate, linear = torch.chunk(x.float(), 2, dim=-1)
    gate = beta * torch.tanh(gate / beta) * torch.sigmoid(gate)
    linear = linear_beta * torch.tanh(linear / linear_beta)
    return (gate * linear).to(x.dtype)


@pytest.mark.parametrize("dtype,rtol,atol", [(torch.bfloat16, 1.6e-2, 1e-2), (torch.float32, 1e-5, 1e-5)])
@pytest.mark.parametrize("shape", [(128, 3072), (17, 192), (16, 4, 1536)])
@pytest.mark.parametrize("betas", [(4.0, 25.0), (3.0, 12.0)])
def test_situ_and_mul_matches_reference_fwd_bwd(dtype, rtol, atol, shape, betas):
    beta, linear_beta = betas
    torch.manual_seed(0)
    x0 = torch.randn(*shape, device="cuda", dtype=dtype) * 5.0
    dy = torch.randn(*shape[:-1], shape[-1] // 2, device="cuda", dtype=dtype)

    x_ref = x0.clone().requires_grad_(True)
    y_ref = _reference_situ_and_mul(x_ref, beta=beta, linear_beta=linear_beta)
    y_ref.backward(dy)

    x_te = x0.clone().requires_grad_(True)
    y_te = situ_and_mul(x_te, beta=beta, linear_beta=linear_beta)
    y_te.backward(dy)

    assert y_te.shape == y_ref.shape and y_te.dtype == dtype
    torch.testing.assert_close(y_te, y_ref, rtol=rtol, atol=atol)
    torch.testing.assert_close(x_te.grad, x_ref.grad, rtol=rtol, atol=atol)


def test_situ_and_mul_noncontiguous_and_mismatched_grad_dtype():
    torch.manual_seed(1)
    base = torch.randn(32, 2, 3072, device="cuda", dtype=torch.bfloat16) * 4.0
    x_ref = base.transpose(0, 1).clone().requires_grad_(True)
    x_te = base.transpose(0, 1).clone().requires_grad_(True)
    assert not x_te.is_contiguous()

    dy_base = torch.randn(1536, 2, 32, device="cuda", dtype=torch.float32)
    dy = dy_base.permute(1, 2, 0)
    assert not dy.is_contiguous()

    y_ref = _reference_situ_and_mul(x_ref)
    y_ref.backward(dy.to(torch.bfloat16))

    y_te = situ_and_mul(x_te)
    y_te.backward(dy)

    torch.testing.assert_close(y_te, y_ref, rtol=1.6e-2, atol=1e-2)
    torch.testing.assert_close(x_te.grad, x_ref.grad, rtol=1.6e-2, atol=1e-2)


def test_situ_and_mul_handles_empty_moe_rank_tensor():
    """Zero-token EP ranks pass (0, 2*H) into TEGroupedMLP; Blackwell TMA fails if rows == 0 reaches TE."""
    x = torch.empty(0, 6144, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y = situ_and_mul(x)
    assert y.shape == (0, 3072) and y.dtype == torch.bfloat16 and y.is_cuda and y.requires_grad
    y.backward(torch.empty_like(y))
    assert x.grad is not None and x.grad.shape == (0, 6144) and x.grad.dtype == torch.bfloat16

    with torch.no_grad():
        y_nograd = situ_and_mul(x.detach())
    assert y_nograd.shape == (0, 3072) and not y_nograd.requires_grad


def test_situ_and_mul_validation_and_missing_te_error(monkeypatch: pytest.MonkeyPatch):
    x = torch.randn(4, 16, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="even last dimension"):
        situ_and_mul(torch.randn(4, 15, device="cuda", dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="CUDA tensor"):
        situ_and_mul(torch.randn(4, 16, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="beta"):
        situ_and_mul(x, beta=0.0)
    with pytest.raises(ValueError, match="linear_beta"):
        situ_and_mul(x, linear_beta=float("inf"))

    monkeypatch.setattr(kimi_k3_ops, "_TE_SITUGLU", None)
    monkeypatch.setitem(sys.modules, "transformer_engine_torch", object())
    with pytest.raises(RuntimeError, match="TransformerEngine >= 2.20.0"):
        situ_and_mul(x)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
