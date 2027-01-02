"""Keep BF16 attention projections independent of the number of tokens on each CP rank."""

from dataclasses import dataclass

import spmd_types as spmd
import torch
import torch.nn.functional as F
from torchtitan.models.common.linear import ColumnParallelLinear, RowParallelLinear


def _matmul(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    from sglang_tpu.rl.true_on_policy import matmul

    # Pallas reduces 512 columns at a time. GPT-OSS 20B has width 2880.
    padding = -x.shape[-1] % 512
    if padding:
        x = F.pad(x, (0, padding))
        weight = F.pad(weight, (0, padding))
    output = matmul(x, weight)
    assert output.dtype == x.dtype, f"GPT-OSS TPU matmul expected {x.dtype}, got {output.dtype}"
    return output


@spmd.register_autograd_function
class _Projection(torch.autograd.Function):
    @staticmethod
    def spmd_typecheck(*, x, weight):
        return spmd.rules.einsum("mk,nk->mn", x, weight, linear_in=(0, 1))

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x, weight)
        # The kernel returns x's dtype. Round only after adding the bias, as in TPU linear.
        return _matmul(x.float(), weight)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        x, weight = ctx.saved_tensors
        grad = grad.to(x.dtype)
        # The default matmul backward uses a row-count-dependent GEMM for dX.
        dx = _matmul(grad, weight.t()) if ctx.needs_input_grad[0] else None
        dw = grad.t().mm(x) if ctx.needs_input_grad[1] else None
        return dx, dw


class _TpuProjection:
    def _linear(self, input: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
        if input.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
            return super()._linear(input, weight, bias)
        output = _Projection.apply(input, weight)
        if bias is not None:
            output = output + bias
        return output.to(input.dtype)


class TpuGptOssQKV(_TpuProjection, ColumnParallelLinear):
    @dataclass(kw_only=True, slots=True)
    class Config(ColumnParallelLinear.Config):
        pass


class TpuGptOssOutput(_TpuProjection, RowParallelLinear):
    @dataclass(kw_only=True, slots=True)
    class Config(RowParallelLinear.Config):
        pass
