import math

import torch
import torch.nn as nn

_MIN_TE_SITUGLU_ERROR = (
    "Kimi K3 native SiTU-GLU requires TransformerEngine >= 2.20.0 "
    "(https://github.com/NVIDIA/TransformerEngine/pull/3402, commit 13c977d6ef)."
)
_SUPPORTED_SITUGLU_DTYPES = (torch.float32, torch.float16, torch.bfloat16)
_TE_SITUGLU = None


def _get_te_situglu():
    global _TE_SITUGLU
    if _TE_SITUGLU is None:
        try:
            # Importing transformer_engine.pytorch loads libtransformer_engine and registers transformer_engine_torch.
            import transformer_engine.pytorch  # noqa: F401
            import transformer_engine_torch as tex

            _TE_SITUGLU = (tex.situglu, tex.dsituglu)
        except (ImportError, AttributeError) as exc:
            raise RuntimeError(_MIN_TE_SITUGLU_ERROR) from exc
    return _TE_SITUGLU


class _TESiTUGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, beta: float, linear_beta: float) -> torch.Tensor:
        ctx.beta = beta
        ctx.linear_beta = linear_beta
        if x.numel() == 0:
            ctx.save_for_backward(x)
            return torch.empty((*x.shape[:-1], x.shape[-1] // 2), device=x.device, dtype=x.dtype)
        situglu_fwd, _ = _get_te_situglu()
        x = x.contiguous()
        ctx.save_for_backward(x)
        return situglu_fwd(x, None, beta, linear_beta)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None, None]:
        (x,) = ctx.saved_tensors
        if x.numel() == 0:
            return torch.empty_like(x), None, None
        _, situglu_bwd = _get_te_situglu()
        if grad_output.dtype != x.dtype:
            grad_output = grad_output.to(x.dtype)
        grad_input = situglu_bwd(grad_output, x, None, ctx.beta, ctx.linear_beta)
        return grad_input, None, None


def situ_and_mul(
    x: torch.Tensor,
    beta: float = 4.0,
    linear_beta: float = 25.0,
) -> torch.Tensor:
    _get_te_situglu()
    if x.ndim == 0 or x.shape[-1] % 2 != 0:
        raise ValueError(f"Expected input with an even last dimension, got shape {tuple(x.shape)}")
    if not x.is_cuda:
        raise ValueError(f"situ_and_mul requires a CUDA tensor, got device {x.device}")
    if x.dtype not in _SUPPORTED_SITUGLU_DTYPES:
        raise ValueError(f"Unsupported dtype for situ_and_mul: {x.dtype}")
    beta = float(beta)
    linear_beta = float(linear_beta)
    if not math.isfinite(beta) or beta <= 0.0:
        raise ValueError(f"beta must be finite and positive, got {beta}")
    if not math.isfinite(linear_beta) or linear_beta <= 0.0:
        raise ValueError(f"linear_beta must be finite and positive, got {linear_beta}")
    return _TESiTUGLU.apply(x, beta, linear_beta)


class KimiRMSNorm(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        eps: float,
        device: torch.device | int | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, device=device, dtype=dtype))
        self.eps = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        normalized = hidden_states.float()
        normalized = normalized * torch.rsqrt(normalized.square().mean(dim=-1, keepdim=True) + self.eps)
        return self.weight * normalized.to(input_dtype)


def attn_res_aggregate(
    prefix_sum: torch.Tensor,
    block_residual: torch.Tensor,
    score_proj: nn.Linear,
    score_norm: KimiRMSNorm,
    output_norm: nn.Module,
) -> torch.Tensor:
    rows = torch.cat((block_residual, prefix_sum.unsqueeze(-2)), dim=-2)
    rows_float = rows.float()
    normalized = rows_float * torch.rsqrt(rows_float.square().mean(dim=-1, keepdim=True) + score_norm.eps)
    score_weight = score_norm.weight.float() * score_proj.weight.squeeze(0).float()
    scores = (normalized * score_weight).sum(dim=-1)
    probabilities = torch.softmax(scores, dim=-1)
    mixed = (probabilities.unsqueeze(-1) * rows_float).sum(dim=-2).to(rows.dtype)
    return output_norm(mixed)
