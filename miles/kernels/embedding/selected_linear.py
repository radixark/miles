"""CUDA linear projection at per-row vocabulary IDs without an [N, K, H] weight gather."""

import torch
import triton
import triton.language as tl


@triton.jit
def _selected_forward(
    H, W, IDS, Y, K: tl.constexpr, D: tl.constexpr, V: tl.constexpr, BK: tl.constexpr, BD: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    k = tl.program_id(1) * BK + tl.arange(0, BK)
    d = tl.arange(0, BD)
    ids = tl.load(IDS + row * K + k, k < K, other=-1).to(tl.int64)
    valid = (ids >= 0) & (ids < V)
    h = tl.load(H + row * D + d, d < D, other=0).to(tl.float32)
    w = tl.load(W + ids[:, None] * D + d[None, :], valid[:, None] & (d[None, :] < D), other=0).to(tl.float32)
    tl.store(Y + row * K + k, tl.sum(w * h[None, :], axis=1), k < K)


@triton.jit
def _selected_backward(
    H,
    W,
    IDS,
    DY,
    DH,
    DW,
    K: tl.constexpr,
    D: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BD: tl.constexpr,
    NEED_DH: tl.constexpr,
    NEED_DW: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    d = tl.program_id(1) * BD + tl.arange(0, BD)
    if NEED_DW:
        h = tl.load(H + row * D + d, d < D, other=0).to(tl.float32)
    dh = tl.full((BD,), 0, tl.float32)
    for start in range(tl.cdiv(K, BK)):
        k = start * BK + tl.arange(0, BK)
        ids = tl.load(IDS + row * K + k, k < K, other=-1).to(tl.int64)
        valid = (ids >= 0) & (ids < V)
        g = tl.load(DY + row * K + k, valid, other=0).to(tl.float32)
        offset = ids[:, None] * D + d[None, :]
        mask = valid[:, None] & (d[None, :] < D)
        if NEED_DH:
            w = tl.load(W + offset, mask, other=0).to(tl.float32)
            dh += tl.sum(w * g[:, None], axis=0)
        if NEED_DW:
            # The same vocabulary row can occur in several responses and twice in the same row.
            tl.atomic_add(DW + offset, g[:, None] * h[None, :], mask, sem="relaxed")
    if NEED_DH:
        tl.store(DH + row * D + d, dh, d < D)


class _SelectedLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, ids):
        hidden, weight, ids = hidden.contiguous(), weight.contiguous(), ids.contiguous()
        rows, width = ids.shape
        vocab, dim = weight.shape
        scores = hidden.new_empty((rows, width))
        if rows and width:
            _selected_forward[(rows, triton.cdiv(width, 8))](
                hidden, weight, ids, scores, width, dim, vocab, 8, triton.next_power_of_2(dim)
            )
        ctx.save_for_backward(hidden, weight, ids)
        return scores

    @staticmethod
    def backward(ctx, grad):
        hidden, weight, ids = ctx.saved_tensors
        rows, width = ids.shape
        vocab, dim = weight.shape
        grad_h = torch.empty_like(hidden) if ctx.needs_input_grad[0] else None
        grad_w = torch.zeros_like(weight, dtype=torch.float32) if ctx.needs_input_grad[1] else None
        if rows:
            _selected_backward[(rows, triton.cdiv(dim, 128))](
                hidden,
                weight,
                ids,
                grad.contiguous(),
                grad_h,
                grad_w,
                width,
                dim,
                vocab,
                16,
                128,
                grad_h is not None,
                grad_w is not None,
            )
        return grad_h, grad_w.to(weight.dtype) if grad_w is not None else None, None


def selected_linear(hidden: torch.Tensor, weight: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """Dot each hidden row with its selected weight rows. IDs outside this TP shard contribute zero."""
    return _SelectedLinear.apply(hidden, weight, ids)
