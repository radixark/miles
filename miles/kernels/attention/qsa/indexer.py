"""Fused Triton QSA (Qwen Sparse Attention) block-scoring and aligned top-k kernels.

Replaces the FP32 ``torch.einsum("mhd,nd->mnh")`` + dense ``torch.topk`` path on CUDA with:
1. Per-sequence BF16 Tensor-Core Triton block scoring (``BLOCK_M=64, BLOCK_N=128``) that
   accumulates ``sum_h relu(q_h @ k^T) * scale`` in FP32 registers without materializing
   the 3D ``[T, H, NB]`` tensor (8-17 GiB at 65k-128k).
2. Early upper-triangular causal tile skipping (2x fewer loads and Tensor-Core ops).
3. ``SCORE_ROW_ALIGN = 4`` trailing ``-inf`` padding so vectorized ``flashinfer.topk.top_k``
   loads stay 16-byte aligned across arbitrary packed sequence block counts, with clean
   fallback to ``torch.topk`` when FlashInfer is unavailable.
"""

from __future__ import annotations

import math
import os

import torch
from torch import Tensor

SCORE_ROW_ALIGN = 4

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    _HAS_TRITON = False

_FI_TOPK = None
_FI_TOPK_CHECKED = False


def _get_flashinfer_topk():
    """Return ``flashinfer.topk.top_k`` if installed and not disabled via env."""
    global _FI_TOPK, _FI_TOPK_CHECKED
    if not _FI_TOPK_CHECKED:
        _FI_TOPK_CHECKED = True
        if os.environ.get("MILES_QSA_INDEXER_FLASHINFER_TOPK", "1") == "1":
            try:
                from flashinfer.topk import top_k as fi_top_k

                _FI_TOPK = fi_top_k
            except Exception:
                _FI_TOPK = None
    return _FI_TOPK


if _HAS_TRITON:

    @triton.jit(do_not_specialize=["M", "N", "stride_qm", "stride_qh", "stride_kn", "stride_lm"])
    def _qsa_score_blocks_kernel(
        q_ptr,  # [M, H, D] bf16
        k_ptr,  # [N, D] bf16
        logits_ptr,  # [M, N_pad] fp32 or bf16
        M,
        N,
        stride_qm,
        stride_qh,
        stride_kn,
        stride_lm,
        SCALE: tl.constexpr,
        R: tl.constexpr,
        H: tl.constexpr,
        D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1).to(tl.int64)

        m_start = pid_m * BLOCK_M
        n_start = pid_n * BLOCK_N
        m_offs = m_start + tl.arange(0, BLOCK_M)
        n_offs = n_start + tl.arange(0, BLOCK_N)
        m_mask = m_offs < M
        n_mask = n_offs < N

        # Early causal skip: maximum valid block index for any query in this BLOCK_M tile.
        m_max = tl.minimum(m_start + BLOCK_M - 1, M - 1)
        max_valid_n = (m_max + 1) // R
        if n_start >= max_valid_n:
            neg_inf = tl.full([BLOCK_M, BLOCK_N], float("-inf"), dtype=logits_ptr.dtype.element_ty)
            tl.store(
                logits_ptr + m_offs[:, None] * stride_lm + n_offs[None, :],
                neg_inf,
                mask=m_mask[:, None] & n_mask[None, :],
            )
            return

        d_offs = tl.arange(0, D)
        k_tile = tl.load(
            k_ptr + n_offs[:, None] * stride_kn + d_offs[None, :],
            mask=n_mask[:, None],
            other=0.0,
        )
        k_t = tl.trans(k_tile)

        acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        for h in tl.static_range(H):
            q_h = tl.load(
                q_ptr + m_offs[:, None] * stride_qm + h * stride_qh + d_offs[None, :],
                mask=m_mask[:, None],
                other=0.0,
            )
            acc += tl.maximum(tl.dot(q_h, k_t, out_dtype=tl.float32), 0.0)

        acc = acc * SCALE
        first_invalid = (m_offs + 1) // R
        valid = n_offs[None, :] < first_invalid[:, None]
        out = tl.where(valid, acc, float("-inf"))
        tl.store(
            logits_ptr + m_offs[:, None] * stride_lm + n_offs[None, :],
            out.to(logits_ptr.dtype.element_ty),
            mask=m_mask[:, None] & n_mask[None, :],
        )


def aligned_num_blocks(num_blocks: int, align: int = SCORE_ROW_ALIGN) -> int:
    """Round ``num_blocks`` up to a multiple of ``align`` for vectorized top-k row loads."""
    if align <= 1 or num_blocks <= 0:
        return num_blocks
    return ((num_blocks + align - 1) // align) * align


def qsa_fused_score_single_seq(
    q: Tensor,
    block_k: Tensor,
    compress_ratio: int,
    head_dim: int,
    logits_dtype: torch.dtype = torch.float32,
    pad_align: int = SCORE_ROW_ALIGN,
) -> Tensor:
    """Fused Triton QSA block scoring for one contiguous sequence.

    Returns ``[M, N_pad]`` logits with causally invalid and trailing padded blocks set to
    ``-inf``. Padding rows to ``SCORE_ROW_ALIGN`` guarantees 16-byte aligned row starts for
    ``flashinfer.topk.top_k`` across arbitrary packed sequence lengths.
    """
    if not _HAS_TRITON or not q.is_cuda:
        raise RuntimeError("qsa_fused_score_single_seq requires CUDA and Triton")

    M, H, D = q.shape
    N = block_k.shape[0]
    N_pad = aligned_num_blocks(N, pad_align)
    if M == 0 or N == 0:
        return torch.full((M, N_pad), float("-inf"), dtype=logits_dtype, device=q.device)

    qb = q if q.dtype == torch.bfloat16 else q.to(torch.bfloat16)
    kb = block_k if block_k.dtype == torch.bfloat16 else block_k.to(torch.bfloat16)
    if qb.stride(-1) != 1:
        qb = qb.contiguous()
    if kb.stride(-1) != 1:
        kb = kb.contiguous()

    logits = torch.empty((M, N_pad), dtype=logits_dtype, device=q.device)
    if N_pad > N:
        logits[:, N:].fill_(float("-inf"))

    BLOCK_M = 64
    BLOCK_N = 128
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    _qsa_score_blocks_kernel[grid](
        qb,
        kb,
        logits,
        M,
        N,
        qb.stride(0),
        qb.stride(1),
        kb.stride(0),
        logits.stride(0),
        SCALE=1.0 / math.sqrt(head_dim),
        R=compress_ratio,
        H=H,
        D=D,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        num_warps=4,
        num_stages=3,
    )
    return logits


def qsa_aligned_topk(logits: Tensor, k: int, num_valid_blocks: int) -> tuple[Tensor, Tensor]:
    """Select top-``k`` block indices from ``[M, N_pad]`` logits, masking invalid entries to ``-1``."""
    fi_tk = _get_flashinfer_topk()
    if (
        fi_tk is not None
        and logits.is_cuda
        and logits.dtype == torch.float32
        and k < num_valid_blocks
        and (logits.stride(0) % SCORE_ROW_ALIGN == 0)
    ):
        scores, idx = fi_tk(logits, k)
    else:
        scores, idx = torch.topk(logits[:, :num_valid_blocks], k, dim=-1)
    idx = idx.masked_fill((scores == float("-inf")) | (idx >= num_valid_blocks), -1)
    return scores, idx


def qsa_fused_score_and_topk(
    q: Tensor,
    block_k: Tensor,
    compress_ratio: int,
    head_dim: int,
    block_topk: int,
) -> Tensor:
    """Score one sequence with Triton and return ``[M, k]`` valid block indices (``-1`` where masked)."""
    nb = block_k.shape[0]
    k = min(block_topk, nb)
    logits = qsa_fused_score_single_seq(q, block_k, compress_ratio, head_dim, logits_dtype=torch.float32)
    _, block_idx = qsa_aligned_topk(logits, k, nb)
    return block_idx
