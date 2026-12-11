"""Tensor-core QSA sparse attention for training: forward + backward.

Same semantics as ``qsa_sparse_attn.py`` -- each query attends exactly the tokens in
its selection row -- but it walks key tiles with ``tl.dot`` and masks each (query, key)
pair to the query's selection, skipping tiles no query in the tile selected. The result
is exact: block-granular membership is a superset of the row, and ``lo``/``hi`` (the
inclusive key range, sequence start .. query position) removes the extra tokens.
"""

import math
from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from torch import Tensor


@triton.jit
def _qsa_bs_fwd_kernel(
    Q,
    K,
    V,
    SEL,
    LO,
    HI,
    BLKBASE,
    TOKBASE,
    KLIST,
    KCNT,
    OUT,
    LSE,
    stride_qt,
    stride_qh,
    stride_kt,
    stride_kh,
    stride_vt,
    stride_vh,
    stride_st,
    stride_kl,
    stride_ot,
    stride_oh,
    T,
    NB,
    scale,
    GROUP: tl.constexpr,
    D: tl.constexpr,
    BQ: tl.constexpr,
    BK: tl.constexpr,
    BLK: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_h = tl.program_id(1)
    kv_head = pid_h // GROUP

    offs_q = pid_t * BQ + tl.arange(0, BQ)
    offs_q64 = offs_q.to(tl.int64)
    offs_d = tl.arange(0, D).to(tl.int64)
    q_mask = offs_q < T

    q = tl.load(
        Q + offs_q64[:, None] * stride_qt + pid_h.to(tl.int64) * stride_qh + offs_d[None, :],
        mask=q_mask[:, None],
        other=0.0,
    )
    lo = tl.load(LO + offs_q64, mask=q_mask, other=0)
    hi = tl.load(HI + offs_q64, mask=q_mask, other=-1)
    blk_base = tl.load(BLKBASE + offs_q64, mask=q_mask, other=0)
    tok_base = tl.load(TOKBASE + offs_q64, mask=q_mask, other=0)

    m_i = tl.full((BQ,), float("-inf"), tl.float32)
    l_i = tl.zeros((BQ,), tl.float32)
    acc = tl.zeros((BQ, D), tl.float32)

    # the tile list is the union over the tile's queries; per-query exactness comes from the mask
    n_tiles = tl.load(KCNT + pid_t.to(tl.int64))
    klist_row = pid_t.to(tl.int64) * stride_kl
    kv_k_off = kv_head.to(tl.int64) * stride_kh
    kv_v_off = kv_head.to(tl.int64) * stride_vh
    for i in range(0, n_tiles):
        kt = tl.load(KLIST + klist_row + i)
        offs_k = kt * BK + tl.arange(0, BK)
        offs_k64 = offs_k.to(tl.int64)
        k_in = offs_k < T

        # per-token block lookup: a packed sequence's blocks start at its own first token,
        # which need not be a multiple of BLK
        blk = blk_base[:, None] + (offs_k[None, :] - tok_base[:, None]) // BLK
        sel = tl.load(
            SEL + offs_q64[:, None] * stride_st + blk.to(tl.int64),
            mask=q_mask[:, None] & k_in[None, :] & (blk >= 0) & (blk < NB),
            other=0,
        )
        ok = (sel != 0) & (offs_k[None, :] <= hi[:, None]) & (offs_k[None, :] >= lo[:, None]) & k_in[None, :]

        k_tile = tl.load(
            K + offs_k64[:, None] * stride_kt + kv_k_off + offs_d[None, :],
            mask=k_in[:, None],
            other=0.0,
        )
        s = tl.dot(q, tl.trans(k_tile)) * scale
        s = tl.where(ok, s, float("-inf"))

        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        m_use = tl.where(m_new == float("-inf"), 0.0, m_new)
        p = tl.exp(s - m_use[:, None])
        p = tl.where(ok, p, 0.0)
        alpha = tl.where(m_i == float("-inf"), 0.0, tl.exp(m_i - m_use))
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]

        v_tile = tl.load(
            V + offs_k64[:, None] * stride_vt + kv_v_off + offs_d[None, :],
            mask=k_in[:, None],
            other=0.0,
        )
        acc += tl.dot(p.to(v_tile.dtype), v_tile)
        m_i = m_new

    l_safe = tl.where(l_i == 0.0, 1.0, l_i)
    out = acc / l_safe[:, None]
    tl.store(
        OUT + offs_q64[:, None] * stride_ot + pid_h.to(tl.int64) * stride_oh + offs_d[None, :],
        out,
        mask=q_mask[:, None],
    )
    lse = tl.where(m_i == float("-inf"), float("-inf"), m_i + tl.log(l_safe))
    tl.store(LSE + pid_h.to(tl.int64) * T + offs_q64, lse, mask=q_mask)


@triton.jit
def _qsa_bs_dq_kernel(
    Q,
    K,
    V,
    SEL,
    LO,
    HI,
    BLKBASE,
    TOKBASE,
    KLIST,
    KCNT,
    OUT,
    LSE,
    DO,
    DQ,
    DELTA,
    stride_qt,
    stride_qh,
    stride_kt,
    stride_kh,
    stride_vt,
    stride_vh,
    stride_st,
    stride_kl,
    stride_ot,
    stride_oh,
    T,
    NB,
    scale,
    GROUP: tl.constexpr,
    D: tl.constexpr,
    BQ: tl.constexpr,
    BK: tl.constexpr,
    BLK: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_h = tl.program_id(1)
    kv_head = pid_h // GROUP

    offs_q = pid_t * BQ + tl.arange(0, BQ)
    offs_q64 = offs_q.to(tl.int64)
    offs_d = tl.arange(0, D).to(tl.int64)
    q_mask = offs_q < T

    q = tl.load(
        Q + offs_q64[:, None] * stride_qt + pid_h.to(tl.int64) * stride_qh + offs_d[None, :],
        mask=q_mask[:, None],
        other=0.0,
    )
    do = tl.load(
        DO + offs_q64[:, None] * stride_ot + pid_h.to(tl.int64) * stride_oh + offs_d[None, :],
        mask=q_mask[:, None],
        other=0.0,
    )
    lse = tl.load(LSE + pid_h.to(tl.int64) * T + offs_q64, mask=q_mask, other=0.0)
    delta = tl.load(DELTA + pid_h.to(tl.int64) * T + offs_q64, mask=q_mask, other=0.0)
    lse_safe = tl.where(lse == float("-inf"), 0.0, lse)
    alive = lse != float("-inf")

    lo = tl.load(LO + offs_q64, mask=q_mask, other=0)
    hi = tl.load(HI + offs_q64, mask=q_mask, other=-1)
    blk_base = tl.load(BLKBASE + offs_q64, mask=q_mask, other=0)
    tok_base = tl.load(TOKBASE + offs_q64, mask=q_mask, other=0)

    dq = tl.zeros((BQ, D), tl.float32)
    n_tiles = tl.load(KCNT + pid_t.to(tl.int64))
    klist_row = pid_t.to(tl.int64) * stride_kl
    kv_k_off = kv_head.to(tl.int64) * stride_kh
    kv_v_off = kv_head.to(tl.int64) * stride_vh
    for i in range(0, n_tiles):
        kt = tl.load(KLIST + klist_row + i)
        offs_k = kt * BK + tl.arange(0, BK)
        offs_k64 = offs_k.to(tl.int64)
        k_in = offs_k < T

        # per-token block lookup, as in the forward kernel
        blk = blk_base[:, None] + (offs_k[None, :] - tok_base[:, None]) // BLK
        sel = tl.load(
            SEL + offs_q64[:, None] * stride_st + blk.to(tl.int64),
            mask=q_mask[:, None] & k_in[None, :] & (blk >= 0) & (blk < NB),
            other=0,
        )
        ok = (
            (sel != 0)
            & (offs_k[None, :] <= hi[:, None])
            & (offs_k[None, :] >= lo[:, None])
            & k_in[None, :]
            & alive[:, None]
        )

        k_tile = tl.load(K + offs_k64[:, None] * stride_kt + kv_k_off + offs_d[None, :], mask=k_in[:, None], other=0.0)
        v_tile = tl.load(V + offs_k64[:, None] * stride_vt + kv_v_off + offs_d[None, :], mask=k_in[:, None], other=0.0)

        s = tl.dot(q, tl.trans(k_tile)) * scale
        s = tl.where(ok, s - lse_safe[:, None], float("-inf"))
        p = tl.exp(s)

        dp = tl.dot(do, tl.trans(v_tile))
        ds = (p * (dp - delta[:, None]) * scale).to(k_tile.dtype)

        dq += tl.dot(ds, k_tile)

    tl.store(
        DQ + offs_q64[:, None] * stride_qt + pid_h.to(tl.int64) * stride_qh + offs_d[None, :], dq, mask=q_mask[:, None]
    )


@triton.jit
def _qsa_bs_dkdv_kernel(
    Q,
    K,
    V,
    SEL,
    LO,
    HI,
    BLKBASE,
    TOKBASE,
    QLIST,
    QCNT,
    LSE,
    DO,
    DELTA,
    DK,
    DV,
    stride_qt,
    stride_qh,
    stride_kt,
    stride_kh,
    stride_vt,
    stride_vh,
    stride_st,
    stride_ql,
    stride_ot,
    stride_oh,
    stride_split,
    T,
    NB,
    scale,
    GROUP: tl.constexpr,
    HEADS_PER_SPLIT: tl.constexpr,
    D: tl.constexpr,
    BQ: tl.constexpr,
    BK: tl.constexpr,
    BLK: tl.constexpr,
):
    """dK/dV keyed on the key tile, so nothing needs atomics.

    Each program sums ``HEADS_PER_SPLIT`` of the ``GROUP`` query heads sharing a KV head into
    its own slice of ``DK``/``DV``; the caller adds the slices.
    """
    pid_k = tl.program_id(0)
    num_splits: tl.constexpr = GROUP // HEADS_PER_SPLIT
    kv_head = tl.program_id(1) // num_splits
    split = tl.program_id(1) % num_splits

    offs_k = pid_k * BK + tl.arange(0, BK)
    offs_k64 = offs_k.to(tl.int64)
    offs_d = tl.arange(0, D).to(tl.int64)
    k_in = offs_k < T

    kv_k_off = kv_head.to(tl.int64) * stride_kh
    kv_v_off = kv_head.to(tl.int64) * stride_vh
    k_tile = tl.load(K + offs_k64[:, None] * stride_kt + kv_k_off + offs_d[None, :], mask=k_in[:, None], other=0.0)
    v_tile = tl.load(V + offs_k64[:, None] * stride_vt + kv_v_off + offs_d[None, :], mask=k_in[:, None], other=0.0)
    dk = tl.zeros((BK, D), tl.float32)
    dv = tl.zeros((BK, D), tl.float32)

    n_q = tl.load(QCNT + pid_k.to(tl.int64))
    qlist_row = pid_k.to(tl.int64) * stride_ql
    for i in range(0, n_q):
        qt = tl.load(QLIST + qlist_row + i)
        offs_q = qt * BQ + tl.arange(0, BQ)
        offs_q64 = offs_q.to(tl.int64)
        q_mask = offs_q < T
        lo = tl.load(LO + offs_q64, mask=q_mask, other=0)
        hi = tl.load(HI + offs_q64, mask=q_mask, other=-1)
        blk_base = tl.load(BLKBASE + offs_q64, mask=q_mask, other=0)
        tok_base = tl.load(TOKBASE + offs_q64, mask=q_mask, other=0)

        blk = blk_base[:, None] + (offs_k[None, :] - tok_base[:, None]) // BLK
        sel = tl.load(
            SEL + offs_q64[:, None] * stride_st + blk.to(tl.int64),
            mask=q_mask[:, None] & k_in[None, :] & (blk >= 0) & (blk < NB),
            other=0,
        )
        ok = (
            (sel != 0)
            & (offs_k[None, :] <= hi[:, None])
            & (offs_k[None, :] >= lo[:, None])
            & k_in[None, :]
            & q_mask[:, None]
        )

        for gh in range(0, HEADS_PER_SPLIT):
            qh = kv_head * GROUP + split * HEADS_PER_SPLIT + gh
            qh64 = qh.to(tl.int64)
            q = tl.load(
                Q + offs_q64[:, None] * stride_qt + qh64 * stride_qh + offs_d[None, :],
                mask=q_mask[:, None],
                other=0.0,
            )
            do = tl.load(
                DO + offs_q64[:, None] * stride_ot + qh64 * stride_oh + offs_d[None, :],
                mask=q_mask[:, None],
                other=0.0,
            )
            lse = tl.load(LSE + qh64 * T + offs_q64, mask=q_mask, other=0.0)
            delta = tl.load(DELTA + qh64 * T + offs_q64, mask=q_mask, other=0.0)
            okh = ok & (lse[:, None] != float("-inf"))

            lse_safe = tl.where(lse == float("-inf"), 0.0, lse)
            sc = tl.dot(q, tl.trans(k_tile)) * scale
            sc = tl.where(okh, sc - lse_safe[:, None], float("-inf"))
            p = tl.exp(sc)

            dp = tl.dot(do, tl.trans(v_tile))
            ds = (p * (dp - delta[:, None]) * scale).to(k_tile.dtype)

            dk += tl.dot(tl.trans(ds), q)
            dv += tl.dot(tl.trans(p.to(do.dtype)), do)

    dk_offs = split.to(tl.int64) * stride_split + offs_k64[:, None] * stride_kt + kv_k_off + offs_d[None, :]
    dv_offs = split.to(tl.int64) * stride_split + offs_k64[:, None] * stride_vt + kv_v_off + offs_d[None, :]
    tl.store(DK + dk_offs, dk, mask=k_in[:, None])
    tl.store(DV + dv_offs, dv, mask=k_in[:, None])


def selection_to_block_bitmap(indices: Tensor, num_tokens: int, block_size: int) -> Tensor:
    """``[T, K]`` token indices (``-1`` pad) -> ``[T, ceil(T / block_size)]`` uint8 flags.

    A block is flagged when any of its tokens appears in the row. Tokens that the caller
    clamped away inside an otherwise selected block are re-excluded by the ``lo``/``hi``
    range test in the kernel, so this stays exact while being ``block_size``x smaller.
    """
    num_blocks = -(-num_tokens // block_size)
    flags = torch.zeros(indices.shape[0], num_blocks, dtype=torch.uint8, device=indices.device)
    valid = indices >= 0
    rows = torch.arange(indices.shape[0], device=indices.device).unsqueeze(1).expand_as(indices)
    blocks = torch.where(valid, indices // block_size, torch.zeros_like(indices))
    flags[rows[valid], blocks[valid].long()] = 1
    return flags


def _tile_mask(sel: Tensor, block_first: Tensor, block_last: Tensor, bq: int, bk: int, block_size: int) -> Tensor:
    """``[NQT, NKT]`` bool: some query in query tile ``i`` selected a block with a token in key tile ``j``.

    Key tiles are absolute token ranges ``[j * bk, (j + 1) * bk)``, as the kernels walk them.
    ``block_first`` / ``block_last`` ``[NB]`` are each block's inclusive token span; packed
    block ids drift from ``token // block_size`` once a sequence length is off the grid.
    """
    T, nb = sel.shape
    nqt = -(-T // bq)
    nkt = -(-T // bk)
    pad_q = nqt * bq - T
    if pad_q:
        sel = torch.nn.functional.pad(sel, (0, 0, 0, pad_q))
    picked = sel.view(nqt, bq, nb).amax(dim=1).to(torch.int32)
    tile = torch.zeros(nqt, nkt, dtype=torch.int32, device=sel.device)
    # a block wider than a tile, or off the tile grid, touches every tile between its first and last token
    first_tile = block_first.long() // bk
    last_tile = block_last.long() // bk
    for off in range(-(-block_size // bk) + 1):
        tile.index_add_(1, torch.minimum(first_tile + off, last_tile), picked)
    return tile > 0


def _compact_tile_mask(mat: Tensor) -> tuple[Tensor, Tensor]:
    """``[R, C]`` bool -> (ascending column ids per row ``[R, maxc]`` int32, counts ``[R]`` int32)."""
    cnt = mat.sum(dim=1).to(torch.int32)
    maxc = max(int(cnt.max().item()), 1)
    order = torch.argsort((~mat).to(torch.int8), dim=1, stable=True)
    return order[:, :maxc].contiguous().to(torch.int32), cnt


def build_tile_index(
    sel: Tensor, block_first: Tensor, block_last: Tensor, bq: int, bk: int, block_size: int
) -> tuple[Tensor, Tensor]:
    """``[T, NB]`` block flags -> (``klist`` [NQT, maxc] int32, ``kcnt`` [NQT] int32).

    ``klist[i]`` lists, ascending, the key tiles that at least one query in query-tile
    ``i`` selected. Per-query exactness still comes from the in-kernel mask; this only
    decides which tiles are worth visiting.
    """
    return _compact_tile_mask(_tile_mask(sel, block_first, block_last, bq, bk, block_size))


def build_tile_index_pair(sel: Tensor, block_first: Tensor, block_last: Tensor, bq: int, bk: int, block_size: int):
    """Both directions of the tile map: (klist, kcnt) per query tile, (qlist, qcnt) per key tile.

    The transposed half is what lets dK/dV be keyed on the key tile and so avoid atomics.
    """
    tile = _tile_mask(sel, block_first, block_last, bq, bk, block_size)
    klist, kcnt = _compact_tile_mask(tile)
    qlist, qcnt = _compact_tile_mask(tile.t().contiguous())
    return klist, kcnt, qlist, qcnt


@dataclass(frozen=True)
class _LaunchConfig:
    bq: int
    bk: int
    num_warps: int
    num_stages: int
    # programs sharing one KV head's query heads in the dK/dV kernel
    dkdv_splits: int = 1


# (forward, backward), measured on GB300 with qwen3.8-next's 4-token QSA blocks and MiniMax-M3's 128-token MSA blocks
_NARROW_BLOCK = (_LaunchConfig(64, 64, 8, 2), _LaunchConfig(128, 64, 8, 1, dkdv_splits=2))
_WIDE_BLOCK = (_LaunchConfig(64, 128, 4, 1), _LaunchConfig(64, 128, 8, 2, dkdv_splits=4))


def _launch_configs(block_size: int) -> tuple[_LaunchConfig, _LaunchConfig]:
    return _WIDE_BLOCK if block_size >= 64 else _NARROW_BLOCK


class _QSABlockSparseAttn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, sel, lo, hi, blk_base, tok_base, block_first, block_last, scale, block_size):
        T, Hq, D = q.shape
        S, Hkv, _ = k.shape
        assert Hq % Hkv == 0
        group = Hq // Hkv
        qc, kc, vc = q.contiguous(), k.contiguous(), v.contiguous()
        selc = sel.contiguous()
        cfg, _ = _launch_configs(block_size)
        klist, kcnt = build_tile_index(selc, block_first, block_last, cfg.bq, cfg.bk, block_size)
        o = torch.empty(T, Hq, D, device=q.device, dtype=torch.float32)
        lse = torch.empty(Hq, T, device=q.device, dtype=torch.float32)
        grid = (triton.cdiv(T, cfg.bq), Hq)
        _qsa_bs_fwd_kernel[grid](
            qc,
            kc,
            vc,
            selc,
            lo,
            hi,
            blk_base,
            tok_base,
            klist,
            kcnt,
            o,
            lse,
            qc.stride(0),
            qc.stride(1),
            kc.stride(0),
            kc.stride(1),
            vc.stride(0),
            vc.stride(1),
            selc.stride(0),
            klist.stride(0),
            o.stride(0),
            o.stride(1),
            T,
            selc.shape[1],
            scale,
            GROUP=group,
            D=D,
            BQ=cfg.bq,
            BK=cfg.bk,
            BLK=block_size,
            num_warps=cfg.num_warps,
            num_stages=cfg.num_stages,
        )
        ctx.save_for_backward(qc, kc, vc, selc, lo, hi, blk_base, tok_base, block_first, block_last, o, lse)
        ctx.scale = scale
        ctx.group = group
        ctx.block_size = block_size
        return o.to(q.dtype)

    @staticmethod
    def backward(ctx, grad_out):
        qc, kc, vc, selc, lo, hi, blk_base, tok_base, block_first, block_last, o, lse = ctx.saved_tensors
        T, Hq, D = qc.shape
        do = grad_out.contiguous().to(qc.dtype)
        # delta once, in torch: both backward kernels need it and neither should redo it
        delta = (do.float() * o.float()).sum(-1).transpose(0, 1).contiguous()
        _, cfg = _launch_configs(ctx.block_size)
        num_kv_tiles = triton.cdiv(T, cfg.bk)
        splits = math.gcd(cfg.dkdv_splits, ctx.group)
        dq = torch.empty(T, Hq, D, device=qc.device, dtype=torch.float32)
        dk = torch.empty(splits, *kc.shape, device=kc.device, dtype=torch.float32)
        dv = torch.empty(splits, *vc.shape, device=vc.device, dtype=torch.float32)

        klist, kcnt, qlist, qcnt = build_tile_index_pair(selc, block_first, block_last, cfg.bq, cfg.bk, ctx.block_size)
        common = (
            qc.stride(0),
            qc.stride(1),
            kc.stride(0),
            kc.stride(1),
            vc.stride(0),
            vc.stride(1),
            selc.stride(0),
        )
        _qsa_bs_dq_kernel[(triton.cdiv(T, cfg.bq), Hq)](
            qc,
            kc,
            vc,
            selc,
            lo,
            hi,
            blk_base,
            tok_base,
            klist,
            kcnt,
            o,
            lse,
            do,
            dq,
            delta,
            *common,
            klist.stride(0),
            do.stride(0),
            do.stride(1),
            T,
            selc.shape[1],
            ctx.scale,
            GROUP=ctx.group,
            D=D,
            BQ=cfg.bq,
            BK=cfg.bk,
            BLK=ctx.block_size,
            num_warps=cfg.num_warps,
            num_stages=cfg.num_stages,
        )
        _qsa_bs_dkdv_kernel[(num_kv_tiles, kc.shape[1] * splits)](
            qc,
            kc,
            vc,
            selc,
            lo,
            hi,
            blk_base,
            tok_base,
            qlist,
            qcnt,
            lse,
            do,
            delta,
            dk,
            dv,
            *common,
            qlist.stride(0),
            do.stride(0),
            do.stride(1),
            dk.stride(0),
            T,
            selc.shape[1],
            ctx.scale,
            GROUP=ctx.group,
            HEADS_PER_SPLIT=ctx.group // splits,
            D=D,
            BQ=cfg.bq,
            BK=cfg.bk,
            BLK=ctx.block_size,
            num_warps=cfg.num_warps,
            num_stages=cfg.num_stages,
        )
        dk, dv = dk.sum(dim=0), dv.sum(dim=0)
        return dq.to(qc.dtype), dk.to(kc.dtype), dv.to(vc.dtype), None, None, None, None, None, None, None, None, None


def qsa_block_sparse_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    sel_blocks: Tensor,
    lo: Tensor,
    hi: Tensor,
    blk_base: Tensor,
    tok_base: Tensor,
    block_first: Tensor,
    block_last: Tensor,
    scale: float,
    block_size: int = 4,
) -> Tensor:
    """``q`` [T, Hq, D], ``k``/``v`` [S, Hkv, D], ``sel_blocks`` [T, NB] uint8.

    ``lo``/``hi`` are the inclusive key range per query; ``blk_base``/``tok_base`` place
    the query's sequence in the packed block grid (both zero for a single sequence);
    ``block_first``/``block_last`` [NB] are each block's inclusive token span.
    """
    return _QSABlockSparseAttn.apply(
        q, k, v, sel_blocks, lo, hi, blk_base, tok_base, block_first, block_last, scale, block_size
    )


def qsa_sparse_attention_from_indices(
    q: Tensor, k: Tensor, v: Tensor, indices: Tensor, scale: float, block_size: int = 4
) -> Tensor:
    """Drop-in for the gather kernel: derives the bitmap and range from ``indices``."""
    T = q.shape[0]
    sel = selection_to_block_bitmap(indices, T, block_size)
    valid = indices >= 0
    big = torch.iinfo(torch.int32).max
    lo = torch.where(valid, indices, torch.full_like(indices, big)).min(dim=1).values.to(torch.int32)
    hi = torch.where(valid, indices, torch.full_like(indices, -1)).max(dim=1).values.to(torch.int32)
    zeros = torch.zeros(T, dtype=torch.int32, device=q.device)
    block_first = torch.arange(sel.shape[1], dtype=torch.int32, device=q.device) * block_size
    block_last = (block_first + block_size).clamp_max(T) - 1
    return qsa_block_sparse_attention(q, k, v, sel, lo, hi, zeros, zeros, block_first, block_last, scale, block_size)
