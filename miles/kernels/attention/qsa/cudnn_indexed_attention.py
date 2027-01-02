"""Blackwell SM100/SM103 cuDNN ``tcgen05`` Indexed QSA backend for ``G in {6, 8, 12}``.

NVIDIA cuDNN Frontend (>= 1.33.0) ships ``tcgen05`` CuTe-DSL kernels
(``cudnn.QSA.kernels.fprop_sm100`` / ``bprop_sm100``) whose MMA tiles natively
support ``GH <= 12`` (zero-masking rows past ``GH`` inside the 12-row slab),
while two host-side checks in ``cudnn.QSA.indexed.api.QUERY_HEADS`` and
``cudnn.QSA._backward.LaunchPlan.__init__`` gate ``GH = 8`` (e.g. Qwen4-35B-A3B
16Q/2KV).

This module provides a shape-guarded dispatcher that:
1. Unlocks ``GH = 8, HKV = 1`` in cuDNN's Python wrapper and loops cleanly over
   ``hkv`` groups (2 groups for 16Q/2KV).
2. Supports both ``CP = 1`` (``query_rows=None``, ``T_q == T_k``) and ``CP > 1``
   (placing each rank's local queries/indices at global ``query_rows`` while
   leaving non-local rows with ``-1`` indices so ``fprop_sm100`` / ``bprop_sm100``
   skip them with zero work).
3. Returns ``False`` from :func:`cudnn_qsa_indexed_available` on non-Blackwell
   GPUs or unsupported shapes so callers fall back transparently to Triton QSA.
"""

from __future__ import annotations

import functools
import math
import os

import torch
from torch import Tensor
from torch.autograd.function import once_differentiable

_SUPPORTED_HEAD_DIM = 256
_SUPPORTED_GROUP_SIZES = (6, 8, 12)
_MAX_INDEXED_KEYS = 2052
_INDEX_WIDTH_ALIGN = 4


@functools.cache
def _cudnn_qsa_module_available() -> bool:
    """Return True if ``cudnn.QSA.indexed.api`` is importable in this environment."""
    try:
        from cudnn.QSA import _backward  # noqa: F401
        from cudnn.QSA.indexed import api  # noqa: F401

        return True
    except Exception:
        return False


def _build_g8_workspace_chunks(plan, b_mod, t_len: int, hq: int, hkv: int, dense_sync_size: int):
    """Build the workspace chunk table for ``LaunchPlan`` with ``gq=8, hkv=1``."""
    pad = b_mod._pad(hkv)
    rec_w = b_mod._rec_w(hkv)
    sp = plan.has_sparse
    nz = t_len * hkv * b_mod.D if plan.sum_sparse else 0
    dense_dkv_size = t_len * hkv * b_mod.D + 64
    keys = (plan.num_keys + 31) // 16 * 16
    cu_len = {b_mod.SEQ_SINGLE: 4, b_mod.SEQ_CU: 0, b_mod.SEQ_ORIGIN: (t_len + 1 + 3) // 4 * 4}[plan.seq_mode]
    t4 = (t_len + 3) // 4 * 4
    nsq = plan._nsq
    return [
        ("delta", (t_len, hq), torch.float32),
        ("sparse_dk_acc", (nz + pad,), torch.float32),
        ("sparse_dv_acc", (nz + pad if plan.sum_sparse else 0,), torch.float32),
        ("dense_block_bitmap", (plan.nsel + 4,), torch.int32),
        ("dq_acc", (t_len * hq * b_mod.D,), torch.float32),
        ("dense_dk_acc", (dense_dkv_size,), torch.float32),
        ("dense_dv_acc", (dense_dkv_size,), torch.float32),
        ("dense_sync", (dense_sync_size,), torch.int32),
        ("seq_lens", (cu_len,), torch.int32),
        ("seq_sparse_base", ((plan.seq_count + 3) // 4 * 4,), torch.int32),
        ("sparse_count", (4,), torch.int32),
        ("window_count", (4 if sp else 0,), torch.int32),
        ("seq_start", (t4,), torch.int32),
        ("dense_hi", (t4,), torch.int32),
        ("nseq", (4,), torch.int32),
        ("dense_unit", (4,), torch.int32),
        ("first_group", (((t_len + b_mod.DP_TT - 1) // b_mod.DP_TT + 3) // 4 * 4,), torch.int32),
        ("active_count", (4 if sp else 0,), torch.int32),
        ("sparse_queries", ((nsq + 3) // 4 * 4 if sp else 0,), torch.int32),
        ("sparse_blocks", (plan.window_capacity * b_mod.PART_W + 16 if sp else 0,), torch.int32),
        ("sparse_pass_offsets", (plan.window_capacity * b_mod.POS + 16 if sp else 0,), torch.int32),
        ("sparse_block_slots", (plan.window_capacity * b_mod.PART_W + 16 if sp else 0,), torch.int32),
        ("key_pair_counts", (keys if sp else 0,), torch.int32),
        ("key_slot_offsets", (keys if sp else 0,), torch.int32),
        ("key_query_bits", (keys * b_mod.QB if sp else 0,), torch.int32),
        ("active_keys", ((plan.keys_per_range + plan.key_ctas + 3) // 4 * 4 if sp else 0,), torch.int32),
        ("slot_queries", ((plan.num_pairs + 31) // 16 * 16 if sp else 0,), torch.int32),
        ("pair_records", (plan.num_pairs * rec_w + 16 if sp else 0,), torch.int32),
    ]


def _init_launch_plan_g8(
    self,
    seq_len: int,
    num_sms: int,
    hkv: int,
    seq_mode: int,
    num_seqs: int,
    max_seq_len: int | None,
    arch: int,
    gq: int,
    rubin: bool,
    deterministic: bool,
) -> None:
    """Initialize ``cudnn.QSA._backward.LaunchPlan`` with ``gq=8, hkv=1`` enabled."""
    from cudnn.QSA import _backward as b_mod

    t_len = int(seq_len)
    assert hkv == 1 and gq == 8
    assert (
        1 <= t_len <= b_mod.max_packed_len(hkv, gq)
    ), f"sequence length {t_len} outside [1, {b_mod.max_packed_len(hkv, gq)}]"
    assert not rubin or arch == 107

    hq = gq * hkv
    self.rubin = bool(rubin)
    self.deterministic = bool(deterministic)
    self.hkv = hkv
    self.gq = gq
    self.arch = int(arch)
    self.seq_len = t_len
    self.seq_mode = seq_mode
    self.seq_count = max(int(num_seqs), 1)

    max_len = t_len if max_seq_len is None else min(int(max_seq_len), t_len)
    dense_cap = b_mod._dense_cap(max_len, seq_mode == b_mod.SEQ_SINGLE)
    self.has_sparse = dense_cap < max_len
    self.nw = (dense_cap + 31) // 32
    bitmap_rows = min(t_len, dense_cap) if seq_mode == b_mod.SEQ_SINGLE else t_len
    self.nsel = (bitmap_rows * self.nw + 64 + 3) // 4 * 4
    dense_tokens = t_len if seq_mode != b_mod.SEQ_SINGLE else min(t_len, dense_cap)
    self.dense_tiles = (dense_tokens + b_mod.DP_TT - 1) // b_mod.DP_TT
    gd = (dense_cap + b_mod.DP_G - 1) // b_mod.DP_G
    causal_work = hkv * sum(
        gd - t * (b_mod.DP_TT // b_mod.DP_G) for t in range((dense_cap + b_mod.DP_TT - 1) // b_mod.DP_TT)
    )
    self.dense_unit = b_mod.DP_U if self.has_sparse else max(1, min(b_mod.DP_U_MAX, -(-causal_work // (num_sms // 2))))
    self.num_sms = num_sms
    reach = (b_mod.DP_TT + dense_cap + b_mod.DP_G - 1) // b_mod.DP_G
    if self.deterministic and not self.has_sparse:
        self.dense_unit = max(self.dense_unit, math.isqrt(reach - 1) + 1)
    self.dense_parts = (reach + self.dense_unit - 1) // self.dense_unit
    dense_sync_size = (1 + (self.dense_parts * self.dense_tiles * hkv if self.deterministic else 0)) * b_mod.DP_SYNC

    self.pass_tokens = b_mod.KV_PASS
    self.num_passes = (t_len + self.pass_tokens - 1) // self.pass_tokens
    assert self.num_passes < b_mod.POS

    nsq = 0 if not self.has_sparse else (t_len - dense_cap if seq_mode == b_mod.SEQ_SINGLE else t_len)
    self._nsq = nsq
    self.window_capacity = min(nsq, b_mod.SPARSE_WINDOW_QUERIES)
    self.query_windows = tuple(
        (lo, min(lo + b_mod.SPARSE_WINDOW_QUERIES, nsq)) for lo in range(0, nsq, b_mod.SPARSE_WINDOW_QUERIES)
    )
    self.sparse_ctas = min(num_sms, (self.window_capacity + 1) // 2 if hkv == 1 else self.window_capacity)
    self.num_ranges = (self.window_capacity + b_mod.QR - 1) // b_mod.QR
    assert self.num_ranges <= 2
    self.keys_per_range = (t_len + 8) // 8 * 8
    self.num_keys = self.num_ranges * self.keys_per_range
    self.num_pairs = self.num_ranges * b_mod.RANGE_PAIRS
    self.key_name = f"key_skip{1 if t_len >= b_mod.KEY_SKIP_MIN_T else 0}"
    self.key_ctas = num_sms
    self.sum_sparse = self.has_sparse or self.deterministic

    nz = t_len * hkv * b_mod.D if self.sum_sparse else 0
    dense_dkv_size = t_len * hkv * b_mod.D + 64
    keys = (self.num_keys + 31) // 16 * 16
    prep_vecs = max(
        t_len * hq // b_mod.PREP_ROWS,
        nz // 8,
        (self.nsel + 4) // 4,
        keys // 4,
        t_len * hq * b_mod.D // 8,
        dense_dkv_size // 8,
        dense_sync_size // 4,
    )
    self.prep_blocks = min(num_sms * 8, (prep_vecs + 255) // 256)
    self.fin_blocks = min(num_sms * 8, (t_len * hkv * b_mod.D // 8 + 255) // 256)
    self.chunks = _build_g8_workspace_chunks(self, b_mod, t_len, hq, hkv, dense_sync_size)


@functools.cache
def _unlock_cudnn_qsa_g8():
    """Enable ``GH=8, HKV=1`` in cuDNN 1.33.0's Python wrapper; newer cuDNN supports ``GH=8`` natively."""
    from cudnn.QSA import _backward as b_mod
    from cudnn.QSA.indexed import api as iapi

    # Newer cudnn-frontend (>= 1.34) supports gq=8 natively and renamed QUERY_HEADS -> KV_HEADS.
    query_heads = getattr(
        iapi, "QUERY_HEADS", None
    )  # config-access-exempt: cudnn.QSA.indexed.api is a third-party module whose attributes vary by version
    if query_heads is not None:
        if 8 not in query_heads:
            iapi.QUERY_HEADS = tuple(sorted(set(query_heads) | {8}))

        if not getattr(
            b_mod.LaunchPlan.__init__, "_miles_g8_unlocked", False
        ):  # config-access-exempt: private patch marker on cudnn LaunchPlan.__init__
            orig_init = b_mod.LaunchPlan.__init__

            def _patched_init(
                self,
                seq_len: int,
                num_sms: int,
                hkv: int,
                seq_mode: int,
                num_seqs: int = 1,
                max_seq_len: int | None = None,
                arch: int = 100,
                gq: int = b_mod.GQ,
                rubin: bool = False,
                deterministic: bool = False,
            ) -> None:
                if gq == 8 and hkv == 1:
                    _init_launch_plan_g8(
                        self,
                        seq_len,
                        num_sms,
                        hkv,
                        seq_mode,
                        num_seqs,
                        max_seq_len,
                        arch,
                        gq,
                        rubin,
                        deterministic,
                    )
                    return
                orig_init(
                    self,
                    seq_len,
                    num_sms,
                    hkv,
                    seq_mode,
                    num_seqs,
                    max_seq_len,
                    arch,
                    gq,
                    rubin,
                    deterministic,
                )

            _patched_init._miles_g8_unlocked = True
            b_mod.LaunchPlan.__init__ = _patched_init

    return iapi.qsa_indexed_forward, iapi.qsa_indexed_backward


class _CudnnQSAGroup(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q: Tensor, k: Tensor, v: Tensor, indices: Tensor, scale: float) -> Tensor:
        fwd, _ = _unlock_cudnn_qsa_g8()
        out, out32, lse = fwd(q, k, v, indices, scale=scale)
        ctx.save_for_backward(q, k, v, indices, out32, lse)
        ctx.scale = scale
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: Tensor):
        q, k, v, indices, out32, lse = ctx.saved_tensors
        _, bwd = _unlock_cudnn_qsa_g8()
        dq, dk, dv = bwd(
            grad_out.contiguous(), q, k, v, out32, lse, indices, scale=ctx.scale, selection_mode="general"
        )
        return dq, dk, dv, None, None


def prepare_cudnn_qsa_indices(selection: Tensor, total_k: int, query_rows: Tensor | None = None) -> Tensor:
    """Prepare contiguous ``[total_k, W]`` int32 indices (``W % 4 == 0``, ``<= 2052``) with ``-1`` padding."""
    sel = selection.to(torch.int32)
    pad_w = (-sel.shape[1]) % _INDEX_WIDTH_ALIGN
    if pad_w:
        sel = torch.nn.functional.pad(sel, (0, pad_w), value=-1)
    if sel.shape[1] > _MAX_INDEXED_KEYS:
        sel = sel[:, :_MAX_INDEXED_KEYS]
    if query_rows is None:
        return sel.contiguous()
    full_idx = torch.full((total_k, sel.shape[1]), -1, dtype=torch.int32, device=sel.device)
    full_idx.index_copy_(0, query_rows.to(torch.int64), sel)
    return full_idx


def cudnn_qsa_indexed_available(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    selection: Tensor,
    query_rows: Tensor | None = None,
) -> bool:
    """Return True if SM100/SM103 cuDNN Indexed QSA can execute this packed QSA call."""
    if os.environ.get("MILES_QSA_CUDNN_INDEXED", "1") != "1":
        return False
    if not (q.is_cuda and k.is_cuda and v.is_cuda and selection.is_cuda):
        return False
    if q.dim() != 3 or k.dim() != 3 or v.dim() != 3 or selection.dim() != 2:
        return False
    if q.dtype != torch.bfloat16 or k.dtype != torch.bfloat16 or v.dtype != torch.bfloat16:
        return False
    if q.shape[-1] != _SUPPORTED_HEAD_DIM or k.shape[-1] != _SUPPORTED_HEAD_DIM or v.shape[-1] != _SUPPORTED_HEAD_DIM:
        return False
    if selection.shape[0] != q.shape[0] or selection.shape[1] > _MAX_INDEXED_KEYS:
        return False
    if query_rows is None and q.shape[0] != k.shape[0]:
        return False
    hq, hkv = q.shape[1], k.shape[1]
    if hkv <= 0 or hq % hkv != 0 or (hq // hkv) not in _SUPPORTED_GROUP_SIZES:
        return False
    if torch.cuda.get_device_capability(q.device)[0] < 10:
        return False
    return _cudnn_qsa_module_available()


def cudnn_qsa_indexed_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    selection: Tensor,
    scale: float,
    query_rows: Tensor | None = None,
) -> Tensor:
    """Run Blackwell SM100/SM103 cuDNN ``tcgen05`` Indexed QSA on packed ``[T, H, 256]`` BF16 tensors."""
    _, hq, dim = q.shape
    n_k, hkv, _ = k.shape
    gh = hq // hkv
    indices = prepare_cudnn_qsa_indices(selection, n_k, query_rows)

    if query_rows is not None:
        rows64 = query_rows.to(torch.int64)
        q_full = torch.zeros((n_k, hq, dim), dtype=q.dtype, device=q.device).index_copy(0, rows64, q)
    else:
        q_full = q

    outs = []
    for g in range(hkv):
        qg = q_full[:, g * gh : (g + 1) * gh, :].contiguous()
        kg = k[:, g : g + 1, :].contiguous()
        vg = v[:, g : g + 1, :].contiguous()
        outs.append(_CudnnQSAGroup.apply(qg, kg, vg, indices, float(scale)))
    out_full = torch.cat(outs, dim=1) if hkv > 1 else outs[0]
    if query_rows is not None:
        return out_full.index_select(0, rows64)
    return out_full
