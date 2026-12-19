"""Fast, low-memory Triton PLE kernels: fused gate + grouped RMSNorm and chunked zero-atomic conv.

All reductions and elementwise math stay in FP32 with a single cast to the output dtype.
Token indices are promoted to int64 before width multiplication, including convolution neighbors.

Design highlights:
- Forward fuses PLE gating and post-gate grouped RMSNorm in a single pass, and runs causal
  depthwise convolution in ``BLOCK_T`` chunks so ``conv_w`` is loaded once per chunk.
- Backward eliminates ``tl.atomic_add`` contention on ``dconvw`` by accumulating per-chunk
  partials in registers (``[num_chunks, W, K]``), reconstructs ``normed`` in a single pass from
  saved ``(value, gate, rstdc, wc)`` instead of re-running gate + RMSNorm forward, and fuses
  grouped-RMSNorm backward + residual add + gate backward into one chunked kernel without
  materializing full ``[T, W]`` FP32 partial weight-gradient buffers.
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

from miles.kernels.norm.grouped_rmsnorm import block_c


@triton.jit(do_not_specialize=["T"])
def _ple_gate_fwd_kernel(
    key_ptr,  # [T, n*C] (any float dtype)
    query_ptr,  # [T, n*C] hc_state
    value_ptr,  # [T, C]
    wk_ptr,  # [n*C]
    wq_ptr,  # [n*C]
    wc_ptr,  # [n*C]
    gated_ptr,  # fp32 out [T, n*C]
    normed_ptr,  # fp32 out [T, n*C]
    gate_ptr,  # fp32 out [T, n]
    rstdk_ptr,  # fp32 out [T, n]
    rstdq_ptr,  # fp32 out [T, n]
    rstdc_ptr,  # fp32 out [T, n]
    T,
    N: tl.constexpr,
    C: tl.constexpr,
    EPS: tl.constexpr,
    SQRTC: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Fused PLE gate + post-gate grouped RMSNorm forward."""
    pid = tl.program_id(0).to(tl.int64)
    t = pid // N
    c = pid % N
    if t >= T:
        return
    offs = tl.arange(0, BLOCK_C)
    mask = offs < C
    base = t * (N * C) + c * C

    k = tl.load(key_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
    q = tl.load(query_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
    wk = tl.load(wk_ptr + c * C + offs, mask=mask, other=0.0).to(tl.float32)
    wq = tl.load(wq_ptr + c * C + offs, mask=mask, other=0.0).to(tl.float32)
    wc = tl.load(wc_ptr + c * C + offs, mask=mask, other=0.0).to(tl.float32)

    rk = 1.0 / tl.sqrt(tl.sum(k * k, axis=0) / C + EPS)
    rq = 1.0 / tl.sqrt(tl.sum(q * q, axis=0) / C + EPS)
    kn = k * rk * (1.0 + wk)
    qn = q * rq * (1.0 + wq)

    score = tl.sum(kn * qn, axis=0) / SQRTC
    mag = tl.maximum(tl.abs(score), 1e-6)
    sgn = tl.where(score >= 0, 1.0, -1.0)
    gate = tl.sigmoid(sgn * tl.sqrt(mag))

    v = tl.load(value_ptr + t * C + offs, mask=mask, other=0.0).to(tl.float32)
    g_val = gate * v
    rc = 1.0 / tl.sqrt(tl.sum(g_val * g_val, axis=0) / C + EPS)
    n_val = g_val * rc * (1.0 + wc)

    tl.store(gated_ptr + base + offs, g_val, mask=mask)
    tl.store(normed_ptr + base + offs, n_val, mask=mask)
    tl.store(gate_ptr + t * N + c, gate)
    tl.store(rstdk_ptr + t * N + c, rk)
    tl.store(rstdq_ptr + t * N + c, rq)
    tl.store(rstdc_ptr + t * N + c, rc)


@triton.jit(do_not_specialize=["T", "W"])
def _ple_conv_fwd_chunked_kernel(
    normed_ptr,  # fp32 [T, W]
    gated_ptr,  # fp32 [T, W]
    convw_ptr,  # [W, K] (weight[:, 0, :] contiguous)
    segstart_ptr,  # int32 [T]
    out_ptr,  # out dtype [T, W]
    conv_ptr,  # fp32 out [T, W] pre-SiLU conv result (saved for bwd)
    T,
    W,
    K: tl.constexpr,
    DIL: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    """Chunked causal depthwise conv forward: loads convw once per BLOCK_T tokens."""
    chunk_id = tl.program_id(0).to(tl.int64)
    wb = tl.program_id(1).to(tl.int64)
    t0 = chunk_id * BLOCK_T
    offs = wb * BLOCK_W + tl.arange(0, BLOCK_W)
    mask = offs < W

    if K == 4:
        w0 = tl.load(convw_ptr + offs * 4 + 0, mask=mask, other=0.0).to(tl.float32)
        w1 = tl.load(convw_ptr + offs * 4 + 1, mask=mask, other=0.0).to(tl.float32)
        w2 = tl.load(convw_ptr + offs * 4 + 2, mask=mask, other=0.0).to(tl.float32)
        w3 = tl.load(convw_ptr + offs * 4 + 3, mask=mask, other=0.0).to(tl.float32)
        for dt in range(BLOCK_T):
            t = t0 + dt
            if t < T:
                seg_lo = tl.load(segstart_ptr + t).to(tl.int64)
                acc = tl.zeros([BLOCK_W], dtype=tl.float32)

                s0 = t - 3 * DIL
                if s0 >= 0:
                    ok0 = s0 >= seg_lo
                    acc += w0 * tl.load(normed_ptr + s0 * W + offs, mask=mask & ok0, other=0.0)
                s1 = t - 2 * DIL
                if s1 >= 0:
                    ok1 = s1 >= seg_lo
                    acc += w1 * tl.load(normed_ptr + s1 * W + offs, mask=mask & ok1, other=0.0)
                s2 = t - 1 * DIL
                if s2 >= 0:
                    ok2 = s2 >= seg_lo
                    acc += w2 * tl.load(normed_ptr + s2 * W + offs, mask=mask & ok2, other=0.0)
                # s3 = t >= seg_lo always holds
                acc += w3 * tl.load(normed_ptr + t * W + offs, mask=mask, other=0.0)

                tl.store(conv_ptr + t * W + offs, acc, mask=mask)
                silu = acc * tl.sigmoid(acc)
                gt = tl.load(gated_ptr + t * W + offs, mask=mask, other=0.0)
                tl.store(out_ptr + t * W + offs, (gt + silu).to(out_ptr.dtype.element_ty), mask=mask)
    else:
        for dt in range(BLOCK_T):
            t = t0 + dt
            if t < T:
                seg_lo = tl.load(segstart_ptr + t).to(tl.int64)
                acc = tl.zeros([BLOCK_W], dtype=tl.float32)
                for j in tl.static_range(K):
                    src = t - (K - 1 - j) * DIL
                    wgt = tl.load(convw_ptr + offs * K + j, mask=mask, other=0.0).to(tl.float32)
                    if src >= 0:
                        ok = src >= seg_lo
                        x = tl.load(normed_ptr + src * W + offs, mask=mask & ok, other=0.0)
                        acc += wgt * x
                tl.store(conv_ptr + t * W + offs, acc, mask=mask)
                silu = acc * tl.sigmoid(acc)
                gt = tl.load(gated_ptr + t * W + offs, mask=mask, other=0.0)
                tl.store(out_ptr + t * W + offs, (gt + silu).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["T", "W"])
def _ple_reconstruct_and_silu_bwd_kernel(
    value_ptr,  # [T, C]
    gate_ptr,  # fp32 [T, N]
    rstdc_ptr,  # fp32 [T, N]
    wc_ptr,  # [W]
    dout_ptr,  # [T, W]
    conv_ptr,  # fp32 [T, W]
    normed_ptr,  # fp32 out [T, W]
    dconv_ptr,  # fp32 out [T, W]
    T,
    W,
    N: tl.constexpr,
    C: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    """Single-pass reconstruction of normed from saved (value, gate, rstdc, wc) + SiLU backward."""
    t = tl.program_id(0).to(tl.int64)
    wb = tl.program_id(1).to(tl.int64)
    if t >= T:
        return
    offs = wb * BLOCK_W + tl.arange(0, BLOCK_W)
    mask = offs < W
    c = offs // C
    col = offs - c * C

    v = tl.load(value_ptr + t * C + col, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(gate_ptr + t * N + c, mask=mask, other=0.0)
    rc = tl.load(rstdc_ptr + t * N + c, mask=mask, other=0.0)
    wc = tl.load(wc_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    normed = (g * v) * rc * (1.0 + wc)
    tl.store(normed_ptr + t * W + offs, normed, mask=mask)

    do = tl.load(dout_ptr + t * W + offs, mask=mask, other=0.0).to(tl.float32)
    cv = tl.load(conv_ptr + t * W + offs, mask=mask, other=0.0)
    sig = tl.sigmoid(cv)
    dconv = do * sig * (1.0 + cv * (1.0 - sig))
    tl.store(dconv_ptr + t * W + offs, dconv, mask=mask)


@triton.jit(do_not_specialize=["T", "W"])
def _ple_conv_bwd_chunked_kernel(
    dconv_ptr,  # fp32 [T, W]
    normed_ptr,  # fp32 [T, W]
    convw_ptr,  # [W, K]
    segstart_ptr,  # int32 [T]
    segend_ptr,  # int32 [T] (exclusive)
    dnormed_ptr,  # fp32 out [T, W]
    dconvw_part_ptr,  # fp32 out [num_chunks, W, K]
    T,
    W,
    K: tl.constexpr,
    DIL: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    """Zero-atomic chunked causal conv backward: accumulates dconvw in registers over BLOCK_T."""
    chunk_id = tl.program_id(0).to(tl.int64)
    wb = tl.program_id(1).to(tl.int64)
    t0 = chunk_id * BLOCK_T
    offs = wb * BLOCK_W + tl.arange(0, BLOCK_W)
    mask = offs < W

    if K == 4:
        w0 = tl.load(convw_ptr + offs * 4 + 0, mask=mask, other=0.0).to(tl.float32)
        w1 = tl.load(convw_ptr + offs * 4 + 1, mask=mask, other=0.0).to(tl.float32)
        w2 = tl.load(convw_ptr + offs * 4 + 2, mask=mask, other=0.0).to(tl.float32)
        w3 = tl.load(convw_ptr + offs * 4 + 3, mask=mask, other=0.0).to(tl.float32)

        dw0 = tl.zeros([BLOCK_W], dtype=tl.float32)
        dw1 = tl.zeros([BLOCK_W], dtype=tl.float32)
        dw2 = tl.zeros([BLOCK_W], dtype=tl.float32)
        dw3 = tl.zeros([BLOCK_W], dtype=tl.float32)

        for dt in range(BLOCK_T):
            t = t0 + dt
            if t < T:
                seg_lo = tl.load(segstart_ptr + t).to(tl.int64)
                seg_hi = tl.load(segend_ptr + t).to(tl.int64)

                dc = tl.load(dconv_ptr + t * W + offs, mask=mask, other=0.0)
                xn_t = tl.load(normed_ptr + t * W + offs, mask=mask, other=0.0)

                # Weight gradients (src <= t)
                s0 = t - 3 * DIL
                if s0 >= 0:
                    ok0 = s0 >= seg_lo
                    dw0 += dc * tl.load(normed_ptr + s0 * W + offs, mask=mask & ok0, other=0.0)
                s1 = t - 2 * DIL
                if s1 >= 0:
                    ok1 = s1 >= seg_lo
                    dw1 += dc * tl.load(normed_ptr + s1 * W + offs, mask=mask & ok1, other=0.0)
                s2 = t - 1 * DIL
                if s2 >= 0:
                    ok2 = s2 >= seg_lo
                    dw2 += dc * tl.load(normed_ptr + s2 * W + offs, mask=mask & ok2, other=0.0)
                dw3 += dc * xn_t

                # Input gradient dnormed[t] (dst >= t)
                acc = w3 * dc
                d2 = t + 1 * DIL
                if d2 < T:
                    ok2 = d2 < seg_hi
                    acc += w2 * tl.load(dconv_ptr + d2 * W + offs, mask=mask & ok2, other=0.0)
                d1 = t + 2 * DIL
                if d1 < T:
                    ok1 = d1 < seg_hi
                    acc += w1 * tl.load(dconv_ptr + d1 * W + offs, mask=mask & ok1, other=0.0)
                d0 = t + 3 * DIL
                if d0 < T:
                    ok0 = d0 < seg_hi
                    acc += w0 * tl.load(dconv_ptr + d0 * W + offs, mask=mask & ok0, other=0.0)
                tl.store(dnormed_ptr + t * W + offs, acc, mask=mask)

        base_dw = chunk_id * (W * 4) + offs * 4
        tl.store(dconvw_part_ptr + base_dw + 0, dw0, mask=mask)
        tl.store(dconvw_part_ptr + base_dw + 1, dw1, mask=mask)
        tl.store(dconvw_part_ptr + base_dw + 2, dw2, mask=mask)
        tl.store(dconvw_part_ptr + base_dw + 3, dw3, mask=mask)
    else:
        for j in tl.static_range(K):
            dw_j = tl.zeros([BLOCK_W], dtype=tl.float32)
            for dt in range(BLOCK_T):
                t = t0 + dt
                if t < T:
                    seg_lo = tl.load(segstart_ptr + t).to(tl.int64)
                    src = t - (K - 1 - j) * DIL
                    if src >= 0:
                        ok = src >= seg_lo
                        dc = tl.load(dconv_ptr + t * W + offs, mask=mask & ok, other=0.0)
                        x = tl.load(normed_ptr + src * W + offs, mask=mask & ok, other=0.0)
                        dw_j += dc * x
            tl.store(dconvw_part_ptr + chunk_id * (W * K) + offs * K + j, dw_j, mask=mask)
        for dt in range(BLOCK_T):
            t = t0 + dt
            if t < T:
                seg_hi = tl.load(segend_ptr + t).to(tl.int64)
                acc = tl.zeros([BLOCK_W], dtype=tl.float32)
                for j in tl.static_range(K):
                    dst = t + (K - 1 - j) * DIL
                    wgt = tl.load(convw_ptr + offs * K + j, mask=mask, other=0.0).to(tl.float32)
                    if dst < T:
                        ok = dst < seg_hi
                        acc += wgt * tl.load(dconv_ptr + dst * W + offs, mask=mask & ok, other=0.0)
                tl.store(dnormed_ptr + t * W + offs, acc, mask=mask)


@triton.jit(do_not_specialize=["T"])
def _ple_norm_and_gate_bwd_chunked_kernel(
    dout_ptr,  # [T, W] residual grad
    dnormed_ptr,  # fp32 [T, W]
    key_ptr,  # [T, W]
    query_ptr,  # [T, W]
    value_ptr,  # [T, C]
    wk_ptr,  # [W]
    wq_ptr,  # [W]
    wc_ptr,  # [W]
    gate_ptr,  # fp32 [T, N]
    rstdk_ptr,  # fp32 [T, N]
    rstdq_ptr,  # fp32 [T, N]
    rstdc_ptr,  # fp32 [T, N]
    dkey_ptr,  # out [T, W]
    dquery_ptr,  # out [T, W]
    dval_pern_ptr,  # fp32 out [T, N, C]
    dwk_part_ptr,  # fp32 out [num_chunks, W]
    dwq_part_ptr,  # fp32 out [num_chunks, W]
    dwc_part_ptr,  # fp32 out [num_chunks, W]
    T,
    N: tl.constexpr,
    C: tl.constexpr,
    SQRTC: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Fused grouped-RMSNorm bwd + residual add + PLE gate bwd with chunked weight-grad reduction.

    Grid: ``(num_chunks, N)``.
    """
    chunk_id = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1).to(tl.int64)
    t0 = chunk_id * BLOCK_T
    offs = tl.arange(0, BLOCK_C)
    mask = offs < C
    c_off = c * C + offs

    wk = tl.load(wk_ptr + c_off, mask=mask, other=0.0).to(tl.float32)
    wq = tl.load(wq_ptr + c_off, mask=mask, other=0.0).to(tl.float32)
    wc = tl.load(wc_ptr + c_off, mask=mask, other=0.0).to(tl.float32)

    dwk_acc = tl.zeros([BLOCK_C], dtype=tl.float32)
    dwq_acc = tl.zeros([BLOCK_C], dtype=tl.float32)
    dwc_acc = tl.zeros([BLOCK_C], dtype=tl.float32)

    for dt in range(BLOCK_T):
        t = t0 + dt
        if t < T:
            base = t * (N * C) + c * C

            v = tl.load(value_ptr + t * C + offs, mask=mask, other=0.0).to(tl.float32)
            g = tl.load(gate_ptr + t * N + c)
            rc = tl.load(rstdc_ptr + t * N + c)
            dn = tl.load(dnormed_ptr + base + offs, mask=mask, other=0.0)
            do = tl.load(dout_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)

            # 1) Grouped RMSNorm bwd on gated = g * v, plus dwc accumulation
            gated = g * v
            x_hat = gated * rc
            dwc_acc += dn * x_hat
            gn = dn * (1.0 + wc)
            dot_c = tl.sum(gn * gated, axis=0)
            dg_out = do + (rc * gn - gated * (rc * rc * rc) * (dot_c / C))

            # 2) PLE gate bwd
            k = tl.load(key_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
            q = tl.load(query_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
            rk = tl.load(rstdk_ptr + t * N + c)
            rq = tl.load(rstdq_ptr + t * N + c)

            kn = k * rk * (1.0 + wk)
            qn = q * rq * (1.0 + wq)

            dgate = tl.sum(dg_out * v, axis=0)
            tl.store(dval_pern_ptr + (t * N + c) * C + offs, dg_out * g, mask=mask)

            score = tl.sum(kn * qn, axis=0) / SQRTC
            mag = tl.maximum(tl.abs(score), 1e-6)
            du = dgate * g * (1.0 - g)
            ds = tl.where(tl.abs(score) > 1e-6, du / (2.0 * tl.sqrt(mag)), 0.0)

            dkn = qn * (ds / SQRTC)
            dqn = kn * (ds / SQRTC)

            dwk_acc += dkn * (k * rk)
            dwq_acc += dqn * (q * rq)

            gk = dkn * (1.0 + wk)
            dotk = tl.sum(gk * k, axis=0)
            dk = rk * gk - k * (rk * rk * rk) * (dotk / C)

            gq = dqn * (1.0 + wq)
            dotq = tl.sum(gq * q, axis=0)
            dq = rq * gq - q * (rq * rq * rq) * (dotq / C)

            tl.store(dkey_ptr + base + offs, dk.to(dkey_ptr.dtype.element_ty), mask=mask)
            tl.store(dquery_ptr + base + offs, dq.to(dquery_ptr.dtype.element_ty), mask=mask)

    part_base = chunk_id * (N * C) + c * C + offs
    tl.store(dwk_part_ptr + part_base, dwk_acc, mask=mask)
    tl.store(dwq_part_ptr + part_base, dwq_acc, mask=mask)
    tl.store(dwc_part_ptr + part_base, dwc_acc, mask=mask)


def _seg_bounds(T: int, cu_seqlens, device):
    if cu_seqlens is None:
        lo = torch.zeros(T, dtype=torch.int32, device=device)
        hi = torch.full((T,), T, dtype=torch.int32, device=device)
        return lo, hi
    cu = cu_seqlens.to(torch.long)
    lens = (cu[1:] - cu[:-1]).clamp_min(0)
    lo = torch.repeat_interleave(cu[:-1], lens).to(torch.int32)
    hi = torch.repeat_interleave(cu[1:], lens).to(torch.int32)
    return lo, hi


class _PLEGateConv(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hc_state, key, value, wk, wq, wc, conv_w, n, eps, dilation, cu_seqlens):
        T, W = hc_state.shape
        C = W // n
        Kk = conv_w.shape[-1]
        dev = hc_state.device

        gated = torch.empty(T, W, dtype=torch.float32, device=dev)
        normed = torch.empty(T, W, dtype=torch.float32, device=dev)
        gate = torch.empty(T, n, dtype=torch.float32, device=dev)
        rstdk = torch.empty(T, n, dtype=torch.float32, device=dev)
        rstdq = torch.empty(T, n, dtype=torch.float32, device=dev)
        rstdc = torch.empty(T, n, dtype=torch.float32, device=dev)
        if T > 0:
            _ple_gate_fwd_kernel[(T * n,)](
                key,
                hc_state,
                value,
                wk,
                wq,
                wc,
                gated,
                normed,
                gate,
                rstdk,
                rstdq,
                rstdc,
                T,
                N=n,
                C=C,
                EPS=eps,
                SQRTC=math.sqrt(C),
                BLOCK_C=block_c(C),
            )

        seg_lo, seg_hi = _seg_bounds(T, cu_seqlens, dev)
        convw2d = conv_w.reshape(W, Kk).contiguous()
        out = torch.empty(T, W, dtype=hc_state.dtype, device=dev)
        conv_pre = torch.empty(T, W, dtype=torch.float32, device=dev)
        BT = 64
        BW = 256
        if T > 0:
            _ple_conv_fwd_chunked_kernel[(triton.cdiv(T, BT), triton.cdiv(W, BW))](
                normed,
                gated,
                convw2d,
                seg_lo,
                out,
                conv_pre,
                T,
                W,
                K=Kk,
                DIL=dilation,
                BLOCK_T=BT,
                BLOCK_W=BW,
            )

        ctx.save_for_backward(
            hc_state, key, value, wk, wq, wc, convw2d, gate, rstdk, rstdq, rstdc, seg_lo, seg_hi, conv_pre
        )
        ctx.dims = (n, eps, dilation, Kk, conv_w.dtype)
        return out

    @staticmethod
    def backward(ctx, dout):
        (hc_state, key, value, wk, wq, wc, convw2d, gate, rstdk, rstdq, rstdc, seg_lo, seg_hi, conv_pre) = (
            ctx.saved_tensors
        )
        n, eps, dilation, Kk, conv_w_dtype = ctx.dims
        T, W = hc_state.shape
        C = W // n
        dev = hc_state.device
        dout = dout.contiguous()

        normed = torch.empty(T, W, dtype=torch.float32, device=dev)
        dconv = torch.empty(T, W, dtype=torch.float32, device=dev)
        BW = 256
        if T > 0:
            _ple_reconstruct_and_silu_bwd_kernel[(T, triton.cdiv(W, BW))](
                value,
                gate,
                rstdc,
                wc,
                dout,
                conv_pre,
                normed,
                dconv,
                T,
                W,
                N=n,
                C=C,
                BLOCK_W=BW,
            )

        BT_CONV = 128
        n_chunks_conv = max(1, triton.cdiv(T, BT_CONV))
        dnormed = torch.empty(T, W, dtype=torch.float32, device=dev)
        dconvw_part = torch.empty(n_chunks_conv, W, Kk, dtype=torch.float32, device=dev)
        if T > 0:
            _ple_conv_bwd_chunked_kernel[(n_chunks_conv, triton.cdiv(W, BW))](
                dconv,
                normed,
                convw2d,
                seg_lo,
                seg_hi,
                dnormed,
                dconvw_part,
                T,
                W,
                K=Kk,
                DIL=dilation,
                BLOCK_T=BT_CONV,
                BLOCK_W=BW,
            )
            dconvw = dconvw_part.sum(dim=0)
        else:
            dconvw = torch.zeros(W, Kk, dtype=torch.float32, device=dev)
        del normed, dconv, dconvw_part

        BT_GATE = 128
        n_chunks_gate = max(1, triton.cdiv(T, BT_GATE))
        dkey = torch.empty_like(key)
        dquery = torch.empty_like(hc_state)
        dval_pern = torch.empty(T, n, C, dtype=torch.float32, device=dev)
        dwk_part = torch.empty(n_chunks_gate, W, dtype=torch.float32, device=dev)
        dwq_part = torch.empty(n_chunks_gate, W, dtype=torch.float32, device=dev)
        dwc_part = torch.empty(n_chunks_gate, W, dtype=torch.float32, device=dev)
        if T > 0:
            _ple_norm_and_gate_bwd_chunked_kernel[(n_chunks_gate, n)](
                dout,
                dnormed,
                key,
                hc_state,
                value,
                wk,
                wq,
                wc,
                gate,
                rstdk,
                rstdq,
                rstdc,
                dkey,
                dquery,
                dval_pern,
                dwk_part,
                dwq_part,
                dwc_part,
                T,
                N=n,
                C=C,
                SQRTC=math.sqrt(C),
                BLOCK_T=BT_GATE,
                BLOCK_C=block_c(C),
            )
            dvalue = dval_pern.sum(dim=1).to(value.dtype)
            dwk = dwk_part.sum(dim=0).to(wk.dtype)
            dwq = dwq_part.sum(dim=0).to(wq.dtype)
            dwc = dwc_part.sum(dim=0).to(wc.dtype)
        else:
            dvalue = torch.zeros_like(value)
            dwk = torch.zeros_like(wk)
            dwq = torch.zeros_like(wq)
            dwc = torch.zeros_like(wc)
        dconv_w = dconvw.view(W, 1, Kk).to(conv_w_dtype)

        return (dquery, dkey, dvalue, dwk, dwq, dwc, dconv_w, None, None, None, None)


def ple_gate_conv(
    hc_state,
    key,
    value,
    norm_key_w,
    norm_query_w,
    norm_conv_w,
    conv1d_weight,
    n: int,
    eps: float,
    dilation: int,
    cu_seqlens,
):
    """Full PLE increment (gate chain + norm + causal conv + SiLU + residual)."""
    return _PLEGateConv.apply(
        hc_state.contiguous(),
        key.contiguous(),
        value.contiguous(),
        norm_key_w,
        norm_query_w,
        norm_conv_w,
        conv1d_weight,
        n,
        eps,
        dilation,
        cu_seqlens,
    )
