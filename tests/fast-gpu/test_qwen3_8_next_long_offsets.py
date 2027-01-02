"""Exercise HC/PLE forward and backward beyond signed int32 element offsets.

Only sampled rows have autograd references, keeping the test smaller than a full
model. Inputs vary across rows and channels so a wrong in-bounds address also fails.
"""

from tests.ci.ci_register import register_cuda_ci, register_rocm_ci

register_cuda_ci(
    est_time=180, suite="stage-b-2-gpu-h200", labels=["miles-plugin"], hardware=["hopper", "blackwell"], num_gpus=1
)
register_rocm_ci(est_time=40, suite="stage-c-2-gpu-mi350", labels=["miles-plugin"])

import math

import pytest
import torch
import torch.nn.functional as F

from miles.kernels.embedding import ple_gate_conv as ple
from miles.kernels.embedding.ple_gather import gather_ple_rows
from miles.kernels.hyper_connection import hc
from miles.kernels.norm import grouped_rmsnorm

N, C = 4, 2560
W, EPS = N * C, 1e-6
LONG_LENGTHS = [1024, 262144]


def _input(tokens, width=W, phase=0, dtype=torch.bfloat16):
    rows = (torch.arange(tokens, device="cuda", dtype=torch.float32) + phase).remainder(17).sub_(8).div_(8)
    cols = (torch.arange(width, device="cuda", dtype=torch.float32) + 3 * phase).remainder(13).sub_(6).div_(7)
    return (rows[:, None] + cols[None, :]).to(dtype)


def _rows(tokens):
    boundary = 2**31 // W
    candidates = [
        0,
        1,
        tokens // 2 - 1,
        tokens // 2,
        tokens // 2 + 1,
        boundary - 1,
        boundary,
        boundary + 1,
        tokens - 1,
    ]
    return torch.tensor(sorted({i for i in candidates if 0 <= i < tokens}), device="cuda")


def _check(actual, rows, expected):
    torch.testing.assert_close(actual[rows], expected.to(actual.dtype), rtol=2e-2, atol=2e-3)


def _norm_reference(x, weight):
    streams = x.reshape(-1, N, C)
    rstd = torch.rsqrt(streams.square().mean(-1) + EPS)
    return (streams * rstd[..., None]).flatten(1) * (1 + weight), rstd


@pytest.mark.parametrize("tokens", [1024, 209715, 209716, 262144])
def test_grouped_rmsnorm_long_offsets(tokens):
    rows = _rows(tokens)
    x = _input(tokens)
    weight = _input(1, phase=1, dtype=torch.float32).flatten() * 0.05
    sample = x[rows].float().requires_grad_()
    expected, expected_rstd = _norm_reference(sample, weight)
    out, rstd = grouped_rmsnorm.grouped_rmsnorm_fwd(x, weight, N, EPS)
    _check(out, rows, expected)
    _check(rstd, rows, expected_rstd)
    del out

    dout = _input(tokens, phase=2)
    expected.backward(dout[rows].float())
    dx = torch.empty_like(x)
    grouped_rmsnorm.grouped_rmsnorm_bwd_kernel[(tokens * N,)](
        x, weight, rstd, dout, dx, tokens, N=N, C=C, BLOCK_C=4096
    )
    _check(dx, rows, sample.grad)


@pytest.mark.parametrize("tokens", LONG_LENGTHS)
def test_gate_mul_mean_long_offsets(tokens):
    rows = _rows(tokens)
    gate, normed = _input(tokens), _input(tokens, phase=1)
    gate_ref, normed_ref = [x[rows].float().requires_grad_() for x in (gate, normed)]
    expected = (gate_ref * normed_ref).reshape(-1, N, C).mean(1)
    out = torch.empty(tokens, C, device="cuda", dtype=torch.bfloat16)
    hc._gate_mul_mean_fwd_kernel[(tokens,)](gate, normed, out, tokens, N=N, C=C, BLOCK_C=4096)
    _check(out, rows, expected)
    del out

    dout = _input(tokens, C, phase=2)
    expected.backward(dout[rows].float())
    dgate, dnormed = [torch.empty(tokens, W, device="cuda") for _ in range(2)]
    hc._gate_mul_mean_bwd_kernel[(tokens,)](dout, gate, normed, dgate, dnormed, tokens, N=N, C=C, BLOCK_C=4096)
    _check(dgate, rows, gate_ref.grad)
    _check(dnormed, rows, normed_ref.grad)


@pytest.mark.parametrize("tokens", LONG_LENGTHS)
def test_combine_long_offsets(tokens):
    rows = _rows(tokens)
    residual, y = _input(tokens), _input(tokens, C, phase=1)
    hpost = _input(tokens, N, phase=2, dtype=torch.float32)
    y_ref, hpost_ref = [x[rows].float().requires_grad_() for x in (y, hpost)]
    expected = (residual[rows].float().reshape(-1, N, C) + hpost_ref[..., None] * y_ref[:, None, :]).flatten(1)
    out = torch.empty_like(residual)
    hc._combine_fwd_kernel[(tokens * N,)](residual, y, hpost, out, tokens, N=N, C=C, BLOCK_C=4096)
    _check(out, rows, expected)
    del out

    # Reuse a varying input as the incoming gradient; no full-size reference graph.
    expected.backward(residual[rows].float())
    dy, dhpost = torch.empty_like(y), torch.empty_like(hpost)
    hc._combine_bwd_kernel[(tokens,)](residual, y, hpost, dy, dhpost, tokens, N=N, C=C, BLOCK_C=4096)
    _check(dy, rows, y_ref.grad)
    _check(dhpost, rows, hpost_ref.grad)


@pytest.mark.parametrize("tokens", LONG_LENGTHS)
def test_ple_gate_long_offsets(tokens):
    rows = _rows(tokens)
    key, query, value = _input(tokens), _input(tokens, phase=3), _input(tokens, C, phase=5)
    wk, wq, wc = [_input(1, phase=p, dtype=torch.float32).flatten() * 0.05 for p in (1, 2, 4)]
    key_ref, query_ref = [x[rows].float().requires_grad_() for x in (key, query)]
    wk_ref, wq_ref, wc_ref = [w.clone().requires_grad_() for w in (wk, wq, wc)]
    value_ref = value[rows].float()[:, None, :].expand(-1, N, -1).clone().requires_grad_()
    kn, rk = _norm_reference(key_ref, wk_ref)
    qn, rq = _norm_reference(query_ref, wq_ref)
    score = (kn * qn).reshape(-1, N, C).sum(-1) / math.sqrt(C)
    gates_ref = torch.sigmoid(torch.where(score >= 0, 1.0, -1.0) * score.abs().clamp_min(1e-6).sqrt())
    gated_ref = (gates_ref[..., None] * value_ref).flatten(1)
    normed_ref, rc_ref = _norm_reference(gated_ref, wc_ref)

    gated = torch.empty(tokens, W, device="cuda")
    normed = torch.empty(tokens, W, device="cuda")
    gates, rstdk, rstdq, rstdc = [torch.empty(tokens, N, device="cuda") for _ in range(4)]
    ple._ple_gate_fwd_kernel[(tokens * N,)](
        key,
        query,
        value,
        wk,
        wq,
        wc,
        gated,
        normed,
        gates,
        rstdk,
        rstdq,
        rstdc,
        tokens,
        N=N,
        C=C,
        EPS=EPS,
        SQRTC=math.sqrt(C),
        BLOCK_C=4096,
    )
    for actual, ref in [
        (gated, gated_ref),
        (normed, normed_ref),
        (gates, gates_ref),
        (rstdk, rk),
        (rstdq, rq),
        (rstdc, rc_ref),
    ]:
        _check(actual, rows, ref)
    del gated, normed, actual

    # Sparse upstream gradients expose per-row input grads and full weight-grad reductions.
    dout = torch.zeros(tokens, W, device="cuda", dtype=torch.bfloat16)
    dout[rows] = _input(len(rows), phase=6)
    dnormed = torch.zeros(tokens, W, device="cuda", dtype=torch.float32)
    dnormed[rows] = _input(len(rows), phase=8, dtype=torch.float32)
    (gated_ref * dout[rows].float() + normed_ref * dnormed[rows]).sum().backward()

    bt = 128
    n_chunks = (tokens + bt - 1) // bt
    dkey, dquery = torch.empty_like(key), torch.empty_like(query)
    dvalue = torch.empty(tokens, N, C, device="cuda")
    dwk_part, dwq_part, dwc_part = [torch.empty(n_chunks, W, device="cuda") for _ in range(3)]
    ple._ple_norm_and_gate_bwd_chunked_kernel[(n_chunks, N)](
        dout,
        dnormed,
        key,
        query,
        value,
        wk,
        wq,
        wc,
        gates,
        rstdk,
        rstdq,
        rstdc,
        dkey,
        dquery,
        dvalue,
        dwk_part,
        dwq_part,
        dwc_part,
        tokens,
        N=N,
        C=C,
        SQRTC=math.sqrt(C),
        BLOCK_T=bt,
        BLOCK_C=4096,
    )
    for actual, ref in [
        (dkey, key_ref.grad),
        (dquery, query_ref.grad),
        (dvalue.flatten(1), value_ref.grad.flatten(1)),
    ]:
        _check(actual, rows, ref)
    for actual, ref in [
        (dwk_part.sum(dim=0), wk_ref.grad),
        (dwq_part.sum(dim=0), wq_ref.grad),
        (dwc_part.sum(dim=0), wc_ref.grad),
    ]:
        torch.testing.assert_close(actual, ref, rtol=2e-2, atol=2e-3)


@pytest.mark.parametrize("tokens", LONG_LENGTHS)
def test_ple_segmented_conv_long_offsets(tokens):
    rows = _rows(tokens)
    kernel, dilation = 3, 2
    normed = _input(tokens, dtype=torch.float32)
    gated = _input(tokens, phase=1)
    weight = _input(W, kernel, phase=2, dtype=torch.float32) * 0.1
    cu = torch.tensor([0, tokens // 2, tokens], device="cuda", dtype=torch.int32)
    lo, hi = ple._seg_bounds(tokens, cu, "cuda")
    source_rows = rows[:, None] - torch.arange(kernel - 1, -1, -1, device="cuda") * dilation
    valid = source_rows >= lo[rows, None]
    samples = normed[source_rows.clamp_min(0)].detach().requires_grad_()
    weight_ref = weight.clone().requires_grad_()
    pre_ref = (samples * valid[..., None] * weight_ref.T).sum(1)
    expected = gated[rows].float() + F.silu(pre_ref)

    out, pre = torch.empty_like(gated), torch.empty_like(normed)
    bt_fwd, bw = 64, 256
    ple._ple_conv_fwd_chunked_kernel[((tokens + bt_fwd - 1) // bt_fwd, W // bw)](
        normed, gated, weight, lo, out, pre, tokens, W, K=kernel, DIL=dilation, BLOCK_T=bt_fwd, BLOCK_W=bw
    )
    _check(out, rows, expected)
    _check(pre, rows, pre_ref)
    del out, gated

    # Sparse upstream gradients make a complete small reference for the weight
    # reduction and neighboring input gradients, including packed boundaries.
    dout = torch.zeros(tokens, W, device="cuda", dtype=torch.bfloat16)
    dout[rows] = _input(len(rows), phase=7)
    expected.backward(dout[rows].float())

    sig = torch.sigmoid(pre)
    dconv = dout.float() * sig * (1.0 + pre * (1.0 - sig))
    bt_bwd = 128
    n_chunks = (tokens + bt_bwd - 1) // bt_bwd
    dnormed = torch.empty_like(normed)
    dweight_part = torch.empty(n_chunks, W, kernel, device="cuda")
    ple._ple_conv_bwd_chunked_kernel[(n_chunks, W // bw)](
        dconv,
        normed,
        weight,
        lo,
        hi,
        dnormed,
        dweight_part,
        tokens,
        W,
        K=kernel,
        DIL=dilation,
        BLOCK_T=bt_bwd,
        BLOCK_W=bw,
    )
    dweight = dweight_part.sum(dim=0)
    checked_rows, inverse = source_rows.clamp_min(0).flatten().unique(return_inverse=True)
    dx_ref = torch.zeros(len(checked_rows), W, device="cuda")
    dx_ref.index_add_(0, inverse, samples.grad.flatten(0, 1))
    _check(dnormed, checked_rows, dx_ref)
    torch.testing.assert_close(dweight, weight_ref.grad, rtol=2e-2, atol=2e-3)


@pytest.mark.parametrize("tokens", [1024, 60000])
def test_ple_gather_long_offsets(tokens):
    heads, rows = 16, 4096
    table = _input(rows, C).cpu().pin_memory()
    ids = (torch.arange(tokens * heads, device="cuda") * 7919).remainder(rows).view(tokens, heads)
    out = gather_ple_rows(table, ids, 0, rows)
    boundary = 2**31 // (heads * C)
    sample = torch.tensor(
        sorted({i for i in (0, boundary - 1, boundary, boundary + 1, tokens - 1) if i < tokens}), device="cuda"
    )
    torch.testing.assert_close(out[sample], table.cuda()[ids[sample]], rtol=0, atol=0)


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v"]))
