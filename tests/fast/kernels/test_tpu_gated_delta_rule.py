import functools

import pytest
import torch
import torch.nn.functional as F

from miles.kernels.tpu.gated_delta_rule import (
    allow_scan_in_selective_checkpoint,
    gated_delta_rule,
    packed_gated_delta_net,
    short_conv,
)

# documents shorter than, as long as and longer than the 4-wide kernel, one token long, and a padding tail
_DOC_LENGTHS = [1, 3, 4, 9, 2, 5]


def _segment_ids(doc_lengths: list[int]) -> torch.Tensor:
    return torch.repeat_interleave(torch.arange(len(doc_lengths), dtype=torch.int32), torch.tensor(doc_lengths))


def _per_document_conv(x_TC: torch.Tensor, weight_C1W: torch.Tensor, doc_lengths: list[int]) -> torch.Tensor:
    outs = []
    for x_doc_TC in x_TC.split(doc_lengths):
        x_1CT = F.pad(x_doc_TC.t().unsqueeze(0), (weight_C1W.shape[-1] - 1, 0))
        outs.append(F.conv1d(x_1CT, weight_C1W, groups=weight_C1W.shape[0]).squeeze(0).t())
    return F.silu(torch.cat(outs))


@pytest.mark.parametrize("doc_lengths", [_DOC_LENGTHS, [2]], ids=["packed", "shorter_than_kernel"])
def test_short_conv_matches_conv1d_run_on_each_document(doc_lengths):
    torch.manual_seed(0)
    x = torch.randn(sum(doc_lengths), 6, dtype=torch.float32, requires_grad=True)
    weight = torch.randn(6, 1, 4, dtype=torch.float32, requires_grad=True)

    out = short_conv(x, weight, segment_ids=_segment_ids(doc_lengths))
    expected = _per_document_conv(x, weight, doc_lengths)
    torch.testing.assert_close(out, expected)

    grad = torch.randn_like(out)
    torch.testing.assert_close(
        torch.autograd.grad(out, (x, weight), grad), torch.autograd.grad(expected, (x, weight), grad)
    )


def test_short_conv_keeps_the_input_dtype():
    x = torch.randn(8, 4, dtype=torch.bfloat16)
    out = short_conv(x, torch.randn(4, 1, 4, dtype=torch.bfloat16), segment_ids=_segment_ids([8]))
    assert out.dtype == torch.bfloat16


def _recurrent_gated_delta(q_THK, k_THK, v_THV, g_TH, beta_TH):
    """The delta rule one token at a time (torchtitan's GDN test reference), on one document."""
    q_THK = q_THK * torch.rsqrt(q_THK.pow(2).sum(-1, keepdim=True) + 1e-6) * q_THK.shape[-1] ** -0.5
    k_THK = k_THK * torch.rsqrt(k_THK.pow(2).sum(-1, keepdim=True) + 1e-6)
    state_HKV = q_THK.new_zeros(v_THV.shape[1], q_THK.shape[-1], v_THV.shape[-1])
    outs = []
    for q_HK, k_HK, v_HV, g_H, beta_H in zip(q_THK, k_THK, v_THV, g_TH, beta_TH, strict=True):
        state_HKV = state_HKV * g_H.exp().reshape(g_H.size(0), -1, 1)
        delta_HV = (v_HV - torch.einsum("hkv,hk->hv", state_HKV, k_HK)) * beta_H[:, None]
        state_HKV = state_HKV + torch.einsum("hk,hv->hkv", k_HK, delta_HV)
        outs.append(torch.einsum("hkv,hk->hv", state_HKV, q_HK))
    return torch.stack(outs)


def _per_document_gated_delta(q_THK, k_THK, v_THV, g_TH, beta_TH, doc_lengths):
    value_heads_per_key_head = v_THV.shape[1] // q_THK.shape[1]
    q_THK = q_THK.repeat_interleave(value_heads_per_key_head, dim=1)
    k_THK = k_THK.repeat_interleave(value_heads_per_key_head, dim=1)
    pieces = zip(*(t.split(doc_lengths) for t in (q_THK, k_THK, v_THV, g_TH, beta_TH)), strict=True)
    return torch.cat([_recurrent_gated_delta(*piece) for piece in pieces])


# with 8-token chunks: documents that end on a chunk boundary, span three chunks, or fit inside one
_CHUNKED_DOC_LENGTHS = [1, 7, 8, 13, 3, 20, 5]


def _inputs(doc_lengths: list[int], *, num_key_heads: int = 2, decay: float | None = None):
    """q, k, v, g, beta for the packed documents; `decay` fixes every token's log decay instead of drawing it."""
    torch.manual_seed(0)
    seq_len = sum(doc_lengths)
    q, k = (torch.randn(seq_len, num_key_heads, 16, requires_grad=True) for _ in range(2))
    v = torch.randn(seq_len, 4, 8, requires_grad=True)
    if decay is None:
        g = (-F.softplus(torch.randn(seq_len, 4))).requires_grad_()
    else:
        g = torch.full((seq_len, 4), decay, requires_grad=True)
    beta = torch.rand(seq_len, 4, requires_grad=True)
    return q, k, v, g, beta


def _assert_matches_the_recurrence(
    inputs, doc_lengths: list[int], *, chunk_size: int, log_decay_lower_bound: float | None = None
) -> None:
    out = gated_delta_rule(
        *inputs,
        segment_ids=_segment_ids(doc_lengths),
        chunk_size=chunk_size,
        log_decay_lower_bound=log_decay_lower_bound
    )
    expected = _per_document_gated_delta(*inputs, doc_lengths)
    torch.testing.assert_close(out, expected, atol=1e-5, rtol=1e-4)

    grad = torch.randn_like(out)
    got, want = torch.autograd.grad(out, inputs, grad), torch.autograd.grad(expected, inputs, grad)
    torch.testing.assert_close(got, want, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("chunk_size", [8, 16, 32, 64, 128])
@pytest.mark.parametrize("num_key_heads", [4, 2], ids=["mha", "grouped_values"])
def test_chunked_delta_rule_matches_the_recurrence_run_on_each_document(num_key_heads, chunk_size):
    inputs = _inputs(_CHUNKED_DOC_LENGTHS, num_key_heads=num_key_heads)
    _assert_matches_the_recurrence(inputs, _CHUNKED_DOC_LENGTHS, chunk_size=chunk_size)


def test_chunk128_matches_recurrence_across_multiple_chunks():
    doc_lengths = [1, 127, 128, 129, 3, 260]
    _assert_matches_the_recurrence(_inputs(doc_lengths), doc_lengths, chunk_size=128)


@pytest.mark.parametrize("decay", [-0.01, -150.0], ids=["weak_decay", "strong_decay"])
def test_chunked_delta_rule_matches_recurrence_at_decay_limits(decay):
    inputs = _inputs(_CHUNKED_DOC_LENGTHS, decay=decay)
    _assert_matches_the_recurrence(inputs, _CHUNKED_DOC_LENGTHS, chunk_size=16)


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
def test_chunked_delta_rule_runs_under_selective_activation_checkpointing(compiled):
    """Selective checkpointing handles scan's dispatch and never asks AOT to cut through a differentiated scan."""
    from torch.utils.checkpoint import CheckpointPolicy, checkpoint, create_selective_checkpoint_contexts

    allow_scan_in_selective_checkpoint()
    inputs = _inputs(_CHUNKED_DOC_LENGTHS)
    ids = _segment_ids(_CHUNKED_DOC_LENGTHS)

    def run(*xs):
        return gated_delta_rule(*xs, segment_ids=ids, chunk_size=16)

    expected = run(*inputs)

    def recompute_everything(ctx, op, *args, **kwargs):
        return CheckpointPolicy.PREFER_RECOMPUTE

    contexts = functools.partial(create_selective_checkpoint_contexts, recompute_everything)

    def checkpointed(*xs):
        return checkpoint(run, *xs, use_reentrant=False, context_fn=contexts)

    out = (torch.compile(checkpointed, backend="aot_eager", fullgraph=True) if compiled else checkpointed)(*inputs)
    torch.testing.assert_close(out, expected)

    grad = torch.randn_like(out)
    got, want = torch.autograd.grad(out, inputs, grad), torch.autograd.grad(expected, inputs, grad)
    torch.testing.assert_close(got, want)


@pytest.mark.parametrize("on_policy", [False, True])
def test_packed_gdn_value_and_gradients(on_policy):
    torch.manual_seed(7)
    lengths = [1, 36, 98]
    tokens = sum(lengths)
    ids = _segment_ids(lengths)
    starts = torch.tensor([0, 1, 37, tokens], dtype=torch.int32)
    q, k, v, a, b = (torch.randn(tokens, c, requires_grad=True) for c in (8, 8, 12, 4, 4))
    conv = tuple(torch.randn(c, 1, 4, requires_grad=True) for c in (8, 8, 12))
    A_log, bias = (torch.randn(4, requires_grad=True) for _ in range(2))
    inputs = (q, k, v, a, b, *conv, A_log, bias)

    def engine(qkv, beta, alpha, weights, decay, dt, offsets, *dims):
        assert dims == (2, 4, 4, 3)
        assert torch.equal(offsets, starts)
        args = (qkv, beta, alpha, weights, decay, dt)
        assert not any(t.requires_grad for t in args)
        torch.testing.assert_close(
            args, (torch.cat([q, k, v], -1), b, a, torch.cat(conv), A_log.bfloat16(), bias.bfloat16())
        )
        return v.detach().reshape(tokens, 4, 3).bfloat16()

    call = functools.partial(
        packed_gated_delta_net,
        q,
        k,
        v,
        a,
        b,
        conv,
        A_log,
        bias,
        key_head_dim=4,
        value_head_dim=3,
        segment_ids=ids,
    )
    if on_policy:
        with pytest.raises(ValueError, match="sequence starts"):
            call(engine_forward=engine)
        with pytest.raises(ValueError, match="engine_forward"):
            call(starts=starts)
        out = call(engine_forward=engine, starts=starts)
        torch.testing.assert_close(out, v.reshape(tokens, 4, 3).bfloat16(), rtol=0, atol=0)
    else:
        out = call()

    query, key, value = (
        _per_document_conv(x, w, lengths).reshape(tokens, -1, dim)
        for x, w, dim in zip((q, k, v), conv, (4, 4, 3), strict=True)
    )
    g = -A_log.exp() * F.softplus(a + bias)
    reference = _per_document_gated_delta(query, key, value, g, b.sigmoid(), lengths)
    if not on_policy:
        torch.testing.assert_close(out, reference, atol=1e-5, rtol=1e-4)
    grad = torch.randn_like(out)
    got = torch.autograd.grad(out, inputs, grad)
    expected = torch.autograd.grad(reference, inputs, grad.float())
    torch.testing.assert_close(got, expected, atol=1e-4, rtol=1e-4)


@torch.no_grad()
def test_packed_gdn_log_probs_skip_training_kernel(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("log-probs should run only the engine")

    monkeypatch.setattr("miles.kernels.tpu.gated_delta_rule.short_conv", unexpected)
    x = torch.randn(2, 4)
    weights = (torch.randn(4, 1, 4),) * 3
    gate = torch.randn(2, 1)
    value = x.unsqueeze(1)
    out = packed_gated_delta_net(
        x,
        x,
        x,
        gate,
        gate,
        weights,
        torch.zeros(1),
        torch.zeros(1),
        key_head_dim=4,
        value_head_dim=4,
        segment_ids=_segment_ids([2]),
        starts=torch.tensor([0, 2], dtype=torch.int32),
        engine_forward=lambda *args: value,
    )
    assert out is value


def test_decay_does_not_leak_across_segments():
    lengths = [37, 129]
    q, k, v, g, beta = _inputs(lengths)
    ids = _segment_ids(lengths)
    start = lengths[0]
    out = gated_delta_rule(q, k, v, g, beta, segment_ids=ids)
    (dg,) = torch.autograd.grad(out[start:].sum(), g)
    assert not dg[:start].count_nonzero()
    assert dg[start:].count_nonzero()

    # An unmasked difference of independent prefix sums would overflow exp at this reset.
    changed = g.detach().clone()
    changed[:start] = -150.0
    other = gated_delta_rule(q, k, v, changed, beta, segment_ids=ids)
    torch.testing.assert_close(other[start:], out[start:], rtol=0, atol=0)


@torch.no_grad()
def test_engine_splits_wide_gdn_at_key_group_boundaries():
    torch.manual_seed(2)
    q, k, v, a, b = (torch.randn(3, c) for c in (32, 32, 512, 128, 128))
    conv = tuple(torch.randn(c, 1, 4) for c in (32, 32, 512))
    decay, bias = torch.randn(128), torch.randn(128)
    calls = []

    def engine(qkv, beta, alpha, weights, log, dt, offsets, nk, nv, dk, dv):
        assert (nk, nv, dk, dv) == (8, 64, 2, 4)
        calls.append((qkv, beta, alpha, weights, log, dt))
        return qkv[:, -nv * dv :].reshape(3, nv, dv)

    out = packed_gated_delta_net(
        q,
        k,
        v,
        a,
        b,
        conv,
        decay,
        bias,
        key_head_dim=2,
        value_head_dim=4,
        segment_ids=_segment_ids([3]),
        starts=torch.tensor([0, 3], dtype=torch.int32),
        engine_forward=engine,
    )
    assert len(calls) == 2
    for i, (qkv, beta, alpha, weights, log, dt) in enumerate(calls):
        expected = (
            torch.cat([x.chunk(2, 1)[i] for x in (q, k, v)], 1),
            b.chunk(2, 1)[i],
            a.chunk(2, 1)[i],
            torch.cat([x.chunk(2)[i] for x in conv]),
            decay.chunk(2)[i].bfloat16(),
            bias.chunk(2)[i].bfloat16(),
        )
        torch.testing.assert_close((qkv, beta, alpha, weights, log, dt), expected)
    torch.testing.assert_close(out.flatten(1), v)


@pytest.mark.parametrize("chunk_size", [8, 16, 32])
def test_per_channel_decay_matches_kimi_delta_recurrence(chunk_size):
    q, k, v, _, beta = _inputs(_CHUNKED_DOC_LENGTHS)
    g = (-F.softplus(torch.randn(*v.shape[:2], q.size(-1)))).requires_grad_()
    _assert_matches_the_recurrence((q, k, v, g, beta), _CHUNKED_DOC_LENGTHS, chunk_size=chunk_size)


@pytest.mark.parametrize("chunk_size", [16, 32])
def test_kimi_decay_at_the_gate_bound_matches_the_recurrence(chunk_size):
    lengths = [32, 1, 17]
    q, k, v, _, beta = _inputs(lengths)
    g = torch.full((*v.shape[:2], q.size(-1)), -5.0)
    g[..., ::2] = 0.0
    _assert_matches_the_recurrence(
        (q, k, v, g.requires_grad_(), beta), lengths, chunk_size=chunk_size, log_decay_lower_bound=-5.0
    )


@pytest.mark.parametrize("length", [99, 128])
def test_single_chunk_delta_rule_matches_packed_recurrence(length):
    lengths = [1, 19, length - 20]
    _assert_matches_the_recurrence(_inputs(lengths), lengths, chunk_size=128)
