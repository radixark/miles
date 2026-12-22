"""miles.kernels.tpu.flash_attention on CPU: the segment block skipping, and the Pallas kernel in interpret mode
against dense attention. Guards the private splash-attention calls at the TPU image's JAX version."""

import functools
import importlib
import importlib.util
import inspect
import math
import sys
from types import ModuleType

import numpy as np
import pytest
import torch
from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="stage-a-cpu", labels=[])

jax = pytest.importorskip("jax")
jnp = jax.numpy


# the functions the module hands torch_tpu's Pallas bridge, recorded by the stub
_BRIDGED: list = []


def _import_flash_attention():
    if importlib.util.find_spec("torch_tpu") is not None:
        return importlib.import_module("miles.kernels.tpu.flash_attention")
    pallas = ModuleType("torch_tpu._internal.pallas")
    pallas.custom_jax_kernel = lambda fn, name: _BRIDGED.append(fn) or fn
    internal = ModuleType("torch_tpu._internal")
    internal.pallas = pallas
    torch_tpu = ModuleType("torch_tpu")
    torch_tpu._internal = internal
    with pytest.MonkeyPatch.context() as mp:
        for module in (torch_tpu, internal, pallas):
            mp.setitem(sys.modules, module.__name__, module)
        return importlib.import_module("miles.kernels.tpu.flash_attention")


fa = _import_flash_attention()


def _segment_ids(lengths: list[int]) -> np.ndarray:
    return np.repeat(np.arange(len(lengths), dtype=np.int32), lengths)


def _random_segment_ids(seq_len: int, seed: int) -> np.ndarray:
    starts = np.random.default_rng(seed).random(seq_len) < 0.004
    starts[0] = False
    return np.cumsum(starts).astype(np.int32)


_SEQ_LEN, _BLOCK = 2048, 256  # an 8 x 8 block grid
_MASK_CASES = {
    "random": _random_segment_ids(_SEQ_LEN, seed=0),
    "ends_on_block_boundary": _segment_ids([3 * _BLOCK, 300, _SEQ_LEN - 3 * _BLOCK - 300]),
    "one_segment": _segment_ids([_SEQ_LEN]),
    "many_tiny_segments": _segment_ids([7] * (_SEQ_LEN // 7) + [_SEQ_LEN % 7]),
}


@pytest.mark.parametrize("is_dkv", [False, True], ids=["fwd", "dkv"])
@pytest.mark.parametrize("segment_ids", _MASK_CASES.values(), ids=_MASK_CASES.keys())
def test_skip_blocks_zeroes_exactly_the_blocks_sharing_no_segment(segment_ids, is_dkv):
    num_heads, num_blocks = 2, _SEQ_LEN // _BLOCK
    _, kernel = fa._kernel(_SEQ_LEN, num_heads, _BLOCK)
    causal = kernel.dkv_mask_info if is_dkv else kernel.fwd_mask_info

    info = fa._skip_blocks_across_segments(causal, jnp.asarray(segment_ids), _BLOCK, _BLOCK, is_dkv=is_dkv)

    blocks = segment_ids.reshape(num_blocks, _BLOCK)
    shares_segment = np.array(
        [[np.intersect1d(blocks[i], blocks[j]).size > 0 for j in range(num_blocks)] for i in range(num_blocks)]
    )
    causal_mask = np.asarray(causal.block_mask)  # [1, q blocks, kv blocks]: the heads share one causal mask
    assert causal_mask.shape[-2:] == (num_blocks, num_blocks)
    np.testing.assert_array_equal(np.asarray(info.block_mask), np.where(shares_segment, causal_mask, 0))
    # kept blocks keep the causal kernel's next-block indices, skipped ones point at block 0; the rest is untouched
    kept = np.asarray(info.block_mask) != 0
    np.testing.assert_array_equal(np.asarray(info.data_next), np.where(kept, np.asarray(causal.data_next), 0))
    for field in set(causal._fields) - {"block_mask", "data_next"}:
        assert (getattr(info, field) is None) == (getattr(causal, field) is None), field
        if getattr(causal, field) is not None:
            np.testing.assert_array_equal(np.asarray(getattr(info, field)), np.asarray(getattr(causal, field)))


def _dense_attention(q, k, v, segment_ids, window_size=None, sinks=None):
    """Causal (sliding-window) attention within each segment, in float32 at full matmul precision. q: [B, Hq, L, D]."""
    k, v = (jnp.repeat(x, q.shape[1] // k.shape[1], axis=1) for x in (k, v))
    scores = jnp.einsum("bhqd,bhkd->bhqk", q, k, precision="highest") / math.sqrt(q.shape[-1])
    positions = jnp.arange(q.shape[2])
    same_segment = segment_ids[:, :, None] == segment_ids[:, None, :]
    distance = positions[:, None] - positions[None, :]
    in_window = (distance >= 0) & (distance < (q.shape[2] if window_size is None else window_size))
    mask = same_segment[:, None] & in_window
    masked = jnp.where(mask, scores, -jnp.inf)
    if sinks is not None:
        lse = jax.scipy.special.logsumexp(masked, axis=-1)
        probs = jax.nn.softmax(masked, axis=-1)
        out = jnp.einsum("bhqk,bhkd->bhqd", probs, v, precision="highest")
        return out * jax.nn.sigmoid(lse - sinks[None, :, None])[..., None]
    probs = jax.nn.softmax(masked, axis=-1)
    return jnp.einsum("bhqk,bhkd->bhqd", probs, v, precision="highest")


# windows of exactly one lane (128), one that pads its reach to 384 rows, and one wider than the band block (256)
@pytest.mark.parametrize(
    "window_size", [None, 128, 300, 1500], ids=["causal", "window-128", "window-300", "window-1500"]
)
def test_interpreted_kernel_matches_dense_attention(window_size):
    batch, q_heads, kv_heads, seq_len, head_dim = 2, 4, 2, 2 * fa.BLOCK, 128
    # row 0: segments cross the block boundary at 1024; row 1: a segment ends on it, so its row skips block (1, 0).
    # Both end in a padding segment.
    segment_ids = jnp.asarray(np.stack([_segment_ids([700, 900, 300, 148]), _segment_ids([1024, 1000, 24])]))
    keys = jax.random.split(jax.random.key(0), 4)
    q, grad_out = (jax.random.normal(key, (batch, q_heads, seq_len, head_dim)) for key in keys[:2])
    k, v = (jax.random.normal(key, (batch, kv_heads, seq_len, head_dim)) for key in keys[2:])

    kw = dict(window_size=window_size, interpret=True)
    out, lse = jax.jit(functools.partial(fa._forward, **kw))(q, k, v, segment_ids)
    grads = jax.jit(functools.partial(fa._backward, **kw))(q, k, v, out, lse, grad_out, segment_ids)

    ref_out, ref_vjp = jax.vjp(lambda q, k, v: _dense_attention(q, k, v, segment_ids, window_size), q, k, v)
    # float32 throughout and full-precision matmuls on CPU, so the kernel differs from the reference only in summation
    # order and the online-softmax rescaling: <= 5e-6 absolute on values up to ~7. A wrong mask, head mapping or scale
    # is off by O(1).
    for name, got, want in zip(("out", "dq", "dk", "dv"), (out, *grads), (ref_out, *ref_vjp(grad_out)), strict=True):
        np.testing.assert_allclose(np.asarray(got), np.asarray(want), rtol=1e-5, atol=5e-5, err_msg=name)


@pytest.mark.parametrize("window_size", [None, 128], ids=["causal", "window-128"])
def test_interpreted_kernel_with_sinks_matches_dense_attention(window_size):
    batch, q_heads, kv_heads, seq_len, head_dim = 2, 4, 2, 2 * fa.BLOCK, 128
    segment_ids = jnp.asarray(np.stack([_segment_ids([700, 900, 300, 148]), _segment_ids([1024, 1000, 24])]))
    keys = jax.random.split(jax.random.key(1), 5)
    q, grad_out = (jax.random.normal(key, (batch, q_heads, seq_len, head_dim)) for key in keys[:2])
    k, v = (jax.random.normal(key, (batch, kv_heads, seq_len, head_dim)) for key in keys[2:4])
    sinks = jax.random.normal(keys[4], (q_heads,))

    kw = dict(window_size=window_size, interpret=True)
    out, lse = jax.jit(functools.partial(fa._forward, **kw))(q, k, v, segment_ids, sinks=sinks)
    grads = jax.jit(functools.partial(fa._backward, **kw))(q, k, v, out, lse, grad_out, segment_ids, sinks=sinks)

    ref_out, ref_vjp = jax.vjp(
        lambda q, k, v, s: _dense_attention(q, k, v, segment_ids, window_size, sinks=s), q, k, v, sinks
    )
    for name, got, want in zip(
        ("out", "dq", "dk", "dv", "dsinks"), (out, *grads), (ref_out, *ref_vjp(grad_out)), strict=True
    ):
        np.testing.assert_allclose(np.asarray(got), np.asarray(want), rtol=1e-5, atol=5e-5, err_msg=name)


@pytest.mark.skipif(importlib.util.find_spec("torch_tpu") is not None, reason="the stub records the bridged functions")
def test_bridged_kernels_take_tensors_only():
    """The bridge traces every parameter, so a defaulted flag (`interpret=False`) reaches Pallas as a tracer."""
    assert len(_BRIDGED) == 4
    for fn in _BRIDGED:
        params = inspect.signature(fn).parameters.values()
        assert all(p.default is inspect.Parameter.empty for p in params), inspect.signature(fn)
        assert all(p.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD for p in params), inspect.signature(fn)


@pytest.mark.parametrize("heads,kv_heads,dim", [(32, 8, 128), (8, 2, 256)], ids=["qwen3-4b", "qwen3.5-2b"])
def test_packed_engine_value_and_splash_gradients(monkeypatch, heads, kv_heads, dim):
    """A distinguishable engine value must not leak into Splash's recomputed residuals."""
    starts = torch.tensor([0, 43, 128], dtype=torch.int32)
    lengths = starts.diff()
    segments = torch.repeat_interleave(starts[:-1], lengths)
    tokens = len(segments)
    rng = torch.Generator().manual_seed(42)
    q, k, v = (torch.randn(tokens, h, dim, generator=rng, requires_grad=True) for h in (heads, kv_heads, kv_heads))
    grad = torch.randn(heads, tokens, dim, generator=rng).transpose(0, 1)

    def engine(q, k, v, offsets, scale):
        assert offsets is starts and scale == dim**-0.5
        return q + 1

    def interpret(fn):
        kernel = jax.jit(functools.partial(fn, interpret=True))

        def run(*args):
            result = kernel(*(jnp.asarray(t.detach().numpy()) for t in args))
            return tuple(torch.from_numpy(np.array(x)) for x in result)

        return run

    monkeypatch.setattr(fa, "_forward_op", interpret(fa._forward))
    monkeypatch.setattr(fa, "_backward_op", interpret(fa._backward))
    attend = fa.bind_packed_attention(engine_forward=engine)
    actual = attend(q, k, v, segments, starts)
    torch.testing.assert_close(actual, q + 1, rtol=0, atol=0)

    # Separate sequences need no segment mask, so this reference also checks isolation across the boundary.
    outputs = []
    for chunk in zip(*(x.split(lengths.tolist()) for x in (q, k, v)), strict=True):
        out = torch.nn.functional.scaled_dot_product_attention(
            *(x.transpose(0, 1) for x in chunk), is_causal=True, enable_gqa=True
        )
        outputs.append(out.transpose(0, 1))
    expected = torch.cat(outputs)
    native = fa.bind_packed_attention()(q, k, v, segments)
    torch.testing.assert_close(native, expected, rtol=1e-5, atol=5e-5)
    got = torch.autograd.grad(actual, (q, k, v), grad)
    want = torch.autograd.grad(expected, (q, k, v), grad)
    for got_grad, want_grad in zip(got, want, strict=True):
        torch.testing.assert_close(got_grad, want_grad, rtol=1e-5, atol=5e-5)


def test_packed_engine_rejects_sliding_window():
    with pytest.raises(ValueError, match="sliding window"):
        fa.bind_packed_attention(window_size=128, engine_forward=lambda *args: None)


@pytest.mark.parametrize("scale", [None, 0.11])
@pytest.mark.parametrize("splash", [False, True])
def test_packed_mla_keeps_unpadded_scale_and_value_width(scale, splash, monkeypatch):
    lengths = (5, 7)
    segments = torch.tensor([0] * 5 + [5] * 7)
    rng = torch.Generator().manual_seed(13)
    inputs = [torch.randn(12, 2, d, generator=rng, requires_grad=True) for d in (192, 192, 128)]

    def kernel(q, k, v, *, segment_ids, sinks, scale):
        assert sinks is None
        assert q.shape == k.shape == (1, 2, 12, 256)
        assert v.shape == (1, 2, 12, 128 if splash else 256)
        allowed = (segment_ids[:, :, None] == segment_ids[:, None, :]).tril()
        return torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=allowed, scale=scale)

    if splash:
        monkeypatch.setattr(fa, "flash_attention", kernel)
    out = fa._packed_training(*inputs, segments, kernel=kernel, scale=scale)
    separate = []
    for chunk in zip(*(x.split(lengths) for x in inputs), strict=True):
        y = torch.nn.functional.scaled_dot_product_attention(
            *(x.transpose(0, 1) for x in chunk), is_causal=True, scale=scale
        )
        separate.append(y.transpose(0, 1))
    expected = torch.cat(separate)
    torch.testing.assert_close(out, expected)
    grad = torch.randn(out.shape, generator=rng)
    actual = torch.autograd.grad(out, inputs, grad)
    reference = torch.autograd.grad(expected, inputs, grad)
    for got, want in zip(actual, reference, strict=True):
        torch.testing.assert_close(got, want)
