"""Sliding-window attention over packed sequences on TPU: Pallas forward and backward kernels.

A grid step takes all G = Hq // Hkv q heads of one kv head for one block of rows, as one (G * BLOCK, D) tile, against
the contiguous kv rows its window reaches. Splash instead runs one head per step, so small blocks are bound by step
overhead and large ones compute keys outside the window. The slice holds every key its rows see: the softmax is exact
in one step, with no online rescaling.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

BLOCK = 256  # fastest fwd+bwd on v7x for windows 128 (head dim 64) and 1024 (head dim 256)
_SUBLANES, _LANES = 8, 128
_MASK_VALUE = -1e30


def _block_size(group: int, head_dim: int, window: int) -> int:
    return 128 if group == 8 and head_dim == 64 and window == 2048 else BLOCK


def _reach(window: int) -> int:
    """Rows before a block that its window reaches, rounded up to whole lanes."""
    return -(-(window - 1) // _LANES) * _LANES


def _lanes(x, cols: int):
    """(rows, 128) -> (rows, cols): Mosaic broadcasts a lane-wide column, not a (rows, 1) one."""
    return x if cols == _LANES else jnp.tile(x, (1, cols // _LANES))


def _sublanes(x, rows: int):
    """(8, cols) -> (rows, cols)."""
    return x if rows == _SUBLANES else jnp.tile(x, (rows // _SUBLANES, 1))


def _per_head(x, group: int):
    """(rows, cols) -> (group * rows, cols), one copy per q head of the tile."""
    return x if group == 1 else jnp.broadcast_to(x[None], (group, *x.shape)).reshape(group * x.shape[0], x.shape[1])


def _mask(q_seg_ref, kv_seg_ref, group: int, *, offset: int, window: int):
    """[G * q rows, kv rows]: 0 <= q position - kv position < window, and the same segment. Padding rows carry
    segment -1, so they match nothing."""
    q_rows, kv_rows = q_seg_ref.shape[0], kv_seg_ref.shape[1]
    q_pos = _per_head(jax.lax.broadcasted_iota(jnp.int32, (q_rows, kv_rows), 0), group)
    kv_pos = jax.lax.broadcasted_iota(jnp.int32, (group * q_rows, kv_rows), 1)
    distance = q_pos - kv_pos + offset
    same_segment = _per_head(_lanes(q_seg_ref[...], kv_rows), group) == _sublanes(kv_seg_ref[...], group * q_rows)
    return (distance >= 0) & (distance < window) & same_segment


def _dot(a, b, *, contract: tuple[int, int]):
    return jax.lax.dot_general(a, b, ((contract[:1], contract[1:]), ((), ())), preferred_element_type=jnp.float32)


def _probs(q, k, lse, mask):
    """exp(q k^T - lse) under the mask. q: [rows, D] (all heads), k: [kv rows, D], lse: [rows, 128]."""
    s = jnp.where(mask, _dot(q, k, contract=(1, 1)), _MASK_VALUE)
    return jnp.exp(s - _lanes(lse, k.shape[0]))


def _forward_kernel(q_ref, k_ref, v_ref, q_seg_ref, kv_seg_ref, out_ref, lse_ref, *, window: int, reach: int):
    group, rows, head_dim = q_ref.shape
    mask = _mask(q_seg_ref, kv_seg_ref, group, offset=reach, window=window)
    s = jnp.where(mask, _dot(q_ref[...].reshape(group * rows, head_dim), k_ref[...], contract=(1, 1)), _MASK_VALUE)
    kv_rows = k_ref.shape[0]
    m = jnp.broadcast_to(jnp.max(s, axis=-1, keepdims=True), (group * rows, _LANES))
    p = jnp.exp(s - _lanes(m, kv_rows))
    total = jnp.broadcast_to(jnp.sum(p, axis=-1, keepdims=True), (group * rows, _LANES))
    out = _dot((p / _lanes(total, kv_rows)).astype(v_ref.dtype), v_ref[...], contract=(1, 0))
    lse = m + jnp.log(total)
    for g in range(group):
        out_ref[g] = out[g * rows : (g + 1) * rows].astype(out_ref.dtype)
        lse_ref[g] = lse[g * rows : (g + 1) * rows]


def _dq_kernel(q_ref, k_ref, v_ref, do_ref, lse_ref, delta_ref, q_seg_ref, kv_seg_ref, dq_ref, *, window, reach):
    group, rows, head_dim = q_ref.shape
    k, kv_rows = k_ref[...], k_ref.shape[0]
    mask = _mask(q_seg_ref, kv_seg_ref, group, offset=reach, window=window)
    p = _probs(q_ref[...].reshape(group * rows, head_dim), k, lse_ref[...].reshape(group * rows, _LANES), mask)
    dp = _dot(do_ref[...].reshape(group * rows, head_dim), v_ref[...], contract=(1, 1))
    ds = p * (dp - _lanes(delta_ref[...].reshape(group * rows, _LANES), kv_rows))
    dq = _dot(ds.astype(k.dtype), k, contract=(1, 0))
    for g in range(group):
        dq_ref[g] = dq[g * rows : (g + 1) * rows].astype(dq_ref.dtype)


def _dkv_kernel(q_ref, k_ref, v_ref, do_ref, lse_ref, delta_ref, q_seg_ref, kv_seg_ref, dk_ref, dv_ref, *, window):
    group, q_rows, head_dim = q_ref.shape
    kv_rows = k_ref.shape[0]
    q = q_ref[...].reshape(group * q_rows, head_dim)
    do = do_ref[...].reshape(group * q_rows, head_dim)
    mask = _mask(q_seg_ref, kv_seg_ref, group, offset=0, window=window)
    p = _probs(q, k_ref[...], lse_ref[...].reshape(group * q_rows, _LANES), mask)
    dv_ref[...] = _dot(p.astype(do.dtype), do, contract=(0, 0)).astype(dv_ref.dtype)
    dp = _dot(do, v_ref[...], contract=(1, 1))
    ds = p * (dp - _lanes(delta_ref[...].reshape(group * q_rows, _LANES), kv_rows))
    dk_ref[...] = _dot(ds.astype(q.dtype), q, contract=(0, 0)).astype(dk_ref.dtype)


def _lane_wide(x):
    """[..., L] -> [..., L, 128]: per-row statistics in the layout the kernels broadcast from."""
    return jnp.broadcast_to(x[..., None], (*x.shape, _LANES))


def _segments(segment_ids, *, before: int = 0, after: int = 0):
    """Segment ids as q rows ([B, L, 128]) or kv rows ([B, 8, L]), with padding rows of segment -1."""
    padded = jnp.pad(segment_ids, ((0, 0), (before, after)), constant_values=-1)
    return _lane_wide(padded), jnp.broadcast_to(padded[:, None], (padded.shape[0], _SUBLANES, padded.shape[1]))


def _params():
    return pltpu.CompilerParams(dimension_semantics=("parallel", "parallel", "parallel"))


def _heads(x, num_kv_heads: int):
    """[B, Hq, ...] -> [B, Hkv, G, ...]: q head h reads kv head h // G."""
    return x.reshape(x.shape[0], num_kv_heads, x.shape[1] // num_kv_heads, *x.shape[2:])


def band_forward(q, k, v, segment_ids, *, window: int, interpret: bool = False):
    """q: [B, Hq, L, D] pre-scaled; k, v: [B, Hkv, L, D]; segment_ids: [B, L] non-decreasing. Each token sees itself
    and the `window - 1` tokens before it within its segment. Returns out [B, Hq, L, D] and lse [B, Hq, L] float32."""
    batch, num_kv_heads, seq_len, head_dim = k.shape
    group, reach = q.shape[1] // num_kv_heads, _reach(window)
    block = _block_size(group, head_dim, window)
    q_seg, _ = _segments(segment_ids)
    _, kv_seg = _segments(segment_ids, before=reach)
    # left padding makes every block's slice [i * block, i * block + reach + block) of the padded rows in bounds
    k, v = (jnp.pad(x, ((0, 0), (0, 0), (reach, 0), (0, 0))) for x in (k, v))
    tile = pl.BlockSpec((None, None, group, block, head_dim), lambda b, h, i: (b, h, 0, i, 0))
    stat = pl.BlockSpec((None, None, group, block, _LANES), lambda b, h, i: (b, h, 0, i, 0))
    kv_slice = pl.BlockSpec(
        (None, None, pl.Element(reach + block), pl.Element(head_dim)), lambda b, h, i: (b, h, i * block, 0)
    )
    out, lse = pl.pallas_call(
        functools.partial(_forward_kernel, window=window, reach=reach),
        out_shape=(
            jax.ShapeDtypeStruct((batch, num_kv_heads, group, seq_len, head_dim), q.dtype),
            jax.ShapeDtypeStruct((batch, num_kv_heads, group, seq_len, _LANES), jnp.float32),
        ),
        grid=(batch, num_kv_heads, seq_len // block),
        in_specs=[
            tile,
            kv_slice,
            kv_slice,
            pl.BlockSpec((None, block, _LANES), lambda b, h, i: (b, i, 0)),
            pl.BlockSpec((None, pl.Element(_SUBLANES), pl.Element(reach + block)), lambda b, h, i: (b, 0, i * block)),
        ],
        out_specs=(tile, stat),
        compiler_params=_params(),
        interpret=interpret,
        name="band_attention_fwd",
    )(_heads(q, num_kv_heads), k, v, q_seg, kv_seg)
    return out.reshape(q.shape), lse[..., 0].reshape(q.shape[:3])


def band_backward(q, k, v, out, lse, grad_out, segment_ids, *, window: int, interpret: bool = False):
    """Gradients of `band_forward`; dq is with respect to the pre-scaled q."""
    batch, num_kv_heads, seq_len, head_dim = k.shape
    group, reach = q.shape[1] // num_kv_heads, _reach(window)
    block = _block_size(group, head_dim, window)
    delta = jnp.sum(out.astype(jnp.float32) * grad_out.astype(jnp.float32), axis=-1)
    q, do = _heads(q, num_kv_heads), _heads(grad_out.astype(q.dtype), num_kv_heads)
    lse, delta = _heads(lse, num_kv_heads), _heads(delta, num_kv_heads)
    tile = pl.BlockSpec((None, None, group, block, head_dim), lambda b, h, i: (b, h, 0, i, 0))
    stat = pl.BlockSpec((None, None, group, block, _LANES), lambda b, h, i: (b, h, 0, i, 0))
    params = dict(grid=(batch, num_kv_heads, seq_len // block), compiler_params=_params(), interpret=interpret)

    # dq: q blocks against the kv rows they see, as in the forward
    q_seg, _ = _segments(segment_ids)
    _, kv_seg = _segments(segment_ids, before=reach)
    kv_slice = pl.BlockSpec(
        (None, None, pl.Element(reach + block), pl.Element(head_dim)), lambda b, h, i: (b, h, i * block, 0)
    )
    k_left, v_left = (jnp.pad(x, ((0, 0), (0, 0), (reach, 0), (0, 0))) for x in (k, v))
    dq = pl.pallas_call(
        functools.partial(_dq_kernel, window=window, reach=reach),
        out_shape=jax.ShapeDtypeStruct(q.shape, q.dtype),
        in_specs=[
            tile,
            kv_slice,
            kv_slice,
            tile,
            stat,
            stat,
            pl.BlockSpec((None, block, _LANES), lambda b, h, i: (b, i, 0)),
            pl.BlockSpec((None, pl.Element(_SUBLANES), pl.Element(reach + block)), lambda b, h, i: (b, 0, i * block)),
        ],
        out_specs=tile,
        name="band_attention_bwd_dq",
        **params,
    )(q, k_left, v_left, do, _lane_wide(lse), _lane_wide(delta), q_seg, kv_seg)

    # dk/dv: kv blocks against the q rows that see them; right padding keeps the last blocks' slices in bounds
    q_seg, _ = _segments(segment_ids, after=reach)
    _, kv_seg = _segments(segment_ids)
    q_rows = pl.Element(block + reach)
    q_slice = pl.BlockSpec(
        (None, None, pl.Element(group), q_rows, pl.Element(head_dim)), lambda b, h, j: (b, h, 0, j * block, 0)
    )
    stat_slice = pl.BlockSpec(
        (None, None, pl.Element(group), q_rows, pl.Element(_LANES)), lambda b, h, j: (b, h, 0, j * block, 0)
    )
    kv_block = pl.BlockSpec((None, None, block, head_dim), lambda b, h, j: (b, h, j, 0))
    right = ((0, 0), (0, 0), (0, 0), (0, reach))
    dk, dv = pl.pallas_call(
        functools.partial(_dkv_kernel, window=window),
        out_shape=(jax.ShapeDtypeStruct(k.shape, k.dtype), jax.ShapeDtypeStruct(v.shape, v.dtype)),
        in_specs=[
            q_slice,
            kv_block,
            kv_block,
            q_slice,
            stat_slice,
            stat_slice,
            pl.BlockSpec((None, q_rows, pl.Element(_LANES)), lambda b, h, j: (b, j * block, 0)),
            pl.BlockSpec((None, _SUBLANES, block), lambda b, h, j: (b, 0, j)),
        ],
        out_specs=(kv_block, kv_block),
        name="band_attention_bwd_dkv",
        **params,
    )(
        jnp.pad(q, right + ((0, 0),)),
        k,
        v,
        jnp.pad(do, right + ((0, 0),)),
        _lane_wide(jnp.pad(lse, right)),
        _lane_wide(jnp.pad(delta, right)),
        q_seg,
        kv_seg,
    )
    return dq.reshape(out.shape), dk, dv
