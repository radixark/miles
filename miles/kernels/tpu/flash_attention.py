"""Causal or sliding-window attention over packed sequences on TPU, called through torch_tpu: JAX's Pallas
splash-attention kernel for causal attention, `miles.kernels.tpu.band_attention` for a sliding window.

The torch ops wrap the JAX functions with torch_tpu's Pallas bridge, as sglang-torchtpu does
(sglang_tpu/attention_pallas.py). Skipping the q/kv blocks that share no segment follows google-pytorch/torchtitan
torchtitan/experiments/tpu/kernels/splash_attention.py (338990d6).
"""

import functools
import math

import jax
import jax.numpy as jnp
import torch
from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_kernel as sk
from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_mask as sm
from torch_tpu._internal import pallas

from miles.kernels.tpu import FLASH_ATTENTION_BLOCK as BLOCK
from miles.kernels.tpu.band_attention import band_backward, band_forward


def _skip_blocks_across_segments(mask_info, segment_ids, block_q: int, block_kv: int, *, is_dkv: bool):
    """Zero the causal block mask where a q block and a kv block share no segment.

    Segment ids are non-decreasing, so a block's segments are the interval [min, max] over it, and a tile holds a
    same-segment pair iff the two intervals overlap.
    """
    seq_len = segment_ids.shape[-1]
    num_q, num_kv = seq_len // block_q, seq_len // block_kv
    q_seg = segment_ids.reshape(num_q, block_q)
    kv_seg = segment_ids.reshape(num_kv, block_kv)
    overlaps = (q_seg.min(-1)[:, None] <= kv_seg.max(-1)[None, :]) & (
        kv_seg.min(-1)[None, :] <= q_seg.max(-1)[:, None]
    )
    block_mask = jnp.where(overlaps[None], mask_info.block_mask, 0).astype(mask_info.block_mask.dtype)
    if is_dkv:
        data_next = jnp.arange(num_q, dtype=jnp.int32)[None, :, None]
    else:
        data_next = jnp.arange(num_kv, dtype=jnp.int32)[None, None, :]
    data_next = jnp.where(block_mask == 0, 0, jnp.broadcast_to(data_next, block_mask.shape))
    return mask_info._replace(block_mask=block_mask, data_next=data_next.astype(mask_info.data_next.dtype))


@functools.cache
def _kernel(seq_len: int, num_heads: int, block: int):
    block = min(block, seq_len)
    block_sizes = sk.BlockSizes(
        block_q=block,
        block_kv=block,
        block_kv_compute=block,
        block_q_dkv=block,
        block_kv_dkv=block,
        block_kv_dkv_compute=block,
        use_fused_bwd_kernel=True,
    )
    mask = sm.MultiHeadMask(masks=(sm.CausalMask(shape=(seq_len, seq_len)),) * num_heads)
    # first built inside a trace: concrete mask metadata, or the cached tracers leak into the other pass's trace
    with jax.ensure_compile_time_eval():
        return block_sizes, sk.make_splash_mha(mask=mask, head_shards=1, q_seq_shards=1, block_sizes=block_sizes)


def _scaled(x):
    # the kernel takes q pre-scaled; scale in fp32 as SDPA does, a bf16 1/sqrt(head_dim) is off by ~1e-4
    return (x.astype(jnp.float32) * (1.0 / math.sqrt(x.shape[-1]))).astype(x.dtype)


def _forward(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    segment_ids: jax.Array,
    *,
    sinks: jax.Array | None = None,
    window_size: int | None = None,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    if window_size is not None:
        out, lse = band_forward(_scaled(q), k, v, segment_ids, window=window_size, interpret=interpret)
    else:
        block_sizes, kernel = _kernel(q.shape[2], q.shape[1], BLOCK)
        kw = kernel.kwargs

        def one(q, k, v, seg):
            info = _skip_blocks_across_segments(
                kernel.fwd_mask_info, seg, block_sizes.block_q, block_sizes.block_kv, is_dkv=False
            )
            out, (lse,) = sk._splash_attention_forward(
                info,
                q,
                k,
                v,
                segment_ids=sk.SegmentIds(q=seg, kv=seg),
                sinks=None,
                mask_value=kw.get("mask_value", sk.DEFAULT_MASK_VALUE),
                is_mqa=False,
                block_sizes=block_sizes,
                residual_checkpoint_name=kw.get("residual_checkpoint_name"),
                save_residuals=True,
                mask_function=kw.get("mask_function"),
                attn_logits_soft_cap=kw.get("attn_logits_soft_cap"),
                interpret=interpret,
            )
            return out, lse

        out, lse = jax.vmap(one)(_scaled(q), k, v, segment_ids)

    if sinks is not None:
        sinks_f32 = sinks.astype(jnp.float32)[None, :, None]
        out = (out.astype(jnp.float32) * jax.nn.sigmoid(lse - sinks_f32)[..., None]).astype(out.dtype)
        lse = jnp.logaddexp(lse, sinks_f32)
    return out, lse


def _backward(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    out: jax.Array,
    lse: jax.Array,
    grad_out: jax.Array,
    segment_ids: jax.Array,
    *,
    sinks: jax.Array | None = None,
    window_size: int | None = None,
    interpret: bool = False,
) -> tuple[jax.Array, ...]:
    if window_size is not None:
        dq, dk, dv = band_backward(
            _scaled(q), k, v, out, lse, grad_out, segment_ids, window=window_size, interpret=interpret
        )
        dq = _scaled(dq)
    else:
        block_sizes, kernel = _kernel(q.shape[2], q.shape[1], BLOCK)
        kw = kernel.kwargs

        def one(q, k, v, out, lse, grad_out, seg):
            info = _skip_blocks_across_segments(
                kernel.dkv_mask_info, seg, block_sizes.block_q_dkv, block_sizes.block_kv_dkv, is_dkv=True
            )
            residuals = (q, k, v, sk.SegmentIds(q=seg, kv=seg), None, out, lse, None, info)
            grads = sk._splash_attention_bwd(
                save_residuals=False,
                mask_value=kw.get("mask_value", sk.DEFAULT_MASK_VALUE),
                is_mqa=False,
                block_sizes=block_sizes,
                residual_checkpoint_name=kw.get("residual_checkpoint_name"),
                mask_function=kw.get("mask_function"),
                attn_logits_soft_cap=kw.get("attn_logits_soft_cap"),
                interpret=interpret,
                res=residuals,
                do=grad_out,
            )
            return grads[3], grads[4], grads[5]

        _, (dq, dk, dv) = jax.lax.scan(
            lambda carry, xs: (carry, one(*xs)), None, (_scaled(q), k, v, out, lse, grad_out, segment_ids)
        )
        dq = _scaled(dq)

    if sinks is not None:
        # out and lse are already post-sink, so splash/band backward computes exact dq, dk, dv with p = exp(s - lse)
        # and delta = sum(out * grad_out). The sink's softmax probability is exp(sinks - lse) with value 0.
        delta = jnp.sum(out.astype(jnp.float32) * grad_out.astype(jnp.float32), axis=-1)
        dsinks = -jnp.sum(jnp.exp(sinks.astype(jnp.float32)[None, :, None] - lse) * delta, axis=(0, 2)).astype(
            sinks.dtype
        )
        return dq, dk, dv, dsinks
    return dq, dk, dv


def _setup_context(ctx, inputs, output):
    q, k, v, segment_ids = inputs
    ctx.save_for_backward(q, k, v, output[0], output[1], segment_ids)


def _setup_sinks_context(ctx, inputs, output):
    q, k, v, sinks, segment_ids = inputs
    ctx.save_for_backward(q, k, v, sinks, output[0], output[1], segment_ids)


@functools.cache
def _register_ops(window_size: int | None, *, with_sinks: bool = False):
    """Register the forward and backward torch ops of one mask, with the backward as the forward's autograd."""
    suffix = "" if window_size is None else f"_window{window_size}"
    if with_sinks:
        suffix = f"_sinks{suffix}"

    # torch_tpu's Pallas bridge traces every parameter of the function it is given, so static settings such as
    # `interpret` or the window would arrive as tracers: the registered kernels take tensors only
    if with_sinks:

        def forward_on_tpu(
            q: jax.Array, k: jax.Array, v: jax.Array, sinks: jax.Array, segment_ids: jax.Array
        ) -> tuple[jax.Array, jax.Array]:
            return _forward(q, k, v, segment_ids, sinks=sinks, window_size=window_size)

        def backward_on_tpu(
            q: jax.Array,
            k: jax.Array,
            v: jax.Array,
            sinks: jax.Array,
            out: jax.Array,
            lse: jax.Array,
            grad_out: jax.Array,
            segment_ids: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            return _backward(q, k, v, out, lse, grad_out, segment_ids, sinks=sinks, window_size=window_size)

        forward_op = torch.library.custom_op(
            f"miles_tpu::flash_attention_fwd{suffix}",
            pallas.custom_jax_kernel(jax.jit(forward_on_tpu), name=f"flash_attention_fwd{suffix}"),
            mutates_args=(),
            schema="(Tensor q, Tensor k, Tensor v, Tensor sinks, Tensor segment_ids) -> (Tensor, Tensor)",
        )
        backward_op = torch.library.custom_op(
            f"miles_tpu::flash_attention_bwd{suffix}",
            pallas.custom_jax_kernel(jax.jit(backward_on_tpu), name=f"flash_attention_bwd{suffix}"),
            mutates_args=(),
            schema="(Tensor q, Tensor k, Tensor v, Tensor sinks, Tensor out, Tensor lse, Tensor grad_out,"
            " Tensor segment_ids) -> (Tensor, Tensor, Tensor, Tensor)",
        )
        forward_op.register_fake(
            lambda q, k, v, sinks, segment_ids: (q.new_empty((*q.shape[:3], v.shape[-1])), q.new_empty(q.shape[:3], dtype=torch.float32))
        )
        backward_op.register_fake(
            lambda q, k, v, sinks, out, lse, grad_out, segment_ids: (
                torch.empty_like(q),
                torch.empty_like(k),
                torch.empty_like(v),
                torch.empty_like(sinks),
            )
        )

        def grad(ctx, grad_out, grad_lse):
            q, k, v, sinks, out, lse, segment_ids = ctx.saved_tensors
            dq, dk, dv, dsinks = backward_op(q, k, v, sinks, out, lse, grad_out.contiguous(), segment_ids)
            return dq, dk, dv, dsinks, None

        forward_op.register_autograd(grad, setup_context=_setup_sinks_context)
        return forward_op, backward_op

    def forward_on_tpu(
        q: jax.Array, k: jax.Array, v: jax.Array, segment_ids: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        return _forward(q, k, v, segment_ids, window_size=window_size)

    def backward_on_tpu(
        q: jax.Array,
        k: jax.Array,
        v: jax.Array,
        out: jax.Array,
        lse: jax.Array,
        grad_out: jax.Array,
        segment_ids: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        return _backward(q, k, v, out, lse, grad_out, segment_ids, window_size=window_size)

    # custom_jax_kernel, not jax_op: jax_op exports the function, and the splash mask metadata it closes over then
    # counts as extra inputs
    forward_op = torch.library.custom_op(
        f"miles_tpu::flash_attention_fwd{suffix}",
        pallas.custom_jax_kernel(jax.jit(forward_on_tpu), name=f"flash_attention_fwd{suffix}"),
        mutates_args=(),
        schema="(Tensor q, Tensor k, Tensor v, Tensor segment_ids) -> (Tensor, Tensor)",
    )
    backward_op = torch.library.custom_op(
        f"miles_tpu::flash_attention_bwd{suffix}",
        pallas.custom_jax_kernel(jax.jit(backward_on_tpu), name=f"flash_attention_bwd{suffix}"),
        mutates_args=(),
        schema="(Tensor q, Tensor k, Tensor v, Tensor out, Tensor lse, Tensor grad_out, Tensor segment_ids)"
        " -> (Tensor, Tensor, Tensor)",
    )
    forward_op.register_fake(
        lambda q, k, v, segment_ids: (q.new_empty((*q.shape[:3], v.shape[-1])), q.new_empty(q.shape[:3], dtype=torch.float32))
    )
    backward_op.register_fake(
        lambda q, k, v, out, lse, grad_out, segment_ids: (
            torch.empty_like(q),
            torch.empty_like(k),
            torch.empty_like(v),
        )
    )

    def grad(ctx, grad_out, grad_lse):
        q, k, v, out, lse, segment_ids = ctx.saved_tensors
        dq, dk, dv = backward_op(q, k, v, out, lse, grad_out.contiguous(), segment_ids)
        return dq, dk, dv, None

    forward_op.register_autograd(grad, setup_context=_setup_context)
    return forward_op, backward_op


# the causal ops at import: a compiled region cannot register ops
_forward_op, _backward_op = _register_ops(None)


def _flash_attention(
    q, k, v, *, segment_ids, forward_op, sinks=None, sinks_forward_op=None, scale=None
) -> torch.Tensor:
    head_dim = q.shape[-1]
    if scale is not None and abs(scale * math.sqrt(head_dim) - 1.0) > 1e-6:
        q = q * (scale * math.sqrt(head_dim))  # the kernel applies 1/sqrt(head_dim)
    if sinks is not None:
        assert (
            sinks_forward_op is not None
        ), "call sliding_window_flash_attention(..., with_sinks=True) or flash_attention_with_sinks"
        out, _ = sinks_forward_op(q.contiguous(), k.contiguous(), v.contiguous(), sinks.contiguous(), segment_ids)
        return out
    out, _ = forward_op(q.contiguous(), k.contiguous(), v.contiguous(), segment_ids)
    return out


def flash_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    segment_ids: torch.Tensor,
    sinks: torch.Tensor | None = None,
    scale: float | None = None,
) -> torch.Tensor:
    """Causal attention within each segment, GQA included. q: [B, Hq, L, D]; k, v: [B, Hkv, L, D];
    segment_ids: [B, L] int32, non-decreasing, L a multiple of `BLOCK`; optional sinks: [Hq]."""
    sinks_forward_op = _register_ops(None, with_sinks=True)[0] if sinks is not None else None
    return _flash_attention(
        q,
        k,
        v,
        segment_ids=segment_ids,
        sinks=sinks,
        scale=scale,
        forward_op=_forward_op,
        sinks_forward_op=sinks_forward_op,
    )


@functools.cache
def flash_attention_with_sinks():
    """`flash_attention` with per-head attention sinks. Call outside any compiled region to register its ops."""
    sinks_forward_op, _ = _register_ops(None, with_sinks=True)
    return functools.partial(_flash_attention, forward_op=_forward_op, sinks_forward_op=sinks_forward_op)


@functools.cache
def sliding_window_flash_attention(window_size: int, *, with_sinks: bool = False):
    """`flash_attention` where each token sees itself and the `window_size - 1` tokens before it. Call it outside
    any compiled region: the first call for a window registers that window's torch ops."""
    forward_op, _ = _register_ops(window_size)
    sinks_forward_op = _register_ops(window_size, with_sinks=True)[0] if with_sinks else None
    return functools.partial(_flash_attention, forward_op=forward_op, sinks_forward_op=sinks_forward_op)


def _bhtd(x: torch.Tensor) -> torch.Tensor:
    return x.transpose(0, 1).unsqueeze(0)


def _thd(x: torch.Tensor) -> torch.Tensor:
    return x.squeeze(0).transpose(0, 1)


def _packed_training(q, k, v, segment_ids, *, kernel, sinks=None, scale=None):
    qk_dim, value_dim = q.shape[-1], v.shape[-1]
    if qk_dim != value_dim:
        # MLA materializes 192-wide Q/K and 128-wide V. Splash accepts separate lane-aligned widths.
        if k.shape[-1] != qk_dim:
            raise ValueError("packed attention requires matching query and key widths")
        width = math.ceil(max(qk_dim, value_dim) / 128) * 128
        q, k = (torch.nn.functional.pad(x, (0, width - qk_dim)) for x in (q, k))
        if kernel is not flash_attention or value_dim % 128:
            v = torch.nn.functional.pad(v, (0, width - value_dim))
        if scale is None:
            scale = qk_dim**-0.5
    out = kernel(_bhtd(q), _bhtd(k), _bhtd(v), segment_ids=segment_ids.unsqueeze(0), sinks=sinks, scale=scale)
    return _thd(out)[..., :value_dim] if qk_dim != value_dim else _thd(out)


def bind_packed_attention(*, window_size: int | None = None, engine_forward=None, with_sinks=False):
    """Bind before compilation. Both paths take [tokens, heads, dim] Q/K/V and per-token segment ids.

    Training accepts per-head sinks and an optional scale. True on-policy also needs the same segments' start offsets for the
    engine, which only supports causal attention at head_dim**-0.5. Inject it to keep SGLang optional.
    """
    if engine_forward is None:
        if window_size is None:
            kernel = flash_attention_with_sinks() if with_sinks else flash_attention
        else:
            kernel = sliding_window_flash_attention(window_size, with_sinks=with_sinks)
        return functools.partial(_packed_training, kernel=kernel)

    if window_size is not None:
        raise ValueError("true on-policy packed attention does not support a sliding window")

    class _PackedAttention(torch.autograd.Function):
        @staticmethod
        def forward(ctx, q, k, v, segment_ids, starts):
            ctx.save_for_backward(q, k, v, segment_ids)
            return engine_forward(q, k, v, starts, q.shape[-1] ** -0.5)

        @staticmethod
        def backward(ctx, grad):
            q, k, v, segment_ids = ctx.saved_tensors
            q4, k4, v4, g4 = (_bhtd(x).contiguous() for x in (q, k, v, grad))
            seg = segment_ids.unsqueeze(0)
            # Recompute both residuals together: Splash's LSE belongs to its own output, not the engine's.
            out, lse = _forward_op(q4, k4, v4, seg)
            dq, dk, dv = _backward_op(q4, k4, v4, out, lse, g4, seg)
            return _thd(dq), _thd(dk), _thd(dv), None, None

    return _PackedAttention.apply
