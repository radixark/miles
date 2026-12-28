"""Qwen3.5's gated delta-net on packed sequences in plain torch, for platforms without attn_gym's CUDA kernels.

Sequences are told apart by `segment_ids`, one non-decreasing id per token as `flash_attention` takes them, which
keeps the static shape torch_tpu compiles; the CUDA kernels take `cu_seqlens` instead, whose length varies.
"""

import torch
import torch.nn.functional as F
from torch._higher_order_ops.scan import scan, scan_op
from torch._higher_order_ops.utils import redirect_to_mode
from torch.utils.checkpoint import _CachedTorchDispatchMode, _CachingTorchDispatchMode


def allow_scan_in_selective_checkpoint() -> None:
    """Let a selective activation checkpoint save or recompute `gated_delta_rule`'s scan whole.

    torch (2.11 to 2.14) registers these rules for flex_attention and invoke_subgraph, not for scan, so a checkpoint
    region around this layer fails on the scan; once torch registers them for scan_op this is a no-op and can go.
    """
    for mode in (_CachingTorchDispatchMode, _CachedTorchDispatchMode):
        if mode not in scan_op.python_key_table:
            redirect_to_mode(scan_op, mode)


def short_conv(x_TC: torch.Tensor, weight_C1W: torch.Tensor, *, segment_ids: torch.Tensor) -> torch.Tensor:
    """attn_gym's varlen `causal_conv1d` with silu: a depthwise causal conv that stops at each segment start.

    Shift-and-multiply rather than F.conv1d, whose compiled backward XLA rejects (b/574632209).
    """
    seq_len, kernel_size = x_TC.shape[0], weight_C1W.shape[-1]
    weight_CW = weight_C1W[:, 0].float()
    out_TC = x_TC.float() * weight_CW[:, -1]
    for shift in range(1, kernel_size):
        shifted_TC = F.pad(x_TC.float(), (0, 0, shift, 0))[:seq_len]
        same_segment_T = segment_ids == F.pad(segment_ids, (shift, 0), value=-1)[:seq_len]
        out_TC = out_TC + shifted_TC * same_segment_T[:, None] * weight_CW[:, -1 - shift]
    return F.silu(out_TC).to(x_TC.dtype)


def packed_gated_delta_net(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    conv_weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    *,
    key_head_dim: int,
    value_head_dim: int,
    segment_ids: torch.Tensor,
    starts: torch.Tensor | None = None,
    engine_forward=None,
) -> torch.Tensor:
    """Packed GDN from projected [tokens, channels] inputs to [tokens, value heads, value head dim].

    The engine takes sequence starts for the value. The differentiable chunked recurrence takes per-token
    ids for the same segments. Keep the original parameters for its backward, including the fp32 decay.
    """
    if (engine_forward is None) != (starts is None):
        raise ValueError("true on-policy GDN needs both engine_forward and sequence starts")

    if engine_forward is not None:
        # The engine keeps recurrent state in VMEM. A single 128-value-head call exceeds 64 MiB
        # on TPU7x. Split at whole key groups so the value heads still read their own query and key.
        n_key = q.shape[-1] // key_head_dim
        n_value = v.shape[-1] // value_head_dim
        per_key = n_value // n_key
        keys_per_call = max(1, 64 // per_key)
        parts = []
        for first in range(0, n_key, keys_per_call):
            last = min(first + keys_per_call, n_key)
            keys = slice(first * key_head_dim, last * key_head_dim)
            heads = slice(first * per_key, last * per_key)
            values = slice(heads.start * value_head_dim, heads.stop * value_head_dim)
            cq, ck, cv = conv_weights
            part = engine_forward(
                torch.cat([q[:, keys], k[:, keys], v[:, values]], dim=-1).detach(),
                b[:, heads].detach(),
                a[:, heads].detach(),
                torch.cat([cq[keys], ck[keys], cv[values]]).detach(),
                A_log[heads].detach().to(torch.bfloat16),
                dt_bias[heads].detach().to(torch.bfloat16),
                starts,
                last - first,
                (last - first) * per_key,
                key_head_dim,
                value_head_dim,
            )
            parts.append(part)
        engine = parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)
        if not torch.is_grad_enabled():
            return engine

    def conv_heads(x: torch.Tensor, weight: torch.Tensor, head_dim: int) -> torch.Tensor:
        return short_conv(x, weight, segment_ids=segment_ids).reshape(q.shape[0], -1, head_dim)

    g = -torch.exp(A_log.float()) * F.softplus(a.float() + dt_bias)
    training = gated_delta_rule(
        conv_heads(q, conv_weights[0], key_head_dim),
        conv_heads(k, conv_weights[1], key_head_dim),
        conv_heads(v, conv_weights[2], value_head_dim),
        g,
        torch.sigmoid(b),
        segment_ids=segment_ids,
    )
    if engine_forward is None:
        return training
    # Preserve the engine's per-token rounding while routing the gradient through the chunked implementation.
    return engine + (training - training.detach()).to(engine.dtype)


def _l2norm(x: torch.Tensor) -> torch.Tensor:
    # attn_gym's rsqrt form, not F.normalize's clamp
    return x * torch.rsqrt(x.pow(2).sum(-1, keepdim=True) + 1e-6)


_INVERSE_BLOCK = 16


def _substitute(n: torch.Tensor) -> torch.Tensor:
    """inv(I - n) for a strictly lower n [..., b, b], by forward substitution."""
    size = n.shape[-1]
    rows = [n[..., :1, :]]
    for i in range(1, size):
        row = n[..., i : i + 1, :]
        rows.append(row + row[..., :i] @ torch.cat(rows, dim=-2))
    return torch.cat(rows, dim=-2) + torch.eye(size, device=n.device, dtype=n.dtype)


def _diagonal_blocks(x: torch.Tensor, size: int) -> torch.Tensor:
    """The [size, size] blocks on the diagonal of x [..., C, C], as [..., C / size, size, size]."""
    blocks = x.unflatten(-2, (-1, size)).unflatten(-1, (-1, size))  # [..., m, size, m, size]
    return torch.diagonal(blocks, dim1=-4, dim2=-2).movedim(-1, -3)


class _UnitLowerInverse(torch.autograd.Function):
    """inv(I - N) for a strictly lower N [..., C, C], saving only the result.

    Substitution on 16-row diagonal blocks, then doubling: for a 2x2 block split, the lower-left of the inverse is
    X22 N21 X11. Autograd through a row-by-row substitution keeps every partial row (O(C^3) per chunk) and runs C
    dependent steps; here backward is one product, dN = tril(X^T dX X^T, -1).
    """

    @staticmethod
    def forward(ctx, n: torch.Tensor) -> torch.Tensor:
        size = min(_INVERSE_BLOCK, n.shape[-1])
        x = _substitute(_diagonal_blocks(n, size))  # [..., C / size, size, size]
        while size < n.shape[-1]:
            x11, x22 = x[..., 0::2, :, :], x[..., 1::2, :, :]
            x21 = x22 @ _diagonal_blocks(n, 2 * size)[..., size:, :size] @ x11
            x = torch.cat([torch.cat([x11, torch.zeros_like(x11)], dim=-1), torch.cat([x21, x22], dim=-1)], dim=-2)
            size *= 2
        x = x.squeeze(-3)
        ctx.save_for_backward(x)
        return x

    @staticmethod
    def backward(ctx, dx: torch.Tensor) -> torch.Tensor:
        (x,) = ctx.saved_tensors
        return (x.mT @ dx @ x.mT).tril(-1)


def _segment_cumsum(g: torch.Tensor, segments: torch.Tensor) -> torch.Tensor:
    """Inclusive log-decay sums within each segment of a chunk, with no cross-segment gradient.

    Subtracting two ordinary prefix sums cancels earlier segments only in exact arithmetic. Double the
    span at each step, adding the previous span only when both endpoints belong to the same segment.
    """
    width = g.shape[-1]
    offset = 1
    while offset < width:
        same = segments[:, offset:] == segments[:, :-offset]
        previous = torch.where(same, g[..., :-offset], 0.0)
        g = g + F.pad(previous, (offset, 0))
        offset *= 2
    return g


def gated_delta_rule(
    q_THK: torch.Tensor,
    k_THK: torch.Tensor,
    v_THV: torch.Tensor,
    g_TH: torch.Tensor,
    beta_TH: torch.Tensor,
    *,
    segment_ids: torch.Tensor,
    chunk_size: int = 128,
    log_decay_lower_bound: float | None = None,
) -> torch.Tensor:
    """attn_gym's `chunk_gdn` (gated delta rule on l2-normalized q, k; scale K^-0.5) with the state reset per segment.

    g_TH is log decay per head [T,H] (GDN) or per key channel [T,H,K] (Kimi Delta Attention).
    For channel decay, a known lower bound on each log decay lets short chunks use two matrix products.
    The chunked form of the recurrence, in fp32. Within a chunk, decays exp(G_i - G_j) are only taken for j <= i
    of one segment, so they never exceed 1; the state crosses chunks in a scan.
    """
    seq_len, num_heads, key_dim = v_THV.shape[0], v_THV.shape[1], q_THK.shape[-1]
    # each query/key head serves a run of consecutive value heads
    q_THK = q_THK.repeat_interleave(num_heads // q_THK.shape[1], dim=1)
    k_THK = k_THK.repeat_interleave(num_heads // k_THK.shape[1], dim=1)
    pad = (-seq_len) % chunk_size

    def chunked(x: torch.Tensor) -> torch.Tensor:
        # [T, H, ...] -> [H, N, C, ...] in fp32
        x = F.pad(x.float(), (0, 0) * (x.dim() - 1) + (0, pad))
        return x.unflatten(0, (-1, chunk_size)).movedim(2, 0)

    q = chunked(_l2norm(q_THK.float())) * key_dim**-0.5
    k = chunked(_l2norm(k_THK.float()))
    v = chunked(v_THV)
    beta = chunked(beta_TH)
    seg = F.pad(segment_ids, (0, pad), value=-1).unflatten(0, (-1, chunk_size))  # [N, C]
    # Keep head-major sums contiguous. With the movedim strides, TorchTPU 0.2.1 misreads saved
    # decays in compiled backward when the layer is not activation-checkpointed.
    prev_seg = F.pad(seg[:-1, -1], (1, 0), value=-2)  # [N], the segment of the token before each chunk
    causal = torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=q.device).tril()
    in_segment_causal = (seg[:, :, None] == seg[:, None, :]) & causal
    if g_TH.ndim == 3:
        # Accumulate each key channel separately. Apply its decay before reducing the dot product.
        g = _segment_cumsum(chunked(g_TH).movedim(-1, 0), seg).movedim(0, -1).contiguous()
        if log_decay_lower_bound is not None and -80.0 <= log_decay_lower_bound * chunk_size <= 0.0:
            # Factor exp(g_i - g_j) across the dot product to avoid [H,N,C,C,K] activations.
            # Center both factors in exp([-40, 40]) so even masked pairs fit in fp32.
            centered = g - 0.5 * log_decay_lower_bound * chunk_size
            scale = centered.exp()
            keys = (k * (-centered).exp()).mT
            a_kk = ((k * scale) @ keys).masked_fill(~in_segment_causal, 0.0)
            a_qk = ((q * scale) @ keys).masked_fill(~in_segment_causal, 0.0)
        else:
            # For unbounded decays mask before exp to avoid overflow at a segment reset.
            diff = g.unsqueeze(-2) - g.unsqueeze(-3)
            weighted_keys = k.unsqueeze(-3) * torch.where(in_segment_causal[..., None], diff, -torch.inf).exp()
            a_kk = (k.unsqueeze(-2) * weighted_keys).sum(-1)
            a_qk = (q.unsqueeze(-2) * weighted_keys).sum(-1)
    else:
        prefix = _segment_cumsum(chunked(g_TH), seg).contiguous()
        decay = torch.where(in_segment_causal, prefix[..., :, None] - prefix[..., None, :], -torch.inf).exp()
        a_kk = (k @ k.mT) * decay
        a_qk = (q @ k.mT) * decay
        g = prefix[..., None]

    transform = _UnitLowerInverse.apply(-a_kk.tril(-1) * beta[..., None])
    u = transform @ (v * beta[..., None])
    # With zero initial state and no successor, only the within-chunk term contributes.
    if seq_len <= chunk_size:
        return (a_qk @ u).flatten(1, 2).movedim(0, 1)[:seq_len].to(v_THV.dtype)
    w = transform @ (k * (beta[..., None] * g.exp()))

    # tokens continuing the carried state's segment read it; the chunk's last segment writes it
    reads_state = (seg == prev_seg[:, None]).float()[..., None]  # [N, C, 1]
    writes_state = seg == seg[:, -1:]
    state_survives = (seg[:, -1] == prev_seg).float()  # [N]
    w_from_state = w * reads_state
    q_from_state = q * g.exp() * reads_state
    # Earlier segments now have independent sums. Mask before exp to avoid inf * 0 at a reset.
    to_last = torch.where(writes_state[..., None], g[..., -1:, :] - g, -torch.inf)
    k_to_last_T = (k * to_last.exp()).mT
    state_decay = g[..., -1, :].exp() * state_survives[:, None]  # [H, N, 1 or K]

    out_HNCV = _ChunkRecurrence.apply(u, w_from_state, q_from_state, a_qk, k_to_last_T, state_decay)
    return out_HNCV.flatten(1, 2).movedim(0, 1)[:seq_len].to(v_THV.dtype)


def _chunk(x_HN: torch.Tensor, index: int) -> torch.Tensor:
    """Chunk `index` of x [H, N, ...] as a tensor of its own.

    A slice (x[:, index]) is a view, which the partitioner hands to the compiled backward as such, and torch_tpu
    materializes a view input by copying its base from the view's offset to the end: over N chunks, O(N^2) memory.
    """
    return x_HN.index_select(1, x_HN.new_full((1,), index, dtype=torch.long)).squeeze(1)


class _ChunkRecurrence(torch.autograd.Function):
    """The state carried across chunks: per chunk with incoming state S, v = u - w S, out = q S + a v, next d S + k v.

    Forward is a `scan`, so saved buffers do not grow with an unrolled graph. Backward is a static loop: compiled
    activation checkpointing cannot partition a differentiated scan, and TorchTPU's compiled reverse scan gave wrong
    multi-chunk gradients.
    """

    @staticmethod
    def forward(ctx, u, w, q, a_qk, k_to_last_T, decay):
        def step(state, chunk):
            u_n, w_n, q_n, a_qk_n, k_to_last_n, decay_n = chunk
            v_new = u_n - w_n @ state
            next_state = state * decay_n[..., None] + k_to_last_n @ v_new
            return next_state, (q_n @ state + a_qk_n @ v_new, state.clone())  # scan outputs may not alias the carry

        initial = q.new_zeros(q.shape[0], q.shape[-1], u.shape[-1])
        # scan chunk-first: torch 2.11 stacks scan outputs on dim 0 whatever `dim` is, later versions on `dim`
        chunks = tuple(x.movedim(1, 0) for x in (u, w, q, a_qk, k_to_last_T, decay))
        _, (out, states) = scan(step, initial, chunks)
        ctx.save_for_backward(u, w, q, a_qk, k_to_last_T, decay, states.movedim(0, 1))
        return out.movedim(0, 1)

    @staticmethod
    def backward(ctx, d_out):
        def step(d_next_state, chunk):
            u_n, w_n, q_n, a_qk_n, k_to_last_n, decay_n, state, d_out_n = chunk
            v_new = u_n - w_n @ state
            d_v = a_qk_n.mT @ d_out_n + k_to_last_n.mT @ d_next_state
            d_state = d_next_state * decay_n[..., None] + q_n.mT @ d_out_n - w_n.mT @ d_v
            grads = (
                d_v,
                -d_v @ state.mT,
                d_out_n @ state.mT,
                d_out_n @ v_new.mT,
                d_next_state @ v_new.mT,
                (d_next_state * state).sum(-1).sum_to_size(decay_n.shape),
            )
            return d_state, grads

        saved = ctx.saved_tensors  # unpack once: activation checkpointing refuses a second unpack
        states = saved[-1]
        d_state = d_out.new_zeros(states.shape[0], *states.shape[2:])
        grads = [[] for _ in range(6)]
        for index in range(states.shape[1] - 1, -1, -1):
            d_state, step_grads = step(d_state, tuple(_chunk(x, index) for x in (*saved, d_out)))
            for parts, grad in zip(grads, step_grads, strict=True):
                parts.append(grad)
        return tuple(torch.stack(list(reversed(parts)), dim=1) for parts in grads)
