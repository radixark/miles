"""Minimal patch: replace HF attention kernel with SGLang Triton extend_attention_fwd_unified.

Instead of monkey-patching the entire attention forward (qkv proj, norm, rope, o_proj),
we register a custom attention backend via HF's ALL_ATTENTION_FUNCTIONS. This way HF
keeps its own qkv_proj, norm, rope, o_proj logic; we ONLY replace the core attention
computation (Q@K^T softmax V) with extend_attention_fwd_unified.

The extend_attention_fwd_unified kernel uses per-request indptrs, which naturally
gives batch-invariant results (each request is computed independently).

The TritonAttnFunction autograd wrapper ensures:
  - Forward: uses SGLang Triton kernel (bitwise-aligned with inference)
  - Backward: computes correct gradients so qkv_proj receives gradient flow
"""

import itertools
import weakref

import torch

# HF hands every layer of a forward the same boundary tensor; keep its host copy so only the first layer syncs.
_last_host_boundaries: tuple[weakref.ref, list[int]] | None = None


def _host_boundaries(cu_seqlens: torch.Tensor) -> list[int]:
    global _last_host_boundaries
    if _last_host_boundaries is not None and _last_host_boundaries[0]() is cu_seqlens:
        return _last_host_boundaries[1]
    host = [int(x) for x in cu_seqlens.tolist()]
    _last_host_boundaries = (weakref.ref(cu_seqlens), host)
    return host


def _check_boundaries(bounds: list[int], row_length: int) -> None:
    # the kernel writes only inside the boundaries and the output buffer starts uninitialized
    if bounds[0] != 0 or bounds[-1] != row_length or any(end < start for start, end in itertools.pairwise(bounds)):
        raise ValueError(
            f"packed boundaries must rise from 0 to the row length {row_length}; got {len(bounds)} boundaries "
            f"starting {bounds[:4]} and ending {bounds[-4:]}"
        )


class TritonAttnFunction(torch.autograd.Function):
    """Autograd wrapper: Triton forward + Triton backward.

    This gives us true on-policy (fwd matches inference exactly) while
    maintaining full gradient flow through q/k/v projections.
    The backward uses memory-efficient tiled Triton kernels (no SxS materialization).
    """

    @staticmethod
    def forward(ctx, q, k, v, B, S, cu_seqlens=None, cu_seqlens_host=None, max_len=None):
        """
        Args:
            q: [total, num_heads, D], bf16, contiguous
            k: [total, num_kv_heads, D], bf16, contiguous
            v: [total, num_kv_heads, D], bf16, contiguous
            B: batch size (int)
            S: sequence length (int)
            cu_seqlens / cu_seqlens_host: packed-document boundaries in the single row, on the device and the host
            max_len: the longest document
        Returns:
            o: [total, num_heads, D], bf16
        """
        from sglang.kernels.ops.attention.extend_attention import extend_attention_fwd_unified

        total = B * S
        device = q.device

        o = torch.empty_like(q)
        if cu_seqlens is not None:
            # packed row: one request per document (and per pad segment), the way the engine scores them
            qo_indptr = cu_seqlens.to(device=device, dtype=torch.int32)
            num_reqs = qo_indptr.numel() - 1
            max_len_extend = max_len
        else:
            qo_indptr = torch.arange(0, B + 1, device=device, dtype=torch.int32) * S
            num_reqs = B
            max_len_extend = S
        kv_indptr = qo_indptr.clone()
        kv_indices = torch.arange(total, device=device, dtype=torch.int64)
        prefix_lens = torch.zeros(num_reqs, device=device, dtype=torch.int32)

        extend_attention_fwd_unified(
            q,
            o,
            k,
            v,
            k_scale=1.0,
            v_scale=1.0,
            qo_indptr=qo_indptr,
            kv_indptr=kv_indptr,
            kv_indices=kv_indices,
            prefix_lens=prefix_lens,
            max_len_extend=max_len_extend,
            is_causal=True,
        )

        ctx.save_for_backward(q, k, v, o)
        ctx.B = B
        ctx.S = S
        ctx.cu_seqlens_host = cu_seqlens_host
        return o

    @staticmethod
    def backward(ctx, grad_output):
        """Memory-efficient Triton backward for causal self-attention."""
        from miles.kernels.attention.dense.backward import dense_attention_backward

        q, k, v, o = ctx.saved_tensors
        B, S = ctx.B, ctx.S
        if ctx.cu_seqlens_host is None:
            dq, dk, dv = dense_attention_backward(q, k, v, o, grad_output, B, S)
            return dq, dk, dv, None, None, None, None, None
        # packed row: causal attention never crosses a document, so the gradient is the per-document gradient
        dq, dk, dv = torch.zeros_like(q), torch.zeros_like(k), torch.zeros_like(v)
        bounds = ctx.cu_seqlens_host
        for start, end in zip(bounds[:-1], bounds[1:], strict=True):
            if end <= start:
                continue
            seg = slice(start, end)
            dq_s, dk_s, dv_s = dense_attention_backward(
                q[seg].contiguous(),
                k[seg].contiguous(),
                v[seg].contiguous(),
                o[seg].contiguous(),
                grad_output[seg].contiguous(),
                1,
                end - start,
            )
            dq[seg], dk[seg], dv[seg] = dq_s, dk_s, dv_s
        return dq, dk, dv, None, None, None, None, None


def _sglang_triton_attention(
    module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask,
    scaling: float,
    dropout: float = 0.0,
    **kwargs,
):
    """Drop-in replacement for HF's attention_interface.

    Input:  query [B, num_heads, S, D], key/value [B, num_kv_heads, S, D]
    Output: attn_output [B, S, num_heads, D], None
    """
    # Packed rows (Miles thd packing, e.g. --use-dynamic-batch-size): the arch adapter passes the document boundaries
    # as cu_seq_lens_q / max_length_q (miles/backends/fsdp_utils/adaptations/packing.py). Ignoring them would run each
    # [B, S] row as one causal sequence, so later documents would attend to earlier ones.
    cu_seqlens = kwargs.get("cu_seq_lens_q")
    max_len = kwargs.get("max_length_q")
    del attention_mask, scaling, dropout, kwargs

    B, num_heads, S, D = query.shape
    cu_seqlens_host = None
    if cu_seqlens is not None:
        if B != 1:
            raise ValueError(f"packed documents are expected in a single row; got {B} rows")
        cu_seqlens_host = _host_boundaries(cu_seqlens)
        _check_boundaries(cu_seqlens_host, S)
        if max_len is None:
            max_len = max(end - start for start, end in itertools.pairwise(cu_seqlens_host))
    num_kv_heads = key.shape[1]
    total = B * S

    q = query.transpose(1, 2).contiguous().view(total, num_heads, D)
    k = key.transpose(1, 2).contiguous().view(total, num_kv_heads, D)
    v = value.transpose(1, 2).contiguous().view(total, num_kv_heads, D)

    # Force kernel inputs to bf16 right before extend_unified to match
    # the SGLang inference-side Triton backend behavior.
    q = q.to(torch.bfloat16)
    k = k.to(torch.bfloat16)
    v = v.to(torch.bfloat16)

    o = TritonAttnFunction.apply(q, k, v, B, S, cu_seqlens, cu_seqlens_host, int(max_len) if max_len is not None else None)

    attn_output = o.view(B, S, num_heads, D)
    return attn_output, None


def apply_sglang_triton_attention_patch(model):
    """Register SGLang Triton as attention backend and activate it on the model."""
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    ALL_ATTENTION_FUNCTIONS["triton"] = _sglang_triton_attention
    model.config._attn_implementation = "triton"

    patched = sum(
        1 for _, m in model.named_modules() if hasattr(m, "q_proj") and hasattr(m, "o_proj")
    )  # config-access-exempt: identify attention modules by their projection capabilities
    return patched
