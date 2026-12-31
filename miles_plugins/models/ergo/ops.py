import contextlib
import functools

import torch
import torch.nn as nn
import torch.nn.functional as F
from megatron.core.transformer.moe import token_dispatcher

from miles.backends.megatron_utils.fp32_param_utils import mark_param_dtype


def _fp32_param(numel: int, config, fill: float) -> nn.Parameter:
    param = nn.Parameter(torch.full((numel,), fill, dtype=torch.float32))
    mark_param_dtype(param, torch.float32)
    # replicated over TP, so its grad is summed over the TP ranks' sequence-parallel token shards
    param.sequence_parallel = config.sequence_parallel
    return param


class ErgoRMSNorm(nn.Module):
    """RMSNorm in fp32 with an fp32 weight; the output stays fp32."""

    def __init__(self, config, hidden_size: int, eps: float) -> None:
        super().__init__()
        self.weight = _fp32_param(hidden_size, config, fill=1.0)
        self.eps = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(hidden_states.float(), self.weight.shape, self.weight, self.eps)


class ErgoCastRMSNorm(ErgoRMSNorm):
    """An ErgoRMSNorm whose consumer is a bf16 matmul or attention, which takes it rounded once."""

    def __init__(self, config, hidden_size: int, eps: float) -> None:
        super().__init__(config, hidden_size, eps)
        self.output_dtype = config.params_dtype

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return super().forward(hidden_states).to(self.output_dtype)


class ErgoResidualBlend(nn.Module):
    """h = sigmoid(s) * branch + sqrt(1 - sigmoid(s)^2) * h, a learned variance-preserving residual update."""

    def __init__(self, config) -> None:
        super().__init__()
        self.scale = _fp32_param(config.hidden_size, config, fill=0.0)

    def forward(self, branch: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        scale = self.scale
        # for s >= 1 the checkpoint's sigmoid(s) * sqrt(2e^-s + e^-2s) form avoids the cancellation; each form is
        # evaluated on its own side of 1 so the one torch.where discards keeps a finite gradient
        low, high = scale.clamp(max=1.0), scale.clamp(min=1.0)
        sigmoid_low, sigmoid_high = torch.sigmoid(low), torch.sigmoid(high)
        residual_coefficient = torch.where(
            scale < 1.0,
            torch.sqrt(1.0 - sigmoid_low * sigmoid_low),
            sigmoid_high * torch.sqrt(2.0 * torch.exp(-high) + torch.exp(-2.0 * high)),
        )
        return torch.sigmoid(scale) * branch + residual_coefficient * residual


class ErgoExpertOutputNorm(nn.Module):
    """One RMSNorm weight per routed expert, applied to that expert's output rows before its routing weight."""

    def __init__(self, config) -> None:
        super().__init__()
        self.num_experts = config.num_moe_experts
        self.eps = config.layernorm_epsilon
        # flat, so Megatron's 1-D no-weight-decay rule covers it like every other norm weight
        self.weight = _fp32_param(config.num_moe_experts * config.hidden_size, config, fill=1.0)

    def forward(
        self,
        expert_output: torch.Tensor,
        tokens_per_expert: list[int],
        local_expert_indices: list[int],
        send_order: torch.Tensor,
    ) -> torch.Tensor:
        """``norm(expert_output)[send_order]``, without holding both. The backward overwrites ``expert_output``."""
        weights = self.weight.view(self.num_experts, -1)[local_expert_indices]
        # rounded per expert as the rollout engine does; ErgoMoELayer upcasts them after the combine all-to-all
        targets = torch.empty_like(send_order)
        targets[send_order] = torch.arange(len(send_order), device=send_order.device)
        return _ChunkedExpertRMSNorm.apply(expert_output, weights, tokens_per_expert, self.eps, targets)


# fp32 rows per chunk of the expert norm; the busiest expert sets the peak without it
EXPERT_NORM_CHUNK_ROWS = 16384


def _expert_row_chunks(tokens_per_expert):
    """(expert, start, end) of each chunk of the concatenated rows; a chunk never spans two experts."""
    offset = 0
    for expert, count in enumerate(tokens_per_expert):
        for start, end in _row_chunks(count, EXPERT_NORM_CHUNK_ROWS):
            yield expert, offset + start, offset + end
        offset += count


class _ChunkedExpertRMSNorm(torch.autograd.Function):
    """F.rms_norm(rows.float(), ...).to(rows.dtype) per expert, in chunks, with row i written to output row targets[i].
    It saves the rows rather than their fp32 copy; the backward rebuilds that copy chunk by chunk, runs the same norm and
    backward on it, and writes the rows' gradient over the rows, which nothing reads after it."""

    @staticmethod
    def forward(ctx, rows: torch.Tensor, weights: torch.Tensor, tokens_per_expert: list[int], eps: float, targets):
        assert len(tokens_per_expert) == len(weights) and sum(tokens_per_expert) == len(rows)
        ctx.save_for_backward(rows, weights, targets)
        ctx.tokens_per_expert, ctx.eps, ctx.rows_overwritten = tuple(tokens_per_expert), eps, False
        output = torch.empty_like(rows)
        for expert, start, end in _expert_row_chunks(tokens_per_expert):
            weight = weights[expert]
            normed = F.rms_norm(rows[start:end].float(), weight.shape, weight, eps)
            output.index_copy_(0, targets[start:end], normed.to(rows.dtype))
        return output

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        rows, weights, targets = ctx.saved_tensors
        assert not ctx.rows_overwritten, "the backward overwrites its saved rows, so it runs once per forward"
        ctx.rows_overwritten = True
        grad_rows = rows.data  # autograd refuses an in-place write to rows, a view that a custom Function returned
        grad_weights = torch.zeros_like(weights)
        for expert, start, end in _expert_row_chunks(ctx.tokens_per_expert):
            with torch.enable_grad():
                upcast = rows[start:end].detach().float().requires_grad_()
                weight = weights[expert].detach().requires_grad_()
                normed = F.rms_norm(upcast, weight.shape, weight, ctx.eps)
            # .to(rows.dtype)'s backward casts the gradient up; .float()'s casts it back down
            grad_chunk = grad_output.index_select(0, targets[start:end]).float()
            grad_upcast, grad_weight = torch.autograd.grad(normed, (upcast, weight), grad_chunk)
            grad_rows[start:end] = grad_upcast
            grad_weights[expert] += grad_weight
            del upcast, normed, grad_upcast  # before the next chunk allocates its own
        return grad_rows, grad_weights, None, None, None


# backward rows per chunk; every chunk keeps >= 600 rows, so CUDA's per-row sums keep the full-size launch shape
COMBINE_BACKWARD_CHUNK_ROWS = 16384
# forward rows per chunk of the elementwise rows * probs; any size gives the same products
COMBINE_FORWARD_CHUNK_ROWS = 16384


def _row_chunks(rows: int, chunk: int):
    """[start, end) ranges of `chunk` rows, a short tail folded into the chunk before it."""
    starts = list(range(0, rows, chunk))
    if len(starts) > 1 and rows - starts[-1] < chunk // 4:
        starts.pop()
    return zip(starts, starts[1:] + [rows] if starts else [], strict=True)


def _permuted_probs(probs: torch.Tensor, routing_map: torch.Tensor) -> torch.Tensor:
    """unpermute's gather of the router's [tokens, experts] probs into the permuted row order."""
    return probs.T.contiguous().masked_select(routing_map.T.contiguous())


def _ordered_unpermute(weighted: torch.Tensor, indices: torch.Tensor, restore_shape) -> torch.Tensor:
    """unpermute's per-token sum of the weighted rows without scatter_add's unordered atomics: a stable sort keeps the
    dispatcher's expert-major row order within each token, and embedding_bag sums each token's rows in that order."""
    if not indices.numel():
        return weighted.new_zeros(restore_shape)
    tokens, order = indices.sort(stable=True)
    offsets = torch.searchsorted(tokens, torch.arange(restore_shape[0] + 1, device=tokens.device, dtype=tokens.dtype))
    return F.embedding_bag(order, weighted, offsets, mode="sum", include_last_offset=True)


class _OrderedGather(torch.autograd.Function):
    """tokens.index_select(0, indices), as permute gathers the rows; the backward sums each token's row gradients in
    row order (_ordered_unpermute) instead of index_select's backward, an index_add whose GPU atomics add in any
    order."""

    @staticmethod
    def forward(ctx, tokens: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(indices)
        ctx.num_tokens = tokens.shape[0]
        return tokens.index_select(0, indices)

    @staticmethod
    def backward(ctx, grad_rows: torch.Tensor):
        (indices,) = ctx.saved_tensors
        return _ordered_unpermute(grad_rows.contiguous(), indices, (ctx.num_tokens, grad_rows.shape[-1])), None


def _ordered_gather_permute(
    permute, tokens, routing_map, probs=None, num_out_tokens=None, fused=False, drop_and_pad=False, **kwargs
):
    """Megatron's permute with its row gather an _OrderedGather. The routing alone sets the row order, so the
    original runs on a zero-width view of the tokens for the indices and probs."""
    if fused or drop_and_pad or not tokens.requires_grad:
        return permute(
            tokens,
            routing_map,
            probs=probs,
            num_out_tokens=num_out_tokens,
            fused=fused,
            drop_and_pad=drop_and_pad,
            **kwargs,
        )
    _, permuted_probs, indices, pad_offsets, tokens_per_expert = permute(
        tokens.detach()[:, :0], routing_map, probs=probs, num_out_tokens=num_out_tokens, **kwargs
    )
    return _OrderedGather.apply(tokens, indices), permuted_probs, indices, pad_offsets, tokens_per_expert


@contextlib.contextmanager
def ordered_dispatch_gather():
    """Within it, the token dispatcher's permute gives the same rows, and its backward sums each token's row
    gradients in a fixed order."""
    original = token_dispatcher.permute
    token_dispatcher.permute = functools.partial(_ordered_gather_permute, original)
    try:
        yield
    finally:
        token_dispatcher.permute = original


class _UpcastCombine(torch.autograd.Function):
    """The alltoall dispatcher's combine of bf16 rows upcast to fp32. It weights the rows a chunk at a time and saves
    the bf16 rows, so neither pass holds their fp32 copy, sums each token's rows in a fixed order, and runs unpermute's
    backward in row chunks instead of four [rows, hidden] fp32 tensors."""

    @staticmethod
    def forward(ctx, rows: torch.Tensor, probs: torch.Tensor, dispatcher) -> torch.Tensor:
        assert dispatcher.probs is probs, "the combine's probs must be the router's, so they get its gradient"
        ctx.save_for_backward(rows, probs)
        ctx.routing_map = routing_map = dispatcher.routing_map
        ctx.indices = indices = dispatcher.reversed_local_input_permutation_mapping
        # unpermute's rows.float() * probs, a row chunk at a time, so no fp32 copy of all the rows is built
        permuted_probs = _permuted_probs(probs, routing_map).unsqueeze(-1)
        weighted = rows.new_empty(rows.shape, dtype=torch.promote_types(torch.float32, probs.dtype))
        for start, end in _row_chunks(rows.shape[0], COMBINE_FORWARD_CHUNK_ROWS):
            torch.mul(rows[start:end].float(), permuted_probs[start:end], out=weighted[start:end])
        # the rest of combine_postprocess, with the weighted rows summed per token in the dispatcher's row order
        output = _ordered_unpermute(weighted, indices, dispatcher.hidden_shape_before_permute)
        del weighted
        dispatcher._release_routing_tensors()
        output = output.to(torch.float32).view(dispatcher.hidden_shape)
        if dispatcher.shared_experts is not None:
            output += dispatcher.shared_experts.get_output()
        return output

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        rows, probs = ctx.saved_tensors
        grad_output = grad_output.reshape(-1, rows.shape[-1])
        # unpermute's gather of the probs, replayed so autograd returns its gradient to the router's [tokens, experts]
        with torch.enable_grad():
            probs_leaf = probs.detach().requires_grad_()
            permuted_probs = _permuted_probs(probs_leaf, ctx.routing_map)
        grad_rows = torch.empty_like(rows)
        grad_permuted_probs = torch.empty_like(permuted_probs)
        for start, end in _row_chunks(rows.shape[0], COMBINE_BACKWARD_CHUNK_ROWS):
            # the scatter-add's backward gathers; then rows * probs' backward, and .float()'s cast back
            grad = grad_output.index_select(0, ctx.indices[start:end])
            grad_rows[start:end] = (grad * permuted_probs[start:end].unsqueeze(-1)).to(rows.dtype)
            grad_permuted_probs[start:end] = (grad * rows[start:end].float()).sum(-1)
        (grad_probs,) = torch.autograd.grad(permuted_probs, probs_leaf, grad_permuted_probs)
        return grad_rows, grad_probs, None


def upcast_combine(dispatcher, rows: torch.Tensor) -> torch.Tensor:
    """dispatcher.combine_postprocess(rows.float()) of the unfused, dropless alltoall dispatcher, without building that
    fp32 copy or keeping it, and with each token's rows summed in the dispatcher's row order, so a rerun repeats it."""
    return _UpcastCombine.apply(rows, dispatcher.probs, dispatcher)
