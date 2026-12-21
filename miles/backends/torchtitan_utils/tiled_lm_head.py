"""Score padded policy rows without keeping the full [tokens, vocabulary] projection for backward."""

from functools import partial

import torch
import torch.nn.functional as F

from miles.backends.training_utils.loss.hub.row_log_prob import _compiled

_VOCAB_TILE = 32768


def _vocab_tile(tokens: int) -> int:
    # Keep each fp32 score tile within 1 GiB, halving to retain aligned widths on longer sequences.
    columns = _VOCAB_TILE
    while columns > 1 and tokens * columns > 2**28:
        columns //= 2
    return columns


def install_tiled_lm_head(model):
    """Use TorchTitan's hidden-state output and let the loss call the original FSDP module."""
    head = model.lm_head
    if head.bias is not None:
        raise ValueError("The tiled LM head requires a bias-free projection")
    model._skip_lm_head = True
    # The decoder owns any transform between projection and temperature scaling.
    cap = getattr(model, "lm_head_softcap", None)  # config-access-exempt: only softcapped decoders expose it.
    head.forward = partial(_score, head, cap)
    return head


def _score(head, cap, hidden, targets, temperature, chunk_size, with_entropy):
    inv_t = 1.0 / temperature if temperature > 0 else 1.0
    rows = chunk_size if chunk_size > 0 else 1024
    return _TiledHead.apply(hidden, head.weight, targets, inv_t, rows, with_entropy, cap)


@_compiled
def _score_rows(hidden, weight, targets, inv_t, with_entropy, cap):
    logits = F.linear(hidden, weight)
    values = logits.float()
    if cap:
        values = torch.tanh(values / cap) * cap
    scores = values * inv_t
    lse = torch.logsumexp(scores, dim=-1)
    picked = logits.gather(-1, targets[:, None]).squeeze(-1).float()
    if cap:
        picked = torch.tanh(picked / cap) * cap
    entropy = lse - (torch.exp(scores - lse[:, None]) * scores).sum(-1) if with_entropy else None
    return picked * inv_t - lse, entropy, lse


@_compiled
def _backward_columns(hidden, weight, targets, inv_t, lse, grad, cap):
    values = F.linear(hidden, weight).float()
    if cap:
        squashed = torch.tanh(values / cap)
        values = squashed * cap
    scores = values * inv_t
    # A label outside this tile contributes no hit. The normalizer covers the whole vocabulary.
    ids = torch.arange(weight.size(0), device=targets.device, dtype=targets.dtype)
    hit = (targets[:, None] == ids).float()
    delta = (hit - torch.exp(scores - lse[:, None])) * (grad * inv_t)[:, None]
    if cap:
        # Match the decoder's multiply, tanh backward and division before rounding to model precision.
        delta = torch.ops.aten.tanh_backward.default(delta * cap, squashed) / cap
    delta = delta.to(weight.dtype)
    return delta @ weight, delta.t() @ hidden


class _TiledHead(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, targets, inv_t, rows, with_entropy, cap):
        # Dynamo guards storage_offset. Copies give every full tile the same offset and one graph.
        parts = [
            _score_rows(x.clone(), weight, y.clone(), inv_t, with_entropy, cap)
            for x, y in zip(hidden.split(rows), targets.split(rows), strict=True)
        ]
        scores, entropies, normalizers = zip(*parts, strict=True)
        ctx.save_for_backward(hidden, weight, targets, torch.cat(normalizers))
        ctx.inv_t = inv_t
        ctx.cap = cap
        entropy = None
        if with_entropy:
            entropy = torch.cat(entropies)
            ctx.mark_non_differentiable(entropy)
        return torch.cat(scores), entropy

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad, _grad_entropy):
        hidden, weight, targets, lse = ctx.saved_tensors
        grad_hidden = torch.zeros_like(hidden, dtype=torch.float32)
        grad_weight = []
        # Recompute by columns so each weight row gets its full reduction over tokens exactly once.
        columns = _vocab_tile(hidden.size(0))
        grad = grad.contiguous()
        for start in range(0, weight.size(0), columns):
            tile = weight[start : start + columns].clone()
            dx, dw = _backward_columns(hidden, tile, targets - start, ctx.inv_t, lse, grad, ctx.cap)
            grad_hidden.add_(dx.float())
            grad_weight.append(dw)
        return grad_hidden.to(hidden.dtype), torch.cat(grad_weight), None, None, None, None, None
