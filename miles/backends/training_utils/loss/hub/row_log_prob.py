"""Log-probs of `[T, V]` logits as one compiled program per shape, for `PaddedRows` on a static-shape platform.

The fp32 upcast and softmax live only inside the programs: the backward keeps the model-precision logits and a
`[T]` logsumexp, not the fp32 softmax the torch path saves for every row (8 GB for 8192 rows of a 248K vocab).
"""

import torch

from miles.platforms import current_platform


def _compiled(fn):
    # one program per padded shape where shapes are static; eager elsewhere (the CPU tests)
    if current_platform.dynamic_shapes:
        return fn
    return torch.compile(fn, backend=current_platform.compile_backend, fullgraph=True, dynamic=False)


def _gather_targets(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """`logits[t, targets[t]]` of every row, in as many gathers as the platform's gather size asks for."""
    limit = current_platform.max_gather_elements
    rows = logits.size(0) if limit is None else max(limit // logits.size(-1), 1)
    if rows >= logits.size(0):
        return logits.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return torch.cat(
        [
            chunk.gather(-1, chunk_targets.unsqueeze(-1)).squeeze(-1)
            for chunk, chunk_targets in zip(logits.split(rows), targets.split(rows), strict=True)
        ]
    )


@_compiled
def _forward(logits: torch.Tensor, targets: torch.Tensor, inv_temperature: torch.Tensor, with_entropy: bool):
    x = logits.float() * inv_temperature
    lse = torch.logsumexp(x, dim=-1)
    # gathered from the model-precision logits (the same values as from x): neuron's indirect DMA addresses its
    # source with a 32-bit offset, which an fp32 [8192, 152K] x overflows
    log_probs = _gather_targets(logits, targets).float() * inv_temperature - lse
    entropy = lse - (torch.exp(x - lse.unsqueeze(-1)) * x).sum(-1) if with_entropy else None
    return log_probs, entropy, lse


@_compiled
def _backward(
    grad: torch.Tensor, logits: torch.Tensor, targets: torch.Tensor, lse: torch.Tensor, inv_temperature: torch.Tensor
):
    x = logits.float() * inv_temperature
    one_hot = torch.nn.functional.one_hot(targets, logits.size(-1)).to(torch.float32)
    return ((one_hot - torch.exp(x - lse.unsqueeze(-1))) * (grad * inv_temperature).unsqueeze(-1)).to(logits.dtype)


class RowLogProb(torch.autograd.Function):
    """Log-probs of `targets` `[T]` under `logits / temperature` `[T, V]` (whole vocabulary on this rank).

    Entropy `[T]`, on request, carries no gradient.
    """

    @staticmethod
    def forward(ctx, logits, targets, temperature, with_entropy):
        # a tensor, not a Python float: a new temperature would otherwise compile new programs
        inv_t = torch.full(
            (), 1.0 / temperature if temperature > 0 else 1.0, dtype=torch.float32, device=logits.device
        )
        log_probs, entropy, lse = _forward(logits, targets, inv_t, with_entropy)
        ctx.save_for_backward(logits, targets, lse, inv_t)
        if with_entropy:
            ctx.mark_non_differentiable(entropy)
        return log_probs, entropy

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_log_probs, grad_entropy):
        logits, targets, lse, inv_t = ctx.saved_tensors
        return _backward(grad_log_probs.contiguous(), logits, targets, lse, inv_t), None, None, None
