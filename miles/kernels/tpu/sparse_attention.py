"""Static-shape reference attention for short, packed TPU integration runs."""

import torch


def pool_ends(positions: torch.Tensor, width: int) -> torch.Tensor:
    """Each run of width consecutive tokens has at most one completed document-local pool."""
    ids = torch.arange(positions.numel(), device=positions.device, dtype=torch.int32)
    ends = torch.where((positions + 1) % width == 0, ids, -1)
    return torch.nn.functional.pad(ends, (0, -ends.numel() % width), value=-1).view(-1, width).amax(-1)


def select_pools(scores, eligible, topk):
    # When fewer than topk groups are complete, mask out the arbitrary -inf ties too.
    best = scores.masked_fill(~eligible, -torch.inf).topk(min(topk, scores.size(-1)), dim=-1).indices
    return torch.zeros_like(eligible).scatter(1, best, True) & eligible


def pool_mask(positions, ends, scores, *, width, topk):
    tokens = torch.arange(positions.numel(), device=positions.device, dtype=torch.int32)
    start = tokens - positions
    eligible = (ends[None] >= start[:, None]) & (ends[None] <= tokens[:, None])
    selected = select_pools(scores, eligible, topk)
    # Until its last token arrives the current group is visible without competing in top-k.
    last = tokens + width - 1 - positions % width
    slot = (last // width).clamp_max(ends.numel() - 1)
    causal = (start[:, None] == start[None]) & (tokens[:, None] >= tokens[None])
    return causal & (selected[:, slot] | (last[None] > tokens[:, None]))


def kpool_mask(q, k, gate, bias, weights, positions, *, width, topk):
    ends = pool_ends(positions, width)
    rows = (ends[:, None] - width + 1 + torch.arange(width, device=k.device)).clamp_min(0)
    mix = (gate[rows].float() + bias.float()).softmax(dim=1)
    pooled = (k[rows].float() * mix).sum(1).to(q.dtype)
    logits = (q @ pooled.T).float().relu()
    scores = (logits * weights.unsqueeze(-1)).sum(1)
    return pool_mask(positions, ends, scores, width=width, topk=topk // width)


def latent_attention(q, kv, visible, scale, sink=None):
    """A learned sink contributes to the denominator with a zero value."""
    scores = (q.transpose(0, 1) @ kv.T).float() * scale
    scores = scores.masked_fill(~visible[None], -torch.inf)
    if sink is not None:
        scores = torch.cat((scores, sink.float()[:, None, None].expand(-1, q.size(0), 1)), dim=-1)
    weights = scores.softmax(-1)[..., : kv.size(0)].to(kv.dtype)
    return (weights @ kv).transpose(0, 1)
