"""FOLIA-inspired counterfactual credit from caller-supplied turn outcomes.

This reward-delta variant accepts precomputed ablation or sibling baselines.
It needs no additional model calls (arXiv:2612.28717).
"""

from typing import Literal, NotRequired, TypedDict

import torch

Normalization = Literal["broadcast", "conserve", "zero_mean"]


class FoliaCredit(TypedDict):
    """One trajectory, using half-open spans in full response coordinates."""

    turn_spans: list[tuple[int, int]]
    turn_rewards: list[float]
    baselines: list[float]
    normalization: NotRequired[Normalization]


def compute_folia_credit(
    loss_mask: torch.Tensor,
    *,
    turn_spans: list[tuple[int, int]],
    turn_rewards: list[float],
    baselines: list[float],
    normalization: Normalization = "conserve",
) -> torch.Tensor:
    """Return an additive policy correction, leaving critic targets untouched.

    ``broadcast`` repeats each signed outcome difference on every valid token.
    ``conserve`` splits the difference equally so the turn's total is independent
    of its length. ``zero_mean`` first centers the differences across nonempty
    turns, preserving the trajectory's total advantage. Gaps, padding and
    fully masked turns never receive credit or enter the centering statistic.
    """
    if loss_mask.ndim != 1:
        raise ValueError("loss_mask must be a one-dimensional response mask")
    if normalization not in ("broadcast", "conserve", "zero_mean"):
        raise ValueError(f"Unknown FOLIA normalization: {normalization}")
    if not len(turn_spans) == len(turn_rewards) == len(baselines):
        raise ValueError("Expected one reward and baseline per turn span")

    credit = torch.zeros_like(loss_mask, dtype=torch.float32)
    if not turn_spans:
        return credit

    valid = loss_mask.bool()
    counts = []
    previous_end = 0
    for start, end in turn_spans:
        if not previous_end <= start < end <= loss_mask.numel():
            raise ValueError("Turn spans must be ordered, disjoint and inside the response")
        counts.append(valid[start:end].sum())
        previous_end = end

    deltas = credit.new_tensor([r - b for r, b in zip(turn_rewards, baselines, strict=True)])
    lengths = torch.stack(counts)
    if normalization == "zero_mean":
        active = lengths > 0
        deltas = deltas - deltas.masked_fill(~active, 0).sum() / active.sum().clamp_min(1)
    if normalization != "broadcast":
        deltas = deltas / lengths.clamp_min(1)

    for (start, end), delta in zip(turn_spans, deltas, strict=True):
        credit[start:end] = torch.where(valid[start:end], delta, 0.0)
    return credit
