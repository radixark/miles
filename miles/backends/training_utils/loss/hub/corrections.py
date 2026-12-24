from argparse import Namespace
from typing import Any

import torch


def vanilla_tis_function(
    args: Namespace,
    *,
    pg_loss: torch.Tensor,
    train_log_probs: list[torch.Tensor],
    rollout_log_probs: list[torch.Tensor],
    loss_masks: list[torch.Tensor],
    **kwargs: Any,
) -> tuple[torch.Tensor, list[torch.Tensor], dict[str, torch.Tensor]]:
    """Truncated importance sampling: clamp `exp(train - rollout)` to
    `[tis_clip_low, tis_clip]` and multiply into `pg_loss` (only with `--use-tis`). `loss_masks` is
    passed through unchanged; metrics report the pre-clamp ratio.
    """
    log_ratio = torch.cat(train_log_probs, dim=0) - torch.cat(rollout_log_probs, dim=0)
    weighted_pg_loss, metrics = truncated_importance_sampling(args, pg_loss=pg_loss, log_ratio=log_ratio)
    # --get-mismatch-metrics alone only reports the metrics; the weights change the loss only with --use-tis.
    if args.use_tis:
        pg_loss = weighted_pg_loss
    return pg_loss, loss_masks, metrics


def truncated_importance_sampling(
    args: Namespace, *, pg_loss: torch.Tensor, log_ratio: torch.Tensor
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """`vanilla_tis_function` on per-token tensors of any layout, `log_ratio` being `train - rollout`."""
    tis = torch.exp(log_ratio)
    tis_weights = torch.clamp(tis, min=args.tis_clip_low, max=args.tis_clip)
    metrics = {
        "tis": tis.clone().detach(),
        "tis_clipfrac": (tis_weights != tis).float(),
        "tis_abs": (tis - 1).abs().detach(),
    }
    return pg_loss * tis_weights, metrics


def icepop_function(
    args: Namespace,
    *,
    pg_loss: torch.Tensor,
    train_log_probs: list[torch.Tensor],
    rollout_log_probs: list[torch.Tensor],
    loss_masks: list[torch.Tensor],
    **kwargs: Any,
) -> tuple[torch.Tensor, list[torch.Tensor], dict[str, torch.Tensor]]:
    """IS clip-or-pop: zero out tokens whose `exp(train - rollout)` is outside
    `[tis_clip_low, tis_clip]` and pass the in-range ratio through unweighted.
    Same return shape as `vanilla_tis_function`.
    """
    rollout_log_probs = torch.cat(rollout_log_probs, dim=0)
    old_log_probs = torch.cat(train_log_probs, dim=0)
    ice_ratio = torch.exp(old_log_probs - rollout_log_probs)
    ice_abs = (torch.exp(old_log_probs - rollout_log_probs) - 1).abs()
    ice_weight = torch.where(
        (ice_ratio >= args.tis_clip_low) & (ice_ratio <= args.tis_clip), ice_ratio, torch.zeros_like(ice_ratio)
    )
    ice_clipfrac = (ice_weight != ice_ratio).float()
    metrics = {
        "tis": ice_ratio.clone().detach(),
        "tis_clipfrac": ice_clipfrac.clone().detach(),
        "tis_abs": ice_abs.clone().detach(),
    }
    # --get-mismatch-metrics alone only reports the metrics; the weights change the loss only with --use-tis.
    if args.use_tis:
        pg_loss = pg_loss * ice_weight
    return pg_loss, loss_masks, metrics
