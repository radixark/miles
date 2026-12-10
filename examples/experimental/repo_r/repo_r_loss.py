"""REPO-R policy loss with a fixed rescaling coefficient (arXiv:2603.11682)."""

from argparse import Namespace
from collections.abc import Callable

import torch
from pydantic import Field

from miles.utils.args.schema import A, Arg, BaseConfig
from miles.utils.types import RolloutBatch


class RepoRConfig(BaseConfig):
    repo_r_zeta: A[
        float,
        Arg(help="Fixed REPO-R advantage-rescaling coefficient. Set to zero for the PPO baseline."),
    ] = Field(default=0.01, ge=-0.05, le=0.05, allow_inf_nan=False)


def repo_r_loss_function(
    args: Namespace,
    batch: RolloutBatch,
    logits: torch.Tensor,
    sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Apply REPO-R to the standard policy gradient with existing masks and reductions."""
    # Keep plugin configuration importable without loading the training backend.
    from miles.backends.training_utils.loss.hub.losses import policy_loss_function

    return policy_loss_function(args, batch, logits, sum_of_sample_mean, pg_loss_fn=compute_repo_r_policy_loss)


def compute_repo_r_policy_loss(
    *,
    args: Namespace,
    log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    ppo_kl: torch.Tensor,
    advantages: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Import lazily for the same reason as the policy-loss dispatcher.
    from miles.backends.training_utils.loss.hub.math_utils import compute_policy_loss

    if args.repo_r_zeta:
        logp = log_probs.detach().to(torch.promote_types(log_probs.dtype, torch.float32))
        logp = torch.where(torch.isfinite(logp), logp.clamp_max(0), 0.0)
        scale = (1 - args.repo_r_zeta * advantages.sign() * logp).clamp_min(0)
        advantages = advantages * scale
    return compute_policy_loss(ppo_kl, advantages, args.eps_clip, args.eps_clip_high, args.eps_clip_c)


repo_r_loss_function.config_class = RepoRConfig
