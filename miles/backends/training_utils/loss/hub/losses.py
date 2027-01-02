from argparse import Namespace
from collections.abc import Callable
from typing import Protocol

import torch

from miles.backends.training_utils.data.context_parallel import all_gather_with_cp
from miles.backends.training_utils.loss.hub.corrections import truncated_importance_sampling
from miles.backends.training_utils.loss.hub.fipo import FipoConfig, compute_fipo_influence_per_sample
from miles.backends.training_utils.loss.hub.logit_processors import get_log_probs_and_entropy, get_values
from miles.backends.training_utils.loss.hub.math_utils import (
    compute_approx_kl,
    compute_gspo_kl,
    compute_opsm_mask,
    compute_policy_loss,
)
from miles.backends.training_utils.loss.hub.response_layout import response_layout
from miles.backends.training_utils.loss.hub.score_centering_loss import score_centering_loss_function
from miles.backends.training_utils.parallel import get_parallel_state
from miles.utils.args.custom_view import compute_custom_function_config
from miles.utils.function_registry import load_function
from miles.utils.types import RolloutBatch


class LossFunction(Protocol):
    """Common signature of the per-loss-type functions dispatched by `get_loss_function`."""

    def __call__(
        self,
        args: Namespace,
        batch: RolloutBatch,
        logits: torch.Tensor,
        sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute a scalar loss with gradient + a dict of detached scalar metrics.

        Args:
            args: Configuration. Each loss type reads its own subset of flags
                (PPO eps, KL coefficients, value clip, TIS settings, OPSM, etc.).
            batch: Mini-batch (`miles.utils.types.RolloutBatch`). Loss-type-
                dependent keys; common ones are `unconcat_tokens`, `response_lengths`,
                `total_lengths`, `loss_masks`, optional `max_seq_lens` (required for
                qkv_format="bshd"). Per-implementation docstrings list extras.
            logits: Float32. Last dim is vocab_size (policy/sft) or 1 (value).
                Outer shape is `[1, T, ...]` for qkv_format="thd" (T = sum of
                total_lengths) or `[B, max_seq_len, ...]` for "bshd".
            sum_of_sample_mean: CP-aware reducer; takes a flat per-token tensor
                and returns a scalar, sample-mean-weighted by `loss_masks`.

        Returns:
            `(loss, metrics)`:
              * `loss`: scalar tensor with grad, un-rescaled (the dispatcher
                applies Megatron scaling on top).
              * `metrics`: dict of detached 0-d scalars; surfaced under `train/`
                in the training log / wandb. Keys per loss type are documented
                on each implementation.
        """
        ...


class PgLossFunction(Protocol):
    """Per-token policy-gradient loss and clip-fraction hook for `policy_loss_function`.

    Inputs are aligned to the microbatch `ResponseLayout` with inactive/padding
    rows zeroed, `old_log_probs` and `advantages` detached, and `NaN`/`+inf`
    sanitized on active rows (`-inf` is preserved in `old_log_probs` for `q = 0`).
    Implementations must return finite `(pg_loss, pg_clipfrac)` tensors with the
    same shape as `log_probs`.
    """

    def __call__(
        self,
        *,
        args: Namespace,
        log_probs: torch.Tensor,
        old_log_probs: torch.Tensor,
        ppo_kl: torch.Tensor,
        advantages: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]: ...


def policy_loss_function(
    args: Namespace,
    batch: RolloutBatch,
    logits: torch.Tensor,
    sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor],
    *,
    pg_loss_fn: PgLossFunction | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute policy loss (PPO/GSPO) and metrics.

    Computes current log-probabilities and entropy from model logits, then
    calculates PPO-style clipped policy gradient loss. For GSPO, gathers
    full sequences via context-parallel all-gather before computing per-sample
    KL. Optionally applies TIS (Truncated Importance Sampling) correction and
    adds KL loss term if configured.

    Args:
        args: Configuration controlling advantage estimator, clipping thresholds,
            entropy/KL coefficients, and TIS settings.
        batch: Mini-batch containing "advantages", "log_probs" (old policy),
            "unconcat_tokens", "response_lengths", "total_lengths", "loss_masks",
            and optionally "ref_log_probs" and "rollout_log_probs".
        logits: Policy logits with shape `[1, T, V]`.
        sum_of_sample_mean: Reduction function that averages per-sample values.
        pg_loss_fn: Optional hook replacing `compute_policy_loss` for custom
            per-token policy-gradient objectives.

    Returns:
        Tuple of `(loss, metrics)` where `loss` is a scalar tensor and `metrics`
        is a dict containing detached scalars: "loss", "pg_loss",
        "entropy_loss", "pg_clipfrac", "ppo_kl". Additional keys "kl_loss",
        "tis", "ois", "tis_clipfrac" are included when the respective features
        are enabled.

    Per-token inputs are rows of the microbatch's `ResponseLayout`, so the same
    function scores packed responses and the padded rows of a platform without dynamic shapes.
    """
    parallel_state = get_parallel_state()
    layout = response_layout(args, batch, logits, sum_of_sample_mean)
    sum_of_sample_mean = layout.sum_of_sample_mean
    advantages = layout.rows([advantage.detach() for advantage in batch["advantages"]])
    rollout_old_log_probs = (
        layout.rows([log_prob.detach() for log_prob in batch["rollout_log_probs"]])
        if batch.get("rollout_log_probs") is not None
        else None
    )
    reference_log_probs = (
        layout.rows([log_prob.detach() for log_prob in batch["ref_log_probs"]])
        if args.use_kl_loss and batch.get("ref_log_probs") is not None
        else None
    )
    if args.use_rollout_logprobs:
        assert (
            rollout_old_log_probs is not None
        ), "rollout_log_probs must be provided when --use-rollout-logprobs is set"
    elif not args.skip_actor_forward_only and batch.get("log_probs") is None:
        raise ValueError("policy loss requires old-policy log-probs")

    response_lengths = batch["response_lengths"]
    total_lengths = batch["total_lengths"]
    max_seq_lens = batch.get("max_seq_lens", None)
    calculate_entropy = args.entropy_coef != 0 or args.observe_training_entropy

    log_probs, entropy = layout.score(
        logits, with_entropy=calculate_entropy, entropy_requires_grad=args.entropy_coef != 0
    )
    if args.skip_actor_forward_only:
        trainer_scored_log_probs = log_probs.detach()
    else:
        trainer_scored_log_probs = (
            layout.rows([log_prob.detach() for log_prob in batch["log_probs"]])
            if batch.get("log_probs") is not None
            else None
        )
    old_log_probs = rollout_old_log_probs if args.use_rollout_logprobs else trainer_scored_log_probs
    train_log_probs = log_probs

    # Pre-gather log probs if needed by OPSM or GSPO to avoid duplicate gathering
    need_full_log_probs = args.use_opsm or args.advantage_estimator == "gspo"

    full_log_probs = None
    full_old_log_probs = None
    if need_full_log_probs:
        full_log_probs = [
            all_gather_with_cp(log_prob, total_length, response_length)
            for log_prob, total_length, response_length in zip(
                layout.per_sample(log_probs), total_lengths, response_lengths, strict=False
            )
        ]
        if args.skip_actor_forward_only and not args.use_rollout_logprobs:
            full_old_log_probs = [full_log_prob.detach() for full_log_prob in full_log_probs]
        else:
            full_old_log_probs = [
                all_gather_with_cp(old_log_prob, total_length, response_length)
                for old_log_prob, total_length, response_length in zip(
                    layout.per_sample(old_log_probs), total_lengths, response_lengths, strict=False
                )
            ]

    # Compute OPSM mask if enabled
    if args.use_opsm:
        opsm_mask, opsm_clipfrac = compute_opsm_mask(
            args=args,
            full_log_probs=full_log_probs,
            full_old_log_probs=full_old_log_probs,
            advantages=layout.per_sample(advantages),
            loss_masks=batch["loss_masks"],
        )

    local_loss_masks = layout.loss_masks()
    active_tokens = local_loss_masks.bool()
    # Compute KL divergence (GSPO uses sequence-level KL, others use per-token KL)
    if args.advantage_estimator == "gspo":
        ppo_kl = compute_gspo_kl(
            full_log_probs=full_log_probs,
            full_old_log_probs=full_old_log_probs,
            local_log_probs=layout.per_sample(log_probs),
            loss_masks=batch["loss_masks"],
        )
    else:
        ppo_kl = old_log_probs - log_probs
    # rows outside the loss mask may score arbitrary targets (the prompt and padding rows of a padded
    # microbatch); zeroing them keeps exp() in the KL terms finite
    log_probs = torch.where(active_tokens, log_probs, 0.0)

    ppo_kl = torch.where(
        active_tokens,
        torch.nan_to_num(ppo_kl, nan=0.0, posinf=0.0, neginf=0.0),
        ppo_kl.new_zeros(()),
    )
    clean_advantages = torch.where(
        active_tokens,
        torch.nan_to_num(advantages, nan=0.0, posinf=0.0, neginf=0.0),
        advantages.new_zeros(()),
    )

    if pg_loss_fn is not None:
        # sanitize NaN/+inf on active rows to current log_probs (w=1 fallback, matching ppo_kl nan_to_num) while keeping -inf (q=0)
        fallback_old_log_probs = torch.where(torch.isfinite(log_probs), log_probs.detach(), 0.0)
        bad_old_log_probs = old_log_probs.isnan() | (old_log_probs == float("inf"))
        clean_old_log_probs = torch.where(
            active_tokens,
            torch.where(bad_old_log_probs, fallback_old_log_probs, old_log_probs),
            0.0,
        )
        pg_loss, pg_clipfrac = pg_loss_fn(
            args=args,
            log_probs=log_probs,
            old_log_probs=clean_old_log_probs,
            ppo_kl=ppo_kl,
            advantages=clean_advantages,
        )
    else:
        pg_loss, pg_clipfrac = compute_policy_loss(
            ppo_kl, clean_advantages, args.eps_clip, args.eps_clip_high, args.eps_clip_c
        )

    if args.dump_details is not None:
        from miles.backends.training_utils.metrics.debug_dump import maybe_dump_policy_loss_debug

        maybe_dump_policy_loss_debug(
            args=args,
            batch=batch,
            train_log_probs=layout.per_sample(train_log_probs),
            old_log_probs=layout.per_sample(old_log_probs),
            rollout_log_probs=None if rollout_old_log_probs is None else layout.per_sample(rollout_old_log_probs),
            advantages=layout.per_sample(advantages),
            local_loss_masks=layout.per_sample(local_loss_masks),
            ppo_kl=ppo_kl,
            pg_loss=pg_loss,
        )

    if args.use_opsm:
        opsm_dtype = torch.promote_types(pg_loss.dtype, opsm_mask.dtype)
        pg_loss = torch.where(opsm_mask.bool(), pg_loss.to(opsm_dtype), 0.0)

    # Apply off-policy correction using importance sampling if enabled
    if args.get_mismatch_metrics or args.use_tis:
        # NOTE:
        # `tis_func` may apply rejection-sampling style masking (RS) and return `modified_response_masks`.
        # We rebuild `sum_of_sample_mean` with those masks to correct denominators for loss/backprop.
        #
        # However, mismatch/TIS/RS metrics (e.g., "truncate_fraction") are often defined over the
        # *pre-RS* valid tokens. If we aggregate metrics with `modified_response_masks`, the rejected
        # tokens are excluded from the denominator and the metric can be artificially driven to 0.
        # Keep a copy of the original reducer (based on `batch["loss_masks"]`) for metric aggregation.
        sum_of_sample_mean_for_mismatch_metrics = sum_of_sample_mean

        ois = (-ppo_kl).exp()
        if (x := args.custom_tis_function_path) is not None:
            tis_kwargs = {
                "args": compute_custom_function_config(args, x),
                "pg_loss": pg_loss,
                "train_log_probs": (
                    None if trainer_scored_log_probs is None else layout.per_sample(trainer_scored_log_probs)
                ),
                "rollout_log_probs": (
                    None if rollout_old_log_probs is None else layout.per_sample(rollout_old_log_probs)
                ),
                "loss_masks": batch["loss_masks"],
                "total_lengths": total_lengths,
                "response_lengths": response_lengths,
                "parallel_state": parallel_state,
                "max_seq_lens": max_seq_lens,
            }
            pg_loss, modified_response_masks, tis_metrics = load_function(x)(**tis_kwargs)

            # [decouple IS and rejection] modified masks correct the numerator only;
            # denominators stay the precomputed rollout_mask_sums.
            sum_of_sample_mean = layout.reducer(modified_response_masks)
        else:
            assert trainer_scored_log_probs is not None, "log_probs must be provided for built-in TIS"
            assert rollout_old_log_probs is not None, "rollout_log_probs must be provided for built-in TIS"
            # elementwise on the rows, so padded microbatches keep one shape; rows outside the loss mask
            # (prompt, padding) get weight 1 instead of exp() of an arbitrary score
            log_ratio = torch.where(active_tokens, trainer_scored_log_probs - rollout_old_log_probs, 0.0)
            pg_loss, tis_metrics = truncated_importance_sampling(args, pg_loss=pg_loss, log_ratio=log_ratio)
            modified_response_masks = batch["loss_masks"]

    # Determine pg_loss reducer: use custom if specified, otherwise default
    if args.custom_pg_loss_reducer_function_path is not None:
        custom_pg_loss_reducer_func = load_function(args.custom_pg_loss_reducer_function_path)
        # Determine which loss_masks to use for pg_loss reducer
        pg_loss_masks = modified_response_masks if (args.get_mismatch_metrics or args.use_tis) else batch["loss_masks"]
        pg_loss_reducer = custom_pg_loss_reducer_func(
            total_lengths, response_lengths, pg_loss_masks, args.backend.calculate_per_token_loss
        )
    else:
        pg_loss_reducer = sum_of_sample_mean

    # ESS (Effective Sample Size) ratio from per-token IS weights
    # w = π_new/π_old = exp(-ppo_kl).  A value of 1.0 is on-policy; near 0
    # means the per-token weights are highly concentrated.
    ess_ratio_sum = layout.ess_ratio(ppo_kl)

    pg_loss = pg_loss_reducer(pg_loss)
    pg_clipfrac = sum_of_sample_mean(pg_clipfrac)
    ppo_kl = sum_of_sample_mean(ppo_kl)

    entropy_loss = pg_loss.new_zeros(())
    loss = pg_loss
    if calculate_entropy:
        entropy_loss = sum_of_sample_mean(torch.where(active_tokens, entropy, 0.0))
        if args.entropy_coef != 0:
            loss = pg_loss - args.entropy_coef * entropy_loss
        else:
            entropy_loss = entropy_loss.detach()

    if args.use_kl_loss:
        assert reference_log_probs is not None, "ref_log_probs must be provided when --use-kl-loss is set"
        importance_ratio = None
        if args.use_unbiased_kl:
            importance_ratio = torch.exp(log_probs - old_log_probs)
        kl = compute_approx_kl(
            log_probs,
            reference_log_probs,
            kl_loss_type=args.kl_loss_type,
            importance_ratio=importance_ratio,
        )
        kl = torch.where(
            active_tokens,
            torch.nan_to_num(kl, nan=0.0, posinf=0.0, neginf=0.0),
            kl.new_zeros(()),
        )
        kl_loss = sum_of_sample_mean(kl)

        if args.kl_loss_coef != 0:
            loss = loss + args.kl_loss_coef * kl_loss

    # Keep an empty rank in backward without reading potentially infinite logits.
    if log_probs.numel() == 0:
        loss += logits[:0].sum(dtype=torch.float32)

    train_rollout_logprob_abs_diff = None
    train_rollout_kl = None
    if batch.get("rollout_log_probs"):
        # The loss baseline may be rollout log-probs. Diagnostics must use an
        # independently scored trainer policy, even in that case.
        train_scored_log_probs = (
            trainer_scored_log_probs if trainer_scored_log_probs is not None else log_probs.detach()
        )
        abs_diff = (train_scored_log_probs - rollout_old_log_probs).abs()
        abs_diff = torch.where(
            active_tokens,
            torch.nan_to_num(abs_diff, nan=0.0, posinf=0.0, neginf=0.0),
            abs_diff.new_zeros(()),
        )
        train_rollout_logprob_abs_diff = sum_of_sample_mean(abs_diff)

        # KL(rollout || train) at sampled tokens via Schulman k3 with per-token clamp [-10, 10]
        rollout_train_kl = compute_approx_kl(rollout_old_log_probs, train_scored_log_probs, kl_loss_type="low_var_kl")
        rollout_train_kl = torch.where(
            active_tokens,
            torch.nan_to_num(rollout_train_kl, nan=0.0, posinf=0.0, neginf=0.0),
            rollout_train_kl.new_zeros(()),
        )
        train_rollout_kl = sum_of_sample_mean(rollout_train_kl)

    reported_loss = {
        "loss": loss.clone().detach(),
        "pg_loss": pg_loss.clone().detach(),
        "entropy_loss": entropy_loss.clone().detach(),
        "pg_clipfrac": pg_clipfrac.clone().detach(),
        "ppo_kl": ppo_kl.clone().detach(),
        "ess_ratio": ess_ratio_sum.squeeze(),
    }

    if train_rollout_logprob_abs_diff is not None:
        reported_loss["train_rollout_logprob_abs_diff"] = train_rollout_logprob_abs_diff.clone().detach()
    if train_rollout_kl is not None:
        reported_loss["train_rollout_kl"] = train_rollout_kl.clone().detach()

    if args.use_kl_loss:
        reported_loss["kl_loss"] = kl_loss.clone().detach()

    if args.get_mismatch_metrics or args.use_tis:
        # Aggregate mismatch/TIS/RS related metrics with the *pre-RS* masks.
        # See comment above where `sum_of_sample_mean_for_mismatch_metrics` is defined.
        reported_loss["ois"] = sum_of_sample_mean_for_mismatch_metrics(ois).clone().detach()
        # Assume all metrics are already cloned and detached
        for metric_key, metric_value in tis_metrics.items():
            key_name = f"{metric_key}"
            reported_loss[key_name] = sum_of_sample_mean_for_mismatch_metrics(metric_value)

    if args.use_opsm:
        reported_loss["opsm_clipfrac"] = opsm_clipfrac

    # Add OPD metrics if available
    if batch.get("opd_reverse_kl") is not None:
        opd_reverse_kl = layout.rows(batch["opd_reverse_kl"])
        reported_loss["opd_reverse_kl"] = sum_of_sample_mean(opd_reverse_kl).clone().detach()

    return loss, reported_loss


def fipo_loss_function(
    args: Namespace,
    batch: RolloutBatch,
    logits: torch.Tensor,
    sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Weight the PPO surrogate by detached Future-KL influence before OPSM and TIS."""
    config = FipoConfig.from_args(args)
    layout = response_layout(args, batch, logits, sum_of_sample_mean)
    stats: dict[str, torch.Tensor] = {}

    def fipo_pg_loss(
        *,
        args: Namespace,
        log_probs: torch.Tensor,
        old_log_probs: torch.Tensor,
        ppo_kl: torch.Tensor,
        advantages: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        weight, token_stats = compute_fipo_influence_per_sample(
            log_probs=layout.per_sample(log_probs),
            old_log_probs=layout.per_sample(old_log_probs),
            advantages=layout.per_sample(advantages),
            loss_masks=batch["loss_masks"],
            config=config,
            eps_clip_c=args.eps_clip_c,
            device=log_probs.device,
            dtype=log_probs.dtype,
            total_lengths=batch["total_lengths"],
            response_lengths=batch["response_lengths"],
            qkv_format=args.qkv_format,
            max_seq_lens=batch.get("max_seq_lens"),
        )
        stats.update(token_stats)
        pg_losses, clipfrac = compute_policy_loss(
            ppo_kl, advantages, args.eps_clip, args.eps_clip_high, args.eps_clip_c
        )
        return pg_losses * weight.to(pg_losses.dtype), clipfrac

    loss, reported = policy_loss_function(args, batch, logits, sum_of_sample_mean, pg_loss_fn=fipo_pg_loss)
    # Influence describes the original response, even if a custom TIS function rejects tokens.
    metrics = {
        "fipo_future_kl": stats["future_kl"],
        "fipo_influence_weight": stats["influence_weight"],
        "fipo_clipfrac": stats["clipped"].float(),
        "fipo_safety_keep_ratio": (~stats["safety_triggered"]).float(),
        "fipo_participating_frac": stats["participating"].float(),
    }
    reported.update({key: layout.sum_of_sample_mean(value).detach() for key, value in metrics.items()})
    return loss, reported


def value_loss_function(
    args: Namespace,
    batch: RolloutBatch,
    logits: torch.Tensor,
    sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute clipped value loss and metrics.

    Extracts current value predictions from `logits`, compares them against
    stored old values with clipping, and computes the maximum of clipped and
    unclipped squared errors (PPO-style value clipping).

    Args:
        args: Configuration containing `value_clip` threshold.
        batch: Mini-batch with "values" (old predictions), "returns",
            "unconcat_tokens", "total_lengths", and "response_lengths".
        logits: Value head output with shape `[1, T, 1]`.
        sum_of_sample_mean: Reduction function that averages per-sample values.

    Returns:
        Tuple of `(loss, metrics)` where `loss` is a scalar tensor and
        `metrics` contains detached scalars "value_loss" and "value_clipfrac".
    """
    old_values = torch.cat(batch["values"], dim=0)

    values = get_values(
        logits,
        args=args,
        unconcat_tokens=batch["unconcat_tokens"],
        total_lengths=batch["total_lengths"],
        response_lengths=batch["response_lengths"],
        max_seq_lens=batch.get("max_seq_lens", None),
    )
    values = torch.cat([value.flatten() for value in values["values"]], dim=0)

    returns = torch.cat(batch["returns"], dim=0)

    values_clipfrac = torch.abs(values - old_values) > args.value_clip
    values_clipped = old_values + (values - old_values).clamp(-args.value_clip, args.value_clip)
    surr1 = (values_clipped - returns) ** 2
    surr2 = (values - returns) ** 2
    loss = torch.max(surr1, surr2)

    loss = sum_of_sample_mean(loss)
    values_clipfrac = sum_of_sample_mean(values_clipfrac.float())

    # make sure the gradient could backprop correctly.
    if values.numel() == 0:
        loss += 0 * values.sum()

    reported_loss = {
        "value_loss": loss.clone().detach(),
        "value_clipfrac": values_clipfrac.clone().detach(),
    }

    return loss, reported_loss


def sft_loss_function(
    args: Namespace,
    batch: RolloutBatch,
    logits: torch.Tensor,
    sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute supervised fine-tuning loss over response tokens.

    Computes log-probabilities of the ground-truth tokens in the response
    segments and returns the negative log-likelihood as the loss.

    Args:
        args: Configuration (passed through to helpers).
        batch: Mini-batch with "unconcat_tokens", "response_lengths", and
            "total_lengths".
        logits: Policy logits with shape `[1, T, V]`.
        sum_of_sample_mean: Reduction function that averages per-sample values.

    Returns:
        Tuple of `(loss, metrics)` where `metrics` contains a single detached
        scalar "loss".
    """
    response_lengths = batch["response_lengths"]
    total_lengths = batch["total_lengths"]

    log_probs_and_entropy = get_log_probs_and_entropy(
        logits,
        args=args,
        unconcat_tokens=batch["unconcat_tokens"],
        total_lengths=total_lengths,
        response_lengths=response_lengths,
        with_entropy=False,
        max_seq_lens=batch.get("max_seq_lens", None),
        response_only_logits=batch.get("response_only_logits", False),
        lm_head=batch.get("lm_head"),
    )

    log_probs = log_probs_and_entropy["log_probs"]
    log_probs = torch.cat(log_probs, dim=0)
    loss = -sum_of_sample_mean(log_probs)

    # make sure the gradient could backprop correctly; fp32 sum avoids fp16 inf -> nan
    if log_probs.numel() == 0:
        loss += 0 * logits.sum(dtype=torch.float32)

    return (
        loss,
        {
            "loss": loss.clone().detach(),
        },
    )


def get_loss_function(args: Namespace, loss_fn: str | None = None) -> LossFunction:
    if loss_fn is not None:
        from miles.backends.training_utils.loss.hub.tinker_losses import TINKER_LOSS_FUNCTIONS

        return TINKER_LOSS_FUNCTIONS[loss_fn]
    match args.loss_type:
        case "score_centering":
            return score_centering_loss_function
        case "policy_loss":
            return policy_loss_function
        case "fipo_loss":
            return fipo_loss_function
        case "value_loss":
            return value_loss_function
        case "sft_loss":
            return sft_loss_function
        case "custom_loss":
            return load_function(args.custom_loss_function_path)
        case _:
            raise ValueError(f"Unknown loss type: {args.loss_type}")
