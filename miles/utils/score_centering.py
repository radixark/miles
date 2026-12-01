"""Configuration contracts for score centering (arXiv:2609.20807)."""

import math
import os
from argparse import Namespace

from miles.utils.args.utils import assert_one_optimizer_step_per_rollout
from miles.utils.rollout_topk_logprobs import validate_rollout_topk_logprobs_sampling


def validate_score_centering_args(args: Namespace) -> None:
    if args.loss_type != "score_centering":
        return
    if args.rollout_top_logprobs_num <= 0:
        raise ValueError("Score centering requires a positive --rollout-top-logprobs-num")
    if not math.isfinite(args.score_centering_tis_clip) or args.score_centering_tis_clip <= 0:
        raise ValueError("--score-centering-tis-clip must be finite and positive")
    low, high = args.score_centering_mis_low, args.score_centering_mis_high
    if not (math.isfinite(low) and math.isfinite(high) and 0 < low <= high):
        raise ValueError("Score-centering MIS bounds must be finite with 0 < low <= high")
    validate_rollout_topk_logprobs_sampling(
        {"top_k": args.rollout_top_k},
        temperature=args.rollout_temperature,
        candidate_count=args.rollout_top_logprobs_num,
    )
    if args.advantage_estimator != "grpo":
        raise ValueError("Score centering currently supports --advantage-estimator grpo (group-centered rewards)")
    incompatible = {
        "use_tis": "use --score-centering-is instead",
        "custom_tis_function_path": "only the built-in score-centering TIS/MIS weights are supported",
        "use_opsm": "sequence masking changes the score-centering estimator",
        "true_on_policy_mode": "score centering uses float32 probability arithmetic",
        "recompute_logprobs_via_prefill": "sampler probabilities must be recorded at generation time",
        "custom_pg_loss_reducer_function_path": "use the standard token/sample reducer",
        "multi_lora": "per-sample Tinker losses bypass the score-centering loss",
        "custom_convert_samples_to_train_data_path": "custom converters skip rollout top-k logprobs validation",
    }
    for option, reason in incompatible.items():
        if getattr(
            args, option
        ):  # config-access-exempt: option is selected from the required compatibility field names
            raise ValueError(f"Score centering is incompatible with --{option.replace('_', '-')}: {reason}")
    if args.use_opd:
        _validate_opd(args)
    speculative = args.sglang_speculative_algorithm
    if speculative and speculative.upper() != "DFLASH":
        raise ValueError(
            f"Score centering is incompatible with --sglang-speculative-algorithm {speculative}: "
            "only DFLASH's candidate log-probs are verified"
        )
    if speculative and (
        args.sglang_speculative_accept_threshold_single != 1.0 or args.sglang_speculative_accept_threshold_acc != 1.0
    ):
        raise ValueError(
            "Score centering with DFLASH requires --sglang-speculative-accept-threshold-single and "
            "--sglang-speculative-accept-threshold-acc of 1.0: lower thresholds accept draft tokens the target would not sample"
        )
    if os.environ.get("SGLANG_RETURN_ORIGINAL_LOGPROB", "").lower() in ("1", "true"):
        raise ValueError("Score centering requires SGLANG_RETURN_ORIGINAL_LOGPROB=0 on rollout servers")


def _validate_opd(args: Namespace) -> None:
    """Score centering cancels only the per-state mean of the OPD advantage.

    The OPD advantage must be log teacher - log p with the trainer's current log probs: with the
    sampler's log q instead, the expected update also increases KL(p||q), and centering keeps that term.
    """
    if args.opd_log_prob_top_k > 0:
        raise ValueError(
            "Score centering supports sampled-token OPD only: top-k OPD forms its reverse KL from the rollout's candidates"
        )
    sampler_baselines = {
        "use_rollout_logprobs": "it uses the sampler's log probs in the OPD advantage",
        "keep_old_actor": "it recomputes the OPD advantage with the sampler's weights",
    }
    for option, reason in sampler_baselines.items():
        if getattr(args, option):  # config-access-exempt: option is selected from the required field names above
            raise ValueError(f"Score centering with OPD is incompatible with --{option.replace('_', '-')}: {reason}")
    if not args.compute_advantages_and_returns:
        raise ValueError(
            "Score centering with OPD is incompatible with --disable-compute-advantages-and-returns: "
            "the OPD advantage would not be built from the trainer's log probs"
        )
    if not args.calculate_per_token_loss:
        # A per-sample mean weights each token by 1 / its response length, which depends on the sampled tokens,
        # so the advantage's per-state mean no longer cancels.
        raise ValueError("Score centering with OPD requires --calculate-per-token-loss")
    if args.skip_actor_forward_only and args.normalize_advantages:
        # The OPD term is added in the loss, after advantages are whitened.
        raise ValueError(
            "Score centering with OPD and --skip-actor-forward-only is incompatible with --normalize-advantages"
        )
    # The OPD advantage is fixed before the first optimizer step, so later steps would use stale trainer log probs.
    assert_one_optimizer_step_per_rollout(args, "Score centering with OPD")
