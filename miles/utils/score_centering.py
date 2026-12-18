"""Configuration contracts for score centering (arXiv:2609.20807)."""

import math
import os
from argparse import Namespace
from typing import TYPE_CHECKING

from miles.backends.sglang_utils.sglang_api_client import WorkerType
from miles.utils.rollout_topk_logprobs import validate_rollout_topk_logprobs_sampling

if TYPE_CHECKING:
    from miles.backends.sglang_utils.sglang_config import SglangConfig


def validate_score_centering_args(args: Namespace, *, sglang: "SglangConfig | None" = None) -> None:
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
        "use_opd": "distillation composition is not supported",
        "custom_convert_samples_to_train_data_path": "custom converters skip rollout top-k logprobs validation",
    }
    for option, reason in incompatible.items():
        if getattr(
            args, option
        ):  # config-access-exempt: option is selected from the required compatibility field names
            raise ValueError(f"Score centering is incompatible with --{option.replace('_', '-')}: {reason}")
    if sglang is None:
        _validate_speculation(
            args.sglang_speculative_algorithm,
            args.sglang_speculative_accept_threshold_single,
            args.sglang_speculative_accept_threshold_acc,
        )
    else:
        # The default generator routes to the first model even if its weights are frozen.
        groups = [
            group.overrides
            for index, model in enumerate(sglang.models)
            if index == 0 or model.update_weights
            for group in model.server_groups
            if group.worker_type in (WorkerType.REGULAR, WorkerType.DECODE)
        ]
        for overrides in groups or [{}]:
            settings = sglang.base_args | overrides
            _validate_speculation(
                settings["speculative_algorithm"],
                settings["speculative_accept_threshold_single"],
                settings["speculative_accept_threshold_acc"],
            )
    if os.environ.get("SGLANG_RETURN_ORIGINAL_LOGPROB", "").lower() in ("1", "true"):
        raise ValueError("Score centering requires SGLANG_RETURN_ORIGINAL_LOGPROB=0 on rollout servers")


def _validate_speculation(speculative: str | None, single: float, acc: float) -> None:
    if speculative and speculative.upper() != "DFLASH":
        raise ValueError(
            f"Score centering is incompatible with --sglang-speculative-algorithm {speculative}: "
            "only DFLASH's candidate log-probs are verified"
        )
    if speculative and (single != 1.0 or acc != 1.0):
        raise ValueError(
            "Score centering with DFLASH requires --sglang-speculative-accept-threshold-single and "
            "--sglang-speculative-accept-threshold-acc of 1.0: lower thresholds accept draft tokens the target would not sample"
        )
