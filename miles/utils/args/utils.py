from typing import Any

from pydantic import BaseModel


def config_values(config: object) -> dict[str, Any]:
    return dict(config) if isinstance(config, BaseModel) else vars(config).copy()


def assert_one_optimizer_step_per_rollout(args: Any, option: str) -> None:
    assert args.num_steps_per_rollout in (None, 1), (
        f"{option} requires exactly one optimizer step per rollout; "
        f"got --num-steps-per-rollout {args.num_steps_per_rollout}"
    )
    if not args.use_dynamic_global_batch_size and not args.multi_lora:
        samples_per_rollout = args.rollout_batch_size * args.n_samples_per_prompt
        assert args.global_batch_size == samples_per_rollout, (
            f"{option} requires exactly one optimizer step for {samples_per_rollout} rollout samples; "
            f"got --global-batch-size {args.global_batch_size}"
        )
