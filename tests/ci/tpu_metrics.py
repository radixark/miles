"""Check one pruned TPU training run before the pod exits."""

import os
import sys
from pathlib import Path

from scripts.tpu.torchtitan_launch import _RECIPES
from tests.ci.ci_utils import CI_GATE_RECORD_DIR_ENV, _merge_attempt_records
from tests.ci.metric_history.gate import parse_merged_record
from tests.ci.metric_history.selection import SelectionError, select

METRICS = (
    "train/grad_norm",
    "train/ppo_kl",
    "train/train_rollout_logprob_abs_diff",
    "train/train_rollout_kl",
)


def check_metrics(record_dir: Path, recipe: str) -> None:
    # Each CI rollout fills exactly one global batch, hence one optimizer step.
    config = _RECIPES[recipe]
    if (
        config.num_rollout is None
        or config.rollout_batch_size * config.n_samples_per_prompt != config.global_batch_size
    ):
        raise ValueError(f"Expected a fixed number of single-step rollouts for {recipe}")
    expected = list(range(config.num_rollout))
    merged = record_dir / "merged.record"
    _merge_attempt_records(str(record_dir), str(merged))
    series = parse_merged_record(str(merged))
    for key in METRICS:
        try:
            points = select(series.get(key, []), "all")
        except SelectionError as exc:
            raise ValueError(f"{key}: {exc}") from exc
        steps = [point.step for point in points]
        if steps != expected:
            raise ValueError(f"{key}: expected steps {expected}, got {steps}")
        print(f"{key}: {[point.value for point in points]}")


if __name__ == "__main__":
    check_metrics(Path(os.environ[CI_GATE_RECORD_DIR_ENV]), sys.argv[1])
