"""Validate one TPU RL CI run's metric records and pack only gated series for the termination log."""

import json
import os
import sys
import tempfile
from pathlib import Path

from scripts.tpu.torchtitan_launch import _RECIPES
from tests.ci.ci_utils import CI_GATE_RECORD_DIR_ENV, _merge_attempt_records
from tests.ci.metric_history.gate import parse_merged_record
from tests.ci.metric_history.register import parse_ci_gate_specs
from tests.ci.metric_history.selection import SelectionError, select

METRICS = tuple(spec.metric_key for spec in parse_ci_gate_specs(str(Path(__file__).with_name("tpu_gate.py"))))
_MAX_TERMINATION_LOG_BYTES = 4096


def _resolve_expected_steps(recipe_or_steps: str) -> int:
    if recipe_or_steps in _RECIPES:
        steps = _RECIPES[recipe_or_steps].num_rollout
        if steps is None or steps < 1:
            raise ValueError(f"Recipe {recipe_or_steps!r} does not define a fixed positive num_rollout")
        return steps
    try:
        steps = int(recipe_or_steps)
    except ValueError as err:
        raise ValueError(
            f"Expected a recipe in {tuple(_RECIPES)} or a positive integer step count, got {recipe_or_steps!r}"
        ) from err
    if steps < 1:
        raise ValueError(f"Expected step count >= 1, got {steps}")
    return steps


def check_metrics(record_dir: Path, expected_steps: int) -> str:
    """Merge `record_dir` snapshots, verify every gated metric covers `0..expected_steps-1`, return JSONL."""
    if expected_steps < 1:
        raise ValueError(f"expected_steps must be >= 1, got {expected_steps}")
    if not record_dir.is_dir():
        raise FileNotFoundError(f"TPU metric record directory does not exist: {record_dir}")

    with tempfile.TemporaryDirectory() as tmp_dir:
        merged_path = os.path.join(tmp_dir, "merged.jsonl")
        _merge_attempt_records(str(record_dir), merged_path)
        if not os.path.isfile(merged_path) or os.path.getsize(merged_path) == 0:
            raise ValueError(f"No metric records found in {record_dir}")
        series = parse_merged_record(merged_path)

    expected = list(range(expected_steps))
    for key in METRICS:
        if key not in series:
            raise SelectionError(f"{key}: missing from merged metric record")
        points = select(series[key], "all")
        steps = [point.step for point in points]
        if key.startswith("train/"):
            if steps != expected:
                raise ValueError(f"{key}: expected steps {expected}, got {steps}")
        else:
            # Under --fully-async, DefaultDataBuffer.get_metrics() resets MetricGatherer after each drain;
            # a fast subsequent drain served from pre-buffered groups can omit rollout/raw_reward for that step.
            if (
                not steps
                or 0 not in steps
                or steps != sorted(set(steps))
                or any(s < 0 or s >= expected_steps for s in steps)
            ):
                raise ValueError(f"{key}: expected increasing steps within {expected} including 0, got {steps}")
        print(f"{key}: {[point.value for point in points]}")

    # Kubernetes caps a container's termination message at 4 KiB; emit only the gated series.
    payload = "".join(json.dumps({"metric": key, "series": series[key]}, allow_nan=False) + "\n" for key in METRICS)
    if not payload or len(payload.encode("utf-8")) > _MAX_TERMINATION_LOG_BYTES:
        raise ValueError(
            f"Missing or oversized TPU gate record ({len(payload.encode('utf-8'))} bytes > {_MAX_TERMINATION_LOG_BYTES})"
        )
    return payload


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python3 -m tests.ci.tpu_metrics <recipe-or-steps> <output-path>")
    expected_steps = _resolve_expected_steps(sys.argv[1])
    payload = check_metrics(Path(os.environ[CI_GATE_RECORD_DIR_ENV]), expected_steps)
    Path(sys.argv[2]).write_text(payload, encoding="utf-8")
