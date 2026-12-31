"""Unit tests for TPU metric validation and runner-side history gating."""

from __future__ import annotations

import json
import math
import types
from pathlib import Path

import pytest
from tests.ci import tpu_gate
from tests.ci.ci_register import register_cpu_ci
from tests.ci.metric_history.gate import parse_merged_record
from tests.ci.metric_history.selection import SelectionError
from tests.ci.metric_history.storage.sqlite_store import SQLiteMetricHistoryStore
from tests.ci.tpu_metrics import METRICS, check_metrics

from miles.utils.tracking_utils.ci_history import RECORD_DIR_ENV, CiHistoryBackend

register_cpu_ci(est_time=1, suite="stage-a-cpu", labels=[])


def _write_run_records(
    record_dir: Path, *, num_steps: int, overrides: dict[str, dict[int, float]] | None = None
) -> None:
    record_dir.mkdir(parents=True, exist_ok=True)
    for existing in record_dir.glob("*.jsonl"):
        existing.unlink()
    overrides = overrides or {}
    backend = CiHistoryBackend()
    backend.init(types.SimpleNamespace())
    for step in range(num_steps):
        metrics = {key: 0.01 * (step + 1) for key in METRICS}
        metrics["train/grad_norm"] = 1.0
        metrics["rollout/raw_reward"] = 0.5
        for key, per_step in overrides.items():
            if step in per_step:
                metrics[key] = per_step[step]
        backend.log(metrics, step=step)
    backend.finish()


def test_check_metrics_validates_and_packs_bounded_jsonl(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    record_dir = tmp_path / "records"
    monkeypatch.setenv(RECORD_DIR_ENV, str(record_dir))
    _write_run_records(record_dir, num_steps=3)

    payload = check_metrics(record_dir, expected_steps=3)
    assert 0 < len(payload.encode("utf-8")) <= 4096

    out_path = tmp_path / "termination-log"
    out_path.write_text(payload, encoding="utf-8")
    parsed = parse_merged_record(str(out_path))
    assert set(parsed) == set(METRICS)
    for key in METRICS:
        assert [step for step, _ in parsed[key]] == [0, 1, 2]


def test_check_metrics_rejects_missing_metric_step_or_nan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    record_dir = tmp_path / "records"
    monkeypatch.setenv(RECORD_DIR_ENV, str(record_dir))

    # Missing metric
    record_dir.mkdir(parents=True)
    (record_dir / "partial.jsonl").write_text(
        json.dumps({"metric": "train/grad_norm", "series": [[0, 1.0], [1, 1.0], [2, 1.0]]}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(SelectionError, match="missing"):
        check_metrics(record_dir, expected_steps=3)

    # Missing step on train/* metric is rejected
    _write_run_records(record_dir, num_steps=2)
    with pytest.raises(ValueError, match="expected steps"):
        check_metrics(record_dir, expected_steps=3)

    # Non-finite value
    _write_run_records(record_dir, num_steps=3, overrides={"train/ppo_kl": {1: math.nan}})
    with pytest.raises(SelectionError, match="non-finite"):
        check_metrics(record_dir, expected_steps=3)


def test_check_metrics_allows_sparse_rollout_reward_under_fully_async(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record_dir = tmp_path / "records"
    monkeypatch.setenv(RECORD_DIR_ENV, str(record_dir))
    record_dir.mkdir(parents=True)

    def _write_custom(reward_steps: list[int]) -> None:
        lines = []
        for key in METRICS:
            steps = reward_steps if key == "rollout/raw_reward" else [0, 1, 2]
            lines.append(json.dumps({"metric": key, "series": [[s, 0.5] for s in steps]}))
        (record_dir / "custom.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Step 2 drained pre-buffered groups so rollout/raw_reward has [0, 1] -> accepted.
    _write_custom([0, 1])
    payload = check_metrics(record_dir, expected_steps=3)
    assert "rollout/raw_reward" in payload

    # Missing step 0 or out-of-range step is still rejected.
    _write_custom([1, 2])
    with pytest.raises(ValueError, match="including 0"):
        check_metrics(record_dir, expected_steps=3)

    _write_custom([0, 1, 3])
    with pytest.raises(ValueError, match="within"):
        check_metrics(record_dir, expected_steps=3)


def test_tpu_gate_enforces_history_and_isolates_suites(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    record_dir = tmp_path / "records"
    record_file = tmp_path / "tpu-metrics.jsonl"
    summary_file = tmp_path / "summary.md"
    monkeypatch.setenv(RECORD_DIR_ENV, str(record_dir))
    monkeypatch.setenv("GITHUB_REPOSITORY", "radixark/miles")
    monkeypatch.setenv("GITHUB_SHA", "deadbeef")
    monkeypatch.setenv("GITHUB_EVENT_NAME", "schedule")
    monkeypatch.setenv("GITHUB_REF", "refs/heads/main")
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary_file))

    store = SQLiteMetricHistoryStore(":memory:", repository="radixark/miles")
    # Keep the in-memory DB alive across run_gate's finally: store.close() calls.
    real_close = store.close
    monkeypatch.setattr(store, "close", lambda: None)
    monkeypatch.setattr(tpu_gate, "build_store_from_env", lambda *, backend: store)

    try:
        _write_run_records(record_dir, num_steps=3)
        record_file.write_text(check_metrics(record_dir, expected_steps=3), encoding="utf-8")
        for _ in range(10):
            assert tpu_gate.run_gate(str(record_file), "tpu-v7x-qwen3_4b-tpu_delta")

        monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request")
        monkeypatch.setenv("GITHUB_REF", "refs/pull/1/merge")

        # Healthy PR run passes.
        assert tpu_gate.run_gate(str(record_file), "tpu-v7x-qwen3_4b-tpu_delta")

        # Outlying grad_norm on step 1 fails once 10 trusted baselines exist.
        _write_run_records(record_dir, num_steps=3, overrides={"train/grad_norm": {1: 100.0}})
        record_file.write_text(check_metrics(record_dir, expected_steps=3), encoding="utf-8")
        assert not tpu_gate.run_gate(str(record_file), "tpu-v7x-qwen3_4b-tpu_delta")

        # Separate protocol suite stays isolated (cold start passes) and PR runs do not write history.
        assert tpu_gate.run_gate(str(record_file), "tpu-v7x-qwen3_4b-ici")
        assert not store.recent_trusted_values(
            "tests/ci/tpu_gate.py", "tpu", "tpu-v7x-qwen3_4b-ici", "train/grad_norm", 1, 20
        )

        # Outlying train_rollout_logprob_abs_diff also fails on the seeded suite.
        _write_run_records(record_dir, num_steps=3, overrides={"train/train_rollout_logprob_abs_diff": {2: 0.5}})
        record_file.write_text(check_metrics(record_dir, expected_steps=3), encoding="utf-8")
        assert not tpu_gate.run_gate(str(record_file), "tpu-v7x-qwen3_4b-tpu_delta")
    finally:
        real_close()


def test_tpu_gate_skips_when_neon_credential_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NEON_DATABASE_URL", raising=False)
    summary_file = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary_file))
    assert tpu_gate.run_gate("unused.jsonl", "tpu-v7x-qwen3_4b-ici")
    assert "NEON_DATABASE_URL is not set" in summary_file.read_text(encoding="utf-8")
