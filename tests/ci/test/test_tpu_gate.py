from tests.ci import tpu_gate
from tests.ci.ci_register import register_cpu_ci
from tests.ci.metric_history import SQLiteMetricHistoryStore
from tests.ci.metric_history.gate import parse_merged_record
from tests.ci.tpu_metrics import METRICS, check_metrics

from miles.utils.tracking_utils.ci_history import RECORD_DIR_ENV, CiHistoryBackend

register_cpu_ci(est_time=1, suite="stage-a-cpu", labels=[])


def test_pruned_gate(tmp_path, monkeypatch):
    store = SQLiteMetricHistoryStore(":memory:", repository="radixark/miles")
    monkeypatch.setattr(tpu_gate, "build_store_from_env", lambda *, backend: store)
    monkeypatch.setenv("GITHUB_REF", "refs/heads/main")
    monkeypatch.setenv("GITHUB_EVENT_NAME", "schedule")
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    record = tmp_path / "termination-log"

    def run(recipe, gradient):
        directory = tmp_path / recipe
        directory.mkdir()
        monkeypatch.setenv(RECORD_DIR_ENV, str(directory))
        backend = CiHistoryBackend()
        backend.init(None)
        for step in range(3 if recipe == "smoke" else 2):
            metrics = dict.fromkeys(METRICS, 0.0)
            metrics["train/grad_norm"] = gradient if step == 1 else 1.0
            metrics["rollout/raw_reward"] = 0.5
            backend.log(metrics, step=step)
        backend.finish()
        record.write_text(check_metrics(directory, recipe), encoding="utf-8")

    run("smoke", 1.0)
    assert set(parse_merged_record(str(record))) == set(METRICS)
    for _ in range(10):
        assert tpu_gate.run_gate(str(record), "first")

    monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request")
    run("two_step", 100.0)
    assert not tpu_gate.run_gate(str(record), "first")
    assert tpu_gate.run_gate(str(record), "second")
    assert not store.recent_trusted_values(
        "tests/ci/tpu_gate.py", "tpu", "tpu-v7x-pruned-second", "train/grad_norm", 1, 20
    )
    store.close()


def test_missing_credential_reports_skip(tmp_path, monkeypatch):
    monkeypatch.delenv("NEON_DATABASE_URL", raising=False)
    summary = tmp_path / "summary"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    assert tpu_gate.run_gate("unused", "first")
    assert "NEON_DATABASE_URL is not set" in summary.read_text()
