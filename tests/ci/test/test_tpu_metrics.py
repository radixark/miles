import pytest
from tests.ci.ci_register import register_cpu_ci
from tests.ci.tpu_metrics import METRICS, check_metrics

from miles.utils.tracking_utils.ci_history import RECORD_DIR_ENV, CiHistoryBackend

register_cpu_ci(est_time=1, suite="stage-a-cpu", labels=[])


@pytest.fixture
def capture(tmp_path, monkeypatch):
    monkeypatch.setenv(RECORD_DIR_ENV, str(tmp_path))
    backend = CiHistoryBackend()
    backend.init(None)
    yield backend
    backend.finish()


@pytest.mark.parametrize("recipe, count", [("two_step", 2), ("smoke", 3)])
def test_complete_run(capture, tmp_path, recipe, count):
    for step in range(count):
        capture.log(dict.fromkeys(METRICS, 0.0), step=step)
    check_metrics(tmp_path, recipe)


@pytest.mark.parametrize(
    "points",
    [
        [],
        [(0, 1.0)],
        [(0, 1.0), (2, 1.0)],
        [(0, 1.0), (1, 1.0), (1, 1.0)],
        [(0, float("nan")), (1, 1.0)],
        [(0, 1.0), (1, float("inf"))],
    ],
)
def test_bad_gradient_series(capture, tmp_path, points):
    for step in range(2):
        capture.log(dict.fromkeys(METRICS[1:], 0.0), step=step)
    for step, value in points:
        capture.log({"train/grad_norm": value}, step=step)
    with pytest.raises(ValueError, match="train/grad_norm"):
        check_metrics(tmp_path, "two_step")
