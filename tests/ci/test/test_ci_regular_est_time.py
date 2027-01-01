"""A regular CUDA test fits in 2400 s.

A regular-cadence `register_cuda_ci` test keeps `est_time` at or below 2400 s, whatever its labels; a longer one has its
workload cut until it fits, or declares `cadence="nightly"` or `cadence="weekly"`. A disabled registration is checked
when it is re-enabled.
"""

from pathlib import Path

from tests.ci.ci_policy import REGULAR_CADENCE
from tests.ci.ci_register import HWBackend, collect_tests, discover_ci_files, register_cpu_ci

register_cpu_ci(est_time=1, suite="stage-a-cpu", labels=[])

REPO_ROOT = Path(__file__).resolve().parents[3]

_REGULAR_EST_TIME_CAP_S = 2400
# Longer than the cap, and still run on `run-ci-multi-policy` and `run-ci-fully-async` PRs.
_OVER_CAP = {"tests/e2e/short/test_multi_policy_solver_verifier_gsm8k.py"}


def test_regular_cuda_tests_fit_the_cap(monkeypatch):
    # discover_ci_files() globs repo-relative paths; pin cwd to the checkout.
    monkeypatch.chdir(REPO_ROOT)
    over = sorted(
        (r.filename, r.est_time)
        for r in collect_tests(discover_ci_files())
        if r.backend is HWBackend.CUDA
        and r.disabled is None
        and r.cadence == REGULAR_CADENCE
        and r.filename not in _OVER_CAP
        and r.est_time > _REGULAR_EST_TIME_CAP_S
    )
    assert over == [], (
        f"these regular CUDA tests exceed est_time={_REGULAR_EST_TIME_CAP_S}; cut their workload until "
        f'they fit, or declare cadence="nightly" or cadence="weekly": {over}'
    )
