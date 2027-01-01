# NOTE: You MUST read tests/e2e/ft/README.md as source-of-truth and documentations
# Thin per-mode CI entry: registers the test and runs ONE mode via bare `python3 <file>`
# (the CUDA CI runner's execution model). Scenario logic lives in
# tests/e2e/ft/conftest_ft/scenario_random_crash_fully_async.py.

from tests.ci.ci_register import register_cuda_ci
from tests.e2e.ft.conftest_ft.scenario_random_crash_fully_async import run_ci

register_cuda_ci(
    est_time=4800,
    suite="stage-c-8-gpu-h200",
    labels=["ft-long"],
    cadence="weekly",
    hardware=["hopper", "blackwell"],
    num_gpus=8,
    # Ray only: conftest_ft/scenario_random_crash.py gives the trainer heartbeat no first wait and runs the
    # final eval only on Ray, so on Kubernetes the soak ends before a healed cell is ready again.
    cluster_backends=["ray"],
)

_MODE: str = "kill_train_rollout__dp2_cp2"

if __name__ == "__main__":
    run_ci(_MODE)
