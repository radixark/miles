# NOTE: You MUST read tests/e2e/ft/README.md as source-of-truth and documentations
# Thin CI entry: registers the test and runs it via bare `python3 <file>`
# (the CUDA CI runner's execution model). Scenario logic lives in
# tests/e2e/ft/conftest_ft/scenario_realistic_gsm8k_fully_async.py.

from tests.ci.ci_register import register_cuda_ci
from tests.e2e.ft.conftest_ft.scenario_realistic_gsm8k_fully_async import run_ci

register_cuda_ci(
    est_time=9000,
    suite="stage-c-8-gpu-h200",
    labels=["ft-long"],
    hardware=["hopper", "blackwell"],
    num_gpus=8,
    # Ray only: on Kubernetes, the trainer controller stalls for over 10 s late in the run, so its in-flight
    # update_weights submits time out, both trainer cells are marked unreachable, and the run exits.
    cluster_backends=["ray"],
)

if __name__ == "__main__":
    run_ci()
