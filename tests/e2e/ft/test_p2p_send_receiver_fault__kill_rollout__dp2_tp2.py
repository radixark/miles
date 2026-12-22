# NOTE: You MUST read tests/e2e/ft/README.md as source-of-truth and documentations
# Thin per-mode CI entry: registers the test and runs ONE mode via bare `python3 <file>`
# (the CUDA CI runner's execution model). Scenario logic lives in
# tests/e2e/ft/conftest_ft/scenario_p2p_send_receiver_fault.py.

from tests.ci.ci_register import register_cuda_ci
from tests.e2e.ft.conftest_ft.scenario_p2p_send_receiver_fault import run_ci

register_cuda_ci(
    est_time=1300,
    suite="stage-c-8-gpu-h200",
    labels=["ft-short"],
    hardware=["hopper", "blackwell"],
    # Ray only: the fault reaches a fault-hook API server that only the Ray backend serves on the trainer's
    # host (conftest_ft/scenario_p2p_send_receiver_fault.py asserts it).
    cluster_backends=["ray"],
)

_MODE: str = "kill_rollout__dp2_tp2"

if __name__ == "__main__":
    run_ci(_MODE)
