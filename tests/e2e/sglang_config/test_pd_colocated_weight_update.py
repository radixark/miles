"""The first trainer cell sends to local prefill over CUDA IPC and remote decode over broadcast."""

from tests.ci.ci_register import register_cuda_ci
from tests.e2e.sglang_config.pd_weight_update import run_pd_training

register_cuda_ci(
    est_time=400,
    suite="stage-c-2-gpu-h200",
    labels=["weight-update", "sglang"],
    hardware=["hopper", "blackwell"],
    num_gpus=2,
)


if __name__ == "__main__":
    # No generation crosses a sync update. The prefill and decode versions must agree.
    run_pd_training(
        test_file=__file__,
        num_gpus=2,
        train_script="train.py",
        layout_args=(
            "--actor-num-gpus-per-node 2 --indep-dp --colocate --no-offload-rollout "
            "--prefill-num-servers 1 --num-rollout 2 --ci-assert-prefill-lag-max 0"
        ),
    )
