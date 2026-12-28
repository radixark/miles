"""The first trainer cell sends to local prefill over CUDA IPC and remote decode over broadcast."""

from tests.ci.ci_register import register_cuda_ci
from tests.e2e.sglang_config.pd_weight_update import run_pd_training

register_cuda_ci(
    est_time=400,
    suite="stage-c-2-gpu-h200",
    labels=["pd", "weight-update", "sglang"],
    hardware=["hopper", "blackwell"],
    num_gpus=2,
)


if __name__ == "__main__":
    run_pd_training(
        test_file=__file__,
        num_gpus=2,
        train_script="train.py",
        layout_args=(
            # Independent cells know their DP layout only on the training side.
            "--actor-num-gpus-per-node 2 --indep-dp --delay-split-train-data-by-dp "
            "--colocate --no-offload-rollout --rollout-num-gpus-per-engine 1 "
            "--prefill-num-servers 1 --num-rollout 2 "
            "--custom-rollout-log-function-path "
            "tests.e2e.sglang_config.pd_weight_update.check_decode_versions"
        ),
    )
