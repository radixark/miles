"""One trainer cell covers the TP2 prefill and TP2 decode engines, so both receive weights over CUDA IPC."""

from tests.ci.ci_register import register_cuda_ci
from tests.e2e.sglang_config.pd_weight_update import run_pd_training

register_cuda_ci(
    est_time=400,
    suite="stage-c-4-gpu-h200",
    labels=["pd", "weight-update", "sglang"],
    hardware=["hopper", "blackwell"],
    num_gpus=4,
)


if __name__ == "__main__":
    run_pd_training(
        test_file=__file__,
        num_gpus=4,
        train_script="train.py",
        layout_args=(
            # Without --indep-dp all trainer ranks form one cell: 0-1 share GPUs with prefill, 2-3 with decode.
            "--actor-num-gpus-per-node 4 --colocate --no-offload-rollout "
            "--rollout-num-gpus-per-engine 2 --prefill-num-servers 1 --num-rollout 2 "
            "--custom-rollout-log-function-path "
            "tests.e2e.sglang_config.pd_weight_update.check_decode_versions"
        ),
    )
