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


def check_decode_versions(rollout_id, args, samples, rollout_extra_metrics, rollout_time) -> bool:
    # Fresh weights start at version 0. Each synchronous rollout trains exactly one global batch.
    assert samples
    for sample in samples:
        versions = {span.version for span in sample.all_weight_version_spans}
        assert versions == {str(rollout_id)}, f"{rollout_id=} {versions=}"
    return False


if __name__ == "__main__":
    run_pd_training(
        test_file=__file__,
        num_gpus=2,
        train_script="train.py",
        layout_args=(
            # Independent cells know their DP layout only on the training side.
            "--actor-num-gpus-per-node 2 --indep-dp --delay-split-train-data-by-dp "
            "--colocate --no-offload-rollout "
            "--prefill-num-servers 1 --num-rollout 2 "
            "--custom-rollout-log-function-path "
            "tests.e2e.sglang_config.test_pd_colocated_weight_update.check_decode_versions"
        ),
    )
