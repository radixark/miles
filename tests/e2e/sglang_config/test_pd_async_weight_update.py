"""Keep serving through packed weight updates with TP1 prefill and TP2 decode."""

from tests.ci.ci_register import register_cuda_ci
from tests.e2e.sglang_config.pd_weight_update import run_pd_training

from miles.utils.external_utils import command_utils

register_cuda_ci(
    est_time=500,
    suite="stage-c-4-gpu-h200",
    labels=["pd", "weight-update", "sglang", "fully-async"],
    hardware=["hopper", "blackwell"],
    num_gpus=4,
)

PD_CONFIG = """\
sglang:
  - name: default
    server_groups:
      - worker_type: prefill
        num_gpus: 1
      - worker_type: decode
        num_gpus: 2
        num_gpus_per_engine: 2
"""


if __name__ == "__main__":
    # Compare both engines with an HF reload after every sync, even with requests in flight.
    run_pd_training(
        test_file=__file__,
        num_gpus=4,
        train_script="train_async.py",
        layout_args=(
            "--actor-num-gpus-per-node 1 --rollout-num-gpus 3 --rollout-num-gpus-per-engine 1 "
            f"--sglang-config {command_utils.encode_pseudo_file(PD_CONFIG)} "
            "--update-weight-transfer-mode broadcast_packed --fully-async "
            # Keep one batch in flight without issuing samples beyond the ownership check's window.
            "--num-rollout 4 --async-submit-within-staleness --max-weight-staleness 1 "
            f"--check-weight-update-replay-dir /root/shared_data/pd-replay-{command_utils.create_run_id()}"
        ),
    )
