"""Disaggregated PD weight update over P2P where prefill and decode engines have the same layout, so the trainer
writes one model replica to both roles (1T + 1P TP1 <-> 2 x 1D TP1, fully-async in_place)."""

import os

from tests.ci.ci_register import register_cuda_ci
from tests.e2e.sglang_config._pd_disagg_p2p import execute, prepare

register_cuda_ci(
    est_time=400,
    suite="stage-c-4-gpu-h200",
    labels=["pd", "megatron", "weight-update"],
    hardware=["hopper", "blackwell"],
    num_gpus=4,
)


if __name__ == "__main__":
    prepare()
    for proxy_var in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        os.environ.pop(proxy_var, None)
    execute(decode_num_gpus_per_engine=1, wandb_file=__file__)
