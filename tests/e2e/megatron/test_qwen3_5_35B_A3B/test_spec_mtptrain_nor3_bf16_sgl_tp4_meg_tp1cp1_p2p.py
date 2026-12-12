"""Qwen3.5-35B-A3B: verify target and trained MTP draft equality after P2P updates without R3."""

import os

from tests.ci.ci_register import register_cuda_ci
from tests.ci.metric_history import register_ci_gate
from tests.e2e.megatron.test_qwen3_5_35B_A3B._common import CaseConfig, execute, prepare

# EP2 exceeds TE's tensor-handle pool during grad clipping (NVIDIA/TransformerEngine#3090)
register_cuda_ci(
    est_time=1400,
    suite="stage-c-8-gpu-h200",
    num_gpus=8,
    labels=["megatron", "qwen35", "weight-update"],
    hardware=["hopper"],
)

register_ci_gate(metric_key="train/grad_norm")
register_ci_gate(metric_key="train/ppo_kl")
register_ci_gate(metric_key="train/train_rollout_logprob_abs_diff")
register_ci_gate(metric_key="train/train_rollout_kl")
register_ci_gate(metric_key="train/mtp_loss")
register_ci_gate(metric_key="train/mtp_loss_depth_1")
register_ci_gate(metric_key="train/mtp_loss_depth_2")
register_ci_gate(metric_key="train/mtp_loss_depth_3")
register_ci_gate(metric_key="rollout/raw_reward")
register_ci_gate(metric_key="perf/actor_train_mfu")

CASE = CaseConfig(
    num_gpus_per_node=4,
    cp_size=1,
    pp_size=1,
    tp_size=1,
    ep_size=4,
    megatron_dispatcher="alltoall",
    colocate=False,
    rollout_num_gpus=4,
    rollout_num_gpus_per_engine=4,
    update_weight_transfer_mode="p2p",
    enable_mtp_training=True,
    use_r3=False,
    # the trainer has no vision weights to sync
    check_weight_update_skip_list=("visual",),
)


if __name__ == "__main__":
    for proxy_var in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        os.environ.pop(proxy_var, None)
    prepare(CASE)
    execute(CASE, wandb_file=__file__)
