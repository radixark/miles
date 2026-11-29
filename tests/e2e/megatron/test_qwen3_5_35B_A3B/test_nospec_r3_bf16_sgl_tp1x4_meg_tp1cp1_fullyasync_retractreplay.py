"""Qwen3.5-35B-A3B fully-async rollout with R3, retract pauses and routed-experts replay on retraction.

4 train GPUs (TP1, DP4, EP4) + four TP1 engines, no DeepEP and no speculative decoding (the replay
rejects TP > 1, DP attention and speculative decoding). Each weight update retracts the in-flight
requests; their re-prefills replay the routed experts captured before the retraction, so R3 replays
the experts the tokens were sampled with.
"""

import os

from tests.ci.ci_register import register_cuda_ci
from tests.ci.metric_history import register_ci_gate
from tests.e2e.megatron.test_qwen3_5_35B_A3B._common import CaseConfig, execute, prepare

# 8x H200 for the same reason as the DP-attention fully-async case: EP must stay >= 4 on the
# training side. est_time is an upper bound until a /rerun-test run measures it.
register_cuda_ci(
    est_time=2400,
    suite="stage-c-8-gpu-h200",
    labels=["megatron", "qwen35", "weight-update", "fully-async", "replay"],
    hardware=["hopper", "blackwell"],
    num_gpus=8,
)

register_ci_gate(metric_key="train/grad_norm")
register_ci_gate(metric_key="train/ppo_kl")
register_ci_gate(metric_key="train/train_rollout_logprob_abs_diff")
register_ci_gate(metric_key="train/train_rollout_kl")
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
    rollout_num_gpus_per_engine=1,
    fully_async=True,
    use_spec=False,
    enable_mtp_training=False,
    use_r3=True,
    # miles has no VLM/vision implementation on the training side, so vision weights are
    # never synced; exclude them from the weight-equality check.
    check_weight_update_skip_list=("visual",),
    # The replay needs a MoE runner whose routing runs in select_experts.
    extra_args=(
        "--pause-generation-mode retract "
        "--sglang-enable-replay-routed-experts-on-retraction "
        "--sglang-moe-runner-backend triton "
    ),
)


if __name__ == "__main__":
    for proxy_var in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        os.environ.pop(proxy_var, None)
    prepare(CASE)
    execute(CASE, wandb_file=__file__)
