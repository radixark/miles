"""Qwen3.5-35B-A3B: 1 MTP layer + speculative-v2 + R3 + DeepEP on both sides + FP8 rollout.

MTP training is on with one draft layer, so the rollout MTP/draft weights are synced from
training (selector "all" checks target and draft; vision weights are skipped), and R3 is on.
The rollout runs DP attention (attention TP1 x DP4) with EP4 through DeepEP (normal mode for
prefill/extend batches, low-latency for every decode-phase forward) and serves
Qwen/Qwen3.5-35B-A3B-FP8 against bf16 training, so every weight update re-quantizes and the
equality check allows quantization error.
"""

import os

from tests.ci.ci_register import register_cuda_ci
from tests.ci.metric_history import register_ci_gate
from tests.e2e.megatron.test_qwen3_5_35B_A3B._common import CaseConfig, execute, prepare

register_cuda_ci(
    est_time=2200, suite="stage-c-4-gpu-h200", labels=["megatron", "qwen35", "replay"], hardware=["hopper"], num_gpus=4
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
    # tp2/pp1/cp1/ep4: dense DP2 with EP4 folded over TP x DP. TP=4 hits the Qwen3.5
    # attention-output-gate sharding bug.
    num_gpus_per_node=4,
    cp_size=1,
    pp_size=1,
    tp_size=2,
    ep_size=4,
    # One TP4 engine: attention TP1 x DP4, EP4.
    rollout_num_gpus_per_engine=4,
    sglang_attn_dp_size=4,
    sglang_ep_size=4,
    enable_mtp_training=True,
    use_r3=True,
    use_output_store=True,
    use_deepep=True,
    use_fp8_rollout=True,
    # miles has no VLM/vision implementation on the training side, so vision weights are
    # never synced; exclude them from the weight-equality check.
    check_weight_update_skip_list=("visual",),
)


if __name__ == "__main__":
    for proxy_var in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        os.environ.pop(proxy_var, None)
    prepare(CASE)
    execute(CASE, wandb_file=__file__)
