import os

from tests.ci.ci_register import register_cuda_ci, register_rocm_ci
from tests.ci.metric_history import register_ci_gate
from tests.e2e.megatron.test_glm47_flash._common import CaseConfig, execute, prepare

register_cuda_ci(
    est_time=1700,
    suite="stage-c-4-gpu-h200",
    labels=["megatron", "weight-update", "replay"],
    hardware=["hopper", "blackwell"],
    num_gpus=4,
)
register_rocm_ci(est_time=1600, suite="stage-c-4-gpu-mi350", labels=["megatron", "weight-update", "replay"])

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

# NCCL broadcast from a disaggregated CP2 trainer (EP2 folded onto the CP ranks) into one TP2
# engine, with R3, MTP training and EAGLE on. Each train GPU holds the dense part plus half the
# experts, so the response cap and max_tokens_per_gpu keep each CP rank to about 2k tokens.
CASE = CaseConfig(
    use_output_store=True,
    use_deepep=False,
    num_gpus_per_node=2,
    cp_size=2,
    pp_size=1,
    tp_size=1,
    ep_size=2,
    colocate=False,
    rollout_num_gpus=2,
    rollout_num_gpus_per_engine=2,
    update_weight_transfer_mode="broadcast",
    max_tokens_per_gpu=2048,
    rollout_max_response_len=4096,
)


if __name__ == "__main__":
    for proxy_var in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        os.environ.pop(proxy_var, None)
    prepare(CASE)
    execute(CASE, wandb_file=__file__)
