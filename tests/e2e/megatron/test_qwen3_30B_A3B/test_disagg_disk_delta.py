import os

from tests.ci.ci_register import register_cuda_ci
from tests.ci.metric_history import register_ci_gate
from tests.e2e.megatron.test_qwen3_30B_A3B._common import CaseConfig, execute, prepare

register_cuda_ci(
    est_time=1500,
    suite="stage-c-4-gpu-h200",
    labels=["megatron", "weight-update"],
    hardware=["hopper", "blackwell"],
    num_gpus=4,
)

register_ci_gate(metric_key="train/grad_norm")
register_ci_gate(metric_key="train/ppo_kl")
register_ci_gate(metric_key="train/train_rollout_logprob_abs_diff")
register_ci_gate(metric_key="train/train_rollout_kl")
register_ci_gate(metric_key="rollout/raw_reward")
register_ci_gate(metric_key="perf/actor_train_mfu")

CASE = CaseConfig(
    use_deepep=False,
    use_fp8_rollout=False,
    use_int4_rollout=False,
    use_bridge=False,
    use_r3=False,
    # 2 train + 2 rollout: EP2 leaves half the routed experts on each trainer rank, so both ranks publish a
    # delta file and each of the two engines pulls the pair.
    num_gpus_per_node=2,
    cp_size=1,
    pp_size=1,
    tp_size=1,
    ep_size=2,
    colocate=False,
    rollout_num_gpus=2,
    rollout_num_gpus_per_engine=1,
    update_weight_transfer_mode="disk-delta",
    extra_args=(
        "--update-weight-disk-dir /root/delta-updates-moe "
        "--update-weight-local-checkpoint-dir /root/delta-local-ckpt-moe "
        # the only CI run where trainer ranks publish the routed experts they hold; check it against a reload
        "--check-weight-update-replay-dir /root/delta-replay-check-moe "
        # with no entropy term the first steps train with zero loss, so every delta would be empty
        "--entropy-coef 0.01 "
    ),
)


if __name__ == "__main__":
    for proxy_var in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        os.environ.pop(proxy_var, None)
    prepare(CASE, need_fp8=CASE.use_fp8_rollout, need_int4=CASE.use_int4_rollout, all_bridge=CASE.use_bridge)
    execute(CASE, wandb_file=__file__)
