import os

from scripts.run_beam import ScriptArgs, _prepare, _train
from tests.ci.ci_register import register_cuda_ci
from tests.ci.metric_history import register_ci_gate

# Layers 0-2 are dense, 3-5 are MoE. Layer 5 is the first full-attention layer (SSMax without RoPE).
register_cuda_ci(
    est_time=1440,
    suite="stage-c-8-gpu-h200",
    labels=["megatron", "model-scripts", "lora"],
    hardware=["hopper", "blackwell"],
    num_gpus=8,
)

register_ci_gate(metric_key="train/grad_norm")
register_ci_gate(metric_key="train/ppo_kl")
register_ci_gate(metric_key="train/train_rollout_logprob_abs_diff")
register_ci_gate(metric_key="train/train_rollout_kl")
register_ci_gate(metric_key="rollout/raw_reward", constraint=None)
register_ci_gate(metric_key="perf/actor_train_mfu")


def _args() -> ScriptArgs:
    return ScriptArgs.from_env(
        model_id="radixark/Beam-1.0-501B-A23B-6layer",
        train_mode="lora",
        num_nodes=1,
        colocate=True,
        enable_eval=False,
        save_interval=None,
        # The slice rarely solves DAPO. Vary rewards within a group so the second rollout sees a real adapter update.
        reward_model="deterministic_random",
        num_rollout=2,
        rollout_batch_size=4,
        n_samples_per_prompt=4,
        global_batch_size=16,
        rollout_max_response_len=256,
        check_lora_weight_equal=True,
        # LoRA has no sample ownership metadata. Use the Miles router to retain routed experts for replay.
        extra_args="--ci-test --no-enable-sample-ownership-checker --use-miles-router",
    )


def prepare(args: ScriptArgs):
    _prepare(args)


def execute(args: ScriptArgs):
    _train(args)


if __name__ == "__main__":
    args = _args()
    prepare(args)
    for proxy_var in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        os.environ.pop(proxy_var, None)
    execute(args)
