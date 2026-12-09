import os

from scripts.run_kimi_k3 import ScriptArgs, _prepare_bf16, _prepare_download, _prepare_torch_dist, _train
from tests.ci.ci_register import register_cuda_ci, register_rocm_ci
from tests.ci.metric_history import register_ci_gate

register_cuda_ci(
    est_time=1000,
    suite="stage-c-8-gpu-h200",
    labels=["megatron", "model-scripts", "lora"],
    hardware=["hopper", "blackwell"],
    num_gpus=8,
    # Ray only until it builds ScriptArgs.from_env: on Kubernetes it starts Ray in the GPU-less driver (#5213).
    cluster_backends=["ray"],
)
register_rocm_ci(
    est_time=400,
    suite="stage-c-8-gpu-mi350",
    labels=["megatron", "model-scripts", "lora"],
)

register_ci_gate(metric_key="train/grad_norm")
register_ci_gate(metric_key="train/ppo_kl")
register_ci_gate(metric_key="train/train_rollout_logprob_abs_diff")
register_ci_gate(metric_key="train/train_rollout_kl")
# deterministic_random scores each sample by a hash bit, so raw_reward is a coin flip over 16
# samples with nothing to regress; track it instead of judging it
register_ci_gate(metric_key="rollout/raw_reward", constraint=None)
register_ci_gate(metric_key="perf/actor_train_mfu")


def _args() -> ScriptArgs:
    return ScriptArgs.from_env(
        model_name="Kimi-K3-4layer-64experts",
        train_mode="lora",
        mode="normal",
        task="gsm8k",
        # the pruned model scores 0 on gsm8k, which zeroes every advantage; a fixed pseudo-random
        # reward keeps the adapter moving so the weight sync carries real deltas
        reward_model="deterministic_random",
        hardware="H200",
        num_nodes=1,
        num_gpus_per_node=8,
        lora_rank=32,
        lora_alpha=64,
        num_rollout=2,
        rollout_batch_size=4,
        n_samples_per_prompt=4,
        global_batch_size=16,
        rollout_max_response_len=256,
        rollout_max_concurrency=16,
        check_lora_weight_equal=True,
        skip_saving=True,
        rollout_bf16=os.getenv("MILES_HARDWARE_PLATFORM") == "rocm",
        extra_args="--ci-test --ci-disable-logprobs-checker --no-enable-sample-ownership-checker ",
    )


def prepare(args: ScriptArgs):
    _prepare_download(args)
    _prepare_bf16(args)
    _prepare_torch_dist(args)


def execute(args: ScriptArgs):
    _train(args)


if __name__ == "__main__":
    args = _args()
    prepare(args)
    for proxy_var in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        os.environ.pop(proxy_var, None)
    execute(args)
