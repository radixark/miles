"""Partial-model LoRA CI for Kimi-K3.1 (layers 0-3, first 64 experts) with R3 and rollout indexer replay.

dapo-math with 4096-token responses runs most samples past the 2048-key DSA top-k; rollout and trainer
share BF16 experts and KV, and R3 plus indexer replay pin the discrete selections.
"""

import os

from scripts.run_kimi_k3 import ScriptArgs, _prepare_bf16, _prepare_download, _prepare_torch_dist, _train
from tests.ci.ci_register import register_cuda_ci
from tests.ci.metric_history import register_ci_gate

register_cuda_ci(
    est_time=1000,
    suite="stage-c-8-gpu-h200",
    labels=["megatron", "model-scripts", "lora"],
    hardware=["hopper"],
    num_gpus=8,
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
        model_name="Kimi-K3.1-4layer-64experts",
        train_mode="lora",
        mode="normal",
        task="dapo-math",
        # the pruned model scores 0 on dapo-math, which zeroes every advantage; a fixed pseudo-random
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
        rollout_max_response_len=4096,
        rollout_max_concurrency=16,
        max_tokens_per_gpu=8192,
        check_lora_weight_equal=True,
        skip_saving=True,
        rollout_bf16=True,
        # SGLang sizes its top-k capture host buffers by KV capacity, which the 4-layer model's tiny KV puts
        # near 200 GB per rank; cap it so eight ranks fit in host memory
        sglang_max_total_tokens=131072,
        # SGLang's FP8 indexer and the trainer's BF16 one share 99.4% of the top-k past 2048 keys, but in some
        # micro-batches up to 6% of tokens fall below the check's 80% per-token overlap; a broken capture fails ~36%
        extra_env_vars="MILES_TEST_R3_THRESHOLD=0.1",
        extra_args=(
            "--ci-test --ci-disable-logprobs-checker --no-enable-sample-ownership-checker "
            "--sglang-kv-cache-dtype bfloat16 --use-rollout-routing-replay --use-rollout-indexer-replay "
        ),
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
