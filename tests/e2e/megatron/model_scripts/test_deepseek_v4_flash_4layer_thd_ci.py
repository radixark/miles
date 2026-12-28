"""Smoke run of DeepSeek-V4-Flash's rollout indexer replay: the 4-layer RL case on eight GPUs (miles impl).

TP8 with sequence parallelism, EP8, and one sample per THD micro-batch, the only THD packing the replay accepts.
The trainer replays the C4 indexer picks each engine returned, and --ci-test compares them with its own. Short
GSM8K samples have fewer compressed keys than the top-k keeps, so a row replays every key it can see: the run
checks that the trainer reads the rollout's column and rows, not which keys a longer context would select.
"""

import fcntl
import os
from pathlib import Path

if os.getenv("MILES_HARDWARE_PLATFORM") == "rocm":
    from scripts.amd.run_deepseek_v4 import ScriptArgs, _prepare_download, _prepare_single, _prepare_spmd, _train
else:
    from scripts.run_deepseek_v4 import ScriptArgs, _prepare_download, _prepare_single, _prepare_spmd, _train

from tests.ci.ci_register import register_cuda_ci
from tests.ci.metric_history import register_ci_gate

register_cuda_ci(
    est_time=1300,
    suite="stage-c-8-gpu-h200",
    labels=["megatron", "model-scripts", "replay"],
    hardware=["hopper", "blackwell"],
    num_gpus=8,
)

register_ci_gate(metric_key="train/grad_norm")
register_ci_gate(metric_key="train/ppo_kl")
register_ci_gate(metric_key="train/train_rollout_logprob_abs_diff")
register_ci_gate(metric_key="train/train_rollout_kl")
register_ci_gate(metric_key="rollout/raw_reward")
register_ci_gate(metric_key="perf/actor_train_mfu")


def _args() -> ScriptArgs:
    return ScriptArgs.from_env(
        model_name="DeepSeek-V4-Flash-FP8-4layer",
        dsv4_impl="miles",
        task="gsm8k",
        enable_eval=False,
        num_nodes=1,
        num_gpus_per_node=8,
        hardware="H200",
        skip_saving=True,
        use_fault_tolerance=False,
        rollout_batch_size=4,
        n_samples_per_prompt=4,
        extra_args=(
            "--ci-test "
            "--check-weight-update-allow-quant-error "
            "--ci-disable-logprobs-checker "
            "--num-rollout 2 "
            "--qkv-format thd "
            "--use-rollout-indexer-replay "
            # The engine captures this model's indexer top-k only at attention TP 1: DP attention across its 4 GPUs.
            "--sglang-attn-dp-size 4 "
            # The capture keeps a host row for every token slot and C4 layer the checkpoint's config lists.
            "--sglang-max-total-tokens 131072 "
        ),
    )


def prepare(args: ScriptArgs):
    model_dir = Path(args.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    lock_path = model_dir / f".{args.model_name}.ci-prepare.lock"
    with lock_path.open("a", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        _prepare_download(args)
        _prepare_single(args)
        _prepare_spmd(args)
    if args.hf_checkpoint is None:
        args.hf_checkpoint = f"{args.model_local_dir}/{args.model_name}"


def execute(args: ScriptArgs):
    _train(args)


if __name__ == "__main__":
    args = _args()
    prepare(args)
    for proxy_var in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        os.environ.pop(proxy_var, None)
    execute(args)
