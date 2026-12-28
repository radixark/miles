import os

import numpy as np
import torch

from scripts.run_kimi_k25 import ScriptArgs, _convert_to_bf16, _execute_train, _prepare_download
from tests.ci.ci_register import register_cuda_ci
from tests.ci.metric_history import register_ci_gate


# Smoke test for the Kimi-K2.5 (MoE + MLA, INT4 rollout + BF16 Megatron bridge) training
# script. It runs the 2-layer pruned model on 2 GPUs of a single H200 node and only verifies that
# the training script is functional, not model accuracy.


register_cuda_ci(
    est_time=1000,
    suite="stage-c-2-gpu-h200",
    labels=["megatron", "model-scripts"],
    hardware=["hopper", "blackwell"],
    num_gpus=2,
)

register_ci_gate(metric_key="train/grad_norm")
register_ci_gate(metric_key="train/ppo_kl")
register_ci_gate(metric_key="train/train_rollout_logprob_abs_diff")
register_ci_gate(metric_key="train/train_rollout_kl")
register_ci_gate(metric_key="rollout/raw_reward")
register_ci_gate(metric_key="perf/actor_train_mfu")


def _args() -> ScriptArgs:
    args = ScriptArgs.from_env(
        hardware="H200",
        model_name="Kimi-K2.5-2layer",
        num_nodes=1,
        num_gpus_per_node=2,
        num_rollout=2,
        rollout_batch_size=4,
        n_samples_per_prompt=4,
        global_batch_size=16,
        extra_args=(
            "--ci-test "
            "--ci-disable-logprobs-checker "
            "--skip-actor-forward-only "
            # 384 experts: the rows arrive as zstd-compressed int16.
            "--sglang-routed-experts-encoding zstd "
        ),
    )
    args.extra_args += f"--save-debug-rollout-data {_rollout_dump(args)} "
    return args


def _rollout_dump(args: ScriptArgs) -> str:
    return f"{args.output_dir}/{args.run_id}/rollout_data/{{rollout_id}}.pt"


def prepare(args: ScriptArgs):
    U = args.create_backend()
    U.exec_command_cpu(f"mkdir -p {args.output_dir}")
    _prepare_download(args)
    _convert_to_bf16(args)


def execute(args: ScriptArgs):
    _execute_train(args)
    samples = torch.load(_rollout_dump(args).format(rollout_id=0), weights_only=False)["samples"]
    assert {sample["rollout_routed_experts"].dtype for sample in samples} == {np.dtype(np.int16)}


if __name__ == "__main__":
    args = _args()
    prepare(args)
    for proxy_var in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        os.environ.pop(proxy_var, None)
    execute(args)
