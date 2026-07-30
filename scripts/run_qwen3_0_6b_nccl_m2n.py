"""Exercise two Qwen3-0.6B refits on one four-GPU node with Megatron PP2 and SGLang TP2.

Prepare the BF16 and torch_dist checkpoints and dapo-math-17k as in examples/nccl_m2n.

Args:
    model_dir: Parent of Qwen3-0.6B and Qwen3-0.6B_torch_dist.
    data_dir: Parent of dapo-math-17k.
    prompt_data: Optional JSONL file with prompt and label fields.
    update_weight_transfer_mode: Use broadcast to measure a baseline.
    m2n_pp_concurrency: Number of trainer stages to transfer in one wave.

Example on an existing Ray cluster:
    MILES_SCRIPT_EXTERNAL_RAY=1 python scripts/run_qwen3_0_6b_nccl_m2n.py --m2n-pp-concurrency 1
"""

import shlex
from dataclasses import dataclass
from typing import Literal

import typer

from miles.utils.external_utils import command_utils


@dataclass
class ScriptArgs(command_utils.ExecuteTrainConfig):
    model_dir: str = "/root/models"
    data_dir: str = "/root/datasets"
    megatron_path: str = "/root/Megatron-LM"
    prompt_data: str | None = None
    update_weight_transfer_mode: Literal["nccl-m2n", "broadcast"] = "nccl-m2n"
    m2n_pp_concurrency: int = 2
    graceful_ray_stop: bool = True
    extra_args: str = ""

    def __post_init__(self):
        if self.prompt_data is None:
            self.prompt_data = f"{self.data_dir}/dapo-math-17k/dapo-math-17k.jsonl"


def execute(args: ScriptArgs):
    model_path = f"{args.model_dir}/Qwen3-0.6B"
    ckpt_args = (
        f"--hf-checkpoint {shlex.quote(model_path)} --load {shlex.quote(model_path + '_torch_dist')} "
        "--no-load-optim --no-load-rng --finetune --bf16"
    )
    parallel_args = (
        "--train-backend megatron --actor-num-nodes 1 --actor-num-gpus-per-node 2 "
        "--num-gpus-per-node 4 --rollout-num-gpus 2 --rollout-num-gpus-per-engine 2 "
        "--tensor-model-parallel-size 1 --pipeline-model-parallel-size 2 "
        "--context-parallel-size 1 --expert-model-parallel-size 1 --expert-tensor-parallel-size 1"
    )
    transfer_args = f"--update-weight-transfer-mode {args.update_weight_transfer_mode} --check-weight-update-equal"
    if args.update_weight_transfer_mode == "nccl-m2n":
        transfer_args += f" --m2n-pp-concurrency {args.m2n_pp_concurrency}"
    rollout_args = (
        f"--prompt-data {shlex.quote(args.prompt_data)} --input-key prompt --label-key label "
        """--apply-chat-template --apply-chat-template-kwargs '{"enable_thinking":false}' """
        "--rm-type math --num-rollout 2 --rollout-batch-size 4 --n-samples-per-prompt 2 "
        "--rollout-max-response-len 256 --rollout-temperature 1 --global-batch-size 8 --micro-batch-size 1 "
        "--sglang-mem-fraction-static 0.5"
    )
    grpo_args = "--advantage-estimator grpo --entropy-coef 0 --eps-clip 0.2 --eps-clip-high 0.28"
    optimizer_args = "--optimizer adam --lr 1e-6 --lr-decay-style constant --weight-decay 0.1"
    perf_args = (
        "--attention-dropout 0 --hidden-dropout 0 --attention-backend flash "
        "--accumulate-allreduce-grads-in-fp32 --attention-softmax-in-fp32"
    )
    args.create_backend().execute_train(
        train_args=(
            f"{parallel_args} {ckpt_args} {transfer_args} {rollout_args} "
            f"{grpo_args} {optimizer_args} {perf_args} {args.extra_args}"
        ).strip(),
        num_gpus_per_node=4,
        megatron_model_type="qwen3-0.6B",
        megatron_path=args.megatron_path,
    )


@command_utils.dataclass_cli
def main(args: ScriptArgs):
    execute(args)


if __name__ == "__main__":
    typer.run(main)
