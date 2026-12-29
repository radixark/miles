"""Qwen3 full SFT on OpenHermes-2.5 with the FSDP backend, single node.

This is the Intel XPU variant for `run_qwen3_sft.py`.
- FSDP instead of Megatron: trains straight from the HF checkpoint, so there is no torch_dist
  conversion and no tensor / sequence / expert parallelism. Attention uses sdpa.
- Pure SFT (`--debug-train-only`): no sglang engine, so every GPU trains.
- Micro-batches are capped at 4096 tokens (the original uses 9216) to fit 24 GB cards.
- Qwen3-4B-Base's fp32 master params, grads and Adam state take ~16 GB per card when sharded
  over 4, which leaves too little of a 24 GB card for activations, so its recipe adds
  `--optimizer-cpu-offload`: they stay in host RAM and the optimizer step runs on the CPU. The
  4 ranks then need ~130 GB of free host RAM. Qwen3-0.6B trains without it.
- `prepare` builds the `messages` parquet from teknium/OpenHermes-2.5.

Args:
  --model-name: Qwen3-4B-Base (default) or Qwen3-0.6B.
  --num-gpus-per-node: GPUs to train on (default: 4).
  --model-dir / --data-dir / --output-dir: Checkpoint, dataset and output directories.
  --extra-args: Extra flags appended to the training command.

Usage:
    python3 scripts/intel/run_qwen3_sft.py
    python3 scripts/intel/run_qwen3_sft.py --model-name Qwen3-0.6B   # quick path check
"""

import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import typer

from miles.utils.external_utils import command_utils

_MODEL_NAMES = Literal["Qwen3-4B-Base", "Qwen3-0.6B"]
SFT_DATA = "openhermes2_5.parquet"

# OpenHermes-2.5 stores ShareGPT-style turns; sft_rollout reads chat `messages`.
_CONVERT_OPENHERMES = """
import json, sys
import pandas as pd
roles = {"system": "system", "human": "user", "gpt": "assistant"}
with open(sys.argv[1]) as f:
    rows = json.load(f)
messages = [[{"role": roles[t["from"]], "content": t["value"]} for t in r["conversations"]] for r in rows]
pd.DataFrame({"messages": messages}).to_parquet(sys.argv[2])
"""


@dataclass(frozen=True)
class _Recipe:
    optimizer_cpu_offload: bool


_RECIPES: dict[str, _Recipe] = {
    "Qwen3-4B-Base": _Recipe(optimizer_cpu_offload=True),
    "Qwen3-0.6B": _Recipe(optimizer_cpu_offload=False),
}


@dataclass
class ScriptArgs(command_utils.ExecuteTrainConfig):
    run_id: str = command_utils.create_run_id()
    model_name: _MODEL_NAMES = "Qwen3-4B-Base"
    num_gpus_per_node: int = 4
    extra_args: str = ""
    data_dir: str = "/root/datasets"
    model_dir: str = "/root/models"

    @property
    def recipe(self) -> _Recipe:
        return _RECIPES[self.model_name]


def prepare(args: ScriptArgs):
    U = args.create_backend()
    U.exec_command_cpu(f"mkdir -p {args.model_dir} {args.data_dir}")
    U.exec_command_cpu(f"hf download Qwen/{args.model_name} --local-dir {args.model_dir}/{args.model_name}")
    if not Path(f"{args.data_dir}/{SFT_DATA}").exists():
        U.hf_download_dataset("teknium/OpenHermes-2.5", data_dir=args.data_dir)
        U.exec_command_cpu(
            f"python3 -c {shlex.quote(_CONVERT_OPENHERMES)} "
            f"{args.data_dir}/OpenHermes-2.5/openhermes2_5.json {args.data_dir}/{SFT_DATA}"
        )


def execute(args: ScriptArgs):
    U = args.create_backend()
    ckpt_args = (
        f"--hf-checkpoint {args.model_dir}/{args.model_name} "
        f"--load {args.output_dir}/checkpoints "
        f"--save {args.output_dir}/checkpoints "
        "--save-interval 1000 "
    )

    sft_args = (
        "--rollout-function-path miles.rollout.sft_rollout.generate_rollout "
        f"--prompt-data {args.data_dir}/{SFT_DATA} "
        "--input-key messages "
        # no --apply-chat-template: sft_rollout renders the raw messages itself, together
        # with the per-token loss mask
        "--rollout-shuffle "
        "--num-epoch 3 "
        "--rollout-batch-size 128 "
        "--global-batch-size 128 "
        "--loss-type sft_loss "
        "--calculate-per-token-loss "
        "--disable-compute-advantages-and-returns "
        # no rollout generation at all, hence no sglang engine
        "--debug-train-only "
    )

    optimizer_args = (
        "--optimizer adam "
        "--lr 1e-5 "
        "--lr-decay-style cosine "
        "--min-lr 1e-6 "
        "--lr-warmup-fraction 0.1 "
        "--weight-decay 0.1 "
        "--adam-beta1 0.9 "
        "--adam-beta2 0.95 "
    )
    if args.recipe.optimizer_cpu_offload:
        optimizer_args += "--optimizer-cpu-offload "

    train_backend_args = "--train-backend fsdp " "--gradient-checkpointing " "--attn-implementation sdpa "

    perf_args = "--use-dynamic-batch-size --max-tokens-per-gpu 4096 "

    misc_args = (
        f"--actor-num-nodes {args.num_nodes} "
        f"--actor-num-gpus-per-node {args.num_gpus_per_node} "
        f"--num-gpus-per-node {args.num_gpus_per_node} "
    )

    U.execute_train(
        train_args=(
            f"{ckpt_args} "
            f"{sft_args} "
            f"{optimizer_args} "
            f"{command_utils.get_default_wandb_args(__file__, run_id=args.run_id)} "
            f"{train_backend_args} "
            f"{perf_args} "
            f"{misc_args} "
            f"{args.extra_args} "
        ),
        num_gpus_per_node=args.num_gpus_per_node,
        megatron_model_type=None,
        train_script="train_async.py",
        extra_env_vars={"MILES_ACCELERATOR": "xpu"},
    )


@command_utils.dataclass_cli
def main(args: ScriptArgs):
    prepare(args)
    execute(args)


if __name__ == "__main__":
    typer.run(main)
