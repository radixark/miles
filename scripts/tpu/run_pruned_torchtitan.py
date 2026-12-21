"""Run a pinned, full-width decoder subset through TPU rollout, GRPO and ICI weight transfer.

Use the Miles TPU image with access to the pinned Hugging Face repositories. Set the same
SGLANG_ADMIN_API_KEY in both shells. Run prepare once, then keep sglang running while train runs
in the other shell.

Args:
    --model-name: Policy to prepare, serve and train. Defaults to Qwen3.5-35B-A3B.
    --recipe: Use two_step for PR validation or smoke for the three-rollout nightly check.
    --model-dir: Local directory shared by all three commands for model weights.
    --data-dir: Local directory for the math datasets.

Example:
    python -m scripts.tpu.run_pruned_torchtitan prepare --model-name Qwen3.5-35B-A3B
    python -m scripts.tpu.run_pruned_torchtitan sglang --model-name Qwen3.5-35B-A3B --recipe two_step
    python -m scripts.tpu.run_pruned_torchtitan train --model-name Qwen3.5-35B-A3B --recipe two_step
"""

from dataclasses import dataclass
from shlex import quote
from typing import Literal

import typer
from scripts.tpu.pruned_checkpoints import checkpoint
from scripts.tpu.torchtitan_launch import (
    QWEN35_ENGINE_ARGS,
    QWEN35_ENGINE_ENV,
    ScriptArgs,
    TitanTpuModel,
    execute_train,
    prepare_model_and_data,
    serve_sglang,
)

from miles.utils.external_utils import command_utils

Policy = Literal["Qwen3.5-35B-A3B", "Qwen3.5-122B-A10B", "Qwen3.5-397B-A17B", "DeepSeek-V3.1", "DeepSeek-R1-0528"]


@dataclass
class PrunedArgs(ScriptArgs):
    model_name: Policy = "Qwen3.5-35B-A3B"
    recipe: Literal["two_step", "smoke"] = "two_step"

    @property
    def model(self) -> TitanTpuModel:
        _, revision = checkpoint(self.model_name)
        qwen = self.model_name.startswith("Qwen3.5-")
        return TitanTpuModel(
            name=f"{self.model_name}-2layer-{revision[:12]}",
            titan_model_name="pruned",
            titan_model_flavor=self.model_name.removeprefix("Qwen3.5-") if qwen else "671B",
            sglang_args="--ep-size 4 " + (QWEN35_ENGINE_ARGS if qwen else "--attention-backend pallas_tpu_mla "),
            sglang_env=QWEN35_ENGINE_ENV if qwen else "",
            # The direct tracer binds MLA's derived KV weights across ICI updates.
            compile_tracer="direct" if qwen else "dynamo",
            # A pruned policy rarely solves math. A stable reward bit per output gives GRPO varying advantages.
            rollout_args="--rm-type deterministic_random ",
            # Shard large expert banks to bound reshapes and FP32 reductions (96.45 GiB for V3/R1 without EP).
            train_args="--optimizer-cpu-offload --sglang-ep-size 4 "
            + ("" if self.model_name == "Qwen3.5-35B-A3B" else "--expert-model-parallel-size 4 "),
        )


def _prepare(args: PrunedArgs) -> None:
    repo, revision = checkpoint(args.model_name)
    path = f"{args.model_dir}/{args.model.name}"
    fp8 = args.model_name.startswith("DeepSeek-")
    src = f"{path}-fp8" if fp8 else path
    commands = [f"hf download {repo} --revision {revision} --local-dir {quote(src)}"]
    if fp8:
        commands.append(
            f"python3 -m tools.fp8_cast_bf16 --input-fp8-hf-path {quote(src)} --output-bf16-hf-path {quote(path)} "
            "--device cpu --strip-quant-config --strip-auto-map"
        )
    prepare_model_and_data(args, commands)


app = typer.Typer()


@app.command()
@command_utils.dataclass_cli
def prepare(args: PrunedArgs):
    """Fetch the pinned snapshot and data before starting the engine."""
    _prepare(args)


@app.command()
@command_utils.dataclass_cli
def sglang(args: PrunedArgs):
    """Serve the same reduced checkpoint as the trainer."""
    serve_sglang(args, args.model)


@app.command()
@command_utils.dataclass_cli
def train(args: PrunedArgs):
    """Train against the live engine and send updated weights between rollouts."""
    _prepare(args)
    execute_train(args, args.model, launcher_file=__file__)


if __name__ == "__main__":
    app()
