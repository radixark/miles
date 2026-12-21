"""Run a pinned, full-width decoder subset through TPU rollout, GRPO and ICI weight transfer.

Set the same `SGLANG_ADMIN_API_KEY` in both shells; run `prepare`, keep `sglang` running, then run `train`.
"""

from dataclasses import dataclass
from shlex import quote
from typing import Literal

import typer
from scripts.tpu.pruned_checkpoints import CHECKPOINTS, checkpoint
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
    def single_file(self) -> bool:
        return CHECKPOINTS[self.model_name].get("single_file", False)

    @property
    def model(self) -> TitanTpuModel:
        repo, revision = checkpoint(self.model_name)
        qwen = self.model_name.startswith("Qwen3.5-")
        suffix = repo.rsplit("/", 1)[-1].removeprefix(f"{self.model_name}-").removesuffix("-TPU")
        # A previous download can leave an index behind even when hf download excludes it.
        layout = "-single" if self.single_file else ""
        return TitanTpuModel(
            name=f"{self.model_name}-{suffix}-{revision[:12]}{layout}",
            titan_model_name="qwen3_5" if qwen else "deepseek_v3",
            titan_model_flavor=self.model_name.removeprefix("Qwen3.5-") if qwen else "671B",
            sglang_args="--ep-size 4 " + (QWEN35_ENGINE_ARGS if qwen else "--attention-backend pallas_tpu_mla "),
            sglang_env=QWEN35_ENGINE_ENV if qwen else "",
            # direct tracer binds MLA's derived KV weights across ICI updates
            compile_tracer="direct" if qwen else "dynamo",
            # stable hash bit gives GRPO signal on pruned outputs
            rollout_args="--rm-type deterministic_random ",
            # EP=4 keeps every 4-layer model comfortably inside v7x 2x2x1 HBM
            train_args="--optimizer-cpu-offload --sglang-ep-size 4 --expert-model-parallel-size 4 ",
        )


def _prepare(args: PrunedArgs) -> None:
    repo, revision = checkpoint(args.model_name)
    path = f"{args.model_dir}/{args.model.name}"
    fp8 = args.model_name.startswith("DeepSeek-")
    src = f"{path}-fp8" if fp8 else path
    commands = [f"hf download {repo} --revision {revision} --local-dir {quote(src)}"]
    if args.single_file:
        # TorchTitan expects a shard number in every indexed filename. model.safetensors has none.
        commands[0] += " --exclude model.safetensors.index.json"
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
