"""GPT-OSS 20B (BF16) GRPO on one TPU v7x 2x2x1 host: torchtitan trainer + sglang-torchtpu rollout.

sglang serves the policy with TP 4 + EP 4 on devices 4-7 and the trainer runs on devices 0-3
(scripts/tpu/torchtitan_launch.py). Start from the pre-dequantized BF16 Hugging Face checkpoint
(`lmsys/gpt-oss-20b-bf16`) so sglang-torchtpu can serve and reload experts in the `gmm_v2` BF16 layout over ICI.
Run `prepare` once, then `sglang` in its own shell (it stays in the foreground), then `train`: sglang reports
healthy only once `train` joins. The one-chip `--true-on-policy` layout cannot run this EP 4 model.
scripts/tpu/README.md describes the environment both expect.

Args:
  --recipe: two_step for two training steps, smoke for a short run, bench, full (default), or epoch.
  --model-dir / --data-dir: directories for the BF16 checkpoint and datasets.
  --sglang-port: port the trainer uses to connect to the rollout server.
  --sglang-env-script: environment script sourced before starting sglang.
  --slice-port-base: first local port used by the shared TPU slice.
  --extra-args: additional train.py flags appended to the recipe.

Examples:
  python scripts/tpu/run_gpt_oss_20b_torchtitan.py prepare
  python scripts/tpu/run_gpt_oss_20b_torchtitan.py sglang
  python scripts/tpu/run_gpt_oss_20b_torchtitan.py train --recipe smoke
"""

import typer
from scripts.tpu.torchtitan_launch import (
    ScriptArgs,
    TitanTpuModel,
    execute_train,
    prepare_model_and_data,
    serve_sglang,
)

from miles.utils.external_utils import command_utils

MODEL = TitanTpuModel(
    is_moe=True,
    name="gpt-oss-20b-bf16",
    titan_model_name="gpt_oss",
    titan_model_flavor="20b",
    sglang_args="--ep-size 4 ",
    # SparseCore ragged_gather_v2 cannot lower GPT-OSS's symbolic EXTEND token dim on TPU
    sglang_env="SGLANG_TPU_FUSED_MOE_SC_GATHER=0 ",
    # ICI sends each engine rank its own experts, so the trainer must know the engine runs one EP rank per device
    train_args="--optimizer-cpu-offload --titan-params-on-device --sglang-ep-size 4 ",
    # GPT-OSS Harmony uses reasoning_effort rather than Qwen's enable_thinking
    chat_template_kwargs='{"reasoning_effort":"low"}',
)

app = typer.Typer()


def _validate_layout(args: ScriptArgs) -> None:
    if args.true_on_policy:
        raise ValueError("--true-on-policy uses TP 1, but GPT-OSS requires EP 4")


@app.command()
@command_utils.dataclass_cli
def sglang(args: ScriptArgs):
    """Serve the policy on devices 4-7 in the foreground."""
    _validate_layout(args)
    serve_sglang(args, MODEL)


def _prepare(args: ScriptArgs) -> None:
    prepare_model_and_data(args, [f"hf download lmsys/{MODEL.name} --local-dir {args.model_dir}/{MODEL.name}"])


@app.command()
@command_utils.dataclass_cli
def prepare(args: ScriptArgs):
    """Download the BF16 model and datasets; sglang serves the downloaded checkpoint."""
    _prepare(args)


@app.command()
@command_utils.dataclass_cli
def train(args: ScriptArgs):
    """Prepare as `prepare` does, then train on devices 0-3 against the sglang server."""
    _validate_layout(args)
    _prepare(args)
    execute_train(args, MODEL, launcher_file=__file__)


@app.callback()
def _callback() -> None:
    pass


if __name__ == "__main__":
    app()
