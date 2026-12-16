"""Qwen3-4B GRPO on one TPU v7x 2x2x1 host: torchtitan trainer + sglang-torchtpu rollout.

sglang serves the policy on devices 4-7 and the trainer runs on devices 0-3 (scripts/tpu/torchtitan_launch.py).
Run `prepare` once, then `sglang` in its own shell (it stays in the foreground), then `train`; scripts/tpu/README.md
has the setup.

Args:
  --recipe: smoke (3 small rollouts of 32 samples), bench (4 full-size rollouts, no eval), full, epoch (full's
    shapes for one pass over dapo-math-17k), or two_step (2 rollouts and 2 training steps).
  --fully-async: generate the next rollouts while the trainer trains (train_async.py).
  --model-dir / --data-dir: directories holding Qwen3-4B / dapo-math-17k and aime-2024.
  --sglang-port: port of the sglang server `train` connects to.
  --kv-cache-dtype: the engine's KV cache dtype; bfloat16 (default) or fp8_e4m3 for capacity.
  --sglang-env-script: sglang-torchtpu's environment script, sourced before the server starts.
  --slice-port-base: first of the 9 local ports the shared slice uses (8 slice builders, 1 store).
  --compile-cache-dir: keeps the trainer's and the engine's compiled programs across runs; one directory per
    torch_tpu build.
  --no-compile-warmup: compile the first step's programs in step 0 instead of while the engine starts.
  --rollout-fp8 / --train-fp8 / --titan-fp8-recipe: channelwise W8A8 FP8 on sglang and/or the trainer.
  --extra-args: more train.py flags, appended last.
  --opd: on-policy distillation from --opd-teacher (which `opd-teacher` serves TP2 on devices 6-7 while the trainer
    takes 0-1 and the policy engine TP4 2-5), or from an external --opd-teacher-url on another host (keeping 0-3
    trainer and 4-7 policy engine). Pass it to `sglang` and `train`.
  --opd-teacher / --opd-teacher-port / --opd-teacher-url / --opd-teacher-standalone: teacher checkpoint under
    --model-dir (Qwen3-8B), its port, an external scoring URL, or standalone TP8 serving on devices 0-7.
  --async-train: train_async.py, which generates rollout N+1 while training on N (samples one update old).

Examples:
  python scripts/tpu/run_qwen3_4b_torchtitan.py prepare
  python scripts/tpu/run_qwen3_4b_torchtitan.py sglang
  python scripts/tpu/run_qwen3_4b_torchtitan.py train --recipe full

  # on-policy distillation from Qwen3-8B (prepare --opd also downloads it), each command in its own shell
  python scripts/tpu/run_qwen3_4b_torchtitan.py prepare --opd
  python scripts/tpu/run_qwen3_4b_torchtitan.py sglang --opd
  python scripts/tpu/run_qwen3_4b_torchtitan.py opd-teacher
  python scripts/tpu/run_qwen3_4b_torchtitan.py train --recipe smoke --opd
"""

from pathlib import Path

import typer
from scripts.tpu.run_qwen3_5_torchtitan import QWEN35_MODELS
from scripts.tpu.torchtitan_launch import (
    ScriptArgs,
    TitanTpuModel,
    execute_train,
    prepare_model_and_data,
    serve_opd_teacher,
    serve_sglang,
)

from miles.utils.external_utils import command_utils

# a dense 4B fits its fully gathered params and grads
MODEL = TitanTpuModel(
    name="Qwen3-4B",
    titan_model_name="qwen3",
    titan_model_flavor="4B",
    train_args="--titan-fsdp-gather-once ",
    opd_eval_rm_type="math",
)

app = typer.Typer()


@app.command()
@command_utils.dataclass_cli
def sglang(args: ScriptArgs):
    """Serve the policy on devices 4-7 (2-5 with --opd) in the foreground."""
    serve_sglang(args, MODEL)


@app.command()
@command_utils.dataclass_cli
def opd_teacher(args: ScriptArgs):
    """Serve the teacher on devices 6-7 or all eight devices with --opd-teacher-standalone."""
    name = Path(args.opd_teacher).name
    teacher = QWEN35_MODELS.get(name)
    if name.startswith("Qwen3.") and teacher is None:
        raise ValueError(f"Unknown --opd-teacher {name}. Supported hybrid checkpoints: {sorted(QWEN35_MODELS)}")
    serve_opd_teacher(args, teacher)


def _prepare(args: ScriptArgs) -> None:
    if args.opd_teacher_standalone:
        names = [args.opd_teacher]
    elif args.local_opd_teacher:
        names = [MODEL.name, args.opd_teacher]
    else:
        names = [MODEL.name]
    prepare_model_and_data(args, [f"hf download Qwen/{name} --local-dir {args.model_dir}/{name}" for name in names])


@app.command()
@command_utils.dataclass_cli
def prepare(args: ScriptArgs):
    """Download the model and datasets; sglang serves the downloaded checkpoint."""
    _prepare(args)


@app.command()
@command_utils.dataclass_cli
def train(args: ScriptArgs):
    """Prepare as `prepare` does, then train on devices 0-3 (0-1 with --opd) against the sglang server."""
    _prepare(args)
    execute_train(args, MODEL, launcher_file=__file__)


@app.callback()
def _callback() -> None:
    pass


if __name__ == "__main__":
    app()
