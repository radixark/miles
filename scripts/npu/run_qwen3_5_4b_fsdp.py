"""Qwen3.5-4B GRPO on one Ascend 950DT host: FSDP trainer and external SGLang.

The jobs are separate processes that the launcher pins with the platform visible-devices variable. `--trainer-device` and
`--engine-device` each take one card (`0`) or a comma-separated list (`0,1`). One `sglang` process serves one
card; start one process per engine card. Weights return through the platform's default `broadcast` mode, a HCCL
weight group between the trainer and the engine.

Start Ray first, one slot per trainer card (starting Ray while the engine runs can abort it), then run `prepare`
once (it only checks the local model and dataset, no download when they already exist), then `sglang` in its own
shell (it stays in the foreground), then `train` with `MILES_SCRIPT_EXTERNAL_RAY=1` so it reuses that Ray cluster
instead of restarting it.

Args:
  --model-dir / --model-name: directory holding the local checkpoint and its subdirectory. Default to
    `/mnt/weight/Qwen3.5-4B`, the layout of the 950 host.
  --data-dir: directory holding `dapo-math-17k/dapo-math-17k.jsonl`. Defaults to `/mnt/share/dataset`.
  --trainer-device / --engine-device: physical card ids, written into the platform visible-devices variable.
  --sglang-port: port of the engine `train` connects to.
  --num-rollout: how many rollouts the closed loop runs.
  --save-dir: checkpoint root; defaults to `{--output-dir}/checkpoints`.
  --extra-args: more train.py flags, appended last.

Examples:
  ray start --head --node-ip-address 127.0.0.1 --num-gpus 1 --disable-usage-stats
  python scripts/npu/run_qwen3_5_4b_fsdp.py prepare
  python scripts/npu/run_qwen3_5_4b_fsdp.py sglang --engine-device 1
  MILES_SCRIPT_EXTERNAL_RAY=1 python scripts/npu/run_qwen3_5_4b_fsdp.py train --trainer-device 0
"""

import os
import shlex
import sys
from dataclasses import dataclass
from pathlib import Path

import typer

from miles.utils.external_utils import command_utils

DATASET = "dapo-math-17k"
# NpuPlatform.weight_transfer_modes; broadcast is the only mode this path uses
WEIGHT_TRANSFER_MODE = "broadcast"
# SGLang main gates the weight-update endpoints behind an admin key; the engine and miles' admin
# client both read it from SGLANG_ADMIN_API_KEY, so the launcher exports the same value for both.
ADMIN_API_KEY = os.environ.get("SGLANG_ADMIN_API_KEY", "miles-local-admin")

# Size presets. The smoke recipe is the 2-card plumbing check; 4card/8card are the recommended
# validation runs, and 8card-reference mirrors the CUDA Qwen3-4B recipe (32x8, 8k response).
RECIPES: dict[str, dict[str, object]] = {
    "smoke": {
        "trainer_device": "0",
        "engine_device": "1",
        "num_rollout": 3,
        "rollout_batch_size": 4,
        "n_samples_per_prompt": 4,
        "rollout_max_response_len": 1024,
        "seq_len": 2048,
        "max_tokens_per_gpu": 2048,
        "save_interval": 3,
        "engine_mem_fraction": 0.5,
        "max_running_requests": 4,
    },
    "4card": {
        "trainer_device": "0,1",
        "engine_device": "2,3",
        "num_rollout": 20,
        "rollout_batch_size": 8,
        "n_samples_per_prompt": 8,
        "rollout_max_response_len": 2048,
        "seq_len": 4096,
        "max_tokens_per_gpu": 4096,
        "save_interval": 5,
        "engine_mem_fraction": 0.7,
        "max_running_requests": 8,
    },
    "4card-reference": {
        "trainer_device": "0,1",
        "engine_device": "2,3",
        "num_rollout": 2,
        "rollout_batch_size": 32,
        "n_samples_per_prompt": 8,
        "rollout_max_response_len": 8192,
        "seq_len": 27808,
        "max_tokens_per_gpu": 8192,
        "save_interval": 1,
        "engine_mem_fraction": 0.8,
        "max_running_requests": 128,
    },
    "8card": {
        "trainer_device": "0,1,2,3",
        "engine_device": "4,5,6,7",
        "num_rollout": 50,
        "rollout_batch_size": 16,
        "n_samples_per_prompt": 8,
        "rollout_max_response_len": 4096,
        "seq_len": 8192,
        "max_tokens_per_gpu": 4096,
        "save_interval": 10,
        "engine_mem_fraction": 0.7,
        "max_running_requests": 8,
    },
    "8card-reference": {
        "trainer_device": "0,1,2,3",
        "engine_device": "4,5,6,7",
        "num_rollout": 3000,
        "rollout_batch_size": 32,
        "n_samples_per_prompt": 8,
        "rollout_max_response_len": 8192,
        "seq_len": 8192,
        "max_tokens_per_gpu": 8192,
        "save_interval": 20,
        "engine_mem_fraction": 0.75,
        "max_running_requests": 8,
    },
}


@dataclass
class ScriptArgs(command_utils.ExecuteTrainConfig):
    run_id: str = command_utils.create_run_id()
    model_dir: str = "/mnt/weight"
    model_name: str = "Qwen3.5-4B"
    data_dir: str = "/mnt/share/dataset"
    recipe: str = "smoke"
    # physical cards; the launcher writes them into the platform visible-devices variable for each job
    trainer_device: str | None = None
    engine_device: str | None = None
    sglang_port: int = 31001
    num_rollout: int | None = None
    save_dir: str | None = None
    extra_args: str = ""
    # the engine runs in its own shell; a run must not SIGKILL it, which the backend's default cleanup does
    graceful_ray_stop: bool = True
    # recipe fields; explicit flags override the preset
    rollout_batch_size: int | None = None
    n_samples_per_prompt: int | None = None
    rollout_max_response_len: int | None = None
    seq_len: int | None = None
    max_tokens_per_gpu: int | None = None
    save_interval: int | None = None
    engine_mem_fraction: float | None = None
    max_running_requests: int | None = None

    def __post_init__(self) -> None:
        if self.recipe not in RECIPES:
            raise typer.BadParameter(f"unknown --recipe {self.recipe!r}; choose from {sorted(RECIPES)}")
        for key, value in RECIPES[self.recipe].items():
            if getattr(self, key) is None:
                setattr(self, key, value)
        self.save_dir = self.save_dir or f"{self.output_dir}/checkpoints"

    @property
    def model_path(self) -> str:
        return f"{self.model_dir}/{self.model_name}"

    @property
    def data_path(self) -> str:
        return f"{self.data_dir}/{DATASET}/{DATASET}.jsonl"


def _require(path: str, what: str) -> None:
    if not Path(path).exists():
        raise typer.BadParameter(f"{what} not found: {path}")


def _cards(value: str) -> list[str]:
    cards = [part.strip() for part in value.split(",") if part.strip()]
    if not cards or any(not card.isdigit() for card in cards):
        raise typer.BadParameter(f"expected comma-separated card ids, got {value!r}")
    if len(set(cards)) != len(cards):
        raise typer.BadParameter(f"duplicate card ids in {value!r}")
    return cards


DEVICE_TYPE = "npu"
VISIBLE_DEVICES_ENV = "ASCEND_RT_VISIBLE_DEVICES"
SGLANG_ATTENTION_BACKEND = "ascend"
EXTRA_PROCESS_ENV = {"ASCEND_USE_FIA": "1"}


def _trainer_env(args: ScriptArgs) -> dict[str, str]:
    env = {
        "MILES_ACCELERATOR": DEVICE_TYPE,
        # Ray's GPU slot is synthetic. This mask is the physical cards, in local-rank order.
        VISIBLE_DEVICES_ENV: ",".join(_cards(args.trainer_device)),
        # Ray must not pin CUDA_VISIBLE_DEVICES to one id: that collapses every rank's local id to 0.
        "RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES": "1",
        # skips the launcher's nvidia-smi probe, exactly as the TPU launcher does
        "NCCL_NVLS_ENABLE": "0",
        **EXTRA_PROCESS_ENV,
        "SGLANG_ADMIN_API_KEY": ADMIN_API_KEY,
    }
    # Ray copies only these variables into the job; config parsing hits the HF hub without them
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        if value := os.environ.get(key):
            env[key] = value
    return env


def _dataset_args(args: ScriptArgs) -> str:
    # the rollout executor builds its data source even when the samples come from --load-debug-rollout-data
    return (
        f"--prompt-data {args.data_path} "
        "--input-key prompt "
        "--label-key label "
        "--apply-chat-template "
        """--apply-chat-template-kwargs '{"enable_thinking":false}' """
        "--rollout-shuffle "
    )


def _recipe_args(args: ScriptArgs) -> str:
    return (
        f"--rollout-batch-size {args.rollout_batch_size} "
        f"--n-samples-per-prompt {args.n_samples_per_prompt} "
        f"--rollout-max-response-len {args.rollout_max_response_len} "
        f"--rollout-temperature 1 "
        f"--global-batch-size {args.rollout_batch_size * args.n_samples_per_prompt} "
        "--advantage-estimator grpo "
        "--entropy-coef 0.00 "
        "--eps-clip 0.2 "
        "--eps-clip-high 0.28 "
        "--optimizer adam "
        "--lr 1e-6 "
        "--lr-decay-style constant "
        "--weight-decay 0.1 "
        "--adam-beta1 0.9 "
        "--adam-beta2 0.98 "
    )


def _train_backend_args(args: ScriptArgs) -> str:
    return (
        "--train-backend fsdp "
        "--micro-batch-size 1 "
        "--gradient-checkpointing "
        "--use-dynamic-batch-size "
        f"--max-tokens-per-gpu {args.max_tokens_per_gpu} "
        "--log-probs-backend torch "
        "--distributed-backend hccl "
    )


def _misc_args(args: ScriptArgs) -> str:
    trainer_cards = len(_cards(args.trainer_device))
    return (
        "--actor-num-nodes 1 "
        f"--actor-num-gpus-per-node {trainer_cards} "
        f"--num-gpus-per-node {trainer_cards} "
        f"--save {args.save_dir} "
        f"--save-interval {args.save_interval} "
    )


def _serve_sglang(args: ScriptArgs) -> None:
    """Serve the policy on one engine card in the foreground."""
    cards = _cards(args.engine_device)
    if len(cards) != 1:
        raise typer.BadParameter("sglang serves one card; start one process per engine card")
    os.environ[VISIBLE_DEVICES_ENV] = cards[0]
    os.environ.update(EXTRA_PROCESS_ENV)
    os.environ["SGLANG_ADMIN_API_KEY"] = ADMIN_API_KEY
    argv = [
        sys.executable,
        "-m",
        "sglang.launch_server",
        "--model-path",
        args.model_path,
        "--device",
        DEVICE_TYPE,
        "--attention-backend",
        SGLANG_ATTENTION_BACKEND,
    ]
    argv += [
        "--language-only",
        "--dtype",
        "bfloat16",
        "--mamba-ssm-dtype",
        "bfloat16",
        "--tp-size",
        "1",
        "--mem-fraction-static",
        str(args.engine_mem_fraction),
        "--context-length",
        str(args.seq_len + args.rollout_max_response_len),
        "--max-running-requests",
        str(args.max_running_requests),
        "--host",
        "127.0.0.1",
        "--port",
        str(args.sglang_port),
    ]
    command = " ".join(shlex.quote(part) for part in argv)
    args.create_backend().exec_command_cpu(command)


def _execute(args: ScriptArgs, train_args: str) -> None:
    backend = args.create_backend()
    backend.execute_train(
        train_args=train_args,
        num_gpus_per_node=len(_cards(args.trainer_device)),
        megatron_model_type=None,
        train_script=str(Path(__file__).resolve().parents[2] / "train.py"),
        extra_env_vars=_trainer_env(args),
    )


app = typer.Typer()


@app.command()
@command_utils.dataclass_cli
def prepare(args: ScriptArgs):
    """Check the local checkpoint and dataset; nothing is downloaded when both exist."""
    _require(args.model_path, "model")
    _require(args.data_path, "dataset")
    typer.echo(f"model:   {args.model_path}")
    typer.echo(f"dataset: {args.data_path}")


@app.command()
@command_utils.dataclass_cli
def sglang(args: ScriptArgs):
    """Serve the policy on --engine-device in the foreground."""
    _serve_sglang(args)


@app.command()
@command_utils.dataclass_cli
def train(args: ScriptArgs):
    """Train on --trainer-device against the SGLang server on --engine-device."""
    _require(args.model_path, "model")
    _require(args.data_path, "dataset")
    os.environ.setdefault("NCCL_NVLS_ENABLE", "0")
    engine_cards = _cards(args.engine_device)
    trainer_cards = _cards(args.trainer_device)
    shared_cards = sorted(set(trainer_cards) & set(engine_cards))
    if shared_cards:
        raise typer.BadParameter(f"trainer and engine cards overlap: {','.join(shared_cards)}")
    engine_addrs = " ".join(f"http://127.0.0.1:{args.sglang_port + index}" for index in range(len(engine_cards)))
    train_args = " ".join(
        [
            f"--hf-checkpoint {args.model_path}",
            _dataset_args(args),
            "--rm-type math",
            f"--num-rollout {args.num_rollout}",
            _recipe_args(args),
            _train_backend_args(args),
            f"{command_utils.get_default_wandb_args(__file__, run_id=args.run_id)}",
            f"--rollout-external-engine-addrs {engine_addrs}",
            f"--rollout-num-gpus {len(engine_cards)}",
            "--rollout-num-gpus-per-engine 1",
            f"--update-weight-transfer-mode {WEIGHT_TRANSFER_MODE}",
            _misc_args(args),
            args.extra_args,
        ]
    )
    _execute(args, train_args)


@app.callback()
def _callback() -> None:
    pass


if __name__ == "__main__":
    app()
