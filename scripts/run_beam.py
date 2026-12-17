"""Beam 501B BF16 GRPO on DAPO-Math-17K with AIME25 eval.

Each rollout samples 8 responses per prompt, up to 4K tokens per response.
By default train_async.py overlaps the next rollout with the current update.
TIS and clipping bound the mismatch from the one-update policy lag.

Full training (default) uses 12 x 8 H200 GPUs. Eight nodes train with
TP8/EP8/expert-TP8 and Adam at lr 1e-6. Four nodes host two TP16 SGLang engines.
With --colocate, the eight trainer nodes also host four TP16 engines, which
receive weights over CUDA IPC. The paused trainer spills to node-local NVMe
while the engines generate, and training runs synchronously (train.py).

--train-mode lora uses 4 x 8 H200 GPUs. Two nodes train the adapter with
TP8/EP16/expert-TP1 and two host one TP16 engine. Adam warms up to lr 1e-4 in
10 steps and decays to 1e-5 by step 400. Its state stays on the GPUs.

AIME25 eval prompts carry the training prompts' answer-format instruction
(Answer: \\boxed{...}, see `prepare`), since the grader requires \\boxed{}.

The six-layer LoRA smoke test uses --colocate on one 8-GPU node and lets the backend start Ray.
The full model requires a Ray cluster of the corresponding size, already running or built by
--join-ray-workers, and a Beam HF checkpoint and datasets on shared storage.

Args:
  --train-mode: Train all parameters (full) or a LoRA adapter (lora).
  --lora-rank / --lora-alpha: Adapter rank and alpha (scaling alpha / rank).
  --resume: Continue from the latest full checkpoint or iter_*/adapter in output-dir.
  --num-rollout: Total rollout count, including completed rollouts when resuming.
  --model-id: Hugging Face repository to download during prepare.
  --model-dir: Shared parent of the checkpoint directory, which is named after
      the model-id repository: /root/models/Beam-1.0-501B-A23B by default.
  --data-dir: Parent of dapo-math-17k/ and aime-2025/ (see `prepare`).
  --output-dir: Shared checkpoint root, unchanged across resumes; dumps go to
      output-dir/dumps.
  --megatron-path: Installed compatible Megatron-LM source directory.
  --optimizer-disk-dir: Node-local NVMe scratch, separate from shared checkpoints.
  --global-batch-size: Samples per optimizer step; a divisor of the rollout's
      responses, each used once (default: all of them, one step per rollout).
  --rollout-max-response-len: Maximum generated tokens per response.
  --check-lora-weight-equal: Check adapter checksums after weight updates.
  --reward-model: Use deterministic_random for the partial-model smoke test.
  --enable-eval / --no-enable-eval: AIME25 every five rollouts (default on).
  --async-training / --no-async-training: train_async.py overlap, or synchronous
      train.py; ignored with `--colocate`.
  --colocate: Share trainer GPUs with rollout (full training or six-layer LoRA).
  --join-ray-workers: Start the Ray head at MASTER_ADDR and ssh every host of
      --ray-hostfile into it. Multi-node runs otherwise submit to the existing
      Ray head on this node, unless RAY_ADDRESS names another.
  --use-rollout-routing-replay / --no-use-rollout-routing-replay: Routing replay
      defaults to off for full training and on for LoRA.
  --extra-args: Extra Miles/Megatron/SGLang flags, appended last so they override.

Examples:
  python scripts/run_beam.py prepare --data-dir /data/datasets

  MASTER_ADDR=10.0.0.1 python scripts/run_beam.py train --num-rollout 100 \
      --model-dir /root/models --data-dir /data/datasets \
      --output-dir /root/shared_data/beam-run

  MASTER_ADDR=10.0.0.1 python scripts/run_beam.py train --colocate --num-rollout 100 \
      --model-dir /root/models --data-dir /data/datasets \
      --output-dir /root/shared_data/beam-colocate-run

  MASTER_ADDR=10.0.0.1 python scripts/run_beam.py train --train-mode lora \
      --output-dir /root/shared_data/beam-lora-run
"""

import os
import shlex
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal

import typer

import miles.utils.external_utils.command_utils as U

app = typer.Typer()

NUM_GPUS_PER_NODE = 8
PROMPT_LENGTH = 1024
RESPONSE_LENGTH = 4096
CONTEXT_LENGTH = PROMPT_LENGTH + RESPONSE_LENGTH
EVAL_FILE = "aime-2025/aime-2025-answer-format.jsonl"

NCCL_ENV = {
    "NCCL_CUMEM_ENABLE": "1",
    "NCCL_NVLS_ENABLE": "0",
    # Match SGLang's deterministic tree all-reduce on a fixed channel count.
    "NCCL_ALGO": "allreduce:tree",
    "NCCL_MIN_NCHANNELS": "8",
    "NCCL_MAX_NCHANNELS": "8",
}


@dataclass(frozen=True)
class _Recipe:
    trainer_nodes: int
    rollout_nodes: int
    expert_parallel_size: int
    expert_tensor_parallel_size: int
    learning_rate: float
    rollout_gpus_per_engine: int = 16

    def rollout_gpus(self, *, colocate: bool) -> int:
        return (self.trainer_nodes if colocate else self.rollout_nodes) * NUM_GPUS_PER_NODE


_TrainMode = Literal["full", "lora"]
_RECIPES: dict[_TrainMode, _Recipe] = {
    "full": _Recipe(
        trainer_nodes=8, rollout_nodes=4, expert_parallel_size=8, expert_tensor_parallel_size=8, learning_rate=1e-6
    ),
    # Expert LoRA requires expert-TP 1 (NVIDIA-NeMo/Megatron-Bridge#5635).
    "lora": _Recipe(
        trainer_nodes=2, rollout_nodes=2, expert_parallel_size=16, expert_tensor_parallel_size=1, learning_rate=1e-4
    ),
}
_LORA_6LAYER = replace(
    _RECIPES["lora"], trainer_nodes=1, rollout_nodes=0, expert_parallel_size=8, rollout_gpus_per_engine=8
)


@dataclass
class BeamArgs(U.ExecuteTrainConfig):
    """Model, adapter and batch options shared by Beam math and SWE."""

    run_id: str = field(default_factory=lambda: U.create_run_id())
    resume: bool = False
    num_rollout: int = 100
    model_id: str = "reflection/Beam-1.0-501B-A23B"
    model_dir: str = "/root/models"
    data_dir: str = "/root/datasets"
    megatron_path: str = "/root/Megatron-LM"
    lora_rank: int = 16
    lora_alpha: int = 32
    rollout_batch_size: int = 32
    n_samples_per_prompt: int = 8
    global_batch_size: int = 256
    extra_args: str = ""

    def validate_lora(self) -> None:
        if self.lora_rank < 1 or self.lora_alpha < 1:
            raise ValueError("LoRA rank and alpha must be positive")

    @property
    def hf_checkpoint(self) -> str:
        return f"{self.model_dir}/{self.model_id.rsplit('/', 1)[-1]}"


@dataclass
class ScriptArgs(BeamArgs):
    train_mode: _TrainMode = "full"
    optimizer_disk_dir: str = "/scratch/beam-optimizer"
    save_interval: int | None = 20
    rollout_max_response_len: int = RESPONSE_LENGTH
    check_lora_weight_equal: bool = False
    reward_model: Literal["deterministic_random"] | None = None
    enable_eval: bool = True
    async_training: bool = True
    use_rollout_routing_replay: bool | None = field(
        default=None, metadata={"help": "Defaults to off for full training and on for LoRA."}
    )
    colocate: bool = False
    ray_hostfile: str = "/root/mpi_rack_hostfile"
    join_ray_workers: bool = False

    def __post_init__(self):
        if self.is_6layer and not (self.is_lora and self.colocate):
            raise ValueError("The six-layer Beam recipe requires --train-mode lora --colocate")
        if self.reward_model and self.enable_eval:
            raise ValueError("The deterministic_random reward requires --no-enable-eval")
        if self.is_lora:
            if self.colocate and not self.is_6layer:
                raise ValueError("LoRA on the full Beam model requires separate rollout GPUs")
            self.validate_lora()
        if self.use_rollout_routing_replay is None:
            self.use_rollout_routing_replay = self.is_lora
        if self.global_batch_size < 1 or self.rollout_batch_size * self.n_samples_per_prompt % self.global_batch_size:
            raise ValueError("global-batch-size must divide the rollout's responses so each is used once")

    @property
    def is_lora(self) -> bool:
        return self.train_mode == "lora"

    @property
    def is_6layer(self) -> bool:
        return Path(self.hf_checkpoint).name == "Beam-1.0-501B-A23B-6layer"

    @property
    def context_length(self) -> int:
        return PROMPT_LENGTH + self.rollout_max_response_len

    @property
    def recipe(self) -> _Recipe:
        return _LORA_6LAYER if self.is_6layer else _RECIPES[self.train_mode]


def _flags(group: dict) -> list[str]:
    return [token for key, value in group.items() for token in ("--" + key, str(value))]


def _checkpoint_args(args: ScriptArgs) -> list[str]:
    directory = Path(args.output_dir)
    load = args.hf_checkpoint
    adapter = []
    if args.is_lora:
        # The base always loads from HF. LoRA saves the training state without a Megatron tracker.
        adapters = sorted(directory.glob("iter_*/adapter")) if directory.exists() else []
        if args.resume:
            if not adapters:
                raise ValueError(f"Resume requires an adapter checkpoint (iter_*/adapter) in {directory}")
            adapter = ["--lora-adapter-path", str(adapters[-1])]
        elif adapters:
            raise ValueError(f"{directory} holds adapter checkpoints: pass --resume, or a new output-dir")
    else:
        tracker = directory / "latest_checkpointed_iteration.txt"
        if args.resume:
            if not tracker.is_file():
                raise ValueError("Resume requires an existing Miles checkpoint in output-dir")
            load = args.output_dir
        elif tracker.exists():
            raise ValueError(f"{directory} holds a checkpoint: pass --resume, or a new output-dir")
    values = _flags({"hf-checkpoint": args.hf_checkpoint, "load": load})
    if args.save_interval is not None:
        values += _flags({"save": args.output_dir, "save-interval": args.save_interval})
    return values + ["--ckpt-format", "torch_dist"] + adapter + ["--use-checkpoint-opt-param-scheduler"]


def _lora_args(args: BeamArgs) -> list[str]:
    # Targets come from the Beam entry of the HF LoRA registry.
    return _flags({"lora-rank": args.lora_rank, "lora-alpha": args.lora_alpha, "lora-dropout": 0.0})


def _sampling_args(
    args: BeamArgs, *, context_length: int, response_length: int, temperature: float, seed: int
) -> list[str]:
    return _flags(
        {
            "num-rollout": args.num_rollout,
            "rollout-batch-size": args.rollout_batch_size,
            "n-samples-per-prompt": args.n_samples_per_prompt,
            "global-batch-size": args.global_batch_size,
            "rollout-max-response-len": response_length,
            "rollout-max-prompt-len": context_length - response_length,
            "max-seq-len": context_length,
            "rollout-temperature": temperature,
            "rollout-top-p": 1.0,
            "rollout-top-k": -1,
            "rollout-seed": seed,
        }
    )


def _rollout_args(args: ScriptArgs) -> list[str]:
    values = _flags(
        {
            "prompt-data": f"{args.data_dir}/dapo-math-17k/dapo-math-17k.jsonl",
            "input-key": "prompt",
            "label-key": "label",
        }
    )
    if args.reward_model:
        values += ["--rm-type", args.reward_model]
    else:
        # Boxed integer accuracy plus DAPO's soft overlong penalty.
        values += ["--custom-rm-path", "examples.beam.reward.reward", "--reward-key", "score"]
    values += _sampling_args(
        args,
        context_length=args.context_length,
        response_length=args.rollout_max_response_len,
        temperature=1.0,
        seed=1234,
    )
    values += ["--apply-chat-template", "--rollout-shuffle", "--balance-data"]
    if args.enable_eval:
        values += ["--eval-prompt-data", "aime25", f"{args.data_dir}/{EVAL_FILE}"]
        values += _flags(
            {
                "eval-interval": 5,
                "eval-input-key": "prompt",
                "eval-label-key": "label",
                # Report plain accuracy, without the +/-1 scale and overlong penalty.
                "eval-reward-key": "acc",
                "n-samples-per-eval-prompt": 8,
                "eval-temperature": 1.0,
                "eval-max-response-len": args.rollout_max_response_len,
            }
        )
    return values


def _parallel_args(
    recipe: _Recipe,
    *,
    context_length: int,
    use_rollout_routing_replay: bool,
    colocate: bool = False,
    attention_backend: str = "unfused",
    context_parallel_size: int = 1,
) -> list[str]:
    placement = {
        "actor-num-nodes": recipe.trainer_nodes,
        "actor-num-gpus-per-node": NUM_GPUS_PER_NODE,
        "num-gpus-per-node": NUM_GPUS_PER_NODE,
    }
    if not colocate:
        # --colocate places the engines on the trainer GPUs instead.
        placement["rollout-num-gpus"] = recipe.rollout_gpus(colocate=False)
    values = _flags(
        {
            "train-backend": "megatron",
            "megatron-to-hf-mode": "bridge",
            **placement,
            "rollout-num-gpus-per-engine": recipe.rollout_gpus_per_engine,
            "tensor-model-parallel-size": 8,
            "pipeline-model-parallel-size": 1,
            "expert-model-parallel-size": recipe.expert_parallel_size,
            "expert-tensor-parallel-size": recipe.expert_tensor_parallel_size,
            "context-parallel-size": context_parallel_size,
            "micro-batch-size": 1,
            "qkv-format": "bshd",
            "attention-backend": attention_backend,
            "seq-length": context_length,
            "data-pad-size-multiplier": 1,
            "recompute-granularity": "full",
            "recompute-method": "uniform",
            "recompute-num-layers": 1,
            "moe-token-dispatcher-type": "alltoall",
            "moe-router-bias-update-rate": 0,
            "moe-aux-loss-coeff": 0,
            "attention-dropout": 0.0,
            "hidden-dropout": 0.0,
        }
    )
    if context_parallel_size > 1:
        # Ring P2P does not support Beam's sliding-window attention.
        values += ["--cp-comm-type", "all_gather"]
    if use_rollout_routing_replay:
        values.append("--use-rollout-routing-replay")
    values += ["--bf16", "--sequence-parallel"]
    return values + (["--colocate"] if colocate else [])


def _algorithm_args() -> list[str]:
    values = _flags(
        {
            "advantage-estimator": "grpo",
            "eps-clip": 0.2,
            "eps-clip-high": 0.28,
            "eps-clip-c": 10.0,
            "kl-coef": 0.0,
            "kl-loss-coef": 0.0,
            "entropy-coef": 0.0,
        }
    )
    return values + ["--calculate-per-token-loss", "--use-tis"]


def _optimizer_args(
    *, learning_rate: float, lora: bool, optimizer_disk_dir: str | None = None, colocate: bool = False
) -> list[str]:
    schedule = {"min-lr": learning_rate, "lr-decay-style": "constant"}
    if lora:
        schedule = {
            "min-lr": learning_rate / 10,
            "lr-decay-style": "cosine",
            "lr-warmup-iters": 10,
            "lr-decay-iters": 400,
        }
    values = _flags(
        {
            "optimizer": "adam",
            "lr": learning_rate,
            **schedule,
            "weight-decay": 0.0,
            "adam-beta1": 0.9,
            "adam-beta2": 0.999,
            "adam-eps": 1e-8,
            "clip-grad": 1.0,
        }
    )
    if optimizer_disk_dir is not None:
        # Full math streams FP32 master weights and BF16 moments through node-local NVMe.
        values += _flags(
            {
                "offload-train-disk-dir": optimizer_disk_dir,
                "offload-train-disk-chunk-mb": 256,
                "stream-optimizer-state-moment-dtype": "bf16",
            }
        )
        if colocate:
            values += ["--offload-train-target", "disk"]
    values.append("--use-distributed-optimizer")
    if optimizer_disk_dir is not None:
        values.append("--stream-optimizer-state-to-disk")
    return values + ["--grad-reduce-in-bf16", "--no-gradient-accumulation-fusion"]


def _sglang_args(*, context_length: int, concurrency: int, colocate: bool = False) -> list[str]:
    values = _flags(
        {
            "sglang-dtype": "bfloat16",
            "sglang-attention-backend": "triton",
            "sglang-moe-runner-backend": "triton",
            "sglang-moe-a2a-backend": "none",
            "sglang-ep-size": 1,
            "sglang-pp-size": 1,
            "sglang-context-length": context_length,
            "sglang-chunked-prefill-size": 8192,
            "sglang-max-running-requests": concurrency,
            # Colocated engines leave room for the trainer's resident CUDA state.
            "sglang-mem-fraction-static": 0.7 if colocate else 0.85,
            "update-weight-transfer-mode": "broadcast",
            "update-weight-buffer-size": 268435456,
            "update-weights-interval": 1,
            "seed": 1234,
        }
    )
    return values + ["--sglang-cuda-graph-max-bs-decode", str(concurrency)]


def _debug_args(args: BeamArgs) -> list[str]:
    # Rollout dumps also cover eval (as eval_<id>); train dumps are one file per DP rank.
    return _flags(
        {
            "save-debug-rollout-data": f"{args.output_dir}/dumps/rollout/{{rollout_id}}.pt",
            "save-debug-train-data": f"{args.output_dir}/dumps/train/{{rollout_id}}_{{rank}}.pt",
        }
    )


def _train_args(args: ScriptArgs) -> list[str]:
    recipe = args.recipe
    engines = recipe.rollout_gpus(colocate=args.colocate) // recipe.rollout_gpus_per_engine
    concurrency = args.rollout_batch_size * args.n_samples_per_prompt // engines
    # Keep existing W&B projects when resuming runs from the two original launchers.
    wandb_name = Path(__file__).stem + ("_lora" if args.is_lora else "")
    return (
        _checkpoint_args(args)
        + (_lora_args(args) if args.is_lora else [])
        + (["--check-lora-weight-equal"] if args.is_lora and args.check_lora_weight_equal else [])
        + _rollout_args(args)
        + _parallel_args(
            recipe,
            context_length=args.context_length,
            use_rollout_routing_replay=args.use_rollout_routing_replay,
            colocate=args.colocate,
        )
        + _algorithm_args()
        + _optimizer_args(
            learning_rate=recipe.learning_rate,
            lora=args.is_lora,
            optimizer_disk_dir=None if args.is_lora else args.optimizer_disk_dir,
            colocate=args.colocate,
        )
        + _sglang_args(context_length=args.context_length, concurrency=concurrency, colocate=args.colocate)
        + _debug_args(args)
        + shlex.split(U.get_default_wandb_args(wandb_name, run_id=args.run_id))
        + shlex.split(args.extra_args)
    )


def _prepare(args: ScriptArgs) -> None:
    backend = args.create_backend()
    backend.exec_command_cpu(shlex.join(["hf", "download", args.model_id, "--local-dir", args.hf_checkpoint]))
    backend.hf_download_dataset("zhuzilin/dapo-math-17k", data_dir=args.data_dir)
    if not args.enable_eval:
        return
    backend.hf_download_dataset("zhuzilin/aime-2025", data_dir=args.data_dir)
    backend.exec_command_cpu(
        f"python {U.repo_base_dir}/tools/add_dapo_answer_instruction.py --boxed-preamble "
        f"--src {args.data_dir}/aime-2025/aime-2025.jsonl --dst {args.data_dir}/{EVAL_FILE}"
    )


@app.command()
@U.dataclass_cli
def prepare(args: ScriptArgs):
    """Download the HF checkpoint and the datasets needed for training and evaluation."""
    _prepare(args)


@app.command()
@U.dataclass_cli
def train(args: ScriptArgs):
    """Train with the checkpoint and datasets placed by prepare."""
    _train(args)


@app.command()
@U.dataclass_cli
def full_train(args: ScriptArgs):
    """Download the checkpoint and datasets, then train, in one command."""
    _prepare(args)
    _train(args)


def _train(args: ScriptArgs) -> None:
    num_nodes = args.recipe.trainer_nodes + (0 if args.colocate else args.recipe.rollout_nodes)
    master = os.environ.get("MASTER_ADDR")
    if (num_nodes > 1 or args.join_ray_workers) and not master:
        raise ValueError(f"Set MASTER_ADDR for the {num_nodes}-node Ray cluster")
    train_args = _train_args(args)
    backend = args.create_backend()
    if num_nodes > 1 and not args.join_ray_workers:
        # the cluster is already up: start no Ray here
        os.environ["MILES_SCRIPT_EXTERNAL_RAY"] = "1"  # backend-parity-exempt: the Ray backend reads it here
    backend.execute_train(
        train_args=shlex.join(train_args),
        num_gpus_per_node=NUM_GPUS_PER_NODE,
        megatron_model_type="beam-6layer" if args.is_6layer else "beam",
        train_script="train_async.py" if args.async_training and not args.colocate else "train.py",
        megatron_path=args.megatron_path,
        before_ray_job_submit=(
            (
                lambda: backend.ssh_start_ray_workers(
                    master_addr=master,
                    num_gpus_per_node=NUM_GPUS_PER_NODE,
                    hostfile=args.ray_hostfile,
                    head_host=os.environ.get("MLP_WORKER_0_HOST"),
                )
            )
            if args.join_ray_workers
            else None
        ),
        extra_env_vars=NCCL_ENV.copy(),
    )


if __name__ == "__main__":
    app()
