"""Beam 501B GRPO on software-engineering tasks through a shared OpenEnv Docker server.

Each episode is one task: the agent runs bash commands in the task's container
through OpenEnv, and the task's tests score the final patch 0 or 1. Fully
asynchronous generation keeps --sandbox-concurrency episodes active; a batch is
--rollout-batch-size task groups of --n-samples-per-prompt trajectories whose
rewards differ, and takes one optimizer step. Held-out tasks are evaluated
before training and every --eval-interval updates.

Full parameter (default): 12 x 8 GPUs, 64 trainers (TP8/EP8/expert-TP8) and four
TP8 SGLang engines. --lora: 6 x 8 H200, 16 trainers (TP8/EP16/expert-TP1) and two
TP16 engines, lr warming up over 10 updates and decaying (cosine) to a tenth by
update 400.

Requires a running Ray cluster of --num-nodes nodes, a Beam HF checkpoint, the
prepared task records and a shared OpenEnv server every rollout worker reaches.
README.md covers preparation, SETUP.md the server.

Args:
  --lora: Train a LoRA adapter on the 6-node topology.
  --resume: Load the latest checkpoint and rollout state from output-dir/checkpoints
      (full parameter only).
  --model-id / --model-dir: The Beam HF checkpoint, tokenizer included, is read
      from the directory under model-dir named after the model-id repository:
      /root/models/Beam-1.0-501B-A23B by default, where scripts/run_beam.py
      prepare puts it.
  --prompt-data / --eval-prompt-data: Training and held-out task records (jsonl);
      empty for train.jsonl and heldout.jsonl of beam-swe/mypy-full245 under
      --data-dir.
  --split-json: Frozen split the agent checks every task against; empty for
      data/mypy-full-split.json. The same path must exist on every rollout worker.
  --openenv-env-url: Shared OpenEnv server, as the rollout workers reach it.
  --openenv-max-turns / --openenv-message-timeout-s: Model turns per episode and
      seconds to wait for one OpenEnv reply.
  --sandbox-concurrency: Episodes in flight, also the engines' request limit.
  --context-length / --response-length: Tokens per trajectory and per model turn.
  --skip-evaluation / --eval-before-train: Turn off evaluation, or only the one
      before training.
  --checkpoint-interval: Updates between saves under output-dir/checkpoints; 0 saves nothing.
  --save-debug-data: Rollout, train and event dumps under output-dir.
  --extra-args: Extra Miles/Megatron/SGLang flags, appended last so they override.

Example:
  MASTER_ADDR=10.0.0.1 python examples/experimental/beam_swe/run_beam_swe.py train \
      --model-dir /root/models --prompt-data /data/swe/train.jsonl \
      --eval-prompt-data /data/swe/heldout.jsonl \
      --openenv-env-url http://env-host:8003 --output-dir /data/swe/run
"""

import os
import shlex
from dataclasses import dataclass, field
from pathlib import Path

import typer

import miles.utils.external_utils.command_utils as U

app = typer.Typer()

NUM_GPUS_PER_NODE = 8
ROLLOUT = "examples.experimental.beam_swe.rollout"
MYPY_RECORDS = "beam-swe/mypy-full245"


@dataclass
class ScriptArgs(U.ExecuteTrainConfig):
    run_id: str = field(default_factory=U.create_run_id)
    resume: bool = False
    model_id: str = "reflection/Beam-1.0-501B-A23B"
    model_dir: str = "/root/models"
    data_dir: str = "/root/datasets"
    megatron_path: str = "/root/Megatron-LM"
    num_nodes: int | None = None
    trainer_nodes: int | None = None
    lora: bool = False
    lora_rank: int = 16
    lora_alpha: int = 32
    num_rollout: int = 500
    rollout_batch_size: int = 8
    n_samples_per_prompt: int = 8
    global_batch_size: int = 64
    max_weight_staleness: int = 4
    prompt_data: str = ""
    eval_prompt_data: str = ""
    split_json: str = ""
    openenv_env_url: str = "http://127.0.0.1:8004"
    openenv_message_timeout_s: int = 2100
    openenv_max_turns: int = 40
    sandbox_concurrency: int = 64
    context_length: int = 65536
    response_length: int = 16000
    learning_rate: float | None = None
    context_parallel_size: int = 1
    attention_backend: str = "flash"
    eval_interval: int = 5
    skip_evaluation: bool = False
    eval_before_train: bool = True
    eval_samples_per_prompt: int = 8
    checkpoint_interval: int = 5
    save_debug_data: bool = True
    rollout_temperature: float = 0.7
    rollout_seed: int = 42
    use_rollout_routing_replay: bool = False
    extra_args: str = ""

    def __post_init__(self):
        if self.openenv_message_timeout_s < 1:
            raise ValueError("OpenEnv message timeout must be positive")
        if self.num_nodes is None:
            self.num_nodes = 6 if self.lora else 12
        if self.trainer_nodes is None:
            self.trainer_nodes = 2 if self.lora else 8
        if self.learning_rate is None:
            self.learning_rate = 1e-4 if self.lora else 2e-6
        if self.lora:
            if (self.num_nodes, self.trainer_nodes) != (6, 2):
                raise ValueError("LoRA requires six nodes: two trainers and four inference nodes")
            if self.lora_rank < 1 or self.lora_alpha < 1:
                raise ValueError("LoRA rank and alpha must be positive")
            if self.resume:
                raise ValueError("SWE LoRA resume is not supported; use a new output directory")
            if self.context_parallel_size != 1:
                raise ValueError("This LoRA topology requires context parallel size one")
        if self.sandbox_concurrency < 1 or self.openenv_max_turns < 1:
            raise ValueError("Concurrency and turn limits must be positive")
        if not self.lora and (self.trainer_nodes not in (8, 16) or self.num_nodes - self.trainer_nodes not in (4, 8)):
            raise ValueError("Use 8 or 16 trainer nodes and 4 or 8 inference nodes")
        if self.n_samples_per_prompt not in (4, 8):
            raise ValueError("Use four or eight trajectories per task")
        if not 1 <= self.num_rollout <= 500 or not 1 <= self.rollout_batch_size <= 20:
            raise ValueError("Use 1–500 rollout batches with 1–20 tasks per batch")
        if self.global_batch_size != self.rollout_batch_size * self.n_samples_per_prompt:
            raise ValueError("Use one global batch per rollout")
        if self.eval_interval < 1 or self.eval_samples_per_prompt < 1:
            raise ValueError("Evaluation interval and samples per prompt must be positive")
        if self.max_weight_staleness < 0:
            raise ValueError("max-weight-staleness must be nonnegative")
        if self.sandbox_concurrency < self.n_samples_per_prompt:
            raise ValueError("Concurrency must accommodate at least one trajectory group")
        if self.checkpoint_interval < 0:
            raise ValueError("checkpoint-interval must be nonnegative")
        if self.skip_evaluation and self.eval_before_train:
            raise ValueError("Initial evaluation requires evaluation to be enabled")
        if self.skip_evaluation and self.eval_prompt_data:
            raise ValueError("Do not provide evaluation data when evaluation is disabled")
        if not self.skip_evaluation and not self.eval_prompt_data and self.split_json:
            raise ValueError("Custom splits require explicit evaluation data or disabled evaluation")
        if not self.prompt_data and self.split_json:
            raise ValueError("Custom splits require explicit training data")
        if not self.prompt_data:
            self.prompt_data = f"{self.data_dir}/{MYPY_RECORDS}/train.jsonl"
        if not self.skip_evaluation and not self.eval_prompt_data:
            self.eval_prompt_data = f"{self.data_dir}/{MYPY_RECORDS}/heldout.jsonl"
        if self.context_parallel_size not in (1, 2):
            raise ValueError("SWE supports context parallel sizes one and two")
        if self.attention_backend not in ("unfused", "flash"):
            raise ValueError("SWE attention backend must be unfused or flash")
        if self.context_parallel_size > 1 and self.attention_backend != "flash":
            raise ValueError("SWE context parallelism requires flash attention")
        if self.learning_rate <= 0:
            raise ValueError("Learning rate must be positive")
        if not 1 <= self.response_length < self.context_length:
            raise ValueError("Response length must be positive and smaller than context length")
        if self.context_length < 4096:
            raise ValueError("SWE context length must be at least 4096")

    @property
    def hf_checkpoint(self) -> str:
        return f"{self.model_dir}/{self.model_id.rsplit('/', 1)[-1]}"

    @property
    def checkpoint_dir(self) -> Path:
        return Path(self.output_dir) / "checkpoints"


def _flags(group: dict) -> list[str]:
    return [token for key, value in group.items() for token in ("--" + key, str(value))]


def _checkpoint_args(args: ScriptArgs) -> list[str]:
    values = _flags(
        {
            "hf-checkpoint": args.hf_checkpoint,
            "load": args.checkpoint_dir if args.resume else args.hf_checkpoint,
            "ckpt-format": "torch_dist",
        }
    )
    values.append("--use-checkpoint-opt-param-scheduler")
    if args.checkpoint_interval:
        values += _flags({"save": args.checkpoint_dir, "save-interval": args.checkpoint_interval})
    return values


def _rollout_args(args: ScriptArgs) -> list[str]:
    values = _flags(
        {
            "prompt-data": args.prompt_data,
            "input-key": "prompt",
            "metadata-key": "metadata",
            "num-rollout": args.num_rollout,
            "rollout-batch-size": args.rollout_batch_size,
            "n-samples-per-prompt": args.n_samples_per_prompt,
            "global-batch-size": args.global_batch_size,
            "rollout-max-response-len": args.response_length,
            "rollout-max-prompt-len": args.context_length - args.response_length,
            "max-seq-len": args.context_length,
            "rollout-temperature": args.rollout_temperature,
            "rollout-top-p": 1.0,
            "rollout-top-k": -1,
            "rollout-seed": args.rollout_seed,
        }
    )
    return values + ["--rollout-shuffle", "--balance-data"]


def _agent_args(args: ScriptArgs) -> list[str]:
    values = _flags(
        {
            "custom-generate-function-path": f"{ROLLOUT}.generate.generate",
            "custom-agent-function-path": f"{ROLLOUT}.openenv_agent.run",
            # infrastructure failures stay unscored instead of becoming reward 0
            "custom-rm-path": f"{ROLLOUT}.agent.reward",
            # a group whose trajectories all score the same carries no GRPO advantage
            "dynamic-sampling-filter-path": "miles.rollout.filter_hub.common_filters.apply_reward_nonzero_std_filter",
            "tito-model": "default",
            "session-server-workers": 1,
            "async-max-concurrent-samples": args.sandbox_concurrency,
            "max-weight-staleness": args.max_weight_staleness,
            "pause-generation-mode": "retract",
        }
    )
    return values + ["--use-session-server", "--fully-async"]


def _eval_args(args: ScriptArgs) -> list[str]:
    if args.skip_evaluation:
        return []
    values = ["--eval-prompt-data", "swe-post-update", args.eval_prompt_data]
    values += _flags(
        {
            "eval-interval": args.eval_interval,
            "eval-input-key": "prompt",
            "n-samples-per-eval-prompt": args.eval_samples_per_prompt,
            "eval-max-response-len": args.response_length,
            "swe-eval-max-retries": 2,
        }
    )
    return values + ([] if args.eval_before_train else ["--skip-eval-before-train"])


def _parallel_args(args: ScriptArgs) -> list[str]:
    values = _flags(
        {
            "train-backend": "megatron",
            "megatron-to-hf-mode": "bridge",
            "actor-num-nodes": args.trainer_nodes,
            "actor-num-gpus-per-node": NUM_GPUS_PER_NODE,
            "num-gpus-per-node": NUM_GPUS_PER_NODE,
            "rollout-num-gpus": (args.num_nodes - args.trainer_nodes) * NUM_GPUS_PER_NODE,
            "rollout-num-gpus-per-engine": 16 if args.lora else 8,
            "tensor-model-parallel-size": 8,
            "pipeline-model-parallel-size": 1,
            # expert LoRA needs expert-TP 1, so the experts shard over all 16 trainers by EP
            "expert-model-parallel-size": 16 if args.lora else 8,
            "expert-tensor-parallel-size": 1 if args.lora else 8,
            "context-parallel-size": args.context_parallel_size,
            "micro-batch-size": 1,
            "qkv-format": "bshd",
            "attention-backend": args.attention_backend,
            "seq-length": args.context_length,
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
    if args.context_parallel_size > 1:
        # ring p2p does not support Beam's sliding-window attention
        values += ["--cp-comm-type", "all_gather"]
    if args.use_rollout_routing_replay:
        values.append("--use-rollout-routing-replay")
    return values + ["--bf16", "--sequence-parallel"]


def _algorithm_args(args: ScriptArgs) -> list[str]:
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


def _optimizer_args(args: ScriptArgs) -> list[str]:
    schedule = {"min-lr": args.learning_rate, "lr-decay-style": "constant"}
    if args.lora:
        schedule = {
            "min-lr": args.learning_rate / 10,
            "lr-decay-style": "cosine",
            "lr-warmup-iters": 10,
            "lr-decay-iters": 400,
        }
    values = _flags(
        {
            "optimizer": "adam",
            "lr": args.learning_rate,
            **schedule,
            "weight-decay": 0.0,
            "adam-beta1": 0.9,
            "adam-beta2": 0.999,
            "adam-eps": 1e-8,
            "clip-grad": 1.0,
        }
    )
    # the optimizer state stays on the GPUs: the NVMe-streamed optimizer of scripts/run_beam.py is not used here
    return values + ["--use-distributed-optimizer", "--grad-reduce-in-bf16", "--no-gradient-accumulation-fusion"]


def _lora_args(args: ScriptArgs) -> list[str]:
    if not args.lora:
        return []
    return _flags({"lora-rank": args.lora_rank, "lora-alpha": args.lora_alpha, "lora-dropout": 0.0})


def _sglang_args(args: ScriptArgs) -> list[str]:
    values = _flags(
        {
            "sglang-dtype": "bfloat16",
            "sglang-attention-backend": "triton",
            "sglang-moe-runner-backend": "triton",
            "sglang-moe-a2a-backend": "none",
            "sglang-ep-size": 1,
            "sglang-pp-size": 1,
            "sglang-context-length": args.context_length,
            "sglang-chunked-prefill-size": 8192,
            "sglang-max-running-requests": args.sandbox_concurrency,
            "sglang-cuda-graph-max-bs-decode": args.sandbox_concurrency,
            "sglang-mem-fraction-static": 0.85,
            "sglang-dist-timeout": 7200,
            "sglang-weight-loader-prefetch-num-threads": 2,
            "sglang-reasoning-parser": "beam",
            "sglang-tool-call-parser": "beam",
            "update-weight-transfer-mode": "broadcast",
            "update-weight-buffer-size": 268435456,
            "update-weights-interval": 1,
            "seed": 1234,
        }
    )
    return values + ["--sglang-disable-custom-all-reduce", "--sglang-weight-loader-prefetch-checkpoints"]


def _debug_args(args: ScriptArgs) -> list[str]:
    if not args.save_debug_data:
        return []
    return _flags(
        {
            "save-debug-rollout-data": f"{args.output_dir}/dumps/rollout/{{rollout_id}}.pt",
            "save-debug-train-data": f"{args.output_dir}/dumps/train/{{rollout_id}}_{{rank}}.pt",
            "save-debug-event-data": f"{args.output_dir}/events",
        }
    )


def _train_args(args: ScriptArgs) -> list[str]:
    return (
        _checkpoint_args(args)
        + _rollout_args(args)
        + _agent_args(args)
        + _eval_args(args)
        + _parallel_args(args)
        + _algorithm_args(args)
        + _optimizer_args(args)
        + _lora_args(args)
        + _sglang_args(args)
        + _debug_args(args)
        + shlex.split(U.get_default_wandb_args(__file__, run_id=args.run_id))
        + shlex.split(args.extra_args)
    )


def _openenv_env(args: ScriptArgs) -> dict[str, str]:
    """What rollout/openenv_agent.py reads on the rollout workers."""
    return {
        "OPENENV_ENV_URL": args.openenv_env_url,
        "OPENENV_MESSAGE_TIMEOUT_S": str(args.openenv_message_timeout_s),
        "OPENENV_MAX_TURNS": str(args.openenv_max_turns),
        "BEAM_SWE_CONCURRENCY": str(args.sandbox_concurrency),
        "BEAM_SWE_SPLIT_JSON": args.split_json,
        "BEAM_SWE_ALLOW_HELDOUT_EVAL": "1" if args.eval_prompt_data else "0",
    }


@app.callback()
def _cli():
    pass


@app.command()
@U.dataclass_cli
def train(args: ScriptArgs):
    """Submit the training job to the running Ray cluster."""
    if not args.openenv_env_url:
        raise ValueError("Set --openenv-env-url to the shared OpenEnv server")
    checkpointed = (args.checkpoint_dir / "latest_checkpointed_iteration.txt").exists()
    # without the tracker Miles starts over from the HF checkpoint
    if args.resume and not checkpointed:
        raise ValueError(
            f"Cannot resume SWE training from {args.checkpoint_dir}: "
            "Resume requires an existing Miles checkpoint in output-dir"
        )
    # until this run's first save, a --resume would load the checkpoint already there
    if checkpointed and not args.resume:
        remedy = "use a new output-dir" if args.lora else "pass --resume, or a new output-dir"
        raise ValueError(f"{args.checkpoint_dir} holds a checkpoint: {remedy}")
    if not os.environ.get("MASTER_ADDR"):
        raise ValueError("Set MASTER_ADDR for the existing Ray cluster")
    # the cluster is already up: start no Ray here
    os.environ["MILES_SCRIPT_EXTERNAL_RAY"] = "1"
    args.create_backend().execute_train(
        train_args=shlex.join(_train_args(args)),
        num_gpus_per_node=NUM_GPUS_PER_NODE,
        megatron_model_type="beam",
        train_script="train_async.py",
        megatron_path=args.megatron_path,
        extra_env_vars={
            **_openenv_env(args),
            "NCCL_CUMEM_ENABLE": "1",
            "NCCL_NVLS_ENABLE": "0",
            # as SGLang's deterministic mode: tree all-reduce on a fixed channel count
            "NCCL_ALGO": "allreduce:tree",
            "NCCL_MIN_NCHANNELS": "8",
            "NCCL_MAX_NCHANNELS": "8",
        },
    )


if __name__ == "__main__":
    app()
