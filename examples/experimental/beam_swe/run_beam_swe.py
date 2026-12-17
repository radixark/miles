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
  MASTER_ADDR=10.0.0.1 python -m examples.experimental.beam_swe.run_beam_swe train \
      --model-dir /root/models --prompt-data /data/swe/train.jsonl \
      --eval-prompt-data /data/swe/heldout.jsonl \
      --openenv-env-url http://env-host:8003 --output-dir /data/swe/run
"""

import os
import shlex
from dataclasses import dataclass, replace
from pathlib import Path

import typer
from scripts import run_beam as beam

import miles.utils.external_utils.command_utils as U

app = typer.Typer()

ROLLOUT = "examples.experimental.beam_swe.rollout"
MYPY_RECORDS = "beam-swe/mypy-full245"

# SWE full training uses TP8 engines and a higher learning rate. LoRA uses two TP16 engines.
_FULL = replace(beam._RECIPES["full"], rollout_gpus_per_engine=8, learning_rate=2e-6)
_LORA = replace(beam._RECIPES["lora"], rollout_nodes=4)


@dataclass
class ScriptArgs(beam.BeamArgs):
    num_nodes: int | None = None
    trainer_nodes: int | None = None
    lora: bool = False
    num_rollout: int = 500
    rollout_batch_size: int = 8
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

    def __post_init__(self):
        if self.openenv_message_timeout_s < 1:
            raise ValueError("OpenEnv message timeout must be positive")
        defaults = _LORA if self.lora else _FULL
        if self.num_nodes is None:
            self.num_nodes = defaults.trainer_nodes + defaults.rollout_nodes
        if self.trainer_nodes is None:
            self.trainer_nodes = defaults.trainer_nodes
        if self.learning_rate is None:
            self.learning_rate = defaults.learning_rate
        if self.lora:
            if (self.trainer_nodes, self.num_nodes - self.trainer_nodes) != (_LORA.trainer_nodes, _LORA.rollout_nodes):
                raise ValueError("LoRA requires six nodes: two trainers and four inference nodes")
            self.validate_lora()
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
    def recipe(self) -> beam._Recipe:
        return replace(
            _LORA if self.lora else _FULL,
            trainer_nodes=self.trainer_nodes,
            rollout_nodes=self.num_nodes - self.trainer_nodes,
            learning_rate=self.learning_rate,
        )

    @property
    def checkpoint_dir(self) -> Path:
        return Path(self.output_dir) / "checkpoints"


def _checkpoint_args(args: ScriptArgs) -> list[str]:
    values = beam._flags(
        {
            "hf-checkpoint": args.hf_checkpoint,
            "load": args.checkpoint_dir if args.resume else args.hf_checkpoint,
            "ckpt-format": "torch_dist",
        }
    )
    values.append("--use-checkpoint-opt-param-scheduler")
    if args.checkpoint_interval:
        values += beam._flags({"save": args.checkpoint_dir, "save-interval": args.checkpoint_interval})
    return values


def _rollout_args(args: ScriptArgs) -> list[str]:
    values = beam._flags({"prompt-data": args.prompt_data, "input-key": "prompt", "metadata-key": "metadata"})
    values += beam._sampling_args(
        args,
        context_length=args.context_length,
        response_length=args.response_length,
        temperature=args.rollout_temperature,
        seed=args.rollout_seed,
    )
    return values + ["--rollout-shuffle", "--balance-data"]


def _agent_args(args: ScriptArgs) -> list[str]:
    values = beam._flags(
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
    values += beam._flags(
        {
            "eval-interval": args.eval_interval,
            "eval-input-key": "prompt",
            "n-samples-per-eval-prompt": args.eval_samples_per_prompt,
            "eval-max-response-len": args.response_length,
            "swe-eval-max-retries": 2,
        }
    )
    return values + ([] if args.eval_before_train else ["--skip-eval-before-train"])


def _sglang_args(args: ScriptArgs) -> list[str]:
    values = beam._sglang_args(context_length=args.context_length, concurrency=args.sandbox_concurrency)
    values += beam._flags(
        {
            "sglang-dist-timeout": 7200,
            "sglang-weight-loader-prefetch-num-threads": 2,
            "sglang-reasoning-parser": "beam",
            "sglang-tool-call-parser": "beam",
        }
    )
    return values + ["--sglang-disable-custom-all-reduce", "--sglang-weight-loader-prefetch-checkpoints"]


def _debug_args(args: ScriptArgs) -> list[str]:
    if not args.save_debug_data:
        return []
    return beam._debug_args(args) + ["--save-debug-event-data", f"{args.output_dir}/events"]


def _train_args(args: ScriptArgs) -> list[str]:
    recipe = args.recipe
    return (
        _checkpoint_args(args)
        + _rollout_args(args)
        + _agent_args(args)
        + _eval_args(args)
        + beam._parallel_args(
            recipe,
            context_length=args.context_length,
            use_rollout_routing_replay=args.use_rollout_routing_replay,
            attention_backend=args.attention_backend,
            context_parallel_size=args.context_parallel_size,
        )
        + beam._algorithm_args()
        # Both SWE modes keep optimizer state on GPUs.
        + beam._optimizer_args(learning_rate=recipe.learning_rate, lora=args.lora)
        + (beam._lora_args(args) if args.lora else [])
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
    # LoRA saves iter_*/adapter without a Megatron tracker. A fresh run reuses those iteration numbers.
    if not args.resume and (checkpointed or any(args.checkpoint_dir.glob("iter_*/adapter"))):
        remedy = "pass --resume, or a new output-dir" if checkpointed and not args.lora else "use a new output-dir"
        raise ValueError(f"{args.checkpoint_dir} holds a checkpoint: {remedy}")
    if not os.environ.get("MASTER_ADDR"):
        raise ValueError("Set MASTER_ADDR for the existing Ray cluster")
    # the cluster is already up: start no Ray here
    os.environ["MILES_SCRIPT_EXTERNAL_RAY"] = "1"
    args.create_backend().execute_train(
        train_args=shlex.join(_train_args(args)),
        num_gpus_per_node=beam.NUM_GPUS_PER_NODE,
        megatron_model_type="beam",
        train_script="train_async.py",
        megatron_path=args.megatron_path,
        extra_env_vars={**_openenv_env(args), **beam.NCCL_ENV},
    )


if __name__ == "__main__":
    app()
