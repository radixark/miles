"""Shared Miles recipe for LIBERO training and evaluation."""

import json
from dataclasses import dataclass
from pathlib import Path
from shlex import quote, split
from typing import Literal

from examples.robot_use.data.make_episodes import read_episodes
from miles.utils.external_utils import command_utils
from miles.utils.external_utils.command_utils.common import ArgvManipulator

EPISODE_DIR = Path(__file__).parent / "data/libero/episodes"
_TURN_TOKENS = 4096
_TRAIN_ROLLOUT = (
    "--num-rollout 30 --rollout-batch-size 16 --n-samples-per-prompt 8 --num-steps-per-rollout 2 "
    f"--rollout-max-response-len {_TURN_TOKENS} "
)


@dataclass(frozen=True)
class _Profile:
    tito: str
    provider: str
    actor: str
    sglang: str


_QWEN35 = _Profile(
    "qwen35",
    "miles_plugins.models.qwen3_5.qwen3_5_mm_model_provider",
    "--use-dynamic-batch-size --max-tokens-per-gpu {context_length} --accumulate-allreduce-grads-in-fp32 ",
    "{attention} --sglang-linear-attn-backend triton ",
)
_QWEN4 = _Profile(
    "qwen4exp",
    "miles_plugins.models.qwen3_8_next.mm_towers.qwen4_mm_model_provider",
    # One THD sequence per microbatch keeps the PLE and mRoPE boundaries aligned.
    "--expert-model-parallel-size {train_gpus} --expert-tensor-parallel-size 1 "
    "--micro-batch-size 1 --grad-reduce-in-bf16 --no-rope-fusion "
    "--qkv-format thd --linear-attention-backend flashqla --model-name qwen4_exp "
    "--optimizer-cpu-offload --overlap-cpu-optimizer-d2h-h2d --use-precision-aware-optimizer ",
    "--sglang-linear-attn-prefill-backend flashinfer --sglang-moe-runner-backend triton "
    "--sglang-chunked-prefill-size 8192 ",
)
_MODEL_PROFILES = {"qwen3.5-4B": _QWEN35, "qwen3.5-9B": _QWEN35, "qwen3.5-27B": _QWEN35, "qwen4-35B-A3B": _QWEN4}


@dataclass
class Recipe(command_utils.ExecuteTrainConfig):
    interface = ""
    sam3_endpoint = pear_root = max_cells = eval_max_cells = None
    mode: Literal["train", "eval"] = "train"
    model_name: str = "Qwen3.5-4B"
    megatron_model_type: str | None = None
    model_dir: str = "/root/models"
    megatron_path: str = "/root/Megatron-LM"
    gpu: Literal["b200", "h200"] = "h200"
    train_gpus: int = 4
    rollout_gpus: int = 4  # Zero colocates the engines with the trainer.
    concurrent_episodes: int = 16  # per engine
    max_places: int | None = None
    worker_python: str = "/scratch/robot/bin/python"
    libero_bundles: str = ""
    train_episode_file: str = "libero_gso_train.json"
    eval_episode_file: str = "libero_gso_eval.json"
    thinking: bool = False
    context_length: int = 65_536
    episode_tokens: int = 40_960
    max_turns: int = 30
    episode_minutes: float = 25.0
    async_train: Literal["off", "lagged", "fully"] = "off"
    eval_interval: int = 10
    eval_before_train: bool = False
    eval_episodes: int | None = None
    eval_max_turns: int = 30
    eval_episode_minutes: float = 90.0
    extra_args: str = ""

    def __post_init__(self):
        if self.megatron_model_type is None:
            self.megatron_model_type = self.model_name.replace("Qwen", "qwen", 1)
        self.profile = _MODEL_PROFILES.get(self.megatron_model_type)
        if self.profile is None:
            raise ValueError(
                f"Unknown --megatron-model-type {self.megatron_model_type!r}. Use {list(_MODEL_PROFILES)}"
            )
        self.qwen4 = self.profile is _QWEN4
        self.training = self.mode == "train"
        self.run_dir = f"{self.output_dir}/{self.run_id}"
        self.train_jsonl = f"{self.run_dir}/episodes_train.jsonl"
        self.eval_jsonl = f"{self.run_dir}/episodes_eval.jsonl"
        self.checkpoint = f"{self.model_dir}/{self.model_name}"
        extra = split(self.extra_args)
        self.external_ref = ArgvManipulator.is_defined(extra, "--ref-load")
        self.media = ArgvManipulator.get_effective(extra, "--shared-media-dir") or f"{self.run_dir}/media"
        self.num_gpus_per_node = self.train_gpus + self.rollout_gpus
        self.engine_n = self.rollout_gpus or self.train_gpus
        if not self.training:
            self.eval_interval = 1
        if self.eval_interval:
            self.eval_manifest = _manifest(self.eval_episode_file)
            self.eval_episodes = len(read_episodes(self.eval_manifest, first=self.eval_episodes))
            if not self.training:
                self.engine_n = min(self.engine_n, self.eval_episodes)
        concurrency = ArgvManipulator.get_effective(extra, "--sglang-server-concurrency")
        self.concurrent_episodes = int(concurrency or self.concurrent_episodes)
        self.explicit_async_limit = ArgvManipulator.is_defined(extra, "--async-max-concurrent-samples")
        self._validate(extra)

    def _validate(self, extra):
        if self.interface != "fast-rua" and not self.libero_bundles.strip():
            raise ValueError("--libero-bundles must name the exported LIBERO tasks")
        if self.interface == "zap" and not self.sam3_endpoint.strip():
            raise ValueError("set --sam3-endpoint to the SAM3 service URL or sim")
        if self.train_gpus < 1 or self.rollout_gpus < 0:
            raise ValueError("training needs positive GPU capacity, rollout GPUs must be nonnegative")
        workers = (self.concurrent_episodes, self.max_places)
        limits = (self.max_turns, self.eval_max_turns, self.episode_tokens, self.max_cells, self.eval_max_cells)
        seconds = min(self.episode_minutes, self.eval_episode_minutes) * 60
        if seconds < 1 or any(x is not None and x < 1 for x in workers + limits):
            raise ValueError("LIBERO requires positive call, time, token and worker limits")
        # Bare --use-session-server selects v1. Do not let extra arguments change the session protocol.
        if ArgvManipulator.is_defined(extra, "--use-session-server"):
            raise ValueError("Robot launchers select session v2. Omit --use-session-server from --extra-args.")
        # Keep the engine and collection limits aligned, including for multimodal observations.
        for flag in ("--max-seq-len", "--sglang-context-length"):
            if int(ArgvManipulator.get_effective(extra, flag) or self.context_length) != self.context_length:
                raise ValueError(f"{flag} conflicts with --context-length. Use --context-length to set both limits.")
        for flag in ("--rollout-max-response-len", "--eval-max-response-len"):
            if not 0 < int(ArgvManipulator.get_effective(extra, flag) or _TURN_TOKENS) < self.context_length:
                raise ValueError(f"{flag} must be positive and leave space for the prompt")
        if self.async_train != "off" and (not self.training or self.async_train == "lagged" and not self.rollout_gpus):
            raise ValueError("async modes require training and lagged mode needs dedicated rollout GPUs")
        if self.async_train != "fully" and ArgvManipulator.is_defined(extra, "--max-weight-staleness"):
            raise ValueError("--max-weight-staleness requires --async-train fully")
        if not self.training:
            return
        # Miles derives global batch size by floor division. Require whole episodes before converting weights.
        argv = split(_TRAIN_ROLLOUT) + extra
        groups = int(ArgvManipulator.get_effective(argv, "--rollout-batch-size"))
        size = int(ArgvManipulator.get_effective(argv, "--n-samples-per-prompt"))
        steps = int(ArgvManipulator.get_effective(argv, "--num-steps-per-rollout"))
        if min(groups, size, steps) < 1:
            raise ValueError("groups, group size and steps per rollout must be positive")
        variance_filter = "miles.rollout.filter_hub.common_filters.apply_reward_nonzero_std_filter"
        if size == 1 and ArgvManipulator.get_effective(extra, "--dynamic-sampling-filter-path") == variance_filter:
            raise ValueError("the reward variance filter requires --n-samples-per-prompt >= 2")
        if self.qwen4 and ArgvManipulator.is_defined(extra, "--max-tokens-per-gpu"):
            raise ValueError("Qwen4 uses one sequence per microbatch, omit --max-tokens-per-gpu")
        if (groups * size) % (steps * (self.train_gpus if self.qwen4 else 1)):
            raise ValueError("use whole episodes per optimizer step and, for Qwen4, per training GPU")


def _manifest(filename: str) -> Path:
    path = Path(filename).expanduser()
    return path.resolve() if path.parent != Path(".") or path.is_file() else EPISODE_DIR / path


def prepare(args: Recipe):
    backend = args.create_backend()
    backend.exec_command_cpu(f"mkdir -p {quote(args.run_dir)}/sim {quote(args.media)}")
    make = f"python -m examples.robot_use.data.make_episodes --interface {args.interface}"

    def limits(turns, minutes, cells):
        flags = f"--max-turns {turns} --episode-timeout-s {int(minutes * 60)}"
        return flags if cells is None else f"{flags} --max-cells {cells}"

    if args.eval_interval:
        cmd = f"{make} {quote(args.eval_jsonl)} {quote(str(args.eval_manifest))} --first {args.eval_episodes}"
        backend.exec_command_cpu(
            f"{cmd} {limits(args.eval_max_turns, args.eval_episode_minutes, args.eval_max_cells)}"
        )
    if not args.training:
        return
    cmd = f"{make} {quote(args.train_jsonl)} {quote(str(_manifest(args.train_episode_file)))}"
    backend.exec_command_cpu(f"{cmd} {limits(args.max_turns, args.episode_minutes, args.max_cells)}")
    if args.external_ref:
        return
    backend.convert_checkpoint(
        model_name=args.model_name,
        megatron_model_type=args.megatron_model_type,
        num_gpus_per_node=2 if args.qwen4 else args.num_gpus_per_node,
        extra_args="--tensor-model-parallel-size 2 --pipeline-model-parallel-size 1" if args.qwen4 else "",
        command_env_vars={"CONVERT_KEEP_PP1": "1"} if args.qwen4 else None,
        dir_dst=args.model_dir,
        hf_checkpoint=args.checkpoint,
        megatron_path=args.megatron_path,
    )


def _rollout_args(args: Recipe) -> str:
    if args.training:
        flags = f"--prompt-data {args.train_jsonl} --rollout-shuffle " + _TRAIN_ROLLOUT
        if not args.eval_interval:
            return flags
        if not args.eval_before_train:
            flags += "--skip-eval-before-train "
    else:
        flags = (
            "--num-rollout 0 --debug-rollout-only --disable-rollout-global-dataset "
            f"--rollout-batch-size {args.engine_n} --n-samples-per-prompt 1 --num-steps-per-rollout 1 "
            f"--save-debug-rollout-data {args.run_dir}/rollout_{{rollout_id}}.pt "
        )
    return flags + (
        f"--eval-interval {args.eval_interval} --eval-prompt-data eval {args.eval_jsonl} "
        "--n-samples-per-eval-prompt 1 --eval-temperature 1.0 --eval-top-p 0.95 --eval-top-k 20 "
        f"--eval-max-response-len {_TURN_TOKENS} "
    )


def _training_args(args: Recipe) -> str:
    if not args.training:
        return f"--rollout-num-gpus {args.engine_n} "
    flags = f"--rollout-num-gpus {args.rollout_gpus} " if args.rollout_gpus else "--colocate "
    flags += (
        "--balance-data --log-probs-backend fused_lm_head --eps-clip-high 0.28 "
        "--optimizer adam --lr 1e-06 --lr-decay-style constant "
        "--weight-decay 0.1 --adam-beta1 0.9 --adam-beta2 0.98 "
    )
    if args.async_train != "off":
        flags += "--use-rollout-logprobs "
    if args.async_train == "fully":
        flags += "--fully-async --pause-generation-mode in_place --no-namespaced-radix-cache "
        if not args.explicit_async_limit:
            flags += f"--async-max-concurrent-samples {args.engine_n * args.concurrent_episodes} "
    return flags


def execute(args: Recipe, script: str):
    ckpt = f"--hf-checkpoint {args.checkpoint} "
    actor_gpus = args.train_gpus if args.training else args.engine_n
    actor = f"--actor-num-nodes 1 --actor-num-gpus-per-node {actor_gpus} --num-gpus-per-node {args.num_gpus_per_node} "
    if args.training:
        if not args.external_ref:
            ckpt += f"--ref-load {args.checkpoint}_torch_dist "
        ckpt += (
            f"--load {args.run_dir}/checkpoints --save {args.run_dir}/checkpoints --save-interval 5 "
            f"--megatron-to-hf-mode raw --custom-model-provider-path {args.profile.provider} "
        )
        actor += (
            "--tensor-model-parallel-size 1 --sequence-parallel "
            "--pipeline-model-parallel-size 1 --context-parallel-size 1 "
            "--recompute-granularity full --recompute-method uniform --recompute-num-layers 1 "
            "--attention-dropout 0.0 --hidden-dropout 0.0 --attention-softmax-in-fp32 --attention-backend flash "
        ) + args.profile.actor.format(train_gpus=args.train_gpus, context_length=args.context_length)

    template = json.dumps({"enable_thinking": args.thinking})
    agent = (
        "--custom-generate-function-path examples.robot_use.generate.generate "
        "--custom-agent-function-path examples.robot_use.agent.run_agent --custom-agent-function-mode inline "
        "--custom-rm-path examples.robot_use.agent.success_reward --use-session-server v2 "
        f"--tito-model {args.profile.tito} --session-server-workers {args.engine_n} "
        f"--input-key prompt --apply-chat-template-kwargs '{template}' --max-seq-len {args.context_length} "
    )
    attention = "--sglang-attention-backend " + ("fa3" if args.gpu == "h200" else "trtllm_mha --sglang-page-size 64")
    sglang = args.profile.sglang.format(attention=attention) + (
        "--sglang-mamba-radix-cache-strategy extra_buffer --rollout-num-gpus-per-engine 1 "
        f"--sglang-mem-fraction-static 0.7 --sglang-context-length {args.context_length} "
        f"--sglang-server-concurrency {args.concurrent_episodes} --router miles "
        f"--multimodal-token-space-processing --shared-media-dir {quote(args.media)} "
        "--sglang-enable-token-space-processor "
    )
    # Miles takes the last scalar value, including overrides passed through --extra-args.
    wandb = command_utils.get_default_wandb_args(script, run_id=args.run_id)
    flags = ckpt + agent + _rollout_args(args) + actor + sglang + _training_args(args)
    args.create_backend().execute_train(
        train_args=f"{flags}{wandb} {args.extra_args} ",
        num_gpus_per_node=args.num_gpus_per_node,
        megatron_model_type=args.megatron_model_type,
        train_script="train.py" if args.async_train == "off" else "train_async.py",
        megatron_path=args.megatron_path,
        extra_env_vars={
            "AGENT_ENV_LOG_DIR": f"{args.run_dir}/sim",
            "ROBOT_USE_WORKER_PYTHON": args.worker_python,
            **({"ROBOT_USE_PEAR_ROOT": args.pear_root} if args.pear_root else {}),
            **({"ROBOT_USE_SAM3_ENDPOINT": args.sam3_endpoint} if args.sam3_endpoint else {}),
            "ROBOT_USE_THINKING": str(int(args.thinking)),
            "AGENT_ENV_MAX_GENERATED_TOKENS": str(args.episode_tokens),
            **(
                {"RUA_HARNESS_ROOT": f"{args.fast_rua_root}/harness", "RUA_HARNESS_LIBERO_ENV": args.libero_env}
                if args.interface == "fast-rua"
                else {"LIBERO_BUNDLES": args.libero_bundles}
            ),
            **({"ROBOT_USE_MAX_PLACES": str(args.max_places)} if args.max_places is not None else {}),
        },
    )
