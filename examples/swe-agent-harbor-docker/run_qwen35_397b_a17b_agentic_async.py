"""Qwen3.5-397B-A17B fully-async agentic training with SWE-bench data.

Disaggregated fully-async GRPO for Qwen3.5-397B-A17B (60 layers: 45 GDN + 15 GQA,
hidden_size=4096, 512 routed experts, top-10, 1 MTP layer) supporting both
``--cluster-backend kubernetes`` and ``--cluster-backend ray`` with identical settings.

Default 8-node (64x H200) layout:
  * Trainer: 4 nodes (32 GPUs), TP=1, PP=2 (30 layers/stage), CP=1, EP=16, ETP=1, DP=16
  * Rollout: 4 nodes (32 GPUs), 2 SGLang engines x 16 GPUs/engine (TP=16, EP=16, 2 nodes each)

Prerequisites:
  * HuggingFace checkpoint at ``<model_dir>/<model_name>`` (and converted torch_dist
    checkpoint at ``<model_dir>/<model_name>_torch_dist`` when ``--skip-prepare`` is set).
  * Prompt JSONL at ``--prompt-data`` with ``prompt`` and ``metadata.instance_id`` fields.
  * Running Harbor agent server reachable at ``--agent-server-url``.

Args:
    --num-nodes: Total cluster nodes (default: 8).
    --train-num-nodes: Nodes dedicated to Megatron training; remaining nodes run SGLang (default: 4).
    --train-tp / --train-pp / --train-cp / --train-ep / --train-etp: Trainer parallelism (default: 1/2/1/16/1).
    --rollout-num-gpus-per-engine: GPUs per SGLang engine for TP and EP (default: 16).
    --max-seq-len: Training session token cap (default: 40960).
    --rollout-max-response-len: Per-turn generation cap (default: 8192).
    --sglang-context-length: Engine hard cap; defaults to ``max_seq_len + rollout_max_response_len``.
    --prepare-only / --skip-prepare / --print-only: Control checkpoint conversion and dry-run printing.
    --cluster-backend: ``kubernetes`` or ``ray`` (inherited from ``ExecuteTrainConfig``).

Usage:
    # Convert HF checkpoint to torch_dist once (2 nodes / 16 GPUs):
    python run_qwen35_397b_a17b_agentic_async.py --prepare-only --convert-num-nodes 2

    # Run on native Kubernetes or Ray with identical settings:
    python run_qwen35_397b_a17b_agentic_async.py --skip-prepare --cluster-backend kubernetes
    python run_qwen35_397b_a17b_agentic_async.py --skip-prepare --cluster-backend ray
"""

import os
import re
import shlex
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import typer

from miles.utils.external_utils import command_utils

SCRIPT_DIR = Path(__file__).resolve().parent

NUM_EXPERTS = 512
NUM_LAYERS = 60
NUM_ATTENTION_HEADS = 32
NUM_QUERY_GROUPS = 2
MOE_FFN_HIDDEN_SIZE = 1024
CONVERT_PP_SIZE = 2

_WANDB_KEY_RE = re.compile(r"(--wandb-key\s+)(?:'[^']*'|\"[^\"]*\"|\S+)")


def _env_default(name: str, fallback: str) -> str:
    return os.environ.get(name, fallback)


def _default_wandb_key() -> str:
    return os.environ.get("WANDB_KEY", os.environ.get("WANDB_API_KEY", ""))


@dataclass
class ScriptArgs(command_utils.ExecuteTrainConfig):
    mode: Literal["normal", "debug_rollout_only"] = "normal"
    megatron_model_type: str = "qwen3.5-397B-A17B"
    num_nodes: int = 8
    num_gpus_per_node: int = 8
    megatron_path: str = "/root/Megatron-LM"

    # Paths
    skip_prepare: bool = False
    prepare_only: bool = False
    print_only: bool = False
    convert_num_nodes: int = 2
    model_name: str = "Qwen3.5-397B-A17B"
    model_dir: str = "/root/models"
    prompt_data: str = "/root/datasets/swe_train.jsonl"
    load_dir: str = ""  # empty: resume from <run_dir>/ckpt when save_checkpoints=True
    save_checkpoints: bool = False
    save_interval: int = 1000
    save_traces_dir: str = ""

    # Trajectory / context sizing
    max_seq_len: int = 40960
    rollout_max_response_len: int = 8192
    sglang_context_length: int | None = None

    # Rollout / training batch sizing
    num_rollout: int = 10
    rollout_batch_size: int = 8
    n_samples_per_prompt: int = 8
    global_batch_size: int = 64
    async_max_concurrent_samples: int | None = None
    rollout_seed: int = 42

    # Loss
    use_kl_loss: bool = False
    kl_loss_coef: float | None = None
    use_tis: bool = True

    # Trainer parallelism & memory
    train_num_nodes: int = 4
    train_tp: int = 1
    train_pp: int = 2
    train_cp: int = 1
    train_ep: int = 16
    train_etp: int = 1
    max_tokens_per_gpu: int | None = None
    optimizer_cpu_offload: bool = True
    use_precision_aware_optimizer: bool = True

    # Rollout engines
    rollout_num_gpus_per_engine: int = 16
    sglang_mem_fraction_static: float = 0.75
    sglang_max_running_requests: int | None = None
    rollout_health_check_first_wait: int = 2400
    enable_spec: bool = True

    # Weight transfer and async
    pause_generation_mode: Literal["in_place", "retract"] = "in_place"
    update_weight_transfer_mode: Literal["broadcast", "broadcast_packed", "p2p"] = "broadcast"
    update_weight_buffer_gb: int = 4
    check_weight_update_equal: bool = False

    # Agent settings
    agent_server_url: str = field(default_factory=lambda: _env_default("AGENT_SERVER_URL", "http://localhost:11000"))
    agent_model_name: str = field(default_factory=lambda: _env_default("AGENT_MODEL_NAME", "model"))
    harbor_tasks_dir: str = field(default_factory=lambda: _env_default("HARBOR_TASKS_DIR", "/data/harbor_tasks"))
    session_server_external_host: str = ""
    session_server_workers: int = 32

    # W&B / Prometheus
    wandb_key: str = field(default_factory=_default_wandb_key)
    wandb_project: str = field(default_factory=lambda: _env_default("WANDB_PROJECT", "my-wandb-project"))
    wandb_team: str = field(default_factory=lambda: _env_default("WANDB_TEAM", ""))
    wandb_run_name: str = "qwen35-397b-a17b-swe-async"
    disable_wandb_random_suffix: bool = True
    use_prometheus: bool = False
    prometheus_port: int = 9090
    prometheus_run_name: str = "qwen35-397b-a17b-swe-async"

    extra_args: str = ""

    def __post_init__(self) -> None:
        if self.async_max_concurrent_samples is None:
            self.async_max_concurrent_samples = 2 * self.rollout_batch_size * self.n_samples_per_prompt
        if self.max_tokens_per_gpu is None:
            self.max_tokens_per_gpu = self.max_seq_len
        if self.sglang_context_length is None:
            self.sglang_context_length = self.max_seq_len + self.rollout_max_response_len
        if self.kl_loss_coef is None:
            self.kl_loss_coef = 0.01 if self.use_kl_loss else 0.0

    @property
    def hf_checkpoint(self) -> str:
        return f"{self.model_dir.rstrip('/')}/{self.model_name}"

    @property
    def ref_load(self) -> str:
        return f"{self.hf_checkpoint}_torch_dist"

    @property
    def run_dir(self) -> str:
        return f"{self.output_dir.rstrip('/')}/{self.run_id}"

    @property
    def rollout_num_nodes(self) -> int:
        return self.num_nodes - self.train_num_nodes

    @property
    def train_gpus(self) -> int:
        return self.train_num_nodes * self.num_gpus_per_node

    @property
    def rollout_gpus(self) -> int:
        return self.rollout_num_nodes * self.num_gpus_per_node


def _conversion_parallelism(args: ScriptArgs) -> tuple[int, int]:
    if args.num_gpus_per_node < 1:
        raise ValueError(f"num_gpus_per_node ({args.num_gpus_per_node}) must be >= 1")
    if args.convert_num_nodes < 1:
        raise ValueError(f"convert_num_nodes ({args.convert_num_nodes}) must be >= 1")
    world_size = args.convert_num_nodes * args.num_gpus_per_node
    if world_size % CONVERT_PP_SIZE != 0:
        raise ValueError(
            f"conversion world size ({world_size}) must be divisible by pipeline parallel size ({CONVERT_PP_SIZE})"
        )
    conv_ep = world_size // CONVERT_PP_SIZE
    if NUM_LAYERS % CONVERT_PP_SIZE != 0 or NUM_EXPERTS % conv_ep != 0:
        raise ValueError(
            f"invalid conversion parallelism PP={CONVERT_PP_SIZE}, EP={conv_ep} for "
            f"{NUM_LAYERS} layers and {NUM_EXPERTS} experts"
        )
    return CONVERT_PP_SIZE, conv_ep


def _convert_extra_args(args: ScriptArgs) -> str:
    conv_pp, conv_ep = _conversion_parallelism(args)
    return (
        "--tensor-model-parallel-size 1 "
        "--expert-tensor-parallel-size 1 "
        f"--pipeline-model-parallel-size {conv_pp} "
        f"--expert-model-parallel-size {conv_ep} "
    )


def _validate_prepare(args: ScriptArgs) -> None:
    _conversion_parallelism(args)


def _validate_execute(args: ScriptArgs) -> None:
    if args.num_gpus_per_node < 1:
        raise ValueError(f"num_gpus_per_node ({args.num_gpus_per_node}) must be >= 1")
    if args.train_num_nodes < 1 or args.rollout_num_nodes < 1:
        raise ValueError(
            f"train_num_nodes ({args.train_num_nodes}) must be between 1 and num_nodes - 1 ({args.num_nodes - 1})"
        )
    for name, val in (
        ("train_tp", args.train_tp),
        ("train_pp", args.train_pp),
        ("train_cp", args.train_cp),
        ("train_ep", args.train_ep),
        ("train_etp", args.train_etp),
    ):
        if val < 1:
            raise ValueError(f"{name} ({val}) must be >= 1")
    if NUM_ATTENTION_HEADS % args.train_tp != 0 or NUM_QUERY_GROUPS % args.train_tp != 0:
        raise ValueError(
            f"train_tp ({args.train_tp}) must divide both attention heads ({NUM_ATTENTION_HEADS}) "
            f"and query groups ({NUM_QUERY_GROUPS})"
        )
    if NUM_LAYERS % args.train_pp != 0:
        raise ValueError(f"NUM_LAYERS ({NUM_LAYERS}) must be divisible by train_pp ({args.train_pp})")
    if NUM_EXPERTS % args.train_ep != 0:
        raise ValueError(f"NUM_EXPERTS ({NUM_EXPERTS}) must be divisible by train_ep ({args.train_ep})")
    if MOE_FFN_HIDDEN_SIZE % args.train_etp != 0:
        raise ValueError(
            f"MOE_FFN_HIDDEN_SIZE ({MOE_FFN_HIDDEN_SIZE}) must be divisible by train_etp ({args.train_etp})"
        )
    model_parallel = args.train_tp * args.train_pp * args.train_cp
    if args.train_gpus % model_parallel != 0:
        raise ValueError(f"train_gpus ({args.train_gpus}) must be divisible by TP*PP*CP ({model_parallel})")
    dp = args.train_gpus // model_parallel
    if (dp * args.train_cp * args.train_tp) % (args.train_ep * args.train_etp) != 0:
        raise ValueError(
            f"DP*CP*TP ({dp * args.train_cp * args.train_tp}) must be divisible by "
            f"EP*ETP ({args.train_ep * args.train_etp})"
        )
    if args.rollout_num_gpus_per_engine < 1 or args.rollout_gpus % args.rollout_num_gpus_per_engine != 0:
        raise ValueError(
            f"rollout_gpus ({args.rollout_gpus}) must be divisible by "
            f"rollout_num_gpus_per_engine ({args.rollout_num_gpus_per_engine})"
        )
    if (
        args.rollout_num_gpus_per_engine > args.num_gpus_per_node
        and args.rollout_num_gpus_per_engine % args.num_gpus_per_node != 0
    ):
        raise ValueError(
            f"multi-node rollout_num_gpus_per_engine ({args.rollout_num_gpus_per_engine}) must be a multiple of "
            f"num_gpus_per_node ({args.num_gpus_per_node})"
        )
    if NUM_ATTENTION_HEADS % args.rollout_num_gpus_per_engine != 0:
        raise ValueError(
            f"NUM_ATTENTION_HEADS ({NUM_ATTENTION_HEADS}) must be divisible by "
            f"rollout_num_gpus_per_engine ({args.rollout_num_gpus_per_engine}) for SGLang TP"
        )
    if NUM_EXPERTS % args.rollout_num_gpus_per_engine != 0:
        raise ValueError(
            f"NUM_EXPERTS ({NUM_EXPERTS}) must be divisible by "
            f"rollout_num_gpus_per_engine ({args.rollout_num_gpus_per_engine}) for SGLang EP"
        )
    if args.pause_generation_mode == "in_place" and args.update_weight_transfer_mode == "p2p":
        raise ValueError(
            "in_place + p2p is not supported: P2P transfer engine conflicts with active NCCL inference. "
            "Use broadcast with in_place, or retract with p2p."
        )
    if args.max_seq_len < 1 or args.rollout_max_response_len < 1:
        raise ValueError("max_seq_len and rollout_max_response_len must be positive")
    if args.sglang_context_length is not None and args.sglang_context_length < args.max_seq_len:
        raise ValueError(
            f"sglang_context_length ({args.sglang_context_length}) must be >= max_seq_len ({args.max_seq_len})"
        )
    if args.max_tokens_per_gpu is not None and args.max_tokens_per_gpu < 1:
        raise ValueError(f"max_tokens_per_gpu ({args.max_tokens_per_gpu}) must be >= 1")
    if not (0.0 < args.sglang_mem_fraction_static < 1.0):
        raise ValueError(f"sglang_mem_fraction_static ({args.sglang_mem_fraction_static}) must be in (0, 1)")
    if args.sglang_max_running_requests is not None and args.sglang_max_running_requests < 1:
        raise ValueError(f"sglang_max_running_requests ({args.sglang_max_running_requests}) must be >= 1")
    if args.rollout_health_check_first_wait < 0:
        raise ValueError(f"rollout_health_check_first_wait ({args.rollout_health_check_first_wait}) must be >= 0")
    if args.update_weight_buffer_gb < 1:
        raise ValueError(f"update_weight_buffer_gb ({args.update_weight_buffer_gb}) must be >= 1")
    if args.num_rollout < 1:
        raise ValueError(f"num_rollout ({args.num_rollout}) must be >= 1")
    if args.rollout_batch_size < 1 or args.n_samples_per_prompt < 1 or args.global_batch_size < 1:
        raise ValueError("rollout_batch_size, n_samples_per_prompt, and global_batch_size must be >= 1")
    if args.global_batch_size % dp != 0:
        raise ValueError(f"global_batch_size ({args.global_batch_size}) must be divisible by trainer DP ({dp})")
    if args.global_batch_size > args.rollout_batch_size * args.n_samples_per_prompt:
        raise ValueError(
            f"global_batch_size ({args.global_batch_size}) cannot exceed "
            f"rollout_batch_size * n_samples_per_prompt ({args.rollout_batch_size * args.n_samples_per_prompt})"
        )
    if args.async_max_concurrent_samples is not None and args.async_max_concurrent_samples < args.n_samples_per_prompt:
        raise ValueError(
            f"async_max_concurrent_samples ({args.async_max_concurrent_samples}) must be >= "
            f"n_samples_per_prompt ({args.n_samples_per_prompt})"
        )
    if args.save_checkpoints and args.save_interval < 1:
        raise ValueError(f"save_interval ({args.save_interval}) must be >= 1 when save_checkpoints is enabled")
    if args.session_server_workers < 1:
        raise ValueError(f"session_server_workers ({args.session_server_workers}) must be >= 1")
    if args.kl_loss_coef is not None and args.kl_loss_coef < 0.0:
        raise ValueError(f"kl_loss_coef ({args.kl_loss_coef}) must be >= 0.0")
    if args.use_prometheus and not (1 <= args.prometheus_port <= 65535):
        raise ValueError(f"prometheus_port ({args.prometheus_port}) must be in [1, 65535]")


def _validate(args: ScriptArgs) -> None:
    if args.prepare_only and args.skip_prepare:
        raise ValueError("prepare_only and skip_prepare cannot both be True")
    if not args.skip_prepare:
        _validate_prepare(args)
    if not args.prepare_only:
        _validate_execute(args)


def _redact_train_args(train_args: str) -> str:
    return _WANDB_KEY_RE.sub(r"\1<REDACTED>", train_args)


def prepare(args: ScriptArgs) -> None:
    """Convert HF checkpoint to torch_dist format."""
    _validate_prepare(args)
    extra_args = _convert_extra_args(args)
    if args.print_only:
        print(
            f"convert_checkpoint: model={args.model_name}, convert_num_nodes={args.convert_num_nodes}, "
            f"extra_args={extra_args.strip()}"
        )
        return
    U = args.create_backend()
    U.convert_checkpoint(
        model_name=args.model_name,
        megatron_model_type=args.megatron_model_type,
        num_gpus_per_node=args.num_gpus_per_node,
        multinode=(args.convert_num_nodes > 1),
        num_nodes=args.convert_num_nodes if args.convert_num_nodes > 1 else None,
        extra_args=extra_args,
        dir_dst=args.model_dir,
        hf_checkpoint=args.hf_checkpoint,
        megatron_path=args.megatron_path,
    )


def _train_args(args: ScriptArgs) -> str:
    ckpt_args = f"--hf-checkpoint {args.hf_checkpoint} --ref-load {args.ref_load} "
    if args.save_checkpoints:
        ckpt_dir = f"{args.run_dir}/ckpt"
        ckpt_args += f"--load {args.load_dir or ckpt_dir} --save {ckpt_dir} --save-interval {args.save_interval} "
    elif args.load_dir:
        ckpt_args += f"--load {args.load_dir} "

    rollout_args = (
        "--fully-async "
        f"--prompt-data {args.prompt_data} "
        "--input-key prompt "
        "--metadata-key metadata "
        "--rollout-shuffle "
        f"--rollout-seed {args.rollout_seed} "
        f"--num-rollout {args.num_rollout} "
        f"--rollout-batch-size {args.rollout_batch_size} "
        f"--n-samples-per-prompt {args.n_samples_per_prompt} "
        "--rollout-temperature 0.8 "
        f"--rollout-max-response-len {args.rollout_max_response_len} "
        f"--max-seq-len {args.max_seq_len} "
        "--dynamic-sampling-filter-path miles.rollout.filter_hub.dynamic_sampling_filters.check_no_aborted "
        f"--global-batch-size {args.global_batch_size} "
        "--balance-data "
        f"--pause-generation-mode {args.pause_generation_mode} "
        f"--async-max-concurrent-samples {args.async_max_concurrent_samples} "
        "--rollout-submission-granularity sample "
    )

    print(
        f"Disagg split: {args.train_num_nodes} nodes ({args.train_gpus} GPUs) training "
        f"[TP={args.train_tp}, PP={args.train_pp}, CP={args.train_cp}, EP={args.train_ep}, ETP={args.train_etp}], "
        f"{args.rollout_num_nodes} nodes ({args.rollout_gpus} GPUs) inference"
    )

    perf_args = (
        f"--tensor-model-parallel-size {args.train_tp} "
        "--sequence-parallel "
        f"--pipeline-model-parallel-size {args.train_pp} "
        f"--context-parallel-size {args.train_cp} "
        f"--expert-model-parallel-size {args.train_ep} "
        f"--expert-tensor-parallel-size {args.train_etp} "
        "--recompute-granularity full "
        "--recompute-method uniform "
        "--recompute-num-layers 1 "
        "--use-dynamic-batch-size "
        f"--max-tokens-per-gpu {args.max_tokens_per_gpu} "
        "--log-probs-chunk-size 4096 "
    )

    kl_coef = args.kl_loss_coef if args.kl_loss_coef is not None else 0.0
    grpo_args = (
        "--advantage-estimator grpo "
        f"{'--use-kl-loss ' if args.use_kl_loss else ''}"
        f"--kl-loss-coef {kl_coef} "
        "--kl-loss-type low_var_kl "
        "--entropy-coef 0.00 "
        "--eps-clip 0.2 "
        "--eps-clip-high 0.28 "
    )
    if args.use_tis:
        grpo_args += "--use-tis --tis-clip 2.0 --tis-clip-low 0.0 "

    optimizer_args = (
        "--optimizer adam "
        "--lr 1e-6 "
        "--lr-decay-style constant "
        "--weight-decay 0.1 "
        "--adam-beta1 0.9 "
        "--adam-beta2 0.98 "
    )
    if args.optimizer_cpu_offload:
        optimizer_args += "--optimizer-cpu-offload --overlap-cpu-optimizer-d2h-h2d "
    if args.use_precision_aware_optimizer:
        optimizer_args += "--use-precision-aware-optimizer "

    sglang_world_size = args.rollout_num_gpus_per_engine
    num_engines = args.rollout_gpus // sglang_world_size
    print(
        f"Inference: {num_engines} engines x {sglang_world_size} GPUs/engine "
        f"(TP={sglang_world_size}, EP={sglang_world_size})"
    )
    sglang_args = (
        f"--rollout-num-gpus-per-engine {sglang_world_size} "
        f"--sglang-mem-fraction-static {args.sglang_mem_fraction_static} "
        f"--sglang-context-length {args.sglang_context_length} "
        "--sglang-mamba-radix-cache-strategy extra_buffer "
        "--sglang-tool-call-parser qwen3_coder "
        "--sglang-reasoning-parser qwen3 "
        "--sglang-router-port 31000 "
        f"--sglang-ep-size {sglang_world_size} "
    )
    max_running_requests = args.sglang_max_running_requests
    if args.enable_spec:
        sglang_args += (
            "--sglang-speculative-algorithm EAGLE "
            "--sglang-speculative-num-steps 2 "
            "--sglang-speculative-eagle-topk 1 "
            "--sglang-speculative-num-draft-tokens 3 "
        )
        if max_running_requests is None and args.async_max_concurrent_samples is not None:
            max_running_requests = max(256, args.async_max_concurrent_samples)
    if max_running_requests is not None:
        sglang_args += f"--sglang-max-running-requests {max_running_requests} "
    if args.update_weight_transfer_mode == "p2p":
        sglang_args += "--sglang-remote-instance-weight-loader-start-seed-via-transfer-engine "

    external_host_arg = (
        f"--session-server-external-host {args.session_server_external_host} "
        if args.session_server_external_host
        else ""
    )

    agent_args = (
        "--custom-generate-function-path miles.rollout.generate_hub.agentic_tool_call.generate "
        "--custom-agent-function-path swe_agent_function.run "
        "--custom-rm-path generate.reward_func "
        "--tito-model qwen35 "
        "--use-session-server v2 "
        "--session-server-port 30000 "
        f"--session-server-workers {args.session_server_workers} "
        f"{external_host_arg}"
    )

    misc_args = (
        "--attention-dropout 0.0 "
        "--hidden-dropout 0.0 "
        f"--update-weight-transfer-mode {args.update_weight_transfer_mode} "
        f"--update-weight-buffer-size {args.update_weight_buffer_gb * 1024**3} "
        f"--actor-num-nodes {args.train_num_nodes} "
        f"--actor-num-gpus-per-node {args.num_gpus_per_node} "
        f"--num-gpus-per-node {args.num_gpus_per_node} "
        f"--rollout-num-gpus {args.rollout_gpus} "
        f"--rollout-health-check-first-wait {args.rollout_health_check_first_wait} "
        "--attention-softmax-in-fp32 "
        "--attention-backend flash "
        "--grad-reduce-in-bf16 "
    )
    if args.check_weight_update_equal:
        misc_args += "--check-weight-update-equal --check-weight-update-skip-list visual "

    traces_dir = args.save_traces_dir or f"{args.run_dir}/traces"
    if traces_dir != "disabled":
        misc_args += f"--dump-details {traces_dir} "

    debug_args = "--debug-rollout-only " if args.mode == "debug_rollout_only" else ""

    wandb_args = ""
    if args.wandb_key:
        wandb_args = (
            "--use-wandb "
            f"--wandb-project {args.wandb_project} "
            f"--wandb-group {args.wandb_run_name} "
            f"--wandb-key {shlex.quote(args.wandb_key)} "
        )
        if args.wandb_team:
            wandb_args += f"--wandb-team {args.wandb_team} "
        if args.disable_wandb_random_suffix:
            wandb_args += "--disable-wandb-random-suffix "

    prometheus_args = ""
    if args.use_prometheus:
        prometheus_args = (
            "--use-prometheus "
            f"--prometheus-port {args.prometheus_port} "
            f"--prometheus-run-name {args.prometheus_run_name} "
        )

    extra = f"{args.extra_args.strip()} " if args.extra_args.strip() else ""

    return (
        f"{ckpt_args}"
        f"{rollout_args}"
        f"{optimizer_args}"
        f"{grpo_args}"
        f"{wandb_args}"
        f"{prometheus_args}"
        f"{perf_args}"
        f"{sglang_args}"
        f"{agent_args}"
        f"{misc_args}"
        f"{debug_args}"
        f"{extra}"
    )


def execute(args: ScriptArgs) -> None:
    _validate_execute(args)
    train_args = _train_args(args)

    extra_env_vars = {
        "SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK": "true",
        "AGENT_SERVER_URL": args.agent_server_url,
        "AGENT_MODEL_NAME": args.agent_model_name,
        "HARBOR_TASKS_DIR": args.harbor_tasks_dir,
    }
    if args.enable_spec:
        extra_env_vars["SGLANG_ENABLE_SPEC_V2"] = "1"

    print(f"megatron model type: {args.megatron_model_type}")
    print(f"train_args: {_redact_train_args(train_args)}")
    print(f"extra_env_vars: {extra_env_vars}")
    if args.print_only:
        return

    U = args.create_backend()
    U.execute_train(
        train_args=train_args,
        num_gpus_per_node=args.num_gpus_per_node,
        megatron_model_type=args.megatron_model_type,
        train_script="train_async.py",
        megatron_path=args.megatron_path,
        extra_env_vars=extra_env_vars,
        extra_python_paths=[str(SCRIPT_DIR)],
    )


@command_utils.dataclass_cli
def main(args: ScriptArgs) -> None:
    _validate(args)
    if not args.skip_prepare:
        prepare(args)
    if args.prepare_only:
        return
    execute(args)


if __name__ == "__main__":
    typer.run(main)
