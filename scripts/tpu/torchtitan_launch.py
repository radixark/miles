"""What the TPU launchers share: GRPO on TPU v7x, torchtitan trainer + sglang-torchtpu rollout.

The host's 8 TensorCores form one slice that the two jobs share. sglang serves the policy on devices 4-7 (chips 2-3),
as one TP4 server or, with `--engine-tp 1|2`, as 4 or 2 smaller servers side by side; the torchtitan trainer runs
as 4 ranks on devices 0-3 (chips 0-1) and drives those servers as external rollout engines. Weights reach every
server device to device over ICI (`--update-weight-transfer-mode ici`). With `--true-on-policy` the two jobs share
one chip instead: the trainer on core 0, a TP1 engine on core 1. With `--opd` a third job joins the slice: the
trainer on devices 0-1, a TP4 engine on 2-5 and a TP2 teacher on 6-7.
Pruned policies can also use two hosts in one slice, one per job.
scripts/tpu/README.md describes the environment both expect.
"""

import dataclasses
import json
import os
import shlex
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, get_args

from miles.utils.external_utils import command_utils

TitanFp8Recipe = Literal["rowwise", "rowwise_with_gw_hp"]

SEQ_LEN = 8192


@dataclass(frozen=True)
class _Layout:
    """Which devices each job takes; together they form the shared slice."""

    trainer_devices: int
    engine_devices: int
    # TORCH_TPU_TOPOLOGY of the slice; v7x adds a cores-per-chip dimension
    topology: str
    # the OPD teacher's devices, after the engine's; it joins the slice but never receives weights
    teacher_devices: int = 0

    @property
    def slice_size(self) -> int:
        return self.trainer_devices + self.engine_devices + self.teacher_devices

    @property
    def engine_base_device(self) -> int:
        return self.trainer_devices

    @property
    def teacher_base_device(self) -> int:
        return self.trainer_devices + self.engine_devices


# the whole host: trainer on devices 0-3, a TP4 engine on devices 4-7
_WHOLE_HOST = _Layout(trainer_devices=4, engine_devices=4, topology="2,2,1,2")
# two v7x hosts: the trainer and the engine each own all eight local devices
_TWO_HOSTS = _Layout(trainer_devices=8, engine_devices=8, topology="2,2,2,2")
# one chip: trainer on core 0, a TP1 engine on core 1. True on-policy serves TP1 only (a TP split rounds partial
# sums), and ICI weight sync pairs trainer rank i with engine TP rank i.
_ONE_CHIP = _Layout(trainer_devices=1, engine_devices=1, topology="1,1,1,2")
# on-policy distillation: trainer on devices 0-1, a TP4 student engine on 2-5, a TP2 teacher on 6-7
_OPD = _Layout(trainer_devices=2, engine_devices=4, topology="2,2,1,2", teacher_devices=2)
# TpuPlatform.weight_transfer_modes; the launcher does not import torch_tpu to read it
WEIGHT_TRANSFER_MODE = "ici"


@dataclass(frozen=True)
class TitanTpuModel:
    """What a launcher fixes about its model; the rest is the shared recipe."""

    # the checkpoint's directory under --model-dir
    name: str
    titan_model_name: str
    titan_model_flavor: str
    is_moe: bool
    sglang_args: str = ""
    # environment assignments for the sglang server, e.g. "NAME=value "
    sglang_env: str = ""
    # environment assignments added when --rollout-fp8 is set, e.g. "SGLANG_FP8_IGNORED_LAYERS=... "
    sglang_fp8_env: str = ""
    # trainer module-name substrings kept in BF16 under --train-fp8, the layers sglang_fp8_env keeps BF16 on the engine
    titan_fp8_filter_fqns: str = ""
    # how rollouts are prompted and scored; math grades the last \boxed{}, deepscaler only after </think>, which a
    # thinking-off response lacks
    rollout_args: str = "--rm-type math "
    # the AIME eval set's directory under --data-dir, graded like the rollouts
    eval_data: str = "aime-2024"
    # the grader an --opd run gives the eval set itself, since the run's reward hook asks the teacher; a model
    # without one has no --opd recipe
    opd_eval_rm_type: str | None = None
    train_args: str = ""
    # Bound the attention matrix for short integration checks that use the eager attention reference.
    smoke_context: int | None = None
    # JSON string passed to --apply-chat-template-kwargs; empty omits the flag
    chat_template_kwargs: str = '{"enable_thinking":false}'
    # direct traces the engine's programs without dynamo: faster decode, a shorter startup, and warmup programs kept
    # across runs (--compile-cache-dir)
    compile_tracer: Literal["direct", "dynamo"] = "direct"

    def replay_routing(self, *, true_on_policy: bool) -> bool:
        # True on-policy already uses the engine's routing in both MoE passes.
        return self.is_moe and not true_on_policy


@dataclass(frozen=True)
class _Recipe:
    # None: one pass over the prompt set (--num-epoch 1)
    num_rollout: int | None
    rollout_batch_size: int
    n_samples_per_prompt: int
    max_response_len: int
    global_batch_size: int
    enable_eval: bool


_RECIPES: dict[str, _Recipe] = {
    # the fewest rollouts that send trained weights to the engine: train.py syncs none after the last step
    "two_step": _Recipe(2, 8, 4, 7168, 32, enable_eval=False),
    "smoke": _Recipe(3, 8, 4, 7168, 32, enable_eval=False),
    "bench": _Recipe(4, 16, 8, 7168, 128, enable_eval=False),
    "full": _Recipe(100, 16, 8, 7168, 128, enable_eval=True),
    "epoch": _Recipe(None, 16, 8, 7168, 128, enable_eval=True),
}


@dataclass
class ScriptArgs(command_utils.ExecuteTrainConfig):
    run_id: str = command_utils.create_run_id()
    recipe: Literal["two_step", "smoke", "bench", "full", "epoch"] = "full"
    model_dir: str = "/root/models"
    data_dir: str = "/root/datasets"
    sglang_port: int = 30000
    # sglang-torchtpu defaults to fp8 without scales, whose logprobs drift from the bf16 trainer's
    kv_cache_dtype: str = "bfloat16"
    sglang_env_script: str = "/sgl-workspace/sglang/benchmark/tpu/common_env.sh"
    slice_port_base: int = 30100
    extra_args: str = ""
    # the engine keeps generating while the trainer trains (--fully-async), driven by train_async.py
    fully_async: bool = False
    # train true on-policy: the engine serves in sglang-torchtpu's true on-policy mode and the trainer runs its ops,
    # so trainer log-probs equal the rollout's bit for bit; one chip (_ONE_CHIP)
    true_on_policy: bool = False
    # the engine shares this host's TPU session, so a run must not SIGKILL anything holding a TPU
    graceful_ray_stop: bool = True
    # keeps compiled programs across runs: the trainer's in torch_tpu's tier-3 cache, so a rerun's step 0 loads them,
    # and the engine's warmup programs in sglang-torchtpu's lowered-graph store under engine/
    compile_cache_dir: str = ""
    # compiles the first step's programs while the engine starts; off for a run whose options the warmup refuses
    compile_warmup: bool = True
    # score centering (--loss-type score_centering) on both commands: the engine serves an fp32 LM head and returns
    # each token's top candidates, whose log-probs the trainer's loss scores
    score_centering: bool = False
    # channelwise W8A8 FP8 on sglang-torchtpu (--quantization fp8 --tpu-fp8-runtime channelwise)
    rollout_fp8: bool = False
    # matching dynamic rowwise W8A8 FP8 GEMMs on the torchtitan trainer (--titan-fp8-recipe)
    train_fp8: bool = False
    titan_fp8_recipe: TitanFp8Recipe | None = None
    # devices per sglang server; 0 = all of the layout's engine devices as one server (a TP4 server on devices 4-7).
    # 2 or 1 start 2 or 4 servers side by side, each on its own devices, slice ranks and port (--sglang-port, +10,
    # ..), for a model whose decode step is latency-bound
    engine_tp: int = 0
    # on-policy distillation from --opd-teacher (a checkpoint directory under --model-dir) in the _OPD layout; the
    # reward is the teacher's sampled-token reverse KL only
    opd: bool = False
    opd_teacher: str = "Qwen3-8B"
    opd_teacher_port: int = 30010
    # train_async.py: generates rollout N+1 while training on N, so samples are one weight update old
    async_train: bool = False
    # requests each sglang server decodes at once (also its torch.compile batch bucket); None = every sample of a
    # rollout step (--rollout-batch-size x --n-samples-per-prompt of the recipe), so a step's samples decode as one wave
    max_running_requests: int | None = None

    @property
    def compile_warmup_enabled(self) -> bool:
        # the warmup's synthetic batch carries neither rollout top-k log-probs nor teacher log-probs (--use-opd)
        return self.compile_warmup and not self.score_centering and not self.opd

    @property
    def slice_hosts(self) -> tuple[str, ...]:
        return ("localhost",)

    @property
    def engine_devices(self) -> int:
        return _layout(self).engine_devices

    def __post_init__(self) -> None:
        if self.titan_fp8_recipe is not None and not self.train_fp8:
            raise ValueError("--titan-fp8-recipe requires --train-fp8")
        if self.titan_fp8_recipe is not None and self.titan_fp8_recipe not in get_args(TitanFp8Recipe):
            raise ValueError(
                f"--titan-fp8-recipe {self.titan_fp8_recipe!r}: expected one of {get_args(TitanFp8Recipe)}"
            )
        if self.true_on_policy and (self.rollout_fp8 or self.train_fp8):
            raise ValueError("--true-on-policy serves and trains unquantized; drop --rollout-fp8 / --train-fp8")
        if self.score_centering and self.opd:
            raise ValueError("--score-centering is incompatible with --opd")
        if self.true_on_policy and self.score_centering:
            raise ValueError("--score-centering is incompatible with --true-on-policy")
        if self.true_on_policy and self.opd:
            raise ValueError("--true-on-policy runs on one chip, which leaves no devices for the --opd teacher")
        if self.async_train and self.fully_async:
            raise ValueError("pass only one of --async-train (one-step async) and --fully-async")
        if self.train_fp8 and not self.rollout_fp8:
            raise ValueError(
                "--train-fp8 requires --rollout-fp8 (on both the sglang and train commands) so rollout and training "
                "share channelwise W8A8 FP8 forward numerics"
            )

        if self.max_running_requests is not None and self.max_running_requests <= 0:
            raise ValueError(f"--max-running-requests must be positive, got {self.max_running_requests}")

    def engine_port(self, index: int) -> int:
        # sglang reserves --port + 233 .. + 239 for its own sockets, so consecutive servers sit 10 ports apart
        return self.sglang_port + 10 * index


# the associative-scan emitter off: libtpu >= 0.0.44 miscompiles cumulative ops for lengths not a multiple of 1024
_SCAN_EMITTER_OFF = "--xla_tpu_use_associative_scan_emitter=false"
# sglang-torchtpu's benchmark/tpu/common_env.sh flags (exporting LIBTPU_INIT_ARGS replaces them there), with scoped
# VMEM at the v7x maximum
_ENGINE_LIBTPU_ARGS = (
    "--xla_tpu_scoped_vmem_limit_kib=65472 "
    "--xla_tpu_enable_async_collective_fusion=true "
    "--xla_tpu_overlap_compute_collective_tc=true "
    "--xla_tpu_enable_async_collective_fusion_multiple_steps=true "
    "--xla_tpu_enable_latency_hiding_scheduler=true "
    "--xla_latency_hiding_scheduler_rerun=10 "
    "--xla_tpu_all_gather_collective_matmul_mode=post_spmd_conservative "
    "--xla_tpu_reduce_scatter_collective_matmul_mode=post_spmd_conservative "
    "--xla_tpu_enable_sparse_core_collective_offload_all_reduce=false "
    "--xla_tpu_offload_gather_to_sparsecore=false "
    "--xla_tpu_enable_sparse_core_collective_offload_reduce_scatter=false "
    f"{_SCAN_EMITTER_OFF}"
)
# the engine's other flags change neither the trainer's compile time nor its step time
_TRAINER_LIBTPU_ARGS = _SCAN_EMITTER_OFF


def _layout(args: ScriptArgs) -> _Layout:
    if len(args.slice_hosts) == 2:
        return _TWO_HOSTS
    if args.true_on_policy:
        return _ONE_CHIP
    return _OPD if args.opd else _WHOLE_HOST


# sglang-torchtpu's default --nccl-port is a random free port per server; two servers started together on one host can
# draw the same one. Servers started side by side get the port sgl-project/sglang-torchtpu#2428 derives from --port,
# under its rule: only below Linux's default ephemeral range (sglang keeps the rendezvous out of it), else the server
# draws its own
_NCCL_PORT_DELTA = 466
_EPHEMERAL_PORTS_START = 32768


def _engine_tp(args: ScriptArgs) -> int:
    return args.engine_tp or _layout(args).engine_devices


def _num_engines(args: ScriptArgs) -> int:
    return _layout(args).engine_devices // _engine_tp(args)


def _nccl_port(args: ScriptArgs, index: int) -> int | None:
    if _num_engines(args) == 1:
        return None
    port = args.engine_port(index) + _NCCL_PORT_DELTA
    return port if port < _EPHEMERAL_PORTS_START else None


def _validate_engine_layout(args: ScriptArgs) -> None:
    engine_devices = _layout(args).engine_devices
    if _engine_tp(args) not in (1, 2, engine_devices) or engine_devices % _engine_tp(args):
        raise ValueError(f"--engine-tp {args.engine_tp} must be 1, 2 or {engine_devices} (the engine devices)")
    if args.opd and _num_engines(args) > 1:
        # the servers after the first take --sglang-port + 10, + 20 ..., where --opd-teacher-port sits by default
        raise ValueError("--opd serves the policy as one server; leave --engine-tp unset")
    # a MoE launcher takes --engine-tp 4 only: under ICI weight transfer miles_validate_args requires
    # --sglang-ep-size == --rollout-num-gpus-per-engine (--engine-tp) == the trainer ranks (4)


def _extra_args_int(extra_args: str, flag: str) -> int | None:
    """The last value `flag` takes in `extra_args` (`--flag N` or `--flag=N`), as train.py's argparse reads it."""
    tokens = shlex.split(extra_args)
    value = None
    for i, token in enumerate(tokens):
        if token == flag and i + 1 < len(tokens):
            value = tokens[i + 1]
        elif token.startswith(f"{flag}="):
            value = token.split("=", 1)[1]
    if value is None:
        return None
    if int(value) <= 0:
        raise ValueError(f"--extra-args {flag} must be positive, got {value}")
    return int(value)


def _samples_per_step(args: ScriptArgs, recipe: _Recipe | None = None) -> int:
    """A rollout step's samples: the recipe's batch x samples per prompt, after any `--extra-args` override of either.

    The sglang and train commands run in separate processes, so each derives this from its own `--recipe` and
    `--extra-args`; both commands must be given the same ones.
    """
    recipe = recipe or _RECIPES[args.recipe]
    batch = _extra_args_int(args.extra_args, "--rollout-batch-size")
    n_samples = _extra_args_int(args.extra_args, "--n-samples-per-prompt")
    return (recipe.rollout_batch_size if batch is None else batch) * (
        recipe.n_samples_per_prompt if n_samples is None else n_samples
    )


def _max_running_requests(args: ScriptArgs) -> int:
    """Each server's running-request cap: a rollout step's samples all at once, unless the caller sized it.

    A cap below the samples a server receives splits the step into sequential waves, and each wave waits for its
    longest sample before the next can start. With --engine-tp servers side by side each keeps the whole step's
    count, as the fixed 128 did, so an uneven split between them still decodes as one wave.
    """
    return _samples_per_step(args) if args.max_running_requests is None else args.max_running_requests


def _running_requests_log_line(args: ScriptArgs) -> str:
    """The sglang command's log line; train prints its samples per step, so a mismatch shows in the two logs."""
    source = "samples per rollout step" if args.max_running_requests is None else "--max-running-requests"
    return (
        f"engine running-request cap {_max_running_requests(args)} ({source}; recipe {args.recipe}, "
        f"{_samples_per_step(args)} samples per rollout step)"
    )


def _shared_slice(args: ScriptArgs, rank_offset: int) -> str:
    """The shared-slice spec of a job whose ranks start at `rank_offset`; the store sits after the builders."""
    size = _layout(args).slice_size
    return f"{rank_offset},{size},{args.slice_hosts[0]}:{args.slice_port_base + size}"


def _clear_chip_masks(args: ScriptArgs | None = None) -> None:
    if args is not None and len(args.slice_hosts) == 2:
        # Each job is local to one host. Only the slice builders span hosts.
        os.environ.pop("TPU_WORKER_HOSTNAMES", None)
        os.environ.pop("TPU_VISIBLE_DEVICES", None)
    # both jobs address the whole host's slice; a chip mask hangs libtpu's session setup
    for key in ("TPU_VISIBLE_CHIPS", "TPU_CHIPS_PER_HOST_BOUNDS", "TPU_HOST_BOUNDS"):
        os.environ.pop(key, None)


def tpu_slice_env(
    *,
    topology: str,
    slicebuilder_addresses: str,
    libtpu_args: str = _ENGINE_LIBTPU_ARGS,
    tier2_cache: str = "disabled",
) -> dict[str, str]:
    """Shared TPU slice environment: topology, slice builders, libtpu flags, inductor cache, and log levels."""
    return {
        "TORCH_TPU_TOPOLOGY": topology,
        "TORCH_TPU_SLICEBUILDER_ADDRESSES": slicebuilder_addresses,
        "LIBTPU_INIT_ARGS": os.environ.get("LIBTPU_INIT_ARGS", libtpu_args),  # a caller's flag set wins
        # the engine compiles each program itself; the trainer shares its programs across ranks (tpu_trainer_env)
        "TORCH_TPU_TIER2_COMPILATION_CACHE": tier2_cache,
        # these store torch_tpu programs without their devices: a 4-rank job would load the 8-device engine's
        "TORCHINDUCTOR_FX_GRAPH_CACHE": "0",
        "TORCHINDUCTOR_AUTOGRAD_CACHE": "0",
        "TPU_STDERR_LOG_LEVEL": os.environ.get("TPU_STDERR_LOG_LEVEL", "1"),
        "TPU_MIN_LOG_LEVEL": os.environ.get("TPU_MIN_LOG_LEVEL", "1"),
        "TF_CPP_MIN_LOG_LEVEL": os.environ.get("TF_CPP_MIN_LOG_LEVEL", "1"),
    }


def tpu_trainer_env(
    *,
    topology: str,
    slicebuilder_addresses: str,
    compile_cache_dir: str = "",
    shared_slice: str | None = None,
    extra_env: dict[str, str] | None = None,
) -> dict[str, str]:
    """Shared TorchTitan TPU trainer environment for both single-slice ICI and multi-slice tpu-sync launchers."""
    compile_cache = {"TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT": compile_cache_dir} if compile_cache_dir else {}
    shared_slice_env = {"MILES_TPU_SHARED_SLICE": shared_slice} if shared_slice is not None else {}
    sglang_admin_key = (
        {"SGLANG_ADMIN_API_KEY": admin_api_key} if (admin_api_key := os.environ.get("SGLANG_ADMIN_API_KEY")) else {}
    )
    base = tpu_slice_env(
        topology=topology,
        slicebuilder_addresses=slicebuilder_addresses,
        libtpu_args=_TRAINER_LIBTPU_ARGS,
        # one rank compiles each program and the others load it; torch_tpu's tier-3 cache needs this tier on
        tier2_cache="miles_trainer",
    )
    return {
        **base,
        **compile_cache,
        "MILES_ACCELERATOR": "tpu",
        **shared_slice_env,
        # wandb's system-stats sampler polls the node's TPU device plugin, whose restarts kill TPU sessions
        "WANDB_X_DISABLE_STATS": "true",
        # no NVLink on a TPU host; naming it spares execute_train's nvidia-smi probe
        "NCCL_NVLS_ENABLE": "0",
        **sglang_admin_key,
        **(extra_env or {}),
    }


def _slice_builders(args: ScriptArgs) -> tuple[str, dict[str, str]]:
    """Enumerate slice ranks in host order and map each rank back to a local device."""
    hosts = args.slice_hosts
    devices = _layout(args).slice_size // len(hosts)
    addresses = ",".join(f"{host}:{args.slice_port_base + index}" for host in hosts for index in range(devices))
    host_env = {"TORCH_TPU_DEVICES_PER_HOST": str(devices)} if len(hosts) > 1 else {}
    return addresses, host_env


def _slice_env(args: ScriptArgs, libtpu_args: str) -> dict[str, str]:
    addresses, host_env = _slice_builders(args)
    env = tpu_slice_env(
        topology=_layout(args).topology,
        slicebuilder_addresses=addresses,
        libtpu_args=libtpu_args,
    )
    return env | host_env


# Shared Qwen3.5 / Qwen3.6 / Qwen3.8 GDN engine & FP8 settings (reused by single-host and multi-slice launchers).
# Warmup compiles the smallest extend buckets only for the multimodal variant, so a short text-only extend (a
# prefix-cache hit) recompiles and fails_on_recompile kills the schedulers.
QWEN35_ENGINE_ARGS = "--tpu-compile-tokens 128 256 512 1024 2048 "
# An empty ladder skips the vision tower's precompile (~14 of ~17 startup minutes); rollouts are text only.
QWEN35_ENGINE_ENV = "SGLANG_TPU_VIT_PRECOMPILE_SIZES='' "
# GDN linear-attention gate projections (in_proj_ba / in_proj_b / in_proj_a) can shard to row counts % 16 != 0
# (e.g. 27B at TP4: 2 * 48 / 4 = 24), so keep them in BF16 on both the FP8 engine and trainer.
QWEN35_FP8_ENGINE_ENV = "SGLANG_FP8_IGNORED_LAYERS=in_proj_ba,in_proj_b,in_proj_a "
QWEN35_TITAN_FP8_FILTER = "in_proj_a in_proj_b"


def tpu_engine_flags(
    *,
    kv_cache_dtype: str,
    context_length: int = SEQ_LEN,
    compile_tracer: str = "direct",
) -> str:
    """Shared TPU sglang server flags for single-host (student/teacher) and multi-slice engines."""
    return (
        "--device tpu "
        "--dtype bfloat16 "
        "--grammar-backend none "
        # disables the piecewise prefill graph, which TPU does not implement
        "--enable-torch-compile "
        f"--tpu-compile-tracer {compile_tracer} "
        # pallas_tpu_rpa_batched needs pages of at least 256 tokens
        "--attention-backend pallas_tpu_rpa_batched "
        "--page-size 256 "
        f"--kv-cache-dtype {kv_cache_dtype} "
        f"--context-length {context_length} "
        "--chunked-prefill-size 2048 "
    )


def _engine_flags(args: ScriptArgs, compile_tracer: str) -> str:
    """The server flags the student engine and the OPD teacher share."""
    return tpu_engine_flags(kv_cache_dtype=args.kv_cache_dtype, compile_tracer=compile_tracer)


def serve_opd_teacher(args: ScriptArgs) -> None:
    """Serve the --opd-teacher checkpoint on the teacher's devices (6-7) of the shared slice in the foreground.

    It answers prefill-only scoring requests, so it needs prompt log-probs, which sglang-torchtpu serves only behind
    SGLANG_TPU_ENABLE_PROMPT_LOGPROB.
    """
    args = dataclasses.replace(args, opd=True)  # the teacher exists only in the --opd layout
    U = args.create_backend()
    _clear_chip_masks(args)
    os.environ.update(_slice_env(args, _ENGINE_LIBTPU_ARGS))  # backend-parity-exempt: the server below reads it
    layout = _layout(args)
    compile_cache_env, compile_cache_args = _compile_cache(args, "direct", subdir="opd_teacher")
    U.exec_command_cpu(
        f"source {args.sglang_env_script} && "
        f"SGLANG_TPU_SHARED_SLICE={_shared_slice(args, rank_offset=layout.teacher_base_device)} "
        "SGLANG_TPU_ENABLE_PROMPT_LOGPROB=1 "
        "SGLANG_TPU_USE_SEQ_ALONG_LANE_KV=1 "
        f"{compile_cache_env}"
        "python3 -m sglang.launch_server "
        f"--model-path {args.model_dir}/{args.opd_teacher} "
        f"{_engine_flags(args, compile_tracer='direct')}"
        f"--tp-size {layout.teacher_devices} "
        f"--base-gpu-id {layout.teacher_base_device} "
        "--gpu-id-step 1 "
        "--mem-fraction-static 0.7 "
        f"{compile_cache_args}"
        f"--host 0.0.0.0 --port {args.opd_teacher_port}"
    )


def serve_sglang(args: ScriptArgs, model: TitanTpuModel) -> None:
    """Serve the policy in the foreground on devices 4-7 (2-5 with --opd, core 1 with --true-on-policy): one server,
    or --engine-tp smaller ones side by side."""
    _validate_engine_layout(args)
    U = args.create_backend()
    _clear_chip_masks(args)
    os.environ.update(_slice_env(args, _ENGINE_LIBTPU_ARGS))  # backend-parity-exempt: the server below reads it
    print(f"sglang: {_running_requests_log_line(args)}", flush=True)
    servers = [_sglang_server_command(args, model, index) for index in range(_num_engines(args))]
    if len(servers) == 1:
        U.exec_command_cpu(f"source {args.sglang_env_script} && {servers[0]}")
        return
    # every server is a direct background job of this shell, so the env script applies to all of them and the kill
    # below reaches each one; the first keeps this terminal, the others log to sglang-<port>.log in the directory the
    # launcher runs in. The first to exit ends them all, as one server's exit ends the single-server command.
    # A SIGTERM to this shell alone never reaches the servers, and a background job of a shell without job control
    # may ignore SIGINT: the trap stops them on Ctrl-C, SIGTERM or any exit of the shell, and an interrupted
    # `wait -n` falls through to the kill + wait below, so the shell still outlives the servers
    launches = " ".join(
        f"({command}) {'' if index == 0 else f'> sglang-{args.engine_port(index)}.log 2>&1 '}& "
        for index, command in enumerate(servers)
    )
    U.exec_command_cpu(
        f"source {args.sglang_env_script} || exit 1; "
        "trap 'kill $(jobs -p) 2> /dev/null' EXIT INT TERM; "
        f"{launches}"
        "wait -n; status=$?; kill $(jobs -p) 2> /dev/null; wait; exit $status"
    )


def _compile_cache(args: ScriptArgs, compile_tracer: str, subdir: str = "engine") -> tuple[str, str]:
    """(env assignments, server flags) that load compiled programs from --compile-cache-dir/<subdir>."""
    # the direct tracer's store hands back each warmup program it holds and traces, compiles and saves the rest;
    # under dynamo the flag loads a bundle saved beforehand, keyed by nothing, so a dynamo engine compiles cold
    if not (args.compile_cache_dir and compile_tracer == "direct"):
        return "", ""
    # the store keys the environment; these two are new on every launch, so keyed, no run would find another's
    return (
        "SGLANG_TPU_LOWERED_GRAPH_UNKEYED_ENV=SGLANG_ADMIN_API_KEY,TORCH_TPU_INTERNAL_TOPMOST_PID ",
        f"--unsafe-load-torch-compile-bundle {args.compile_cache_dir}/{subdir} ",
    )


def _sglang_server_command(args: ScriptArgs, model: TitanTpuModel, index: int) -> str:
    """Server `index`: devices engine_base + index * tp .., the slice ranks behind the trainer's, port --sglang-port
    + 10 index."""
    layout = _layout(args)
    compile_cache_env, compile_cache_args = _compile_cache(args, model.compile_tracer)
    first_device = (0 if len(args.slice_hosts) == 2 else layout.engine_base_device) + index * _engine_tp(args)
    rank_offset = layout.trainer_devices + index * _engine_tp(args)
    return (
        f"SGLANG_TPU_SHARED_SLICE={_shared_slice(args, rank_offset=rank_offset)} "
        f"{'SGLANG_TPU_ENABLE_TRUE_ON_POLICY=1 ' if args.true_on_policy else ''}"
        # the batched ragged paged attention reads this KV layout fastest; the cache stays bf16
        "SGLANG_TPU_USE_SEQ_ALONG_LANE_KV=1 "
        f"{model.sglang_env}"
        f"{model.sglang_fp8_env if args.rollout_fp8 else ''}"
        f"{compile_cache_env}"
        "python3 -m sglang.launch_server "
        f"--model-path {args.model_dir}/{model.name} "
        f"{tpu_engine_flags(kv_cache_dtype=args.kv_cache_dtype, compile_tracer=model.compile_tracer, context_length=model.smoke_context or SEQ_LEN)}"
        f"--tp-size {_engine_tp(args)} "
        f"--base-gpu-id {first_device} "
        "--gpu-id-step 1 "
        # no other job shares the engine's devices; the rest of HBM holds XLA's program buffers
        "--mem-fraction-static 0.7 "
        # a rollout step's samples (128 for the bench and full recipes) decode as one wave
        f"--max-running-requests {_max_running_requests(args)} "
        f"--torch-compile-max-bs {_max_running_requests(args)} "
        f"{model.sglang_args}"
        f"{'--quantization fp8 --tpu-fp8-runtime channelwise ' if args.rollout_fp8 else ''}"
        f"{'--enable-return-routed-experts ' if model.replay_routing(true_on_policy=args.true_on_policy) else ''}"
        f"{'--enable-fp32-lm-head ' if args.score_centering else ''}"
        f"{compile_cache_args}"
        f"{f'--nccl-port {nccl_port} ' if (nccl_port := _nccl_port(args, index)) is not None else ''}"
        f"--host 0.0.0.0 --port {args.engine_port(index)}"
    )


def prepare_model_and_data(
    args: ScriptArgs, model_commands: Sequence[str], dataset_commands: Sequence[str] = ()
) -> None:
    """Make the checkpoint with `model_commands`, fetch the datasets, then derive any with `dataset_commands`.

    Each command skips what is already there.
    """
    U = args.create_backend()
    U.exec_command_cpu(f"mkdir -p {args.model_dir} {args.data_dir}")
    for command in model_commands:
        U.exec_command_cpu(command)
    U.hf_download_dataset("zhuzilin/dapo-math-17k", data_dir=args.data_dir)
    U.hf_download_dataset("zhuzilin/aime-2024", data_dir=args.data_dir)
    for command in dataset_commands:
        U.exec_command_cpu(command)


def _trainer_env(args: ScriptArgs) -> dict[str, str]:
    addresses, host_env = _slice_builders(args)
    return tpu_trainer_env(
        topology=_layout(args).topology,
        slicebuilder_addresses=addresses,
        compile_cache_dir=args.compile_cache_dir,
        shared_slice=_shared_slice(args, rank_offset=0),
        extra_env=host_env,
    )


def _opd_args(args: ScriptArgs) -> str:
    """Sampled-token on-policy distillation: the teacher scores each rollout, the reward is its reverse KL only."""
    return (
        "--use-opd --opd-type sglang --opd-kl-coef 1.0 "
        "--custom-rm-path miles.rollout.on_policy_distillation.reward_func "
        "--custom-reward-post-process-path miles.rollout.on_policy_distillation.post_process_rewards "
        f"--rm-url http://localhost:{args.opd_teacher_port}/generate "
    )


def _opd_eval_config(eval_data: str, rm_type: str) -> str:
    """The eval set graded by its rm_type: its own custom_rm_path opts it out of the run's OPD reward hook."""
    dataset = {
        "name": "aime",
        "path": eval_data,
        "rm_type": rm_type,
        "custom_rm_path": "miles.rollout.rm_hub.rule_based_rm",
    }
    config = {"eval": {"datasets": [dataset]}}
    return f"--eval-config {command_utils.encode_pseudo_file(json.dumps(config))} "


def execute_train(args: ScriptArgs, model: TitanTpuModel, *, launcher_file: str) -> None:
    """Train on the trainer's devices (0-3; 0-1 with --opd; core 0 with --true-on-policy) against the sglang server(s)."""
    _validate_engine_layout(args)
    if args.opd and model.opd_eval_rm_type is None:
        raise ValueError(f"--opd has no recipe for {model.name}: its launcher sets no opd_eval_rm_type")
    U = args.create_backend()
    recipe = _RECIPES[args.recipe]
    length = model.smoke_context or SEQ_LEN
    if model.smoke_context is not None:
        if args.recipe not in ("two_step", "smoke") or length <= 1024:
            raise ValueError("Short-context policies require a smoke recipe and space for a 1024-token prompt")
        recipe = _Recipe(recipe.num_rollout, 4, 4, length - 1024, 16, False)
    # the engine's cap is set by the sglang command; below this, a step decodes in sequential waves
    print(
        f"train: {_samples_per_step(args, recipe)} samples per rollout step (recipe {args.recipe}); the sglang command's "
        "engine running-request cap should be at least this",
        flush=True,
    )
    _clear_chip_masks(args)

    model_path = f"{args.model_dir}/{model.name}"
    ckpt_args = f"--hf-checkpoint {model_path}"

    rollout_args = (
        f"--prompt-data {args.data_dir}/dapo-math-17k/dapo-math-17k.jsonl "
        "--input-key prompt "
        "--label-key label "
        "--apply-chat-template "
        # thinking off by default: a thinking response often runs out of tokens before its answer, so every reward is 0
        f"""{f"--apply-chat-template-kwargs '{model.chat_template_kwargs}' " if model.chat_template_kwargs else ""}"""
        "--rollout-shuffle "
        f"{_opd_args(args) if args.opd else model.rollout_args}"
        f"{'--num-epoch 1 ' if recipe.num_rollout is None else f'--num-rollout {recipe.num_rollout} '}"
        f"--rollout-batch-size {recipe.rollout_batch_size} "
        f"--n-samples-per-prompt {recipe.n_samples_per_prompt} "
        f"--rollout-max-response-len {recipe.max_response_len} "
        # sglang refuses a prompt that leaves less than the response budget in its context
        f"--rollout-max-prompt-len {length - recipe.max_response_len} "
        "--rollout-temperature 1 "
        f"--global-batch-size {recipe.global_batch_size} "
    )

    eval_args = ""
    if recipe.enable_eval:
        eval_data = f"{args.data_dir}/{model.eval_data}/{model.eval_data}.jsonl"
        eval_set = (
            _opd_eval_config(eval_data, model.opd_eval_rm_type)
            if args.opd
            else f"--eval-prompt-data aime {eval_data} "
        )
        eval_args = (
            "--eval-interval 10 "
            f"{eval_set}"
            "--n-samples-per-eval-prompt 4 "
            f"--eval-max-response-len {recipe.max_response_len} "
            "--eval-top-p 1 "
        )

    # no KL term: its reference model would cost a third compiled pass for a zero coefficient
    grpo_args = "--advantage-estimator grpo --entropy-coef 0.00 --eps-clip 0.2 --eps-clip-high 0.28 "

    optimizer_args = (
        "--optimizer adam "
        "--lr 1e-6 "
        "--lr-decay-style constant "
        "--weight-decay 0.1 "
        "--adam-beta1 0.9 "
        "--adam-beta2 0.98 "
    )

    engine_addrs = " ".join(
        f"http://{args.slice_hosts[-1]}:{args.engine_port(index)}" for index in range(_num_engines(args))
    )
    sglang_args = (
        f"--rollout-external-engine-addrs {engine_addrs} "
        f"--rollout-num-gpus {_layout(args).engine_devices} "
        f"--rollout-num-gpus-per-engine {_engine_tp(args)} "
        f"--update-weight-transfer-mode {WEIGHT_TRANSFER_MODE} "
    )

    fp8_filter = f"--titan-fp8-filter-fqns {model.titan_fp8_filter_fqns} " if model.titan_fp8_filter_fqns else ""
    fp8_args = f"--titan-fp8-recipe {args.titan_fp8_recipe or 'rowwise_with_gw_hp'} {fp8_filter}"
    train_backend_args = (
        "--train-backend torchtitan "
        f"--titan-model-name {model.titan_model_name} "
        f"--titan-model-flavor {model.titan_model_flavor} "
        f"--seq-length {length} "
        "--micro-batch-size 1 "
        "--gradient-checkpointing "
        "--distributed-backend tpu_dist "
        f"{'--compile-warmup ' if args.compile_warmup_enabled else ''}"
        f"{'--use-rollout-routing-replay ' if model.replay_routing(true_on_policy=args.true_on_policy) else ''}"
        "--use-dynamic-batch-size "
        f"--max-tokens-per-gpu {length} "
        f"{fp8_args if args.train_fp8 else ''}"
        f"{model.train_args}"
    )

    misc_args = (
        "--actor-num-nodes 1 "
        f"--actor-num-gpus-per-node {_layout(args).trainer_devices} "
        f"--num-gpus-per-node {_layout(args).trainer_devices} "
    )

    train_args = (
        f"{ckpt_args} "
        f"{rollout_args} "
        f"{eval_args} "
        f"{grpo_args} "
        f"{optimizer_args} "
        f"{command_utils.get_default_wandb_args(launcher_file, run_id=args.run_id)} "
        f"{sglang_args} "
        f"{train_backend_args} "
        f"{misc_args} "
        f"{'--true-on-policy-mode ' if args.true_on_policy else ''}"
        f"{'--loss-type score_centering --rollout-top-logprobs-num 128 ' if args.score_centering else ''}"
        f"{'--fully-async ' if args.fully_async else ''}"
        f"{args.extra_args} "
    )

    U.execute_train(
        train_args=train_args,
        num_gpus_per_node=_layout(args).trainer_devices,
        megatron_model_type=None,
        train_script="train_async.py" if (args.async_train or args.fully_async) else "train.py",
        extra_env_vars=_trainer_env(args),
    )
