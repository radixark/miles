"""What the TPU launchers share: GRPO on one TPU v7x 2x2x1 host, torchtitan trainer + sglang-torchtpu rollout.

The host's 8 TensorCores form one slice that the two jobs share. sglang serves the policy on devices 4-7 (chips 2-3),
as one TP4 server or, with `--engine-tp 1|2`, as 4 or 2 smaller servers side by side; the torchtitan trainer runs
as 4 ranks on devices 0-3 (chips 0-1) and drives those servers as external rollout engines. Weights reach every
server device to device over ICI (`--update-weight-transfer-mode ici`). With `--true-on-policy` the two jobs share
one chip instead: the trainer on core 0, a TP1 engine on core 1.
scripts/tpu/README.md describes the environment both expect.
"""

import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, get_args

from miles.utils.external_utils import command_utils

TitanFp8Recipe = Literal["rowwise", "rowwise_with_gw_hp"]

SEQ_LEN = 8192


@dataclass(frozen=True)
class _Layout:
    """Which devices of the host the two jobs take; together they form the shared slice."""

    trainer_devices: int
    engine_devices: int
    # TORCH_TPU_TOPOLOGY of the slice; v7x adds a cores-per-chip dimension
    topology: str

    @property
    def slice_size(self) -> int:
        return self.trainer_devices + self.engine_devices

    @property
    def engine_base_device(self) -> int:
        return self.trainer_devices


# the whole host: trainer on devices 0-3, a TP4 engine on devices 4-7
_WHOLE_HOST = _Layout(trainer_devices=4, engine_devices=4, topology="2,2,1,2")
# one chip: trainer on core 0, a TP1 engine on core 1. True on-policy serves TP1 only (a TP split rounds partial
# sums), and ICI weight sync pairs trainer rank i with engine TP rank i.
_ONE_CHIP = _Layout(trainer_devices=1, engine_devices=1, topology="1,1,1,2")
# TpuPlatform.weight_transfer_modes; the launcher does not import torch_tpu to read it
WEIGHT_TRANSFER_MODE = "ici"


@dataclass(frozen=True)
class TitanTpuModel:
    """What a launcher fixes about its model; the rest is the shared recipe."""

    # the checkpoint's directory under --model-dir
    name: str
    titan_model_name: str
    titan_model_flavor: str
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
    train_args: str = ""
    # MoE: replay the engine's expert routing (R3)
    routing_replay: bool = False
    # direct traces the engine's programs without dynamo: faster decode, a shorter startup, and warmup programs kept
    # across runs (--compile-cache-dir)
    compile_tracer: Literal["direct", "dynamo"] = "direct"


@dataclass(frozen=True)
class _Recipe:
    num_rollout: int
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
}


@dataclass
class ScriptArgs(command_utils.ExecuteTrainConfig):
    run_id: str = command_utils.create_run_id()
    recipe: Literal["two_step", "smoke", "bench", "full"] = "full"
    model_dir: str = "/root/models"
    data_dir: str = "/root/datasets"
    sglang_port: int = 30000
    # sglang-torchtpu defaults to fp8 without scales, whose logprobs drift from the bf16 trainer's
    kv_cache_dtype: str = "bfloat16"
    sglang_env_script: str = "/sgl-workspace/sglang/benchmark/tpu/common_env.sh"
    slice_port_base: int = 30100
    extra_args: str = ""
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
    # channelwise W8A8 FP8 on sglang-torchtpu (--quantization fp8 --tpu-fp8-runtime channelwise)
    rollout_fp8: bool = False
    # matching dynamic rowwise W8A8 FP8 GEMMs on the torchtitan trainer (--titan-fp8-recipe)
    train_fp8: bool = False
    titan_fp8_recipe: TitanFp8Recipe | None = None
    # devices per sglang server; 0 = all of the layout's engine devices as one server (a TP4 server on devices 4-7).
    # 2 or 1 start 2 or 4 servers side by side, each on its own devices, slice ranks and port (--sglang-port, +10,
    # ..), for a model whose decode step is latency-bound
    engine_tp: int = 0

    def __post_init__(self) -> None:
        if self.titan_fp8_recipe is not None and not self.train_fp8:
            raise ValueError("--titan-fp8-recipe requires --train-fp8")
        if self.titan_fp8_recipe is not None and self.titan_fp8_recipe not in get_args(TitanFp8Recipe):
            raise ValueError(
                f"--titan-fp8-recipe {self.titan_fp8_recipe!r}: expected one of {get_args(TitanFp8Recipe)}"
            )
        if self.true_on_policy and (self.rollout_fp8 or self.train_fp8):
            raise ValueError("--true-on-policy serves and trains unquantized; drop --rollout-fp8 / --train-fp8")
        if self.train_fp8 and not self.rollout_fp8:
            raise ValueError(
                "--train-fp8 requires --rollout-fp8 (on both the sglang and train commands) so rollout and training "
                "share channelwise W8A8 FP8 forward numerics"
            )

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
    return _ONE_CHIP if args.true_on_policy else _WHOLE_HOST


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


def _engine_ep_size(model: TitanTpuModel) -> int:
    """The expert-parallel size the launcher fixes for its engine (sglang's --ep-size), 1 for a dense model."""
    match = re.search(r"--ep-size[= ](\d+)", model.sglang_args)
    return int(match.group(1)) if match else 1


def _validate_engine_layout(args: ScriptArgs, model: TitanTpuModel) -> None:
    engine_devices = _layout(args).engine_devices
    if _engine_tp(args) not in (1, 2, engine_devices) or engine_devices % _engine_tp(args):
        raise ValueError(f"--engine-tp {args.engine_tp} must be 1, 2 or {engine_devices} (the engine devices)")
    ep_size = _engine_ep_size(model)
    if ep_size > 1 and ep_size != _engine_tp(args):
        raise ValueError(
            f"{model.name} serves its experts over --ep-size {ep_size} devices (--ep-size and --sglang-ep-size in its "
            f"launcher), so it takes --engine-tp {ep_size} only"
        )


def _shared_slice(args: ScriptArgs, rank_offset: int) -> str:
    """The shared-slice spec of a job whose ranks start at `rank_offset`; the store sits after the builders."""
    size = _layout(args).slice_size
    return f"{rank_offset},{size},localhost:{args.slice_port_base + size}"


def _clear_chip_masks() -> None:
    # both jobs address the whole host's slice; a chip mask hangs libtpu's session setup
    for key in ("TPU_VISIBLE_CHIPS", "TPU_CHIPS_PER_HOST_BOUNDS", "TPU_HOST_BOUNDS"):
        os.environ.pop(key, None)


def _slice_env(args: ScriptArgs, libtpu_args: str) -> dict[str, str]:
    """What both jobs share: one topology and the slice builders; each job brings its own libtpu flags."""
    return {
        "TORCH_TPU_TOPOLOGY": _layout(args).topology,
        "TORCH_TPU_SLICEBUILDER_ADDRESSES": ",".join(
            f"localhost:{args.slice_port_base + index}" for index in range(_layout(args).slice_size)
        ),
        "LIBTPU_INIT_ARGS": os.environ.get("LIBTPU_INIT_ARGS", libtpu_args),  # a caller's flag set wins
        # the engine compiles each program itself; the trainer shares its programs across ranks (_trainer_env)
        "TORCH_TPU_TIER2_COMPILATION_CACHE": "disabled",
        # these store torch_tpu programs without their devices: a 4-rank job would load the 8-device engine's
        "TORCHINDUCTOR_FX_GRAPH_CACHE": "0",
        "TORCHINDUCTOR_AUTOGRAD_CACHE": "0",
        "TPU_STDERR_LOG_LEVEL": os.environ.get("TPU_STDERR_LOG_LEVEL", "1"),
        "TPU_MIN_LOG_LEVEL": os.environ.get("TPU_MIN_LOG_LEVEL", "1"),
        "TF_CPP_MIN_LOG_LEVEL": os.environ.get("TF_CPP_MIN_LOG_LEVEL", "1"),
    }


def serve_sglang(args: ScriptArgs, model: TitanTpuModel) -> None:
    """Serve the policy on the engine's devices (4-7, or core 1 with --true-on-policy) in the foreground: one server,
    or --engine-tp smaller ones side by side."""
    _validate_engine_layout(args, model)
    U = args.create_backend()
    _clear_chip_masks()
    os.environ.update(_slice_env(args, _ENGINE_LIBTPU_ARGS))  # backend-parity-exempt: the server below reads it
    servers = [_sglang_server_command(args, model, index) for index in range(_num_engines(args))]
    if len(servers) == 1:
        U.exec_command_cpu(f"source {args.sglang_env_script} && {servers[0]}")
        return
    # every server is a direct background job of this shell, so the env script applies to all of them and the kill
    # below reaches each one; the first keeps this terminal, the others log to sglang-<port>.log in the directory the
    # launcher runs in. The first to exit ends them all, as one server's exit ends the single-server command
    launches = " ".join(
        f"({command}) {'' if index == 0 else f'> sglang-{args.engine_port(index)}.log 2>&1 '}& "
        for index, command in enumerate(servers)
    )
    U.exec_command_cpu(
        f"source {args.sglang_env_script} || exit 1; {launches}"
        "wait -n; status=$?; kill $(jobs -p) 2> /dev/null; wait; exit $status"
    )


def _compile_cache(args: ScriptArgs, model: TitanTpuModel) -> tuple[str, str]:
    """(env assignments, server flags) that load the engine's compiled programs from --compile-cache-dir."""
    # the direct tracer's store hands back each warmup program it holds and traces, compiles and saves the rest;
    # under dynamo the flag loads a bundle saved beforehand, keyed by nothing, so a dynamo engine compiles cold
    if not (args.compile_cache_dir and model.compile_tracer == "direct"):
        return "", ""
    # the store keys the environment; these two are new on every launch, so keyed, no run would find another's
    return (
        "SGLANG_TPU_LOWERED_GRAPH_UNKEYED_ENV=SGLANG_ADMIN_API_KEY,TORCH_TPU_INTERNAL_TOPMOST_PID ",
        f"--unsafe-load-torch-compile-bundle {args.compile_cache_dir}/engine ",
    )


def _sglang_server_command(args: ScriptArgs, model: TitanTpuModel, index: int) -> str:
    """Server `index`: devices engine_base + index * tp .., the slice ranks behind the trainer's, port --sglang-port
    + 10 index."""
    layout = _layout(args)
    compile_cache_env, compile_cache_args = _compile_cache(args, model)
    first_device = layout.engine_base_device + index * _engine_tp(args)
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
        "--device tpu "
        "--dtype bfloat16 "
        "--grammar-backend none "
        # disables the piecewise prefill graph, which TPU does not implement
        "--enable-torch-compile "
        f"--tpu-compile-tracer {model.compile_tracer} "
        # pallas_tpu_rpa_batched needs pages of at least 256 tokens
        "--attention-backend pallas_tpu_rpa_batched "
        "--page-size 256 "
        f"--kv-cache-dtype {args.kv_cache_dtype} "
        f"--context-length {SEQ_LEN} "
        "--chunked-prefill-size 2048 "
        f"--tp-size {_engine_tp(args)} "
        f"--base-gpu-id {first_device} "
        "--gpu-id-step 1 "
        # the engine has its devices to itself; the rest of HBM holds XLA's program buffers
        "--mem-fraction-static 0.7 "
        # the bench and full recipes generate 128 samples per rollout: decode them all at once
        "--max-running-requests 128 "
        "--torch-compile-max-bs 128 "
        f"{model.sglang_args}"
        f"{'--quantization fp8 --tpu-fp8-runtime channelwise ' if args.rollout_fp8 else ''}"
        f"{'--enable-return-routed-experts ' if model.routing_replay else ''}"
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
    compile_cache = (
        {"TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT": args.compile_cache_dir} if args.compile_cache_dir else {}
    )
    sglang_admin_key = (
        {"SGLANG_ADMIN_API_KEY": admin_api_key} if (admin_api_key := os.environ.get("SGLANG_ADMIN_API_KEY")) else {}
    )
    return {
        **_slice_env(args, _TRAINER_LIBTPU_ARGS),
        # one rank compiles each program and the others load it; torch_tpu's tier-3 cache needs this tier on
        "TORCH_TPU_TIER2_COMPILATION_CACHE": "miles_trainer",
        **compile_cache,
        "MILES_ACCELERATOR": "tpu",
        "MILES_TPU_SHARED_SLICE": _shared_slice(args, rank_offset=0),
        # wandb's system-stats sampler polls the node's TPU device plugin, whose restarts kill TPU sessions
        "WANDB_X_DISABLE_STATS": "true",
        **sglang_admin_key,
    }


def execute_train(args: ScriptArgs, model: TitanTpuModel, *, launcher_file: str) -> None:
    """Train on the trainer's devices (0-3, or core 0 with --true-on-policy) against the sglang server(s)."""
    _validate_engine_layout(args, model)
    U = args.create_backend()
    recipe = _RECIPES[args.recipe]
    _clear_chip_masks()
    # exported rather than passed as extra_env_vars so execute_train skips its nvidia-smi probe
    os.environ.setdefault("NCCL_NVLS_ENABLE", "0")  # backend-parity-exempt: the Ray backend reads it here

    model_path = f"{args.model_dir}/{model.name}"
    ckpt_args = f"--hf-checkpoint {model_path}"

    rollout_args = (
        f"--prompt-data {args.data_dir}/dapo-math-17k/dapo-math-17k.jsonl "
        "--input-key prompt "
        "--label-key label "
        "--apply-chat-template "
        # thinking off: a thinking response often runs out of tokens before its answer, so every reward is 0
        """--apply-chat-template-kwargs '{"enable_thinking":false}' """
        "--rollout-shuffle "
        f"{model.rollout_args}"
        f"--num-rollout {recipe.num_rollout} "
        f"--rollout-batch-size {recipe.rollout_batch_size} "
        f"--n-samples-per-prompt {recipe.n_samples_per_prompt} "
        f"--rollout-max-response-len {recipe.max_response_len} "
        # sglang refuses a prompt that leaves less than the response budget in its context
        f"--rollout-max-prompt-len {SEQ_LEN - recipe.max_response_len} "
        "--rollout-temperature 1 "
        f"--global-batch-size {recipe.global_batch_size} "
    )

    eval_args = ""
    if recipe.enable_eval:
        eval_args = (
            "--eval-interval 10 "
            f"--eval-prompt-data aime {args.data_dir}/{model.eval_data}/{model.eval_data}.jsonl "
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

    engine_addrs = " ".join(f"http://localhost:{args.engine_port(index)}" for index in range(_num_engines(args)))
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
        f"--seq-length {SEQ_LEN} "
        "--micro-batch-size 1 "
        "--gradient-checkpointing "
        "--distributed-backend tpu_dist "
        f"{'--compile-warmup ' if args.compile_warmup else ''}"
        f"{'--use-rollout-routing-replay ' if model.routing_replay else ''}"
        "--use-dynamic-batch-size "
        f"--max-tokens-per-gpu {SEQ_LEN} "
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
        f"{args.extra_args} "
    )

    U.execute_train(
        train_args=train_args,
        num_gpus_per_node=_layout(args).trainer_devices,
        megatron_model_type=None,
        extra_env_vars=_trainer_env(args),
    )
