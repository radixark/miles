import argparse
import dataclasses
import difflib
import logging
import typing
from dataclasses import dataclass

import yaml

from miles.backends.training_utils.weight_update.protocol_registry import CUSTOM_MODE
from miles.platforms import current_platform

logger = logging.getLogger(__name__)


@dataclass
class FSDPArgs:
    # Optim
    optimizer: str = "adam"  # Optimizer type: "adam" (AdamW)
    lr: float = 2e-5
    lr_warmup_init: float = 0.0
    min_lr: float = 0.0
    lr_decay_style: str = "constant"
    lr_decay_iters: int | None = None
    lr_warmup_iters: int = 0
    lr_warmup_fraction: float | None = None
    lr_wsd_decay_iters: int | None = None
    lr_wsd_decay_style: str | None = None
    use_checkpoint_lr_scheduler: bool = True
    override_lr_scheduler: bool = False
    weight_decay: float = 0.0
    adam_beta1: float = 0.9
    adam_beta2: float = 0.95
    adam_eps: float = 1e-8
    warmup_ratio: float = 0.03

    attn_implementation: str = "flash_attention_2"

    # Compute kernels. "hub" resolves the module-level kernels in plugins/hf_kernels/presets.py
    # from the Hugging Face Hub instead of the image's wheels; see plugins/hf_kernels/loader.py.
    kernel_backend: str = "native"  # {"native", "hub"}
    kernel_mapping_path: str = ""  # dotted path to a (args) -> dict[str, HubKernelSpec] provider
    kernel_strict: bool = False  # raise instead of falling back to the native kernel

    # Logging
    wandb_project: str = "miles-fsdp"
    wandb_run_name: str | None = None

    # Precision
    bf16: bool = True
    fp16: bool = False
    # Activation recompute: --recompute-granularity full is Megatron's spelling of the same switch
    gradient_checkpointing: bool = False
    recompute_granularity: str | None = None
    keep_fp32_master: bool = True

    # FSDP configuration
    fsdp_state_dict_cpu_offload: bool = True  # If True, offload full state dict to CPU during collection.
    # Megatron's name for the same switch: the fp32 master params (FSDP's sharded params), their grads and the
    # optimizer state live on the host, and the optimizer steps on the CPU
    optimizer_cpu_offload: bool = False
    fsdp_cpu_offload: bool = False  # deprecated spelling of --optimizer-cpu-offload
    fsdp_cpu_backend: str | None = (
        "gloo"  # CPU backend for FSDP CPU offload (e.g., "gloo"). Set to None to disable hybrid backend.
    )
    # FSDP2 hybrid-shard replica count.
    dp_replicate_size: int = 1

    deterministic_mode: bool = False  # This name must be the same as Megatron's

    # The FSDP backend is pure data parallel. This knob only exists so shared argument
    # validation can reject a context-parallel run with a clear message.
    context_parallel_size: int = 1
    # Profile
    record_memory_history: bool = False
    memory_snapshot_path: str = "snapshot.pickle"
    use_pytorch_profiler: bool = False
    profile_step_start: int = 10
    profile_step_end: int = 12
    # Names and defaults match Megatron's profiling flags, which miles/utils/profile_utils.py reads.
    pytorch_profiler_collect_shapes: bool = False
    pytorch_profiler_collect_callstack: bool = False
    profile_ranks: list[int] = dataclasses.field(default_factory=list)
    tensorboard_dir: str | None = None

    # YAML bookkeeping
    config: str | None = None


def build_dataclass_parser(
    args_cls: type,
    prog: str,
    extra_args_provider=None,
) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog)
    parser.add_argument("--config", type=str, default=None, help="YAML config path")
    for f in dataclasses.fields(args_cls):
        if f.name == "config":
            continue

        if typing.get_origin(f.type) is list:
            (item_type,) = typing.get_args(f.type)
            parser.add_argument(
                f"--{f.name.replace('_', '-')}", type=item_type, nargs="+", default=f.default_factory()
            )
            continue

        # Handle union types like int | None, str | None, etc.
        if hasattr(
            f.type, "__args__"
        ):  # Check if it's a Union type  # config-access-exempt: inspect union type arguments when deriving dataclass CLI types
            # For T | None, use T as the type
            non_none_types = [t for t in f.type.__args__ if t is not type(None)]
            arg_type = non_none_types[0] if non_none_types else str
        else:
            arg_type = f.type

        if arg_type is bool:
            parser.add_argument(
                f"--{f.name.replace('_', '-')}", action=argparse.BooleanOptionalAction, default=f.default
            )
        else:
            parser.add_argument(f"--{f.name.replace('_', '-')}", type=arg_type, default=f.default)

    if extra_args_provider is not None:
        parser = extra_args_provider(parser)
    return parser


def build_fsdp_parser(extra_args_provider=None) -> argparse.ArgumentParser:
    return build_dataclass_parser(FSDPArgs, "FSDP SFT Training (miles)", extra_args_provider)


def parse_fsdp_cli(extra_args_provider=None):
    return build_fsdp_parser(extra_args_provider).parse_args()


def reject_unknown_config_keys(data: dict, known: set[str]) -> None:
    unknown = sorted(set(data) - known)
    if not unknown:
        return

    described = []
    for key in unknown:
        close = difflib.get_close_matches(key, known, n=1)
        described.append(f"{key!r} (did you mean {close[0]!r}?)" if close else repr(key))
    raise ValueError(f"unknown key(s) in the YAML config: {', '.join(described)}")


def load_args_from_parser(parser: argparse.ArgumentParser):
    args = parser.parse_args()
    if args.config:
        with open(args.config) as f:
            data = yaml.safe_load(f) or {}
        reject_unknown_config_keys(data, set(vars(args)))
        parser.set_defaults(**data)
        args = parser.parse_args()
    args.bf16 = not args.fp16
    if args.recompute_granularity is not None:
        if args.recompute_granularity != "full":
            raise ValueError(
                f"--recompute-granularity {args.recompute_granularity!r}: this backend recomputes whole layers only; use full"
            )
        args.gradient_checkpointing = True
    if args.fsdp_cpu_offload:
        logger.warning("--fsdp-cpu-offload is deprecated; use --optimizer-cpu-offload, its name on every backend")
        args.optimizer_cpu_offload = True
    del args.fsdp_cpu_offload
    return args


def load_fsdp_args(extra_args_provider=None):
    return load_args_from_parser(build_fsdp_parser(extra_args_provider))


def validate_kernel_backend_args(args) -> None:
    """Validate --kernel-backend and keep hub kernels out of the bit-exact run modes.

    --true-on-policy-mode requires the training-side kernel to match SGLang's build exactly;
    until that equivalence is established per hub kernel, the two stay mutually exclusive.
    """
    if args.kernel_backend not in ("native", "hub"):
        raise ValueError(f"--kernel-backend must be one of ('native', 'hub'), got {args.kernel_backend!r}")

    if args.kernel_backend != "hub":
        if args.kernel_strict:
            raise ValueError("--kernel-strict only applies with --kernel-backend hub")
        if args.kernel_mapping_path:
            raise ValueError("--kernel-mapping-path only applies with --kernel-backend hub")
        return

    if args.true_on_policy_mode or args.deterministic_mode:
        raise ValueError("--kernel-backend hub is incompatible with --true-on-policy-mode / --deterministic-mode")


def validate_platform_args(args) -> None:
    """Refuse what the process's platform cannot run, at startup rather than at the first call that needs it."""
    platform = current_platform
    if args.log_probs_backend == "fused" and not platform.triton_kernels:
        raise ValueError(
            f"--log-probs-backend fused is a Triton kernel; on {platform.device_type} use --log-probs-backend torch"
        )
    # colocate syncs through CUDA IPC, outside the transfer modes; a custom protocol class brings its own transport
    modes = platform.weight_transfer_modes
    if modes is not None and (args.colocate or args.update_weight_transfer_mode not in (*modes, CUSTOM_MODE)):
        raise ValueError(
            f"on {platform.device_type} the trainer syncs weights with --update-weight-transfer-mode "
            f"{' or '.join(sorted(modes))} to disaggregated engines; got "
            f"{args.update_weight_transfer_mode!r}{' with --colocate' if args.colocate else ''}"
        )


def validate_hybrid_shard_args(args) -> None:
    """Validate that the training topology can form the requested FSDP2 mesh."""
    replicate_size = args.dp_replicate_size
    if replicate_size < 1:
        raise ValueError(f"dp_replicate_size must be at least 1, got {replicate_size}")

    world_size = args.actor_num_nodes * args.actor_num_gpus_per_node
    if world_size % replicate_size:
        raise ValueError(f"world_size({world_size}) must be divisible by dp_replicate_size({replicate_size})")
