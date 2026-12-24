import math
from dataclasses import dataclass, field

import torch

from miles.backends.fsdp_utils.arguments import (
    FSDPArgs,
    build_dataclass_parser,
    load_args_from_parser,
    validate_platform_args,
)
from miles.backends.training_utils.loss.hub.response_layout import padded_rows_enabled, validate_response_layout_args
from miles.kernels.tpu import FLASH_ATTENTION_BLOCK
from miles.platforms import current_platform, tpu_shared_slice
from miles.utils.hf_utils.weight_mapping import is_fp8_checkpoint
from miles.utils.lora.utils import is_lora_enabled, lora_rollout_enabled, lora_sync_sends_base

_FSDP_REDUCE_DTYPES = ("float32", "bfloat16")
TITAN_FP8_RECIPES = ("rowwise", "rowwise_with_gw_hp")


@dataclass
class TorchtitanArgs(FSDPArgs):
    # torchtitan.models.<name>.model_registry(<flavor>)
    titan_model_name: str = "qwen3"
    titan_model_flavor: str = "0.6B"

    # the HF checkpoint the trainer loads its weights from, when the engine serves --hf-checkpoint in a precision
    # the trainer cannot load (FP8): the same model under the same tensor names. Defaults to --hf-checkpoint
    titan_train_hf_checkpoint: str | None = None

    seq_length: int = 4096

    tensor_model_parallel_size: int = 1
    pipeline_model_parallel_size: int = 1
    expert_model_parallel_size: int = 1

    # FSDP all-gathers params once per pass and reduce-scatters grads once per step; each rank holds full
    # bf16 params and fp32 grads for the pass
    titan_fsdp_gather_once: bool = False
    # FSDP's gradient reduce dtype: bfloat16 halves the reduce-scatter buffers and bytes
    titan_fsdp_reduce_dtype: str = "float32"
    # static-shape EP dispatch (AllGatherTokenDispatcher): each rank's expert buffer holds this many times its own
    # routed rows (tokens x top-k) and drops the rows past it; unset: the worst case, every routed row, nothing dropped
    titan_moe_capacity_factor: float | None = None
    # dynamic rowwise W8A8 FP8 GEMMs on transformer block projections ("rowwise" or "rowwise_with_gw_hp")
    titan_fp8_recipe: str | None = None
    # module FQN substrings kept in BF16 when --titan-fp8-recipe is set
    titan_fp8_filter_fqns: list[str] = field(default_factory=list)
    # with --optimizer-cpu-offload: fp32 params and grads stay on the device and only the AdamW update runs on the host,
    # one grad copy down and one param copy up per step (host_adamw.py); without it they live on the host too
    titan_params_on_device: bool = False


def build_torchtitan_parser(extra_args_provider=None):
    parser = build_dataclass_parser(TorchtitanArgs, "torchtitan Training (miles)", extra_args_provider)
    # torchtitan's LoRA initializes lora_A kaiming_uniform_(a=sqrt(5)); --lora-type defaults in validate_lora_args
    parser.set_defaults(lora_A_init_method="kaiming")
    return parser


def load_torchtitan_args(extra_args_provider=None):
    return load_args_from_parser(build_torchtitan_parser(extra_args_provider))


def validate_torchtitan_args(args) -> None:
    torch_version = tuple(int(part) for part in torch.__version__.split(".")[:2])
    if torch_version < (2, 14):
        raise ValueError(f"the torchtitan backend needs torch>=2.14; this environment runs {torch.__version__}")
    if args.context_parallel_size != 1 and args.titan_model_name == "qwen3_5":
        raise ValueError("torchtitan does not support context parallelism for qwen3_5")

    if args.max_seq_len is not None:
        if args.seq_length < args.max_seq_len:
            raise ValueError(
                f"--seq-length {args.seq_length} is shorter than "
                f"--max-seq-len {args.max_seq_len}: torchtitan builds its "
                "rotary embeddings for the former, so a longer sequence would index past them"
            )
    elif args.seq_length <= args.rollout_max_response_len:
        raise ValueError(
            f"--seq-length {args.seq_length} leaves no room for a prompt ahead of "
            f"--rollout-max-response-len {args.rollout_max_response_len}: torchtitan builds its "
            "rotary embeddings for the former, and a prompt-plus-response beyond them asserts "
            "inside the rope kernel"
        )

    if args.titan_fsdp_reduce_dtype not in _FSDP_REDUCE_DTYPES:
        raise ValueError(
            f"--titan-fsdp-reduce-dtype {args.titan_fsdp_reduce_dtype!r}: expected one of {_FSDP_REDUCE_DTYPES}"
        )
    if args.titan_moe_capacity_factor is not None:
        if not math.isfinite(args.titan_moe_capacity_factor) or args.titan_moe_capacity_factor <= 0:
            raise ValueError(
                f"--titan-moe-capacity-factor {args.titan_moe_capacity_factor}: expected a finite value > 0"
            )
        if args.expert_model_parallel_size == 1 or current_platform.dynamic_shapes:
            raise ValueError(
                "--titan-moe-capacity-factor sizes the static-shape EP dispatcher; it needs "
                "--expert-model-parallel-size > 1 on a static-shape platform (TPU)"
            )
    if args.titan_fp8_recipe is not None and args.titan_fp8_recipe not in TITAN_FP8_RECIPES:
        raise ValueError(f"--titan-fp8-recipe {args.titan_fp8_recipe!r}: expected one of {TITAN_FP8_RECIPES}")
    if args.titan_fp8_filter_fqns and args.titan_fp8_recipe is None:
        raise ValueError("--titan-fp8-filter-fqns requires --titan-fp8-recipe")
    _validate_platform_args(args)
    if args.update_weight_transfer_mode == "ici" and tpu_shared_slice.spec() is None:
        raise ValueError(
            f"--update-weight-transfer-mode ici needs {tpu_shared_slice.ENV_VAR} on the trainer, naming the slice "
            "it shares with the engine"
        )
    if args.titan_fsdp_gather_once and args.pipeline_model_parallel_size > 1:
        raise ValueError("--titan-fsdp-gather-once does not apply to the pipeline schedule; drop it under PP")
    # with gradient sync off until the last microbatch, FSDP accumulates the unsharded gradients in the reduce dtype
    if args.titan_fsdp_gather_once and args.titan_fsdp_reduce_dtype != "float32":
        raise ValueError(
            f"--titan-fsdp-gather-once would accumulate microbatch gradients in --titan-fsdp-reduce-dtype "
            f"{args.titan_fsdp_reduce_dtype}; use float32 with it"
        )
    if args.ref_update_interval is not None:
        raise ValueError("--ref-update-interval is not supported by the torchtitan backend")
    if args.async_save and is_lora_enabled(args):
        raise ValueError("torchtitan saves LoRA adapters synchronously; drop --async-save")
    if args.true_on_policy_mode:
        _validate_true_on_policy_args(args)
    if args.fp16:
        raise ValueError("the torchtitan backend trains in bf16 mixed precision; --fp16 is not supported")
    if args.lr_decay_style not in ("constant", "linear", "cosine"):
        raise ValueError(
            f"torchtitan's LR schedule has no {args.lr_decay_style!r} decay; use constant, linear or cosine"
        )
    if args.lr_warmup_fraction is not None or args.lr_wsd_decay_iters is not None or args.lr_decay_iters is not None:
        raise ValueError(
            "torchtitan's LR schedule takes --lr-warmup-iters only; fraction, WSD and decay-iters are unsupported"
        )
    if args.use_routing_replay and not args.use_rollout_routing_replay and not current_platform.dynamic_shapes:
        raise ValueError(
            "--use-routing-replay without --use-rollout-routing-replay records the ids inside a compiled block, which "
            "recompiles every microbatch on a static-shape platform. Use --use-rollout-routing-replay."
        )
    if args.ci_test and args.use_routing_replay and not current_platform.dynamic_shapes:
        raise ValueError(
            "--ci-test with --use-routing-replay: the replay checker syncs to the host from inside a block, which a "
            "static-shape platform compiles fullgraph. Drop --ci-test or run the check on a dynamic-shape platform."
        )
    if args.titan_params_on_device:
        _validate_params_on_device(args)
    if args.stream_optimizer_state_to_disk:
        if not args.optimizer_cpu_offload:
            raise ValueError(
                "--stream-optimizer-state-to-disk on torchtitan backs the host-resident Adam moments; "
                "it needs --optimizer-cpu-offload"
            )
        if args.stream_optimizer_state_moment_dtype != "fp32":
            raise ValueError(
                "torchtitan keeps the moments in the dtype AdamW steps them in; "
                f"--stream-optimizer-state-moment-dtype {args.stream_optimizer_state_moment_dtype} is unsupported"
            )
    if args.titan_train_hf_checkpoint is not None and lora_sync_sends_base(args):
        raise ValueError(
            "--titan-train-hf-checkpoint: this run's weight sync sends base weights, which would write the "
            "trainer's precision into engines serving --hf-checkpoint. It needs LoRA with --lora-base-cpu-backup "
            "and no weight-update checker, so that only the adapter is synced"
        )
    if is_lora_enabled(args):
        _validate_lora_args(args)
        _validate_w8a16_base_is_not_synced(args)
    if args.multimodal_token_space_processing and args.titan_model_name not in _MULTIMODAL_MODEL_NAMES:
        supported = ", ".join(_MULTIMODAL_MODEL_NAMES) if _MULTIMODAL_MODEL_NAMES else "none"
        raise ValueError(
            f"torchtitan multimodal token-space processing is not supported for "
            f"--titan-model-name {args.titan_model_name!r} (supported: {supported})"
        )
    validate_response_layout_args(args)


def _validate_params_on_device(args) -> None:
    if not current_platform.titan_params_on_device:
        raise ValueError(
            f"--titan-params-on-device is validated on TPU only; on {current_platform.device_type} use "
            "--optimizer-cpu-offload alone"
        )
    if not args.optimizer_cpu_offload:
        raise ValueError("--titan-params-on-device keeps AdamW on the host; it needs --optimizer-cpu-offload")
    if args.stream_optimizer_state_to_disk:
        raise ValueError(
            "--titan-params-on-device holds the Adam moments in host memory; --stream-optimizer-state-to-disk is "
            "unsupported with it"
        )
    if args.offload_train:
        raise ValueError(
            "--titan-params-on-device keeps the params and grads on the device, and moving them to the host for "
            "--offload-train is not implemented"
        )
    if args.kl_coef != 0 or args.use_kl_loss:
        raise ValueError(
            "--titan-params-on-device leaves no HBM for the reference model, which moves onto the device for each "
            "pass; drop --kl-coef / --use-kl-loss or the flag"
        )


def _validate_w8a16_base_is_not_synced(args) -> None:
    trainer_checkpoint = args.titan_train_hf_checkpoint or args.hf_checkpoint
    if trainer_checkpoint and is_fp8_checkpoint(trainer_checkpoint) and lora_sync_sends_base(args):
        raise ValueError(
            "the trainer keeps this FP8 checkpoint's base in FP8 (W8A16) and cannot export it, but this run's "
            "weight sync sends base weights. It needs LoRA with --lora-base-cpu-backup and no weight-update "
            "checker, so that only the adapter is synced"
        )


# the models whose LoRA targets map onto torchtitan projections and back onto HF adapter names
_LORA_MODEL_NAMES = ("qwen3", "glm_loop")
# the models that consume multimodal_train_inputs and 3D mrope_positions from token-space processing
_MULTIMODAL_MODEL_NAMES = ("glm_loop",)


def _validate_lora_args(args) -> None:
    if args.titan_model_name not in _LORA_MODEL_NAMES:
        raise ValueError(
            f"torchtitan LoRA is validated on --titan-model-name {' and '.join(_LORA_MODEL_NAMES)} only; "
            f"{args.titan_model_name} builds projections whose module paths or HF names the LoRA target mapping "
            "does not handle yet"
        )
    if args.lora_type != "lora":
        raise ValueError(
            "torchtitan fuses q/k/v and gate/up and shares one lora_A across each, which is --lora-type lora; "
            f"--lora-type {args.lora_type} gives each projection its own lora_A"
        )
    if args.lora_A_init_method != "kaiming":
        raise ValueError(
            "torchtitan initializes lora_A as --lora-A-init-method kaiming; "
            f"got --lora-A-init-method {args.lora_A_init_method}"
        )
    if args.lora_dropout != 0:
        raise ValueError(f"torchtitan's LoRA has no dropout; got --lora-dropout {args.lora_dropout}")
    if lora_rollout_enabled(args) and args.colocate_memory_peak_device == "gpu":
        raise ValueError(
            "--colocate-memory-peak-device gpu pauses the LoRA grad buffers of the megatron backend, "
            "which the torchtitan backend does not have; use the default cpu"
        )


def _validate_platform_args(args) -> None:
    platform = current_platform
    if args.multimodal_keys is not None and not platform.trains_multimodal_encoders:
        raise ValueError(
            f"--multimodal-keys: multimodal training is not supported on {platform.device_type} yet; the trainer "
            "builds the language model alone there"
        )
    if args.tensor_model_parallel_size != 1 and not platform.tensor_parallel:
        raise NotImplementedError(
            f"--tensor-model-parallel-size {args.tensor_model_parallel_size} is not supported on "
            f"{platform.device_type} yet; train with FSDP alone"
        )
    if args.expert_model_parallel_size != 1 and not platform.grouped_mm:
        raise NotImplementedError(
            f"--expert-model-parallel-size {args.expert_model_parallel_size} is not supported on "
            f"{platform.device_type}: its routed experts run on the platform's own MoE kernels, which hold every expert"
        )
    if args.titan_fp8_recipe is not None and not platform.titan_fp8_rowwise:
        raise ValueError(
            f"--titan-fp8-recipe is not supported on {platform.device_type}; "
            "use the megatron backend's --fp8-recipe on CUDA or run on TPU"
        )
    validate_platform_args(args)
    if platform.dynamic_shapes:
        return
    # without dynamic shapes, every packed microbatch is padded to --seq-length, the one compiled shape
    if args.seq_length % FLASH_ATTENTION_BLOCK != 0:
        raise ValueError(
            f"--seq-length {args.seq_length} must be a multiple of {FLASH_ATTENTION_BLOCK} on {platform.device_type}: "
            f"the splash attention kernel works in {FLASH_ATTENTION_BLOCK}-token blocks and every microbatch pads to "
            "--seq-length"
        )
    if args.seq_length % args.context_parallel_size:
        raise ValueError(
            f"--context-parallel-size {args.context_parallel_size} does not divide --seq-length {args.seq_length}: "
            "every microbatch pads to --seq-length and shards evenly across the CP ranks"
        )
    if args.titan_fp8_recipe is not None and (args.seq_length // args.context_parallel_size) % 16 != 0:
        raise ValueError(
            f"--titan-fp8-recipe requires --seq-length / --context-parallel-size "
            f"({args.seq_length} / {args.context_parallel_size} = "
            f"{args.seq_length // args.context_parallel_size}) to be a multiple of 16 for torch._scaled_mm"
        )
    # ICI weight sync sends engine EP rank i % k the whole experts of trainer rank i, k = one replica's ranks (all of
    # them without HSDP). torchtitan's sparse mesh (pp, dp_replicate, efsdp, ep) keeps ep innermost, so EP over the k
    # ranks (efsdp = 1) puts EP shard i % k, whole, on rank i; a smaller EP group splits each shard over efsdp
    num_trainer_ranks = args.actor_num_nodes * args.actor_num_gpus_per_node
    replica_ranks = num_trainer_ranks // args.dp_replicate_size
    if args.expert_model_parallel_size not in (1, replica_ranks):
        raise ValueError(
            f"--expert-model-parallel-size {args.expert_model_parallel_size} must be 1 or {replica_ranks} (the "
            f"trainer's {num_trainer_ranks} ranks / --dp-replicate-size {args.dp_replicate_size}) on "
            f"{platform.device_type}: ICI weight sync sends each engine EP rank the whole experts of one trainer rank, "
            "which an EP group smaller than one replica's ranks splits further over FSDP"
        )
    if args.use_dynamic_batch_size and args.max_tokens_per_gpu > args.seq_length:
        raise ValueError(
            f"--max-tokens-per-gpu {args.max_tokens_per_gpu} exceeds --seq-length {args.seq_length}, "
            "the shape every microbatch pads to"
        )
    if not args.use_dynamic_batch_size and args.micro_batch_size > 1:
        raise ValueError(
            f"--micro-batch-size {args.micro_batch_size} can pack more than --seq-length {args.seq_length} "
            "tokens, the shape every microbatch pads to; use --use-dynamic-batch-size with --max-tokens-per-gpu"
        )


def _validate_true_on_policy_args(args) -> None:
    """The trainer reproduces sglang-torchtpu's true on-policy programs (true_on_policy.py): TPU, no split reductions."""
    if current_platform.device_type != "tpu":
        raise ValueError("--true-on-policy-mode on the torchtitan backend runs on TPU only")
    splits = {
        "--tensor-model-parallel-size": args.tensor_model_parallel_size,
        "--context-parallel-size": args.context_parallel_size,
        "--pipeline-model-parallel-size": args.pipeline_model_parallel_size,
        "--expert-model-parallel-size": args.expert_model_parallel_size,
    }
    if bad := [f"{name} {size}" for name, size in splits.items() if size != 1]:
        raise ValueError(f"--true-on-policy-mode needs every parallel split at 1, got {', '.join(bad)}")
    # the engine does not check its own configuration: a TP split rounds partial sums, and nothing would say so
    if args.rollout_num_gpus_per_engine != 1:
        raise ValueError(
            f"--true-on-policy-mode serves from a TP 1 engine, got --rollout-num-gpus-per-engine "
            f"{args.rollout_num_gpus_per_engine}"
        )
    if args.entropy_coef != 0:
        raise ValueError("--true-on-policy-mode scores with the engine's log-prob kernel, which has no entropy term")
    if not padded_rows_enabled(args):
        raise ValueError(
            f"--true-on-policy-mode scores with the engine's log-prob kernel, which only the padded-row losses call; "
            f"--loss-type {args.loss_type} does not"
        )
    # the installed forward runs each projection's base weight, so the adapters would drop out of the graph
    if is_lora_enabled(args):
        raise ValueError("--true-on-policy-mode does not cover LoRA")
    if args.rollout_top_p != 1.0 or args.rollout_top_k > 0:
        raise ValueError("--true-on-policy-mode covers plain temperature sampling: --rollout-top-p 1, no top-k")
    # the installed forward multiplies each projection's BF16 weight directly, skipping the FP8 linear
    if args.titan_fp8_recipe is not None:
        raise ValueError("--true-on-policy-mode does not cover --titan-fp8-recipe")
    if args.use_routing_replay or args.use_rollout_routing_replay:
        raise ValueError(
            "--true-on-policy-mode uses the engine's routing for both MoE passes. Drop the routing replay flags"
        )
