import argparse
import logging
import math
import os
import re
import tempfile
from collections.abc import Callable, Iterable
from pathlib import Path
from string import Formatter
from typing import Any

import yaml

from miles.backends.fsdp_utils.config import FsdpArgsNamespace
from miles.backends.megatron_utils.megatron_config import (
    ACTOR_ROLE,
    CRITIC_ROLE,
    MegatronTrainerConfig,
    compute_trainer_checkpoint_dir,
    resolve_megatron_config,
    resolve_mtp_num_layers,
)
from miles.backends.megatron_utils.msc import require_enable_msc, validate_msc_checkpoint_args
from miles.backends.sglang_utils.arguments import collect_eval_sglang_overrides
from miles.backends.sglang_utils.arguments import validate_args as sglang_validate_args
from miles.backends.sglang_utils.sglang_api_client import WorkerType
from miles.backends.sglang_utils.sglang_config import SglangConfig
from miles.backends.sglang_utils.sglang_scaling_config import SglangScalingConfig
from miles.backends.torchtitan_utils.args_namespace import TorchtitanArgsNamespace
from miles.backends.torchtitan_utils.checkpoint_paths import latest_torchtitan_step_dir
from miles.backends.training_utils.checkpoint.tracker import read_checkpoint_tracker_iteration
from miles.backends.training_utils.data.token_space_media_process import RolloutEngineProcessorArgs
from miles.backends.training_utils.weight_update.protocol_registry import validate_weight_transfer_mode
from miles.backends.training_utils.weight_update.weights_export import validate_engine_weights_export_args
from miles.platforms import current_platform
from miles.ray.placement_group_layout import get_placement_group_layout, resolve_non_gpu_bundle_size
from miles.ray.specs.train import external_trainer_controller_addrs
from miles.rollout.checkpoint_eval import is_checkpoint_eval_fn
from miles.rollout.reward_shaping import validate_length_penalty_args
from miles.router.backend import RouterKind
from miles.router.dynamo.arguments import validate_frontend_args as validate_dynamo_frontend_args
from miles.router.dynamo.arguments import validate_rollout_args as validate_dynamo_rollout_args
from miles.utils.args.checkpointer_args import prepare_checkpointer_args
from miles.utils.args.configs.data import DataConfig
from miles.utils.args.configs.fault_tolerance import _DEFAULT_FT_API_SERVER_PORT
from miles.utils.args.configs.router import RouterConfig
from miles.utils.args.custom_function import (
    CustomFunctionConfig,
    _compute_config_class,
    add_user_provided_function_arguments,
    resolve_custom_function_configs,
)
from miles.utils.args.runtime import AllConfig
from miles.utils.args.schema import reset_arg
from miles.utils.audit_utils.config_snapshot.enabled import SNAPSHOT_TESTING_ENABLED
from miles.utils.audit_utils.config_snapshot.generated_value_registry import generated_value_registry
from miles.utils.audit_utils.event_logger.logger import EVENTS_DIRNAME
from miles.utils.chat_template_utils.tito_tokenizer import TITOTokenizerType, resolve_reasoning_and_tool_call_parser
from miles.utils.environ import use_legacy_rollout_v1
from miles.utils.eval_config import EvalDatasetConfig, build_eval_dataset_configs, ensure_dataset_list
from miles.utils.file_arg_utils import resolve_file_arg
from miles.utils.function_registry import load_function
from miles.utils.hf_utils.config import is_dsa, load_hf_config
from miles.utils.logging_utils import configure_logger_raw
from miles.utils.lora.arguments import validate_lora_args, validate_lora_args_after_megatron
from miles.utils.lora.hf_lora_targets import unembed_lora_targets
from miles.utils.lora.utils import is_lora_enabled, is_multi_lora_enabled, lora_rollout_enabled, lora_sync_sends_base
from miles.utils.megatron_args_utils import compute_megatron_world_size_except_dp, pp_layer_splits
from miles.utils.msc_utils import reject_msc_checkpoint_args, storage_path
from miles.utils.object_store_config import (
    MOONCAKE_MASTER_ADDRESS_KEY,
    ObjectStoreBackend,
    compute_mooncake_init_kwargs_from_env,
    compute_mooncake_init_kwargs_vanilla,
)
from miles.utils.output_store.config import check_output_store_args
from miles.utils.rollout_data_config import RolloutDatasetConfig, check_dataset_length_limits, load_rollout_data_config
from miles.utils.rollout_topk_logprobs import validate_rollout_topk_logprobs_args
from miles.utils.run_uuid import generate_run_uuid, validate_run_uuid
from miles.utils.score_centering import validate_score_centering_args
from miles.utils.tracking_utils.ci_history import RECORD_DIR_ENV
from miles.utils.weight_version import samples_must_carry_published_versions
from miles.utils.workers.argv_utils import with_relax_parser_required_args, with_suppressed_parser_help
from miles.utils.workers.naming import DEPLOY_INSTANCE_ID_MAX_LENGTH, DNS_LABEL_PATTERN
from miles.utils.workers.types import (
    ClusterBackend,
    DeployComponent,
    KubernetesColocateMode,
    WorkerCommBackend,
    resolve_kubernetes_colocate_mode,
    resolve_worker_comm_backend,
)
from miles.utils.workers.worker_provider.static import parse_host_and_port
from miles_plugins.models.deepseek_v4.arguments import DSV4_SPEC_MODULE

logger = logging.getLogger(__name__)

LINEAR_ATTENTION_BACKENDS = ("fla", "flashqla")
# Backend arguments whose 'cake' choice runs a kernel from the miles-ext-kernels submodule.
CAKE_BACKEND_ARGS = ("linear_attention_backend", "dsa_attention_backend", "miles_dsa_topk_backend")
LINEAR_ATTENTION_INPUT_NORMS = ("te", "hf")

FULLY_ASYNC_ROLLOUT_PATH = "miles.rollout.fully_async_rollout.FullyAsyncRolloutFn"
INFERENCE_ROLLOUT_PATH = "miles.rollout.inference_rollout.inference_rollout_common.InferenceRolloutFn"
HOST_LOCAL_ROLLOUT_PATH = "miles.rollout.inference_rollout.host_local.HostLocalRolloutFn"


def resolve_rollout_function_paths(args: argparse.Namespace) -> None:
    """The (rollout, eval) function paths the arguments select."""
    if use_legacy_rollout_v1():
        standard_path = "miles.rollout.sglang_rollout.generate_rollout"
    else:
        standard_path = INFERENCE_ROLLOUT_PATH
    rollout_path = args.rollout_function_path or standard_path
    if args.fully_async:
        rollout_path = FULLY_ASYNC_ROLLOUT_PATH
    elif rollout_path == INFERENCE_ROLLOUT_PATH and args.rollout_host_local_port is not None:
        rollout_path = HOST_LOCAL_ROLLOUT_PATH
    # Resolved after the override: shared-engine eval must reach the producer it pauses.
    eval_path = args.eval_function_path or rollout_path
    args.rollout_function_path = rollout_path
    args.eval_function_path = eval_path


def driver_owns_generation_pause(args) -> bool:
    return args.fully_async and args.colocate


def supports_partial_target_weight_update(args) -> bool:
    from miles.backends.training_utils.weight_update.protocol import get_weight_transfer_protocol_class

    return get_weight_transfer_protocol_class(args).supports_partial_target


def check_pd_weight_update(args, receiver_types: Iterable[WorkerType]) -> None:
    """Reject a weight update that cannot serve prefill and decode engines. ``receiver_types`` are the types of the
    engines that receive it: those in the launch config at startup, those actually found before each dispatch."""
    if {WorkerType.PREFILL, WorkerType.DECODE}.isdisjoint(receiver_types):
        return
    if args.debug_train_only or args.debug_rollout_only:
        return
    from miles.backends.training_utils.weight_update.protocol import get_weight_transfer_protocol_class

    protocol_class = get_weight_transfer_protocol_class(args)
    assert protocol_class.supports_pd, (
        f"{protocol_class.__name__} (--update-weight-transfer-mode {args.update_weight_transfer_mode}) does not support "
        "prefill-decode disaggregation. A custom protocol tested with it declares supports_pd = True."
    )
    assert args.debug_skip_weight_update or args.pause_generation_mode == "in_place", (
        "Weight updates of prefill-decode engines require --pause-generation-mode in_place, because paused KV transfers "
        "can block a cache flush. --fully-async --colocate cannot pause in place, so it cannot run them."
    )


def _check_pd_weight_update_args(args, *, sglang: SglangConfig) -> None:
    if DeployComponent(args.deploy_component) is DeployComponent.INFERENCE:
        return  # it sends no weights, so its transfer options are not used
    receiver_types = set(sglang.weight_receiver_types)
    if args.rollout_external_router_pd and not is_multi_lora_enabled(args):  # multi-LoRA never updates the base
        receiver_types |= {WorkerType.PREFILL, WorkerType.DECODE}
    check_pd_weight_update(args, receiver_types)


def _resolve_rollout_functions(args) -> None:
    if args.rollout_function_path == FULLY_ASYNC_ROLLOUT_PATH:
        # The selection --fully-async makes, so enable the mode: as a plugin path it would
        # skip the checks below and train.py's async-driver guard. A subclass passes the flag.
        logger.info("--rollout-function-path selects FullyAsyncRolloutFn: enabling --fully-async")
        args.fully_async = True
        args.rollout_function_path = None
    if args.partial_rollout and args.mask_offpolicy_in_partial_rollout and not use_legacy_rollout_v1():
        raise ValueError(
            "--mask-offpolicy-in-partial-rollout does not re-extend the loss mask on the "
            "class-based rollout path yet; set MILES_USE_LEGACY_ROLLOUT_V1=1"
        )
    if args.fully_async:
        assert (
            not use_legacy_rollout_v1()
        ), "--fully-async needs the class-based rollout API; unset MILES_USE_LEGACY_ROLLOUT_V1"
        # Runs after validate_multi_lora_args, which selects a rollout function of its own.
        assert not args.multi_lora, "--fully-async and multi-LoRA select different rollout functions"
        assert (
            args.rollout_function_path is None
        ), "--fully-async and --rollout-function-path both select a rollout function; pass only one"
        if args.colocate:
            assert args.train_backend != "fsdp", (
                "--fully-async --colocate needs the megatron IPC weight updater; the FSDP updater still "
                "pauses and resumes generation on its own"
            )
            assert args.pause_generation_mode != "in_place", (
                "--fully-async --colocate releases the KV cache to make room for training, so the "
                "in_place promise to keep it cannot hold: use --pause-generation-mode retract"
            )
            assert not (
                args.offload_rollout and "weight" in args.offload_rollout_level and args.update_weights_interval > 1
            ), (
                "--fully-async --colocate with rollout weight offload requires --update-weights-interval 1: "
                "offloaded weights must be republished before generation resumes. "
                "Use --offload-rollout-level kv_cache to retain weights between updates."
            )
            assert "rollout" not in args.ft_components, (
                "--fully-async --colocate does not support rollout fault tolerance: a cell replaced while "
                "generation is paused for training would neither inherit the pause nor get its KV cache back "
                "before serving"
            )
        assert not args.partial_rollout, "--fully-async does not support --partial-rollout"
        assert args.pause_generation_mode != "abort", (
            "--fully-async cannot use --pause-generation-mode abort: generation is always in flight, "
            "so every weight update would kill it and force a full regeneration"
        )
        assert (
            not args.recompute_logprobs_via_prefill
        ), "--fully-async does not support --recompute-logprobs-via-prefill"
        assert (
            args.rollout_all_samples_process_path is None
        ), "--fully-async does not support --rollout-all-samples-process-path"
        if args.over_sampling_batch_size is not None:
            # Runs before the default fills it in, so non-None means the user passed it.
            logger.warning(
                "--over-sampling-batch-size has no effect under --fully-async: groups are submitted "
                "continuously and each step drains --rollout-batch-size of them. "
                "Use --async-max-concurrent-samples to control how many samples are in flight."
            )

    user_eval_path = args.eval_function_path
    resolve_rollout_function_paths(args)
    # An inherited eval path is the rollout fn serving eval itself, never a checkpoint
    # backend: skip the resolve so custom rollout modules are not imported on the driver.
    checkpoint_backend = user_eval_path is not None and is_checkpoint_eval_fn(args.eval_function_path)
    assert not (args.eval_num_gpus > 0 and checkpoint_backend), (
        "--eval-num-gpus and a CheckpointEvalFn --eval-function-path each select an eval "
        "backend; the fleet would boot and then hand the work to the other one."
    )
    assert not (
        args.eval_num_gpus > 0 and _compute_rollout_external(args)
    ), "eval_num_gpus cannot be set with external rollout engines."
    args.eval_uses_snapshots = args.eval_num_gpus > 0 or checkpoint_backend


def _add_miles_ext_kernels_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    try:
        with with_relax_parser_required_args(parser), with_suppressed_parser_help(parser):
            args_partial, _ = parser.parse_known_args()
    except SystemExit:
        return parser
    if args_partial.use_miles_ext_kernels:
        import miles_ext_kernels

        miles_ext_kernels.add_arguments(parser)
    return parser


def get_miles_extra_args_provider(
    add_custom_arguments: Callable[[argparse.ArgumentParser], argparse.ArgumentParser] | None = None,
) -> Callable[[argparse.ArgumentParser], argparse.ArgumentParser]:
    def add_miles_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
        parser.set_defaults(entry="train")

        # Add custom arguments in front to prevent overwritten some miles arguments.
        if add_custom_arguments is not None:
            parser = add_custom_arguments(parser)

        AllConfig.add_arguments(parser=parser)
        parser = _add_miles_ext_kernels_arguments(parser)
        parser = add_user_provided_function_arguments(parser, modify_args=resolve_rollout_function_paths)

        reset_arg(
            parser,
            "--custom-config-path",
            type=str,
            default=None,
            help="Path to the YAML config for custom function arguments, or an inline `base64:<payload>`.",
        )
        reset_arg(
            parser,
            "--megatron-config",
            type=str,
            default=None,
            help=(
                "Path to a YAML config naming every trainer (or an inline `base64:<payload>`), "
                "symmetric to --sglang-config. Format: "
                "`trainers: [{model_id: ..., role: ..., trainer_id: ..., overrides: {lr: ...}}]`. "
                "Each `model_id` is the policy model id: it is what a custom rollout function writes into "
                "Sample.trainer_model_id, and it must match a --sglang-config model with update_weights: true. "
                "Each `role` defaults to 'actor', and each `trainer_id` addresses one trainer controller and "
                "its engine pool, defaulting to `<model_id>-<role>`. "
                "Each `overrides` mapping overrides the base CLI arguments for that trainer only. Omitting the flag "
                "is a single policy run. Several policies require train_multi_policy.py."
            ),
        )
        parser.set_defaults(trainer_id=ACTOR_ROLE, trainer_model_id=None)

        return parser

    return add_miles_arguments


def parse_args(
    add_custom_arguments: Callable[[argparse.ArgumentParser], argparse.ArgumentParser] | None = None,
    entry: str = "train",
    preprocess_args: Callable[[argparse.Namespace], None] | None = None,
) -> AllConfig:
    args, _ = parse_args_and_get_parser(
        add_custom_arguments=add_custom_arguments, entry=entry, preprocess_args=preprocess_args
    )
    return args


def _resolve_dsa_indexer_args(args, hf_config) -> None:
    """Populate DSA indexer metadata from *hf_config* for replay stream sizing."""
    if not is_dsa(hf_config):
        return
    getter = getattr(
        hf_config, "get_text_config", None
    )  # config-access-exempt: model-family schemas differ in optional get_text_config metadata
    text_config = (
        getter() if callable(getter) else getattr(hf_config, "text_config", None)
    ) or hf_config  # config-access-exempt: HF configs may wrap text_config for multimodal checkpoints
    args.indexer_rope_interleave = bool(
        getattr(text_config, "indexer_rope_interleave", False)
    )  # config-access-exempt: model-family schemas differ in optional indexer_rope_interleave metadata
    logger.info(f"Setting indexer_rope_interleave: {args.indexer_rope_interleave} into args")
    dsa_config = getattr(
        text_config, "dsa_config", None
    )  # config-access-exempt: Kimi-K3.1 nests DSA metadata under text_config.dsa_config
    if dsa_config is not None:
        # Kimi-K3.1 lists 1-indexed DSA layer numbers (pruned checkpoints may keep the full 93-layer list).
        args.rollout_indexer_topk_num_streams = sum(
            layer <= text_config.num_hidden_layers for layer in dsa_config["dsa_layers"]
        )
        args.rollout_indexer_topk_width = dsa_config["index_topk"]
    else:
        # one indexer top-k stream per DSA layer; GLM-5.3-Flash's KDA layers have none
        layer_types = (
            getattr(text_config, "layer_types", None) or []
        )  # config-access-exempt: HF model families may omit layer_types metadata
        args.rollout_indexer_topk_num_streams = text_config.num_hidden_layers - layer_types.count("linear_attention")
        # ids per stream and token; sizes the output store buffer
        args.rollout_indexer_topk_width = text_config.index_topk


def parse_args_and_get_parser(
    add_custom_arguments: Callable[[argparse.ArgumentParser], argparse.ArgumentParser] | None = None,
    entry: str = "train",
    preprocess_args: Callable[[argparse.Namespace], None] | None = None,
) -> tuple[AllConfig, argparse.ArgumentParser]:
    assert entry in ("train", "serve"), f"unknown entry {entry!r}"
    # Users may call `parse_args` very early, thus we ensure logger is configured here
    configure_logger_raw("main")

    add_miles_arguments = get_miles_extra_args_provider(add_custom_arguments)
    parser: argparse.ArgumentParser | None = None
    # TODO: Revisit this after Zhichen's training backend refactor.
    training_backend_arg_names: set[str] = set()

    def add_miles_arguments_and_capture_parser(value: argparse.ArgumentParser) -> argparse.ArgumentParser:
        nonlocal parser
        training_backend_arg_names.update(action.dest for action in value._actions)
        parser = add_miles_arguments(value)
        return parser

    backend = parse_args_train_backend()
    if backend == "megatron":
        from miles.backends.megatron_utils.arguments import parse_args as megatron_parse_args
        from miles.backends.megatron_utils.arguments import set_default_megatron_args
        from miles.backends.megatron_utils.arguments import validate_args as megatron_validate_args

        args = megatron_parse_args(extra_args_provider=add_miles_arguments_and_capture_parser)
        training_backend_arg_names.update(
            vars(args).keys() - {action.dest for action in parser._actions} - parser._defaults.keys()
        )
        previous_arg_names = set(vars(args))
        args.compress_ratios = None
        args.rollout_indexer_topk_num_streams = None
        args.rollout_indexer_topk_width = None
        if args.hf_checkpoint:
            hf_config = load_hf_config(args.hf_checkpoint)
            args.compress_ratios = getattr(
                hf_config, "compress_ratios", None
            )  # config-access-exempt: model-family schemas differ in optional compress_ratios metadata
            hf_validate_args(args, hf_config)
            validate_routed_expert_quantization_args(args, hf_config)

            _resolve_dsa_indexer_args(args, hf_config)

        # TODO: unify this .rank and .world_size w/ indep_dp logics
        args.rank = 0
        args.world_size = args.actor_num_nodes * args.actor_num_gpus_per_node
        args = set_default_megatron_args(args)
        training_backend_arg_names.update(vars(args).keys() - previous_arg_names)
    else:
        if backend == "torchtitan":
            from miles.backends.torchtitan_utils.arguments import load_torchtitan_args

            args = load_torchtitan_args(extra_args_provider=add_miles_arguments_and_capture_parser)
        else:
            from miles.backends.fsdp_utils.arguments import load_fsdp_args

            args = load_fsdp_args(extra_args_provider=add_miles_arguments_and_capture_parser)
        # TODO: unify this .rank and .world_size w/ indep_dp logics
        args.rank = 0  # Primary process rank for wandb initialization
        args.world_size = args.actor_num_nodes * args.actor_num_gpus_per_node

        if args.hf_checkpoint:
            args.num_layers = resolve_fsdp_num_layers(load_hf_config(args.hf_checkpoint))
        else:
            args.num_layers = None
        if args.routed_expert_qat is not None or args.rollout_routed_expert_format is not None:
            raise ValueError("--routed-expert-qat and --rollout-routed-expert-format require the Megatron backend.")

        if backend == "fsdp":
            assert args.context_parallel_size == 1, "Context parallelism is not supported for FSDP backend."

    # On iff the CI harness injected MILES_CI_GATE_RECORD_DIR (the same env var
    # locates the per-test record). No CLI flag: non-CI runs always stay False.
    args.ci_enable_metrics_capture = bool(os.environ.get(RECORD_DIR_ENV))

    args.entry = entry
    if preprocess_args is not None:
        preprocess_args(args)
    miles_validate_args(args)

    if backend == "megatron":
        previous_arg_names = set(vars(args))
        if args.async_save and not args.use_persistent_ckpt_worker:
            raise ValueError(
                "--async-save requires --use-persistent-ckpt-worker; without it Megatron falls back to synchronous "
                "saves with only a rank-0 warning."
            )
        megatron_validate_args(args)

        # always use varlen
        args.variable_seq_lengths = True
        if args.moe_token_dispatcher_type == "allgather":
            logger.info(
                "--moe-token-dispatcher-type allgather does not support variable sequence length, "
                "please use alltoall dispatcher instead."
            )
            args.moe_token_dispatcher_type = "alltoall"

        validate_lora_args_after_megatron(args)

        if args.pipeline_model_parallel_size == 1:
            assert args.decoder_first_pipeline_num_layers is None and args.decoder_last_pipeline_num_layers is None, (
                "decoder_first_pipeline_num_layers and decoder_last_pipeline_num_layers should be None when "
                "pipeline_model_parallel_size is 1."
            )
        # After megatron_validate_args, which derives the virtual pipeline size. SGLang stores each replay field in
        # parts split at these layers, so each pipeline stage reads only its own (non-Megatron backends: none).
        args.replay_layer_splits = pp_layer_splits(args)
        training_backend_arg_names.update(vars(args).keys() - previous_arg_names)
    elif backend == "torchtitan":
        from miles.backends.torchtitan_utils.arguments import validate_torchtitan_args

        validate_torchtitan_args(args)
    else:
        from miles.backends.fsdp_utils.arguments import (
            validate_hybrid_shard_args,
            validate_kernel_backend_args,
            validate_platform_args,
        )

        validate_hybrid_shard_args(args)
        validate_kernel_backend_args(args)
        validate_platform_args(args)

    current_platform.validate_profiler_args(args)

    if backend != "megatron":
        training_backend_arg_names.update(
            {
                "bf16",
                "calculate_per_token_loss",
                "ckpt_step",
                "clip_grad",
                "disable_grad_buffers_cpu_backup",
                "disable_param_buffers_cpu_backup",
                "finetune",
                "load",
                "mtp_detach_heads",
                "mtp_loss_scaling_factor",
                "mtp_num_layers",
                "no_load_optim",
                "no_load_rng",
                "no_save_optim",
                "rank",
                "world_size",
            }
        )

    sglang_validate_args(args)

    if backend == "fsdp" and args.optimizer_cpu_offload:
        args.offload_train = False

    vars(args).setdefault("ckpt_step", None)
    vars(args).setdefault("lora_A_init_method", "xavier")
    vars(args).setdefault("lora_B_init_method", "zero")

    assert parser is not None
    resolve_custom_function_configs(args)
    validate_dynamo_rollout_args(args)
    backend_values = {name: value for name, value in vars(args).items() if name in training_backend_arg_names}
    _validate_argument_ownership(args, parser=parser, training_backend_arg_names=training_backend_arg_names)
    sglang, sglang_scaling = SglangConfig.parse_args(args)
    validate_dynamo_frontend_args(args, sglang=sglang)
    raw_megatron = resolve_megatron_config(args, base_args=backend_values if backend == "megatron" else {})
    _disable_weight_update_check_on_trained_load(args, trainers=raw_megatron.trainers)
    check_output_store_args(args, sglang=sglang, megatron=raw_megatron)
    _check_stop_token_replace_streaming_session(args, sglang=sglang)
    _check_multimodal_token_space_processing_args(args, sglang=sglang)
    _check_weight_update_replay_load_format(args, sglang=sglang)
    _check_pd_weight_update_args(args, sglang=sglang)
    _check_rollout_host_local_args(args, sglang=sglang)
    validate_score_centering_args(args, sglang=sglang)
    args.require_prefill_weight_versions = _resolve_require_prefill_weight_versions(args, sglang=sglang)
    values = {name: value for name, value in vars(args).items() if name in AllConfig.model_fields} | {
        "raw_megatron": raw_megatron,
        "raw_fsdp": FsdpArgsNamespace(**backend_values) if backend == "fsdp" else None,
        "raw_torchtitan": TorchtitanArgsNamespace(**backend_values) if backend == "torchtitan" else None,
        "sglang": sglang,
        "sglang_scaling": sglang_scaling,
        "sglang_model_routers": None,
        "init_expected_num_cells": _compute_init_expected_num_cells(
            args, sglang=sglang, sglang_scaling=sglang_scaling
        ),
    }
    values.update(RouterConfig.from_args(args))
    config = AllConfig.model_validate(values)
    _check_non_gpu_whole_host_args(config)
    return config, parser


def _check_non_gpu_whole_host_args(args: AllConfig) -> None:
    resource_key = current_platform.ray_accelerator_resource
    if resource_key != "GPU" and args.update_weight_transfer_mode == "disk-delta":
        num_devices, rollout_offset = get_placement_group_layout(args)
        if num_devices > 0:
            resolve_non_gpu_bundle_size(
                args, num_devices=num_devices, rollout_offset=rollout_offset, resource_key=resource_key
            )


def _disable_weight_update_check_on_trained_load(
    args: argparse.Namespace, *, trainers: list[MegatronTrainerConfig]
) -> None:
    """The check compares the first sync with the HF weights the engines load, so it only holds for trainers that
    start from those weights. Off for the whole run, so the engines neither snapshot nor scramble their weights."""
    if not args.check_weight_update_equal:
        return
    load_dirs = {
        (
            compute_trainer_checkpoint_dir(base_dir=args.requested_load, trainer_id=trainer.trainer_id)
            if trainer.model_id is not None
            else args.requested_load
        )
        for trainer in trainers
    }
    if trained := sorted(d for d in load_dirs if _holds_training_checkpoint(d, ckpt_step=args.ckpt_step)):
        logger.warning(
            f"Turning off --check-weight-update-equal: the trainer loads trained weights from {trained}, not the "
            "HF weights the engines compare the first weight sync against"
        )
        args.check_weight_update_equal = False
        args.lora_sync_sends_base = lora_sync_sends_base(args)


def _holds_training_checkpoint(load_dir: str | None, *, ckpt_step: int | None) -> bool:
    # a converted HF checkpoint's tracker reads "release", which read_checkpoint_tracker_iteration ignores
    return (
        read_checkpoint_tracker_iteration(load_dir) is not None
        or (ckpt_step is not None and load_dir is not None and Path(load_dir, f"iter_{ckpt_step:07d}").is_dir())
        or latest_torchtitan_step_dir(load_dir, dump_subdir="actor") is not None
    )


def _validate_argument_ownership(
    args: argparse.Namespace, *, parser: argparse.ArgumentParser, training_backend_arg_names: set[str]
) -> None:
    sglang_arg_names = {
        action.dest for action in parser._actions if action.dest.startswith(("sglang_", "eval_sglang_"))
    }
    owned_arg_names = (
        AllConfig.model_fields.keys()
        | training_backend_arg_names
        | sglang_arg_names
        | RouterConfig.arg_names()
        | {"custom_config_path", "megatron_config"}
    )
    if unknown_arg_names := vars(args).keys() - owned_arg_names:
        raise ValueError(f"Parsed arguments have no configuration owner: {sorted(unknown_arg_names)}")


def parse_args_train_backend():
    if os.environ.get("MILES_BACKEND") is not None:
        raise Exception("`MILES_BACKEND` is deprecated, please use --train-backend directly.")

    parser = argparse.ArgumentParser()
    get_miles_extra_args_provider()(parser)
    args_partial, _ = parser.parse_known_args()
    return args_partial.train_backend


def _resolve_eval_datasets(args) -> list[EvalDatasetConfig]:
    """
    Build evaluation dataset configurations from either --eval-config or --eval-prompt-data.
    """
    datasets_config = []
    defaults: dict[str, Any] = {}

    if args.eval_config:
        from omegaconf import OmegaConf

        cfg = OmegaConf.create(resolve_file_arg(args.eval_config))
        cfg_dict = OmegaConf.to_container(cfg, resolve=True)
        if not isinstance(cfg_dict, dict):
            raise ValueError("--eval-config must contain a mapping at the root.")

        eval_cfg = cfg_dict.get("eval", cfg_dict)
        if not isinstance(eval_cfg, dict):
            raise ValueError("--eval-config must define an `eval` mapping or be a mapping itself.")

        defaults = dict(eval_cfg.get("defaults") or {})
        datasets_config = ensure_dataset_list(eval_cfg.get("datasets"))
        if not datasets_config:
            raise ValueError("--eval-config does not define any datasets under `eval.datasets`.")
    elif args.eval_prompt_data:
        values = list(args.eval_prompt_data)
        if len(values) == 1:
            logger.info("[legacy] only one eval_prompt_data detected, will assume it is data for aime")
            values = ["aime", values[0]]
        if len(values) % 2 != 0:
            raise ValueError("eval prompt data must be provided as name/path pairs.")
        datasets_config = [{"name": values[i], "path": values[i + 1]} for i in range(0, len(values), 2)]
    else:
        datasets_config = []

    eval_datasets = build_eval_dataset_configs(args, datasets_config, defaults)
    run_rm_path = getattr(  # config-access-exempt: still a path string before custom hooks resolve
        args.custom_rm_path, "path", args.custom_rm_path
    )
    for dataset in eval_datasets:
        if dataset.custom_rm_path not in (None, run_rm_path) and _compute_config_class(
            load_function(dataset.custom_rm_path), path=dataset.custom_rm_path
        ):
            raise ValueError(
                f"--eval-config dataset {dataset.name!r}: custom_rm_path {dataset.custom_rm_path} "
                "declares its own config, which a per-sample reward_spec cannot carry; set it as --custom-rm-path"
            )
    if eval_datasets:
        args.eval_prompt_data = [item for dataset in eval_datasets for item in (dataset.name, dataset.path)]
    else:
        args.eval_prompt_data = None

    return eval_datasets


_DEFAULT_GENERATE_FUNCTION_PATH = "miles.rollout.generate_hub.single_turn.generate"
# built-in generate functions that never read a sample's metadata["agent_config"]
_GENERATE_FUNCTIONS_WITHOUT_AGENT_CONFIG = frozenset(
    {
        _DEFAULT_GENERATE_FUNCTION_PATH,
        "miles.rollout.generate_hub.multi_turn.generate",
        "miles.rollout.sglang_rollout.generate",
    }
)
_DEFAULT_DATA_SOURCE_PATH = DataConfig.model_fields["data_source_path"].default.path
_DATASET_AGENT_FIELDS = ("agent", "custom_agent_function_path", "max_seq_len")


def _dataset_fields_read_by(generate_path: str) -> frozenset[str]:
    """The per-dataset agent fields a generate function reads.

    The free-form ``agent`` block is open to any non-built-in; ``custom_agent_function_path`` and ``max_seq_len``
    arrive as Sample fields that only a function marked ``reads_sample_agent_fields`` (agentic_tool_call, or a
    wrapper) reads.
    """
    if generate_path in _GENERATE_FUNCTIONS_WITHOUT_AGENT_CONFIG:
        return frozenset()
    generate = load_function(generate_path)
    if getattr(generate, "reads_sample_agent_fields", False):  # config-access-exempt: generate hook protocol discovery
        return frozenset(_DATASET_AGENT_FIELDS)
    return frozenset({"agent"})


def _check_dataset_rewards(args, datasets: list[RolloutDatasetConfig]) -> None:
    """A dataset's custom_rm_path / rm_type become its samples' reward_spec; reject what that spec cannot do."""
    run_rm_path = getattr(  # config-access-exempt: still a path string before custom hooks resolve
        args.custom_rm_path, "path", args.custom_rm_path
    )
    for dataset in datasets:
        other_rm_path = dataset.custom_rm_path not in (None, run_rm_path)
        if args.group_rm and run_rm_path is not None and (other_rm_path or dataset.rm_type is not None):
            raise ValueError(
                f"--rollout-data-yaml-config dataset {dataset.name!r} sets its own reward, but --group-rm scores "
                f"every group with the batched --custom-rm-path {run_rm_path}; drop the dataset's reward fields"
            )
        # a custom reward function outranks any rm_type, so the dataset's rm_type would never run
        if run_rm_path is not None and dataset.rm_type is not None and dataset.custom_rm_path is None:
            raise ValueError(
                f"--rollout-data-yaml-config dataset {dataset.name!r} sets rm_type {dataset.rm_type}, but "
                f"--custom-rm-path {run_rm_path} scores every sample without a custom_rm_path of its own; set the "
                "dataset's custom_rm_path or drop --custom-rm-path"
            )
        if other_rm_path and _compute_config_class(load_function(dataset.custom_rm_path), path=dataset.custom_rm_path):
            raise ValueError(
                f"--rollout-data-yaml-config dataset {dataset.name!r}: custom_rm_path {dataset.custom_rm_path} "
                "declares its own config, which a per-sample reward_spec cannot carry; set it as --custom-rm-path"
            )


def _validate_rollout_data_yaml_config(args) -> None:
    if args.rollout_data_yaml_config is None:
        return
    if args.prompt_data is not None:
        raise ValueError("--rollout-data-yaml-config replaces --prompt-data; set only one of them")
    if not args.rollout_global_dataset:
        raise ValueError("--rollout-data-yaml-config cannot be combined with --disable-rollout-global-dataset")
    datasets = load_rollout_data_config(args.rollout_data_yaml_config)
    check_dataset_length_limits(
        datasets,
        rollout_max_prompt_len=args.rollout_max_prompt_len,
        rollout_max_response_len=args.rollout_max_response_len,
        max_seq_len=args.max_seq_len,
    )
    _check_dataset_rewards(args, datasets)
    default_generate = getattr(  # config-access-exempt: still a path string before custom hooks resolve
        args.custom_generate_function_path, "path", args.custom_generate_function_path
    )
    default_agent = getattr(  # config-access-exempt: still a path string before custom hooks resolve
        args.custom_agent_function_path, "path", args.custom_agent_function_path
    )
    for dataset in datasets:
        generate_path = dataset.custom_generate_function_path or default_generate or _DEFAULT_GENERATE_FUNCTION_PATH
        read = _dataset_fields_read_by(generate_path)
        set_fields = dataset.model_dump(exclude_none=True)
        if unread := [f for f in _DATASET_AGENT_FIELDS if f in set_fields and f not in read]:
            raise ValueError(
                f"--rollout-data-yaml-config dataset {dataset.name!r} sets {', '.join(unread)}, but its generate "
                f"function {generate_path} never reads it; use an agentic generate function or drop the field"
            )
        if (
            "custom_agent_function_path" in read
            and dataset.custom_agent_function_path is None
            and default_agent is None
        ):
            raise ValueError(
                f"--rollout-data-yaml-config dataset {dataset.name!r} runs {generate_path}, which needs an agent; "
                "set custom_agent_function_path on the dataset or --custom-agent-function-path"
            )
    for eval_dataset in args.eval_datasets or []:
        # eval samples do not come from the mixer, so no dataset agent reaches them
        eval_generate = eval_dataset.custom_generate_function_path
        generate_path = (eval_generate.path if eval_generate is not None else None) or default_generate
        generate_path = generate_path or _DEFAULT_GENERATE_FUNCTION_PATH
        if "custom_agent_function_path" in _dataset_fields_read_by(generate_path) and default_agent is None:
            raise ValueError(
                f"eval dataset {eval_dataset.name!r} runs {generate_path}, which needs an agent, but only "
                "--rollout-data-yaml-config datasets carry their own; set --custom-agent-function-path"
            )
    if args.num_rollout is None:
        # an epoch has no single length across independently wrapping datasets
        raise ValueError("--rollout-data-yaml-config needs --num-rollout; --num-epoch is not supported with it")
    if args.partial_rollout:
        raise ValueError("--rollout-data-yaml-config does not support --partial-rollout yet")
    if args.data_source_path != _DEFAULT_DATA_SOURCE_PATH:
        raise ValueError(
            f"--rollout-data-yaml-config selects its own data source; drop --data-source-path {args.data_source_path}"
        )
    args.data_source_path = "miles.rollout.data_source.MixedRolloutDataSource"


def _compute_init_expected_num_cells(
    args: argparse.Namespace, *, sglang: SglangConfig, sglang_scaling: SglangScalingConfig
) -> int | dict[str, int] | None:
    if (declared := args.init_expected_num_cells) is not None:
        return declared
    if args.rollout_external or not DeployComponent(args.deploy_component).deploys_own_inference_engines():
        return None
    return {model.name: model.num_server_cells(sglang_scaling) for model in sglang.models}


def _compute_rollout_external(args: argparse.Namespace) -> bool:
    return args.rollout_external_engine_addrs is not None or args.custom_inference_engine_provider_path is not None


_BACKEND_ENGINE_PROVIDER_PATH = "miles.ray.specs.inference.backend_inference_engine_provider"
_STATIC_EXTERNAL_ENGINE_PROVIDER_PATH = "miles.ray.rollout.external_engine_provider.static_inference_engine_provider"


def _compute_custom_inference_engine_provider_path(args: argparse.Namespace) -> str:
    if (path := args.custom_inference_engine_provider_path) is not None:
        return path
    if args.rollout_external_engine_addrs is not None:
        return _STATIC_EXTERNAL_ENGINE_PROVIDER_PATH
    return _BACKEND_ENGINE_PROVIDER_PATH


_DEPLOY_INSTANCE_ID_PATTERN = re.compile(DNS_LABEL_PATTERN)


def _resolve_cluster_backend(args: argparse.Namespace) -> None:
    """Fit the arguments to what --cluster-backend provides.

    A backend with a Ray cluster needs nothing, and this returns at once. A backend without one, such as kubernetes,
    refuses the features that need Ray (distributed post, and multi-LoRA, which drives RayWorkerManager), forces the
    object store to mooncake in place of the Ray object store, and fills in the mooncake store's init kwargs when this
    process runs the orchestration script and none were given.
    """
    cluster_backend = ClusterBackend(args.cluster_backend)
    if cluster_backend.provides_ray_cluster():
        return

    flag = f"--cluster-backend {cluster_backend.value}"
    assert (
        not args.use_distributed_post
    ), f"--use-distributed-post reads ray.nodes(), which {flag} has no Ray cluster for"
    assert (
        args.multi_lora_n_adapters == 0
    ), f"--multi-lora-n-adapters drives RayWorkerManager, which {flag} does not use"
    if ObjectStoreBackend(args.object_store_backend) != ObjectStoreBackend.MOONCAKE:
        logger.info(
            f"Overriding --object-store-backend {args.object_store_backend} with "
            f"{ObjectStoreBackend.MOONCAKE.value} under {flag}, which has no Ray object store."
        )
        args.object_store_backend = ObjectStoreBackend.MOONCAKE.value
    if not args.mooncake_store_init_kwargs and DeployComponent(args.deploy_component).deploys_orchestration_script():
        args.mooncake_store_init_kwargs = (
            compute_mooncake_init_kwargs_vanilla() | compute_mooncake_init_kwargs_from_env()
        )


def _validate_deploy_component(args: argparse.Namespace) -> None:
    component = DeployComponent(args.deploy_component)

    _validate_deploy_instance_id(args, component=component)
    _validate_static_addrs_external_launch(args, component=component)
    _validate_registration(args, component=component)
    _validate_single_engine_source(args, component=component)

    if not component.is_split():
        return

    cluster_backend = ClusterBackend(args.cluster_backend)
    assert not cluster_backend.launches_workers_from_driver() or (
        WorkerCommBackend(args.worker_comm_backend) is WorkerCommBackend.RPC
    ), (
        f"--deploy-component {component.value} needs --cluster-backend {ClusterBackend.KUBERNETES.value}, or "
        f"a backend whose driver launches its workers with --worker-comm-backend {WorkerCommBackend.RPC.value} "
        f"and a cluster per deployment; got --cluster-backend {args.cluster_backend} --worker-comm-backend "
        f"{args.worker_comm_backend}"
    )

    assert (
        not args.colocate
    ), f"--deploy-component {component.value} cannot be combined with --colocate, which shares gpus across the two"

    if component.deploys_orchestration_script():
        assert (
            args.trainer_controller_addrs is not None
        ), f"--deploy-component {component.value} deploys no trainer, so it needs --trainer-controller-addrs"
        _validate_trainer_controller_addrs(args)

    if component is DeployComponent.TRAINER:
        _validate_single_deployed_trainer(args)
        assert not (
            args.debug_rollout_only and cluster_backend.launches_workers_from_driver()
        ), f"--debug-rollout-only needs an inference side, which --deploy-component {component.value} has none"

    if component is not DeployComponent.INFERENCE:
        _validate_shared_object_store(args, component=component)
    _validate_watched_cells_deployed_locally(args, component=component)


def _validate_deploy_instance_id(args: argparse.Namespace, *, component: DeployComponent) -> None:
    if (instance_id := args.deploy_instance_id) is None:
        return

    assert component.takes_instance_id(), (
        f"--deploy-instance-id {instance_id!r} names one deployment of {component.value} apart from the others, and "
        f"a run has exactly one {component.value}; only "
        f"{[one.value for one in DeployComponent if one.takes_instance_id()]} are deployed more than once"
    )

    if component is not DeployComponent.INFERENCE:
        return

    assert _DEPLOY_INSTANCE_ID_PATTERN.fullmatch(instance_id), (
        f"--deploy-instance-id {instance_id!r} names the release this launch installs and the pool ids of the "
        f"engines it deploys, so it has to match {_DEPLOY_INSTANCE_ID_PATTERN.pattern}"
    )
    assert len(instance_id) <= DEPLOY_INSTANCE_ID_MAX_LENGTH, (
        f"--deploy-instance-id {instance_id!r} is {len(instance_id)} characters, and it is carried inside every "
        f"engine pool id this deployment names, which kubernetes bounds; it takes at most "
        f"{DEPLOY_INSTANCE_ID_MAX_LENGTH}"
    )


def _validate_single_deployed_trainer(args: argparse.Namespace) -> None:
    trainers = resolve_megatron_config(args, base_args={}).trainers
    assert len(trainers) == 1, (
        f"--deploy-component trainer deploys one trainer and its arguments describe {len(trainers)} "
        f"({[t.trainer_id for t in trainers]}); give this deployment the config of the one trainer it carries, "
        f"and launch every other trainer as a deployment of its own"
    )
    assert not args.use_critic, (
        "--use-critic grows this run by a critic trainer, and --deploy-component trainer carries exactly the "
        "one trainer its config describes; deploy the critic separately with an explicit single-trainer config"
    )
    assert trainers[0].role != CRITIC_ROLE, (
        f"--deploy-component trainer carries the trainer {trainers[0].trainer_id!r}, whose role is "
        f"{CRITIC_ROLE!r}; a critic is deployed together with the run that drives it, and deploying one on its own "
        f"is not supported yet"
    )
    assert args.deploy_instance_id is None or args.deploy_instance_id == trainers[0].trainer_id, (
        f"--deploy-instance-id {args.deploy_instance_id!r} names this deployment, but its config describes trainer "
        f"{trainers[0].trainer_id!r}; the run reaches a trainer by the id its config declares, so the two must "
        f"agree"
    )


def _validate_static_addrs_external_launch(args: argparse.Namespace, *, component: DeployComponent) -> None:
    assert component.deploys_orchestration_script() or args.trainer_controller_addrs is None, (
        f"--trainer-controller-addrs describes the trainer side the orchestration script drives, but "
        f"--deploy-component {component.value} carries no orchestration script, so nothing here would call those "
        f"addresses"
    )
    assert not (
        component.selects(DeployComponent.TRAINER) and args.trainer_controller_addrs is not None
    ), f"--deploy-component {component.value} deploys the trainer itself, so drop --trainer-controller-addrs"


def _validate_registration(args: argparse.Namespace, *, component: DeployComponent) -> None:
    if (init_expected := args.init_expected_num_cells) is not None:
        assert component in (DeployComponent.ALL, DeployComponent.PRIMARY), (
            f"--init-expected-num-cells gates the run that drives the engines, so it needs --deploy-component "
            f"{DeployComponent.ALL.value} or {DeployComponent.PRIMARY.value}, not {component.value}"
        )
        assert (
            init_expected >= 1
        ), f"--init-expected-num-cells {init_expected} lets the run start before a single engine registered into it"

    if component is DeployComponent.INFERENCE:
        assert args.deploy_instance_id is not None, (
            f"--deploy-component {component.value} needs --deploy-instance-id: it names the engine pools this "
            f"deployment reports and tells it apart from the other engine deployments of the run"
        )
        assert args.inference_controller_addr is not None, (
            f"--deploy-component {component.value} deploys engines and nothing that drives them, so the one "
            f"inference controller of the run has to be named by --inference-controller-addr"
        )
        parse_host_and_port(args.inference_controller_addr)
    else:
        assert args.inference_controller_addr is None, (
            f"--deploy-component {component.value} holds the one inference controller of the run, so it reaches it "
            f"in its own process rather than through --inference-controller-addr"
        )


def _validate_single_engine_source(args: argparse.Namespace, *, component: DeployComponent) -> None:
    if component is not DeployComponent.PRIMARY:
        return

    assert args.rollout_external_engine_addrs is None, (
        f"--deploy-component {component.value} serves the engines that register into it, so "
        f"--rollout-external-engine-addrs would be dropped and the run would wait for registrations forever"
    )
    assert (path := args.custom_inference_engine_provider_path) in (None, _BACKEND_ENGINE_PROVIDER_PATH), (
        f"--deploy-component {component.value} serves the engines that register into it, so "
        f"--custom-inference-engine-provider-path {path!r} would be dropped and never asked for an engine"
    )


def _validate_watched_cells_deployed_locally(args: argparse.Namespace, *, component: DeployComponent) -> None:
    if not component.deploys_orchestration_script():
        unservable = sorted(set(args.ft_components) - {"train", "weight_update"})
        assert not unservable, (
            f"--deploy-component {component.value} installs no inference engines, and {unservable} cells are "
            f"suspended and resumed through the controller of the deployment that owns them, so this launch cannot "
            f"answer for them; pass --ft-components train"
        )
        return

    assert (
        not args.api_server_port
    ), f"--deploy-component {component.value} watches cells it does not deploy; pass --api-server-port 0"


def _validate_trainer_controller_addrs(args: argparse.Namespace) -> None:
    trainer_ids = [trainer.trainer_id for trainer in resolve_megatron_config(args, base_args={}).trainers]
    external_trainer_controller_addrs(args, trainer_ids=trainer_ids)


def _validate_shared_object_store(args: argparse.Namespace, *, component: DeployComponent) -> None:
    assert ObjectStoreBackend(args.object_store_backend) == ObjectStoreBackend.MOONCAKE, (
        f"--deploy-component {component.value} needs --object-store-backend "
        f"{ObjectStoreBackend.MOONCAKE.value}, shared by every deployment of the run"
    )

    if component.deploys_orchestration_script():
        return

    address = (args.mooncake_store_init_kwargs or {}).get(MOONCAKE_MASTER_ADDRESS_KEY)
    assert isinstance(address, str) and ":" in address, (
        f"--deploy-component {component.value} runs no object store master, so it needs "
        f'--mooncake-store-init-kwargs \'{{"{MOONCAKE_MASTER_ADDRESS_KEY}": "<host>:<port>"}}\' '
        f"(got {address!r})"
    )


def _validate_store_survives_a_lost_trainer(args: argparse.Namespace) -> None:
    if (
        "train" not in args.ft_components
        or ObjectStoreBackend(args.object_store_backend) != ObjectStoreBackend.MOONCAKE
    ):
        return
    assert args.mooncake_replica_num >= 2, (
        f"--ft-components train with --object-store-backend {ObjectStoreBackend.MOONCAKE.value} (which a cluster "
        f"backend without a Ray cluster always uses) needs --mooncake-replica-num 2 or more: "
        f"trainers contribute the store's segments, so a lost trainer takes the only copy of every object it held "
        f"(got {args.mooncake_replica_num})"
    )


_FT_DEFAULT_COMPONENTS: list[str] = ["rollout", "weight_update"]


def _resolve_kubernetes_colocate_mode(args: argparse.Namespace) -> None:
    mode = resolve_kubernetes_colocate_mode(
        cluster_backend=ClusterBackend(args.cluster_backend),
        colocate=args.colocate,
        requested=args.kubernetes_colocate_mode,
    )
    args.kubernetes_colocate_mode = None if mode is None else mode.value
    if mode is KubernetesColocateMode.PAIRING:
        logger.warning(
            f"--kubernetes-colocate-mode {mode.value} is unmaintained and may be removed; "
            f"{KubernetesColocateMode.SAME_POD.value} is the supported mode"
        )
    assert not (mode is KubernetesColocateMode.SAME_POD and "train" in args.ft_components), (
        f"--colocate with train fault tolerance is not supported yet under --kubernetes-colocate-mode {mode.value}: "
        "healing a trainer cell restarts its pods and the engines in them, and a colocated run cannot yet lose engines"
    )


def _resolve_ft_components(args: argparse.Namespace) -> list[str]:
    if not args.use_fault_tolerance:
        if args.ft_components is not None:
            logger.warning("--ft-components is ignored without --use-fault-tolerance")
        return []
    if args.ft_components is None:
        return list(_FT_DEFAULT_COMPONENTS)
    return list(args.ft_components)


def _validate_rematerialize_param_from_master_weight(args):
    if not args.rematerialize_param_from_master_weight:
        return
    if args.debug_train_only or args.debug_rollout_only:
        # update_weights never runs (rollout-only builds no trainer model at all), so the param buffer would
        # never be paused.
        args.rematerialize_param_from_master_weight = False
        return
    assert (
        args.train_backend == "megatron"
    ), "--rematerialize-param-from-master-weight reads Megatron's distributed-optimizer main params"
    assert not is_lora_enabled(args), "--rematerialize-param-from-master-weight does not support LoRA"
    assert not args.debug_disable_optimizer, "--debug-disable-optimizer leaves no main params to rematerialize from"
    assert not args.indep_dp, (
        "--rematerialize-param-from-master-weight drops the backup inside update_weights, which "
        "RayTrainGroup runs on the first alive cell only. Every other cell would keep it for the whole "
        "run. Lift this once all cells update weights."
    )
    assert args.colocate and args.offload_train
    assert args.offload_train_target == "cpu", (
        "--offload-train-target=disk streams the weights to NVMe and reads them back from GPU after "
        "resume, so there is no backup for the rebuild to replace"
    )
    assert args.use_distributed_optimizer
    assert not args.keep_old_actor
    assert not args.use_precision_aware_optimizer or args.optimizer_cpu_offload, (
        "--use-precision-aware-optimizer on GPU keeps the master weights inside TE FusedAdam, stored as "
        "int16 remainders of the params. There is nothing standalone to rebuild from. Add "
        "--optimizer-cpu-offload, which holds standalone masters instead."
    )
    assert (
        not args.overlap_param_gather
    ), "the rebuild calls DDP.start_param_sync outside the training step; overlap-param-gather does not support that"
    assert (
        args.compute_advantages_and_returns
    ), "the per-cycle rebuild runs in the compute_advantages_and_returns block; without it training would run on dropped weights"
    assert (
        args.num_critic_only_steps == 0
    ), "critic-only steps run update_weights repeatedly without an intervening actor wake_up"
    args.disable_param_buffers_cpu_backup = True
    if args.ci_test:
        args.check_rematerialize_param_from_master_weight = True


def _resolve_api_server_port(args: argparse.Namespace) -> int:
    if (port := args.api_server_port) is not None:
        return port
    return _DEFAULT_FT_API_SERVER_PORT if args.ft_components else 0


def _resolve_mini_ft_controller_enable(args: argparse.Namespace) -> bool:
    if (enable := args.mini_ft_controller_enable) is not None:
        return enable
    return bool(args.ft_components) and args.api_server_port != 0


def _resolve_run_uuid(args: argparse.Namespace) -> str:
    if (given := args.run_uuid) is not None:
        return validate_run_uuid(given)

    component = DeployComponent(args.deploy_component)
    assert not component.is_split(), (
        f"--deploy-component {component.value} installs one part of a run whose other parts are installed by other "
        f"launches, and nothing but the run uuid joins them, so the layer that deploys them all has to name it "
        f"with --run-uuid"
    )
    return generate_run_uuid()


def validate_miles_ext_kernels_args(args) -> None:
    for name in CAKE_BACKEND_ARGS:
        backend = getattr(args, name)  # config-access-exempt: backend flags named in CAKE_BACKEND_ARGS
        if backend == "cake" and not args.use_miles_ext_kernels:
            raise ValueError(f"--{name.replace('_', '-')} cake requires --use-miles-ext-kernels")
    if args.use_miles_ext_kernels:
        import miles_ext_kernels

        miles_ext_kernels.validate_args(args)


def validate_external_engine_discovery_timeout(args) -> None:
    timeout = args.rollout_external_engine_discovery_timeout
    if not (math.isfinite(timeout) and timeout > 0):
        raise ValueError(
            f"--rollout-external-engine-discovery-timeout must be a positive, finite number of seconds, got {timeout}"
        )


def validate_log_probs_backend_args(args) -> None:
    """Reject settings the fused log-prob ops do not cover, at startup rather than mid-run."""
    backend = args.log_probs_backend
    if backend not in ("fused", "fused_lm_head"):
        return
    if args.true_on_policy_mode:
        raise ValueError(
            f"--log-probs-backend {backend} does not support --true-on-policy-mode, which needs bitwise "
            "parity with the rollout engine's own log-softmax; use --log-probs-backend torch."
        )
    if args.use_sampling_support_replay:
        raise ValueError(
            f"--log-probs-backend {backend} does not support sampling-support replay "
            f"(--rollout-top-p {args.rollout_top_p}, --rollout-top-k {args.rollout_top_k}); "
            "use --log-probs-backend torch."
        )
    # unset, the actor falls back to the tokenizer's vocab_size, which can leave out added special tokens
    if args.train_backend == "megatron" and args.vocab_size is None:
        raise ValueError(
            f"--log-probs-backend {backend} needs --vocab-size (the HF config's vocab_size) on the megatron "
            "backend, to exclude Megatron's vocabulary padding from the softmax."
        )
    if backend == "fused_lm_head":
        _validate_fused_lm_head_args(args)


def _validate_fused_lm_head_args(args) -> None:
    """The model returns the output layer's input, so only losses that score target tokens can read it."""
    if args.train_backend != "megatron":
        raise ValueError(
            "--log-probs-backend fused_lm_head needs --train-backend megatron (GPTModel's output_processor)"
        )
    if args.loss_type not in ("policy_loss", "sft_loss"):
        raise ValueError(
            f"--log-probs-backend fused_lm_head supports --loss-type policy_loss and sft_loss, got {args.loss_type}"
        )
    # the raw flag: args.multi_lora is derived from it later, in validate_lora_args
    if args.multi_lora_n_adapters > 0:
        raise ValueError("--log-probs-backend fused_lm_head does not support multi-LoRA (--multi-lora-n-adapters)")
    # Megatron runs the combined 1F1B schedule only with this overlap, and that schedule takes no output_processor
    if args.overlap_moe_expert_parallel_comm:
        raise ValueError(
            "--log-probs-backend fused_lm_head does not support --overlap-moe-expert-parallel-comm (combined 1F1B)"
        )
    # Megatron stashes the output layer's input on each call; the tiles' checkpoint replay stashes it twice per gradient
    if args.defer_embedding_wgrad_compute:
        raise ValueError("--log-probs-backend fused_lm_head does not support --defer-embedding-wgrad-compute")
    # Megatron computes the MTP loss inside GPTModel's postprocess, before the output_processor runs
    if args.enable_mtp_training and not (
        args.cross_entropy_loss_fusion and args.cross_entropy_fusion_impl == "linear"
    ):
        logger.warning(
            "--log-probs-backend fused_lm_head does not cover the MTP heads: with --enable-mtp-training each MTP "
            "layer's loss still materializes its fp32 logits, [tokens x vocab/TP] per layer, unless "
            "--cross-entropy-loss-fusion --cross-entropy-fusion-impl linear is set"
        )


def _validate_fused_lm_head_lora_targets(args) -> None:
    """Bridge wraps a LoRA-adapted output layer in LoRALinear, which has none of the Megatron layer's attributes
    fused_lm_head reads."""
    if args.log_probs_backend != "fused_lm_head" or not is_lora_enabled(args):
        return
    adapted = unembed_lora_targets(args.hf_lora_targets, load_hf_config(args.hf_checkpoint).to_dict())
    if adapted:
        raise ValueError(
            f"--log-probs-backend fused_lm_head does not support LoRA on the output layer ({adapted}); "
            "leave it out of --target-modules, e.g. --target-modules attn,mlp"
        )


def _resolve_event_logging(args: argparse.Namespace) -> None:
    if args.dump_details is not None:
        args.save_debug_event_data = f"{args.dump_details}/{EVENTS_DIRNAME}"
    if args.save_debug_event_data is None and args.save is not None:
        args.save_debug_event_data = f"{args.save}/{EVENTS_DIRNAME}"
    if args.save_debug_event_data is None and args.ci_test:
        root = Path(args.ci_event_root) if args.ci_event_root is not None else Path(tempfile.gettempdir())
        args.save_debug_event_data = str(root / "miles-ci" / args.run_uuid / EVENTS_DIRNAME)

    if args.log_inference_engine_weight_checksums is None:
        args.log_inference_engine_weight_checksums = args.enable_event_analyzer
    if args.enable_event_analyzer and not args.log_inference_engine_weight_checksums:
        raise ValueError(
            "--enable-event-analyzer (also implied by train fault tolerance) requires every published weight "
            "version to carry engine weight checksums, so it cannot run with "
            "--no-log-inference-engine-weight-checksums"
        )


def _resolve_sample_ownership_check(args: argparse.Namespace) -> None:
    if args.sample_ownership_grace_steps is None:
        args.sample_ownership_grace_steps = 2 if args.ci_test else 10
    if args.enable_sample_ownership_checker is None:
        args.enable_sample_ownership_checker = args.ci_test
    if not args.enable_sample_ownership_checker:
        return

    assert (
        args.custom_convert_samples_to_train_data_path is None
    ), "--enable-sample-ownership-checker is incompatible with --custom-convert-samples-to-train-data-path"

    multi_policy = (
        args.train_backend == "megatron"
        and args.megatron_config is not None
        and len(
            [config for config in resolve_megatron_config(args, base_args={}).trainers if config.role == ACTOR_ROLE]
        )
        > 1
    )
    unsupported = [
        reason
        for condition, reason in (
            (args.train_backend != "megatron", "the FSDP backend has no model companion info"),
            (is_lora_enabled(args), "LoRA training has no model companion info"),
            (args.multi_lora, "multi-LoRA training can replay samples"),
            (multi_policy, "multi-policy training has separate model companion lineages"),
            (args.debug_train_only, "train-only mode has no issuing data source"),
            (args.debug_rollout_only, "rollout-only mode has no trainer model companion"),
            (args.debug_disable_optimizer, "a disabled optimizer trains nothing"),
            (args.num_critic_only_steps > 0, "critic-only warmup steps drop actor samples"),
        )
        if condition
    ]
    if unsupported:
        raise ValueError(f"--enable-sample-ownership-checker is not supported here: {'; '.join(unsupported)}")

    if args.sample_ownership_grace_steps < 0:
        raise ValueError("--sample-ownership-grace-steps must be non-negative")

    if args.save_debug_event_data is None:
        raise ValueError(
            "--enable-sample-ownership-checker needs an event directory: "
            "pass --save-debug-event-data, --save, or --dump-details"
        )


def _resolve_allow_stop_token_replace(args: argparse.Namespace) -> bool:
    if not args.use_session_server:
        if args.allow_stop_token_replace is not None:
            raise ValueError(
                "--allow-stop-token-replace requires --use-session-server; "
                "this flag only configures the session-server TITO middleware."
            )
        return False
    family_default = TITOTokenizerType.get_tokenizer_class(TITOTokenizerType(args.tito_model)).allow_stop_token_replace
    # An explicit flag wins over the --tito-model family default.
    allowed = family_default if args.allow_stop_token_replace is None else args.allow_stop_token_replace
    source = (
        f"--tito-model={args.tito_model} default"
        if args.allow_stop_token_replace is None
        else "explicit --allow-stop-token-replace"
    )
    logger.info(f"Session server stop-token replacement {'allowed' if allowed else 'rejected'} ({source})")
    return allowed


def _resolve_allow_truncated_continuation(args: argparse.Namespace) -> bool:
    if not args.use_session_server:
        if args.allow_truncated_continuation is not None:
            raise ValueError(
                "--allow-truncated-continuation requires --use-session-server; "
                "this flag only configures the session-server TITO middleware."
            )
        return False
    fixed_template = TITOTokenizerType.get_tokenizer_class(TITOTokenizerType(args.tito_model)).FIXED_TEMPLATE
    family_default = fixed_template.truncation_closer is not None
    if args.allow_truncated_continuation and not family_default:
        raise ValueError(
            f"--allow-truncated-continuation is not supported with --tito-model={args.tito_model}: "
            "this family declares no closer for a turn cut by finish_reason=length."
        )
    # An explicit flag wins over the --tito-model family default.
    allowed = family_default if args.allow_truncated_continuation is None else args.allow_truncated_continuation
    source = (
        f"--tito-model={args.tito_model} default"
        if args.allow_truncated_continuation is None
        else "explicit --allow-truncated-continuation"
    )
    logger.info(f"Session server truncated-turn continuation {'allowed' if allowed else 'rejected'} ({source})")
    return allowed


def _validate_session_fit_max_seq_len(args: argparse.Namespace) -> None:
    if not args.session_fit_max_seq_len:
        return
    # A dataset's max_seq_len may only lower --max-seq-len, so the run-wide limit is the one required.
    if args.use_session_server != "v2" or args.max_seq_len is None:
        raise ValueError("--session-fit-max-seq-len requires --use-session-server v2 and --max-seq-len")


def _check_stop_token_replace_streaming_session(args: argparse.Namespace, *, sglang: SglangConfig) -> None:
    if args.allow_stop_token_replace and sglang.common_value("enable_streaming_session"):
        raise ValueError(
            f"Stop-token replacement (allowed by --tito-model={args.tito_model} or --allow-stop-token-replace) "
            "cannot be combined with --sglang-enable-streaming-session: replacing the sampled stop token rewrites "
            "the last generated token, while a streaming session extends the engine's stored tokens append-only. "
            "Change the agent harness so a stop at a role token is followed by the message that token opens and "
            "pass --no-allow-stop-token-replace, or drop --sglang-enable-streaming-session."
        )


_REMOVED_DASHBOARD_ARGS = {
    "use_miles_dashboard": "install packages/miles-dashboard and set MILES_DASHBOARD=1 instead",
    "dashboard_flush_interval": "set MILES_DASHBOARD_FLUSH_INTERVAL instead",
    "dashboard_gpu_sample_interval": "set MILES_DASHBOARD_GPU_SAMPLE_INTERVAL instead",
    "dashboard_sglang_scrape_interval": "set MILES_DASHBOARD_SGLANG_SCRAPE_INTERVAL instead",
    "dashboard_sglang_metrics": "set MILES_DASHBOARD_SGLANG_METRICS instead",
    "dashboard_forward_prometheus": "set MILES_DASHBOARD_FORWARD_PROMETHEUS=1 instead",
    "dashboard_sglang_scrape_mode": "drop it: the dashboard always scrapes each engine directly",
}


def _apply_custom_config(args, data: dict) -> None:
    # configs written before --router
    if data.pop("use_miles_router", False):
        data["router"] = RouterKind.MILES
    # configs written before the dashboard read environment variables
    if removed := [key for key in data if key in _REMOVED_DASHBOARD_ARGS]:
        raise ValueError(
            "The --custom-config-path file sets dashboard arguments that no longer exist: "
            + ", ".join(f"{key} ({_REMOVED_DASHBOARD_ARGS[key]})" for key in removed)
        )
    for k, v in data.items():
        if hasattr(args, k):  # config-access-exempt: attribute selected at runtime from k
            logger.info(
                f"Warning: Argument {k} is already set to {getattr(args, k)}, will override with {v}."
            )  # config-access-exempt: attribute selected at runtime from k
        setattr(args, k, v)


def _check_weight_update_replay_load_format(args, *, sglang: SglangConfig) -> None:
    """The replay reload reads with the engines' launch load format; a dummy one would load random weights."""
    if args.check_weight_update_replay_dir is None:
        return
    if "dummy" in sglang.actor_values("load_format") or os.environ.get("MILES_SGLANG_DUMMY_LOAD") == "1":
        raise ValueError(
            "--check-weight-update-replay-dir reloads the exported checkpoint with the engines' load format, "
            "which is dummy here (--sglang-load-format dummy or MILES_SGLANG_DUMMY_LOAD=1)"
        )


def _check_rollout_host_local_args(args, *, sglang: SglangConfig) -> None:
    """Refuse what host-local rollout does not carry to the companions, so no setting silently stops applying."""
    if args.rollout_host_local_port is None:
        return
    if not 1 <= args.rollout_host_local_port <= 65535:
        raise ValueError(f"--rollout-host-local-port must be in [1, 65535], got {args.rollout_host_local_port}")
    if args.rollout_host_local_auth_token_file is None:
        raise ValueError("--rollout-host-local-port requires --rollout-host-local-auth-token-file")
    rollout_path = args.rollout_function_path
    if isinstance(rollout_path, CustomFunctionConfig):
        rollout_path = rollout_path.path
    unsupported = {
        "engines not listed in --rollout-external-engine-addrs": args.rollout_external_engine_addrs is None,
        "a rollout function other than the built-in one": rollout_path != HOST_LOCAL_ROLLOUT_PATH,
        "--fully-async or --partial-rollout": args.fully_async or args.partial_rollout,
        "--colocate": args.colocate,
        "--use-distributed-post": args.use_distributed_post,
        "custom generate or agent functions, or the session server": (
            args.custom_generate_function_path is not None
            or args.custom_agent_function_path is not None
            or bool(args.use_session_server)
        ),
        "oversampling or sample filters": (
            args.over_sampling_batch_size != args.rollout_batch_size
            or args.dynamic_sampling_filter_path is not None
            or args.rollout_sample_filter_path is not None
            or args.rollout_all_samples_process_path is not None
        ),
        "rollout side outputs (routing or indexer replay, output store, top logprobs, sampling support)": (
            args.use_rollout_routing_replay
            or args.use_rollout_indexer_replay
            or args.use_output_store
            or args.rollout_top_logprobs_num > 0
            or args.use_sampling_support_replay
        ),
        "--recompute-logprobs-via-prefill or on-policy distillation": (
            args.recompute_logprobs_via_prefill or args.use_opd
        ),
        "--multimodal-token-space-processing": args.multimodal_token_space_processing,
        "LoRA rollout": lora_rollout_enabled(args),
        "rollout fault tolerance": "rollout" in args.ft_components,
        "PD or Dynamo routing": args.rollout_external_router_pd or args.dynamo_config is not None,
        "debug modes that skip rollout or weight updates": (
            args.debug_rollout_only
            or args.debug_train_only
            or args.debug_skip_weight_update
            or args.load_debug_rollout_data is not None
        ),
        "--disable-rollout-global-dataset": not args.rollout_global_dataset,
        "more than one policy model": len(sglang.models) > 1,
        # The companion sends /generate to the engines directly, without the router's engine credentials.
        "engines that require --sglang-api-key": bool(sglang.base_args["api_key"]),
    }
    if refused := [name for name, active in unsupported.items() if active]:
        raise ValueError(f"--rollout-host-local-port does not support: {'; '.join(refused)}")


def _resolve_require_prefill_weight_versions(args, *, sglang: SglangConfig) -> bool:
    """Whether every sample must say which weights computed its prompt KV. Only the engines that run prompts report it."""
    if not current_platform.prefill_weight_versions or "enable_prefill_weight_versions" not in sglang.base_args:
        return False  # the platform's engines do not report them, or the image's SGLang predates the option
    enabled = sglang.actor_values(
        "enable_prefill_weight_versions", worker_types=(WorkerType.PREFILL, WorkerType.REGULAR)
    )
    if any(enabled) and not all(enabled) and samples_must_carry_published_versions(args):
        raise ValueError(
            "enable_prefill_weight_versions must be the same for every engine that runs prompts: a sample does not "
            "say which of them served it, so a missing version could not be told from one that was never reported"
        )
    return all(enabled)


def _check_multimodal_token_space_processing_args(args, *, sglang: SglangConfig) -> None:
    """Reject launch settings under which the trainer cannot rebuild the rollout engines' media features."""
    if args.inline_media and not args.multimodal_token_space_processing:
        raise ValueError(
            "--inline-media carries token-space media references; set --multimodal-token-space-processing"
        )
    if args.inline_media and args.shared_media_dir is not None:
        raise ValueError("--inline-media and --shared-media-dir are alternatives: pick one way to carry media")
    if not args.multimodal_token_space_processing:
        return
    if args.train_backend not in ("megatron", "fsdp"):
        raise ValueError(
            f"--multimodal-token-space-processing supports the Megatron and FSDP backends only, not "
            f"{args.train_backend}: the other trainers never consume the rebuilt media features."
        )
    if not sglang.actor_value("enable_token_space_processor"):
        raise ValueError(
            "--multimodal-token-space-processing needs the actor engines to expand media placeholders in token "
            "space; set --sglang-enable-token-space-processor (a frozen reward or reference engine group that "
            "serves its own requests may override it off)."
        )
    if args.rollout_external_engine_addrs:
        raise ValueError(
            "--multimodal-token-space-processing builds the trainer's processor from the server args Miles "
            "launches its engines with, which external engines do not share."
        )
    if args.trainer_mm_processor_worker_num < 1:
        raise ValueError(
            f"--trainer-mm-processor-worker-num must be at least 1, got {args.trainer_mm_processor_worker_num}"
        )
    if args.trainer_mm_io_worker_num < 0:
        raise ValueError(f"--trainer-mm-io-worker-num must be at least 0, got {args.trainer_mm_io_worker_num}")
    for name in ("rl_on_policy_target", "true_on_policy_contract", "decrypted_config_file"):
        if sglang.actor_value(name) is not None:
            raise ValueError(
                f"--multimodal-token-space-processing does not support --sglang-{name.replace('_', '-')}: the "
                "trainer cannot yet build its processor the way the engines then do."
            )
    if sglang.actor_value("mm_attention_backend") is not None:
        raise ValueError(
            "--multimodal-token-space-processing does not support --sglang-mm-attention-backend: the trainer runs "
            "the vision tower with the device's default attention kernel, so the engine must too."
        )
    # Actor engine groups that disagree on a processor setting fail here, not after the first rollout.
    RolloutEngineProcessorArgs.from_sglang_config(sglang, hf_checkpoint=args.hf_checkpoint)


def _validate_rollout_routing_replay_forcing(args) -> None:
    """The Miles side of routing replay forcing; SGLang refuses at startup the engine settings it cannot honor."""
    if not args.use_rollout_routing_replay_forcing:
        return
    if not args.use_rollout_routing_replay or args.use_session_server not in (True, "v1", "v2"):
        raise ValueError(
            "--use-rollout-routing-replay-forcing requires --use-rollout-routing-replay and --use-session-server"
        )
    if args.router == RouterKind.MILES or args.sglang_router_policy not in (None, "manual", "consistent_hashing"):
        raise ValueError(
            "--use-rollout-routing-replay-forcing needs a router policy that pins a session to one engine "
            "(manual or consistent_hashing, with --router sglang)"
        )


def miles_validate_args(args):
    from miles.backends.training_utils.weight_update.protocol import (
        WeightTransferProtocol,
        get_weight_transfer_protocol_class,
    )
    from miles.backends.training_utils.weight_update.session import weight_update_selector

    if args.custom_config_path:
        logger.warning("--custom-config-path is deprecated; use the custom function's declared CLI arguments instead.")
        _apply_custom_config(args, yaml.safe_load(resolve_file_arg(args.custom_config_path)) or {})

    validate_length_penalty_args(args)
    mode = args.update_weight_transfer_mode
    validate_weight_transfer_mode(args)
    # NCCL has no float8_e8m0fnu type; the packed mode sends the MXFP4 scales as raw bytes. It is the only
    # non-colocated mode validated with MXFP4 routed experts.
    if mode != "broadcast_packed" and not args.colocate and args.rollout_routed_expert_format == "mxfp4":
        raise ValueError(
            "Without --colocate, --rollout-routed-expert-format mxfp4 supports only the packed transfer mode, "
            f"not {mode!r}; use --update-weight-transfer-mode broadcast_packed."
        )
    validate_miles_ext_kernels_args(args)
    if args.train_gc_freeze and args.train_backend != "megatron":
        raise ValueError(f"--train-gc-freeze supports --train-backend megatron only, not {args.train_backend}")

    args.ft_components = _resolve_ft_components(args)
    _resolve_kubernetes_colocate_mode(args)
    assert "rollout" not in args.ft_components or supports_partial_target_weight_update(args), (
        "rollout fault tolerance needs a partial-target weight update (--update-weight-transfer-mode p2p or a "
        "custom protocol that declares supports_partial_target, no --colocate): a rollout cell may be stopped "
        "during a weight update"
    )
    assert "weight_update" not in args.ft_components or (
        args.train_backend == "megatron" and supports_partial_target_weight_update(args)
    ), "weight_update FT requires Megatron, a partial-target weight update (see rollout FT), and no --colocate"
    assert not ("rollout" in args.ft_components and args.eval_num_gpus > 0), (
        "rollout fault tolerance does not support a dedicated eval fleet (--eval-num-gpus > 0): "
        "the eval fleet pins engine addresses once at startup, so a healed eval cell would make "
        "every later eval skip silently"
    )
    args.eval_datasets = _resolve_eval_datasets(args)

    if "train" in args.ft_components:
        args.indep_dp = True
        args.delay_split_train_data_by_dp = True
        args.save_local_weight_checksum = True
        args.enable_event_analyzer = True
        args.enable_witness = True
        args.non_persistent_ckpt_type = "local"
        if args.non_persistent_local_ckpt_dir is None:
            args.non_persistent_local_ckpt_dir = "/tmp/miles_local_ckpt"
        # atomic: each rank saves independently, no collective communication.
        # fully_parallel needs all_gather_object which hangs after ncclCommAbort in healing.
        args.non_persistent_local_ckpt_algo = "atomic"
        logger.info(
            "train in ft_components. Auto set indep_dp=True, delay_split_train_data_by_dp=True, save_local_weight_checksum=True, enable_event_analyzer=True, enable_witness=True, non_persistent_ckpt_type='local', non_persistent_local_ckpt_algo=%r",
            args.non_persistent_local_ckpt_algo,
        )

    if args.indep_dp:
        assert (
            args.train_backend == "megatron"
        ), f"indep_dp requires train_backend='megatron', got '{args.train_backend}'"
        assert args.use_dynamic_batch_size, (
            "--indep-dp requires --use-dynamic-batch-size (with --max-tokens-per-gpu): "
            "the live cell count after a fault need not divide global_batch_size"
        )
        assert not args.use_dynamic_global_batch_size, (
            "--indep-dp does not support --use-dynamic-global-batch-size: "
            "independent cells do not expose a DP size to the rollout side"
        )
        per_replica_size = compute_megatron_world_size_except_dp(args)
        logger.info(f"indep_dp: adjusting args.world_size from {args.world_size} to {per_replica_size} (per-cell)")
        args.world_size = per_replica_size

    if args.recompute_logprobs_via_prefill:
        assert args.true_on_policy_mode, "--recompute-logprobs-via-prefill requires --true-on-policy-mode"

    if args.use_session_server not in (False, True, "v1", "v2"):
        raise ValueError(
            f"--use-session-server={args.use_session_server!r} is not a known session server "
            "version; pass it bare (or 'v1') for the append-only linear server, or 'v2' for "
            "tree serving."
        )

    assert not (
        args.use_session_server and args.partial_rollout
    ), "--use-session-server does not support --partial-rollout"

    if args.use_session_server == "v2":
        unsupported = [
            flag
            for enabled, flag in (
                (args.group_rm, "--group-rm"),
                (args.recompute_logprobs_via_prefill, "--recompute-logprobs-via-prefill"),
            )
            if enabled
        ]
        if unsupported:
            raise ValueError(
                f"--use-session-server v2 does not support {', '.join(unsupported)}; v2 returns list[Sample]"
            )

    if (
        args.use_session_server
        and args.use_rollout_routing_replay
        and args.pause_generation_mode == "retract"
        and not args.use_rollout_routing_replay_forcing
    ):
        logger.warning(
            "--use-session-server with --use-rollout-routing-replay and --pause-generation-mode=retract: "
            "earlier turns keep the routes they were decoded with, but a turn retracted while decoding "
            "re-prefills with recomputed routes, so R3 replays those for the tokens it decoded before the retract."
        )

    if not 0.0 < args.rollout_top_p <= 1.0:
        raise ValueError(f"--rollout-top-p must be in (0, 1], got {args.rollout_top_p}")
    if args.rollout_top_k != -1 and args.rollout_top_k < 1:
        raise ValueError(f"--rollout-top-k must be -1 or at least 1, got {args.rollout_top_k}")
    args.use_sampling_support_replay = args.rollout_top_p < 1.0 or args.rollout_top_k > 0
    args.rollout_sampling_logprobs_mode = "support" if args.use_sampling_support_replay else "selected"
    if args.use_sampling_support_replay:
        if args.rollout_top_k == -1:
            raise ValueError(
                "--rollout-top-p below 1 requires a positive --rollout-top-k; "
                "top-p alone does not bound the returned support size"
            )
        if args.recompute_logprobs_via_prefill:
            raise ValueError(
                "sampling-support replay cannot be combined with --recompute-logprobs-via-prefill; "
                "prefill scoring does not preserve the rollout sampling support"
            )
        if args.kl_coef != 0 or args.use_kl_loss or args.use_opd:
            # The actor still produces full-vocabulary logits, but replay currently exposes only the
            # support-normalized actor score to the loss. These objectives can be enabled once the loss
            # path also preserves an unmasked actor score from the same forward pass.
            raise ValueError(
                "sampling-support replay cannot currently be combined with reference KL or teacher distillation; "
                "those objectives require a separate full-policy actor score"
            )
    validate_rollout_topk_logprobs_args(args)

    validate_log_probs_backend_args(args)

    if not args.use_session_server and args.tito_model != TITOTokenizerType.DEFAULT.value:
        raise ValueError(
            f"--tito-model={args.tito_model} requires --use-session-server; "
            "this flag only configures the session-server TITO middleware."
        )

    # DEFAULT uses the checkpoint's native or caller-provided template. Its
    # maximal four-role surface is best-effort rather than a Miles-verified
    # FixedTemplate contract.
    if args.use_session_server and args.tito_model == TITOTokenizerType.DEFAULT.value:
        logger.warning(
            "--tito-model=default uses a best-effort four-role append surface. "
            "Incremental tokenization assumes appended messages do not change how "
            "earlier turns render, which may not hold for user messages on "
            "context-sensitive chat templates (e.g. last_query_index logic, "
            "thinking-token trimming). This can cause input_ids to diverge from "
            "the canonical template output. Use at your own risk."
        )

    args.allow_stop_token_replace = _resolve_allow_stop_token_replace(args)
    args.allow_truncated_continuation = _resolve_allow_truncated_continuation(args)
    _validate_session_fit_max_seq_len(args)
    if args.session_server_auth_token_file:
        args.session_server_auth = True
    if args.session_server_auth and not args.use_session_server:
        raise ValueError("--session-server-auth requires --use-session-server")

    if args.debug_disable_optimizer:
        args.no_load_optim = True
        args.no_save_optim = True

    # Normalize the deprecated ``--chat-template-path=autofix`` alias to None
    # up-front so the rest of this block treats it as "no path given".
    if args.chat_template_path == "autofix":
        logger.warning(
            "--chat-template-path=autofix is deprecated; remove the flag and rely "
            "on --tito-model to auto-resolve. The "
            "alias will be removed in a future release."
        )
        args.chat_template_path = None

    # Named families require their registered template and fixed kwargs to keep
    # the renderer consistent with the roles they support.
    if args.tito_model != TITOTokenizerType.DEFAULT.value:
        tito_model = TITOTokenizerType(args.tito_model)
        from miles.utils.chat_template_utils import resolve_fixed_chat_template

        if args.chat_template_path is not None:
            raise ValueError(
                f"--chat-template-path cannot override the template registered for "
                f"--tito-model={tito_model.value}; use --tito-model=default for a custom template"
            )

        resolved_path, resolved_kwargs = resolve_fixed_chat_template(tito_model)
        if resolved_path is not None:
            args.chat_template_path = resolved_path
        user_kwargs = dict(args.apply_chat_template_kwargs or {})
        user_kwargs.update(resolved_kwargs)
        args.apply_chat_template_kwargs = user_kwargs

        # Without its parsers an engine returns reasoning and tool calls as plain content, so an agent sees no
        # tool call and the episode ends early without an error.
        args.sglang_reasoning_parser, args.sglang_tool_call_parser = resolve_reasoning_and_tool_call_parser(
            tito_model,
            user_reasoning_parser=args.sglang_reasoning_parser,
            user_tool_call_parser=args.sglang_tool_call_parser,
        )

    if args.chat_template_path is not None:
        if not os.path.isfile(args.chat_template_path):
            raise FileNotFoundError(f"--chat-template-path file not found: {args.chat_template_path}")
        args.sglang_chat_template = args.chat_template_path

    if args.train_backend != "megatron":
        reject_msc_checkpoint_args(args)
    if args.no_moe_permute_fusion:
        assert args.train_backend == "megatron", "--no-moe-permute-fusion applies to --train-backend megatron"
        assert not args.moe_permute_fusion, "--moe-permute-fusion and --no-moe-permute-fusion contradict each other"
    if args.kl_coef != 0 or args.use_kl_loss:
        if args.train_backend == "megatron":
            # Before the existence check, which would reach object storage for an msc:// path.
            require_enable_msc("--ref-load", args.ref_load, args)
        # storage_path("") would resolve to the working directory, so an empty path fails here.
        ref_load = storage_path(args.ref_load) if args.ref_load else None
        if ref_load is None or not ref_load.exists():
            raise FileNotFoundError(f"ref_load {args.ref_load} does not exist, please check the path.")

        if not (ref_load / "latest_checkpointed_iteration.txt").exists():
            logger.info(
                f"ref_load {args.ref_load} does not have latest_checkpointed_iteration.txt, "
                "please make sure it is a valid megatron checkpoint directory."
            )

    # Validate on-policy distillation (OPD) arguments
    if args.use_opd:
        if args.opd_type is None:
            raise ValueError("--opd-type must be specified when --use-opd is enabled. Choose 'sglang' or 'megatron'.")
        if args.opd_log_prob_top_k < 0:
            raise ValueError("--opd-log-prob-top-k must be non-negative.")
        if args.opd_log_prob_top_k > 0 and args.opd_type != "sglang":
            raise ValueError("--opd-log-prob-top-k is currently supported only with --opd-type=sglang.")
        if args.opd_log_prob_top_k > 0 and args.opd_top_k_strategy != "only-teacher" and not use_legacy_rollout_v1():
            raise ValueError(
                "--opd-log-prob-top-k with a student-side strategy needs opd_student_top_logprobs, "
                "which only the v1 rollout produces; set MILES_USE_LEGACY_ROLLOUT_V1=1"
            )
        if args.opd_teacher_urls:
            if args.opd_type != "sglang":
                raise ValueError("--opd-teacher-urls is only supported with --opd-type=sglang.")
            # Local import to keep miles.utils free of rollout imports at module load.
            from miles.rollout.on_policy_distillation import parse_teacher_urls

            parse_teacher_urls(args.opd_teacher_urls)  # fail fast on malformed/duplicate entries

        if args.opd_type == "megatron":
            if args.opd_teacher_load is None:
                raise ValueError(
                    "--opd-teacher-load is required when --opd-type=megatron. "
                    "Please provide the path to the teacher model checkpoint."
                )
            if not os.path.exists(args.opd_teacher_load):
                raise FileNotFoundError(
                    f"opd_teacher_load {args.opd_teacher_load} does not exist, please check the path."
                )
            if not os.path.exists(os.path.join(args.opd_teacher_load, "latest_checkpointed_iteration.txt")):
                logger.info(
                    f"opd_teacher_load {args.opd_teacher_load} does not have latest_checkpointed_iteration.txt, "
                    "please make sure it is a valid megatron checkpoint directory."
                )

        elif args.opd_type == "sglang":
            if args.opd_teacher_load is not None:
                raise ValueError(
                    "--opd-teacher-load should not be set when --opd-type=sglang. "
                    "In sglang mode, teacher log-probs are obtained from external server during rollout."
                )
    else:
        if args.opd_teacher_load is not None:
            raise ValueError("--opd-teacher-load is set but --use-opd is not enabled. Please add --use-opd flag.")
        if args.opd_teacher_urls:
            raise ValueError("--opd-teacher-urls is set but --use-opd is not enabled. Please add --use-opd flag.")

    validate_engine_weights_export_args(args)
    prepare_checkpointer_args(args)
    # TODO: refactor
    args.requested_load = args.load

    if args.eval_interval is not None:
        assert args.eval_datasets, "Evaluation datasets must be configured when eval_interval is set."

    if args.eval_num_gpus > 0:
        assert args.eval_num_gpus % args.eval_num_gpus_per_engine == 0, (
            f"eval_num_gpus ({args.eval_num_gpus}) must be divisible by "
            f"eval_num_gpus_per_engine ({args.eval_num_gpus_per_engine})."
        )
    else:
        overrides = collect_eval_sglang_overrides(args)
        assert not overrides, (
            f"--eval-sglang-* configures the dedicated eval fleet, which needs --eval-num-gpus > 0. "
            f"Got {sorted(overrides)} with --eval-num-gpus 0."
        )

    if args.save_interval is not None:
        assert args.save is not None, "'--save' is required when save_interval is set."

    if args.save_trigger_sentinel is not None:
        assert args.save is not None, "'--save' is required when save_trigger_sentinel is set."

    assert (args.keep_recent_checkpoints is None) == (
        args.keep_checkpoint_every is None
    ), "--keep-recent-checkpoints and --keep-checkpoint-every must be set together."
    if args.keep_recent_checkpoints is not None:
        assert args.save is not None, "'--save' is required when keep_recent_checkpoints is set."
        assert args.keep_recent_checkpoints >= 1 and args.keep_checkpoint_every >= 1
        assert args.save_interval is not None and args.keep_checkpoint_every % args.save_interval == 0, (
            f"--keep-checkpoint-every {args.keep_checkpoint_every} must be a multiple of --save-interval "
            f"{args.save_interval}, or decay keeps fewer steps than asked."
        )
    # decay of the in-place layout; an installed checkpointer handles decay for its own
    if args.keep_recent_checkpoints is not None and args.custom_checkpointer_path is None:
        assert (
            not args.async_save or args.keep_recent_checkpoints >= 2
        ), "--async-save needs --keep-recent-checkpoints >= 2: the newest step is not final until the next save."
        assert args.train_backend == "megatron", "--keep-recent-checkpoints relies on megatron's iter_N layout."
        assert args.save_retain_interval is None, (
            "--keep-recent-checkpoints cannot be combined with --save-retain-interval, which deletes checkpoints "
            "on its own schedule, including steps decay keeps or pins. Drop it: --keep-checkpoint-every replaces it."
        )
        assert args.megatron_config is None, (
            "--keep-recent-checkpoints does not support --megatron-config: its trainers save under "
            "<save>/trainers/<trainer_id>, which decay does not scan."
        )
        # use_critic is derived from advantage_estimator further down, so check the source here.
        assert args.advantage_estimator != "ppo", "--keep-recent-checkpoints does not prune the critic's checkpoints."

    if args.custom_megatron_post_save_hook_path is not None:
        assert args.save is not None, "'--save' is required when custom_megatron_post_save_hook_path is set."

    validate_lora_args(args)
    _validate_fused_lm_head_lora_targets(args)
    _resolve_data_source_path(args)

    assert not (args.kl_coef != 0 and args.kl_loss_coef != 0), "Only one of kl_coef and kl_loss_coef can be set"

    if args.advantage_estimator in ["reinforce_plus_plus", "reinforce_plus_plus_baseline"]:
        assert args.normalize_advantages, (
            "The 'reinforce_plus_plus' and 'reinforce_plus_plus_baseline' advantage estimators "
            "require advantage normalization. Please add `--normalize-advantages` to your command."
        )

    if args.use_rollout_logprobs:
        assert not args.use_tis, "use_rollout_logprobs and use_tis cannot be set at the same time."

    if args.get_mismatch_metrics:
        assert (
            args.custom_tis_function_path is not None
        ), "custom_tis_function_path must be set when get_mismatch_metrics is set"

    if args.use_dynamic_batch_size:
        assert args.max_tokens_per_gpu is not None, "max_tokens_per_gpu must be set when use_dynamic_batch_size is set"

    # --use-dynamic-global-batch-size has two motivations:
    # 1. compaction/subagent rollouts: static micro-batching cannot guarantee alignment
    #    when the physical sample count is data-dependent, so --use-dynamic-batch-size
    #    is required.
    # 2. multi-LoRA (auto-enabled, no compaction/subagent): the per-round sample count is
    #    a config-shaped multiple of dp_size trained as exactly one step on the legacy
    #    training-side schedule; static micro-batching stays valid there.
    assert (
        args.dynamic_global_batch_steps >= 1
    ), f"--dynamic-global-batch-steps must be at least 1, got {args.dynamic_global_batch_steps}"
    if args.dynamic_global_batch_steps != 1:
        assert args.use_dynamic_global_batch_size, (
            "--dynamic-global-batch-steps only applies with --use-dynamic-global-batch-size; "
            "a fixed --global-batch-size already sets the number of steps per rollout"
        )
        assert not args.multi_lora, "--dynamic-global-batch-steps is not supported with multi-LoRA"
        assert (
            not args.disable_rollout_trim_samples
        ), "--dynamic-global-batch-steps requires rollout trimming, which --disable-rollout-trim-samples bypasses"

    if args.use_dynamic_global_batch_size and not args.multi_lora:
        assert args.use_dynamic_batch_size, (
            "--use-dynamic-global-batch-size requires --use-dynamic-batch-size (with --max-tokens-per-gpu): "
            "static micro-batching cannot guarantee dp_size * mb_group alignment when the physical sample count "
            "is data-dependent; this configuration is not supported."
        )

    if args.balance_by_flops:
        assert args.use_dynamic_batch_size, "--balance-by-flops requires --use-dynamic-batch-size"

    if args.eps_clip_high is None:
        args.eps_clip_high = args.eps_clip

    if args.eval_reward_key is None:
        args.eval_reward_key = args.reward_key

    if args.dump_details is not None:
        args.save_debug_rollout_data = f"{args.dump_details}/rollout_data/{{rollout_id}}.pt"
        args.save_debug_train_data = f"{args.dump_details}/train_data/{{rollout_id}}_{{rank}}.pt"
        args.save_debug_trajectory_data = f"{args.dump_details}/trajectory/{{rollout_id}}.jsonl"

    if args.load_debug_rollout_data is not None:
        logger.info(
            f"load_debug_rollout_data {args.load_debug_rollout_data} is set, "
            "will not instantiate sglang servers and will only run the training process."
        )
        args.debug_train_only = True

    assert (args.ci_inject_rollout_data_path is None) == (args.ci_inject_rollout_data_start_rollout_id is None), (
        "--ci-inject-rollout-data-path and --ci-inject-rollout-data-start-rollout-id " "must be set together."
    )
    if args.ci_inject_rollout_data_path is not None:
        assert args.load_debug_rollout_data is None, (
            "--ci-inject-rollout-data-path replaces data of individual rollouts while engines "
            "stay alive; it cannot be combined with --load-debug-rollout-data (debug_train_only)."
        )

    args.use_critic = args.advantage_estimator == "ppo"
    if args.allow_partial_train_step:
        assert args.train_backend == "megatron", (
            "--allow-partial-train-step requires Megatron: torch-native LR decay and TorchTitan resume "
            "assume a fixed number of full steps per rollout"
        )
    if args.score_untrained_samples:
        assert (
            args.train_backend == "megatron" or current_platform.dynamic_shapes
        ), "--score-untrained-samples requires dynamic shapes for torch-native rollout-side scheduling"
        assert not args.indep_dp, "--score-untrained-samples is unsupported with --indep-dp"
        assert args.train_backend == "fsdp" or all(
            trainer.pipeline_model_parallel_size == 1 for trainer in _trainer_args(args)
        ), (
            "--score-untrained-samples is unsupported with pipeline parallelism: only the last stage holds the "
            "log-probs its metrics read, and the forward-only micro-batches are not grouped per virtual stage"
        )
        assert (
            args.use_dynamic_batch_size
        ), "--score-untrained-samples does nothing without --use-dynamic-batch-size, which alone leaves rows out"
        # --skip-actor-forward-only, requested or resolved, is refused in _compute_skip_actor_forward_only_blockers
        assert not args.use_rollout_logprobs or args.get_mismatch_metrics, (
            "--score-untrained-samples does nothing for the actor under --use-rollout-logprobs without "
            "--get-mismatch-metrics: the actor's forward-only pass is skipped"
        )
        assert (
            args.advantage_estimator != "ppo"
        ), "--score-untrained-samples is unsupported with a critic: its values cover only the trained samples"
        assert not args.use_rollout_routing_replay and not args.use_rollout_indexer_replay, (
            "--score-untrained-samples is untested with routing or indexer replay: the replayed decisions are "
            "attached per training micro-batch"
        )
    if args.train_backend == "megatron":
        # After use_critic: the msc:// checks cover every trainer, the critic's --critic-load included.
        validate_msc_checkpoint_args(args)
    if args.use_critic:
        assert not args.indep_dp, (
            "Shared Actor/Critic PPO hands the critic outputs to a single trainer cell as external data; "
            "it does not support --indep-dp, which train fault tolerance also implies"
        )
        if args.train_backend != "megatron":
            raise ValueError("Shared Actor/Critic PPO requires the Megatron backend")
        assert args.kl_coef == 0, (
            "Shared Actor/Critic PPO does not support reward-level KL (--kl-coef): the critic "
            "trains before the actor and never sees ref log probs, so its value targets would "
            "silently exclude the KL penalty applied to the actor's rewards. Use --use-kl-loss "
            "for KL regularization instead."
        )
        args.critic_num_gpus_per_node = args.actor_num_gpus_per_node
        args.critic_num_nodes = args.actor_num_nodes
    if args.critic_load is None and args.train_backend != "megatron":
        args.critic_load = args.load
    if args.critic_lr is None:
        args.critic_lr = args.lr
    if args.critic_save is None and args.save is not None:
        # a sibling dir, not args.save itself: sharing a dir would clobber the actor's iteration tracker
        args.critic_save = args.save.rstrip("/") + "_critic"
        if SNAPSHOT_TESTING_ENABLED:
            for entry in generated_value_registry.read():
                if entry.kind == "run_id" and args.save.rstrip("/").rsplit("/", 1)[-1] == entry.value:
                    generated_value_registry.register(
                        kind="critic_run_id", name=entry.name, value=f"{entry.value}_critic"
                    )

    if args.offload:
        args.offload_train = True
        args.offload_rollout = True
    del args.offload

    if args.debug_rollout_only:
        if args.colocate and (not args.rollout_num_gpus):
            args.rollout_num_gpus = args.actor_num_gpus_per_node * args.actor_num_nodes
        else:
            args.actor_num_gpus_per_node = min(8, args.rollout_num_gpus)
            args.actor_num_nodes = args.rollout_num_gpus // args.actor_num_gpus_per_node
        args.colocate = False
        args.kubernetes_colocate_mode = None
        args.offload_train = args.offload_rollout = False
        # The forced value wins over the user's: no trainer runs, so a disk target would only trip
        # its --offload-train requirement on a recipe reused for a rollout-only run.
        args.offload_train_target = "cpu"
        if args.train_memory_margin_bytes > 0:
            logger.warning("Force train_memory_margin_bytes=0 since debug_rollout_only does not support it")
            args.train_memory_margin_bytes = 0

    assert not (args.debug_rollout_only and args.debug_train_only), (
        "debug_rollout_only and debug_train_only cannot be set at the same time, " "please set only one of them."
    )

    if (
        args.ci_test
        and not args.debug_rollout_only
        and not args.debug_train_only
        and not args.ci_disable_weight_update_checker
    ):
        args.check_weight_update_equal = True
    if args.check_weight_transfer_checksum is None:
        args.check_weight_transfer_checksum = args.ci_test

    if args.check_weight_update_selector is None:
        # reset_tensors scrambles every tensor it covers, so it must cover only what the sync rewrites
        args.check_weight_update_selector = weight_update_selector(enable_mtp_training=args.enable_mtp_training)

    if args.check_weight_update_replay_dir is not None:
        assert args.train_backend == "megatron", (
            "--check-weight-update-replay-dir needs the trainer to export an HF checkpoint, which only the "
            f"Megatron trainer implements (export_hf); got --train-backend {args.train_backend}"
        )
        assert not args.colocate, (
            "--check-weight-update-replay-dir is untested with --colocate: the export needs the trainer's "
            "weights on the GPUs the engines are reloading on"
        )
        assert not is_lora_enabled(args), (
            "--check-weight-update-replay-dir is untested with LoRA: the reload path loads base weights, "
            "and an adapter-only update never rewrites them"
        )
        assert args.megatron_to_hf_mode == "raw" or (
            getattr(
                load_hf_config(args.hf_checkpoint), "quantization_config", None
            )  # config-access-exempt: unquantized HF checkpoints omit quantization_config
            is None
        ), (
            "--check-weight-update-replay-dir with --megatron-to-hf-mode bridge needs an unquantized "
            "--hf-checkpoint: the bridge export does not quantize the way the sync does"
        )

    # always true on offload for colocate at the moment.
    assert (
        args.update_weight_engine_request_timeout > 0
    ), f"--update-weight-engine-request-timeout must be positive, got {args.update_weight_engine_request_timeout!r}"
    assert (
        args.update_weights_timeout > 0
    ), f"--update-weights-timeout must be positive, got {args.update_weights_timeout!r}"
    if args.update_weight_transfer_mode == "p2p":
        assert not args.colocate, (
            "P2P weight transfer mode is not compatible with --colocate. "
            "Please use broadcast mode or disable colocate."
        )
        assert args.lora_rank <= 0, "LoRA weight sync is not supported for p2p (RDMA) weight transfer."

    if args.update_weight_transfer_mode == "disk-delta":
        assert not args.colocate, (
            "Disk-delta weight transfer mode is not compatible with --colocate. Colocate transfers "
            "weights via CUDA IPC (only a handle crosses processes), so the delta bookkeeping "
            "(snapshot + diff + encode) is pure overhead."
        )
        assert args.lora_rank <= 0, "LoRA weight sync is not supported for disk-delta weight transfer."
        assert args.update_weight_disk_dir, (
            "--update-weight-transfer-mode=disk-delta requires --update-weight-disk-dir to point at "
            "a filesystem shared between the trainer and the rollout engines."
        )
        assert args.update_weight_local_checkpoint_dir, (
            "--update-weight-transfer-mode=disk-delta requires --update-weight-local-checkpoint-dir "
            "(a rollout-host-local directory, e.g. NVMe)."
        )
        assert args.update_weight_disk_reload_wave is None or args.update_weight_disk_reload_wave >= 1, (
            f"--update-weight-disk-reload-wave {args.update_weight_disk_reload_wave} must be at least 1 "
            "(leave it unset to reload every engine at once)"
        )
        assert os.path.isdir(args.hf_checkpoint), (
            "--update-weight-transfer-mode=disk-delta requires --hf-checkpoint to be a local directory: "
            "the baseline snapshot is seeded from its safetensors bytes."
        )

    if args.update_weight_transfer_mode == "http-lora":
        assert is_lora_enabled(args) and not args.multi_lora, (
            "--update-weight-transfer-mode=http-lora publishes a single LoRA adapter: it needs --lora-rank > 0 "
            "and does not support multi-LoRA."
        )
        assert not args.colocate, "--update-weight-transfer-mode=http-lora is for non-colocated engines"
        assert args.http_lora_ship == "tensors" or args.update_weight_disk_dir, (
            "--http-lora-ship path requires --update-weight-disk-dir as the staging directory (shared with "
            "the engines, or replicated by --custom-update-weight-post-write-path)."
        )
        assert args.http_lora_ship == "tensors" or not args.check_lora_weight_equal, (
            "--check-lora-weight-equal verifies the adapter in the weight-update session's end_weight_update, "
            "which only --http-lora-ship tensors uses; path mode has no checksum to compare against."
        )

    protocol_class = get_weight_transfer_protocol_class(args)
    protocol_class.validate_args(args)
    if protocol_class.supports_background_sync:
        assert not protocol_class.supports_partial_target, (
            f"{protocol_class.__name__} cannot combine supports_background_sync with supports_partial_target: "
            "pending background weight updates cannot be merged across trainer cells."
        )
        assert args.train_backend in {"fsdp", "torchtitan"}, (
            f"{protocol_class.__name__} declares supports_background_sync=True, which is only supported by "
            f"torch_native backends (fsdp, torchtitan), not {args.train_backend!r}."
        )
    if (
        protocol_class.prepare_attempt is not WeightTransferProtocol.prepare_attempt
        or protocol_class.make_receipt is not WeightTransferProtocol.make_receipt
        or protocol_class.record_candidate_receipt is not WeightTransferProtocol.record_candidate_receipt
    ):
        assert args.train_backend in {"fsdp", "torchtitan"}, (
            f"{protocol_class.__name__} overrides protocol receipt hooks, which are only wired for "
            f"torch_native backends (fsdp, torchtitan), not {args.train_backend!r}."
        )
    if protocol_class.yields_rank_local_experts:
        assert args.train_backend == "torchtitan", (
            f"{protocol_class.__name__} declares yields_rank_local_experts=True, which is only implemented "
            f"by the torchtitan weight iterator, not {args.train_backend!r}."
        )
    if protocol_class.validate_model_config.__func__ is not WeightTransferProtocol.validate_model_config.__func__:
        assert args.train_backend == "torchtitan", (
            f"{protocol_class.__name__} overrides validate_model_config, which is only called by "
            f"the torchtitan backend, not {args.train_backend!r}."
        )

    if args.colocate:
        if args.offload_train is None:
            args.offload_train = True
        if args.offload_rollout is None:
            args.offload_rollout = True
        if args.sglang_cuda_graph_backend_prefill is None:
            args.sglang_cuda_graph_backend_prefill = "disabled"
            logger.info(
                "Colocate mode: defaulting --sglang-cuda-graph-backend-prefill=disabled to avoid NVLS OOM. "
                "Set --sglang-cuda-graph-backend-prefill explicitly to override."
            )
        elif args.sglang_cuda_graph_backend_prefill != "disabled":
            logger.warning(
                f"Warning: colocate mode with --sglang-cuda-graph-backend-prefill="
                f"{args.sglang_cuda_graph_backend_prefill} may trigger NVLS OOM."
            )
        if args.rollout_num_gpus != args.actor_num_gpus_per_node * args.actor_num_nodes:
            logger.info(
                f"rollout_num_gpus {args.rollout_num_gpus} != actor_num_gpus_per_node {args.actor_num_gpus_per_node} "
                f"* actor_num_nodes {args.actor_num_nodes}, overriding rollout_num_gpus to match actor_num_gpus_per_node * actor_num_nodes."
            )
            args.rollout_num_gpus = args.actor_num_gpus_per_node * args.actor_num_nodes

    if args.debug_train_only:
        args.rollout_num_gpus = 0
    args.starts_inference_engines = not args.debug_train_only or args.eval_num_gpus > 0

    if args.use_critic and not args.debug_rollout_only:
        if args.offload_train is None:
            args.offload_train = True
        elif not args.offload_train:
            logger.warning(
                "--no-offload-train with shared Actor/Critic PPO is reserved for offload debugging: "
                "both models stay resident on the shared train GPUs, so make sure they fit."
            )

    if args.offload_train is None:
        args.offload_train = False
    if args.offload_rollout is None:
        args.offload_rollout = False
    assert args.check_weight_update_replay_dir is None or not args.offload_train, (
        "--check-weight-update-replay-dir exports the trainer's weights right after the sync, which an "
        "offloaded trainer (--offload-train) does not hold"
    )
    # One decision for both the colocated LoRA weight sync and the trainer's host backup.
    args.lora_sync_sends_base = lora_sync_sends_base(args)

    if args.offload_train:
        args.disable_grad_buffers_cpu_backup = True
        args.disable_param_buffers_cpu_backup = True

    _validate_rematerialize_param_from_master_weight(args)

    if (args.offload_train_target == "disk" or args.stream_optimizer_state_to_disk) and (
        args.offload_train_disk_dir is None
    ):
        uid = os.getuid() if hasattr(os, "getuid") else 0  # config-access-exempt: os.getuid is platform-dependent
        args.offload_train_disk_dir = os.path.join(os.environ.get("SCRATCH", "/scratch"), f"miles_train_offload_{uid}")

    if args.offload_train_target == "disk":
        assert args.offload_train, "--offload-train-target=disk requires --offload-train"
        assert (
            args.train_backend == "megatron"
        ), "--offload-train-target=disk is only supported on the megatron backend"
        assert args.offload_train_disk_chunk_mb > 0, "--offload-train-disk-chunk-mb must be positive"
        logger.info(
            f"Train offload target=disk, dir={args.offload_train_disk_dir}, "
            f"chunk={args.offload_train_disk_chunk_mb}MB"
        )

    if args.stream_optimizer_state_to_disk:
        assert args.train_backend in (
            "megatron",
            "torchtitan",
        ), f"--stream-optimizer-state-to-disk supports the megatron and torchtitan backends, got {args.train_backend}"
    if args.stream_optimizer_state_to_disk and args.train_backend == "megatron":
        assert args.offload_train_target == "disk" or not args.offload_train, (
            "--stream-optimizer-state-to-disk with --offload-train requires "
            "--offload-train-target=disk: a run that cannot hold the optimizer state on GPU for "
            "the duration of the step will not hold a pinned host copy of the whole actor either. "
            "Disaggregated runs do not offload the trainer at all, and the target is unused there."
        )
        assert not args.indep_dp, (
            "--stream-optimizer-state-to-disk does not support --indep-dp: each cell has its own "
            "process group, so torch.distributed.get_rank() restarts at 0 per cell and two cells "
            "on one node would share a store directory"
        )
        _muon_disk_state = "muon" in (args.optimizer or "").lower()
        if _muon_disk_state:
            # Megatron's validate_args has not run yet, so gate on the dist_ prefix rather than
            # use_layer_wise_distributed_optimizer.
            assert args.optimizer.lower().startswith("dist_"), (
                "--stream-optimizer-state-to-disk with Muon requires the layer-wise distributed "
                f"optimizer; pass --optimizer dist_muon, got {args.optimizer}"
            )
            assert args.chunked_optimizer_state_offload and args.optimizer_state_offload_fraction > 0.0, (
                "--stream-optimizer-state-to-disk with Muon is the disk backend for the chunked "
                "offloader; pass --chunked-optimizer-state-offload and a non-zero "
                "--optimizer-state-offload-fraction"
            )
            assert args.stream_optimizer_state_page_cache_mb is None, (
                "--stream-optimizer-state-page-cache-mb caps the Adam bucket store; Muon's disk state is "
                "file-backed mappings the chunked offloader owns"
            )
        else:
            assert (
                args.stream_optimizer_state_page_cache_mb is None or args.stream_optimizer_state_page_cache_mb >= 0
            ), "--stream-optimizer-state-page-cache-mb must be >= 0"
            assert (
                args.use_distributed_optimizer
            ), "--stream-optimizer-state-to-disk requires the distributed optimizer"
            assert (
                args.optimizer == "adam"
            ), f"--stream-optimizer-state-to-disk requires --optimizer adam, got {args.optimizer}"
            # The streamed params have fp32 gradients only inside the optimizer step.
            assert not (args.fp16 or args.loss_scale), (
                "--stream-optimizer-state-to-disk does not support loss scaling (--fp16 or --loss-scale): "
                "unscaling reads the fp32 gradients before the step, where the streamed params have none"
            )
            assert not args.log_num_zeros_in_grad, (
                "--stream-optimizer-state-to-disk does not support --log-num-zeros-in-grad: the zero count reads "
                "the fp32 gradients outside the step, where the streamed params have none"
            )
            assert not (args.enable_mtp_training and args.mtp_detach_heads), (
                "--stream-optimizer-state-to-disk does not support --enable-mtp-training: the detached MTP heads "
                "are clipped by their own grad norm, which reads the fp32 gradients outside the step"
            )
        assert not (args.multi_lora or is_lora_enabled(args)), (
            "--stream-optimizer-state-to-disk does not support LoRA: the LoRA checkpoint path "
            "persists optimizer.state_dict(), which the store leaves empty, and restores the "
            "adapter into the model params without refreshing the streamed main params"
        )
        assert not args.optimizer_cpu_offload, "--stream-optimizer-state-to-disk excludes --optimizer-cpu-offload"
        assert _muon_disk_state or not (
            args.offload_optimizer_states
            or (args.chunked_optimizer_state_offload and args.optimizer_state_offload_fraction > 0.0)
        ), "--stream-optimizer-state-to-disk excludes --chunked-optimizer-state-offload / --offload-optimizer-states"
        assert (
            not args.use_precision_aware_optimizer
        ), "--stream-optimizer-state-to-disk requires mcore to hold the fp32 main params"
        assert not args.reset_optimizer_states, (
            "--reset-optimizer-states walks the master optimizer's state, which the NVMe store "
            "leaves empty, so the reset would silently do nothing"
        )
        assert not args.save_local_weight_checksum, (
            "--save-local-weight-checksum reads param.main_param, whose storage the NVMe store "
            "resizes to 0 between steps"
        )
        assert (
            not args.enable_witness
        ), "--enable-witness reads the master optimizer's per-param state, which the NVMe store owns"
        page_cache_mb = args.stream_optimizer_state_page_cache_mb
        logger.info(
            f"Streaming optimizer state to disk, dir={args.offload_train_disk_dir}, "
            f"chunk={args.offload_train_disk_chunk_mb}MB, moments={args.stream_optimizer_state_moment_dtype}, "
            f"page cache {'left to the kernel' if page_cache_mb is None else f'capped at {page_cache_mb}MB'}"
        )
    else:
        assert args.stream_optimizer_state_page_cache_mb is None, (
            "--stream-optimizer-state-page-cache-mb caps the Megatron Adam bucket store; it needs "
            "--stream-optimizer-state-to-disk and is not supported on other backends"
        )

    if args.enable_witness and args.train_backend == "megatron":
        assert not (
            (args.chunked_optimizer_state_offload or args.offload_optimizer_states)
            and args.optimizer_state_offload_fraction > 0.0
        ), "--enable-witness does not support --chunked-optimizer-state-offload (offloaded optimizer state lives on CPU)"

    if args.async_max_concurrent_samples is not None:
        assert args.async_max_concurrent_samples >= args.n_samples_per_prompt, (
            f"--async-max-concurrent-samples ({args.async_max_concurrent_samples}) must be at least "
            f"--n-samples-per-prompt ({args.n_samples_per_prompt}): the worker submits whole groups, "
            f"so one group already puts n_samples_per_prompt trajectories in flight"
        )

    _resolve_rollout_functions(args)

    if args.namespaced_radix_cache is None:
        args.namespaced_radix_cache = args.fully_async and args.pause_generation_mode == "in_place"
        if args.namespaced_radix_cache:
            logger.info(
                "--fully-async with --pause-generation-mode in_place never flushes the engine cache: "
                "defaulting to --namespaced-radix-cache so prefix KV computed under old "
                "weights cannot serve a later rollout call. Pass "
                "--no-namespaced-radix-cache to keep one shared cache."
            )

    if args.namespaced_radix_cache:
        assert args.use_session_server in (
            False,
            "v2",
        ), "--namespaced-radix-cache requires --use-session-server v2 when using a session server"
        assert not use_legacy_rollout_v1(), (
            "--namespaced-radix-cache requires the class-based rollout API; "
            "unset MILES_USE_LEGACY_ROLLOUT_V1 or pass --no-namespaced-radix-cache"
        )

    # Both snapshot postures drive the same RolloutManager._eval_checkpoint path.
    # (The fleet-vs-CheckpointEvalFn conflict is asserted where the posture is derived.)
    if args.eval_uses_snapshots:
        assert (
            not use_legacy_rollout_v1()
        ), "Snapshot eval requires the class-based rollout API; unset MILES_USE_LEGACY_ROLLOUT_V1"
        assert args.eval_interval is not None, "Snapshot eval requires --eval-interval."
        assert args.eval_hf_dir is not None or args.save_hf is not None, (
            "Snapshot eval requires a snapshot source: set --eval-hf-dir (staging exports) "
            "or --save-hf (reuse periodic HF checkpoints)."
        )
        assert not args.colocate, "Snapshot eval is not supported with --colocate."
        assert not args.debug_rollout_only, "Snapshot eval is not supported with debug_rollout_only."
        assert (
            args.load_debug_rollout_data is None
        ), "Snapshot eval is not supported with --load-debug-rollout-data: no rollout functions are loaded."
        if args.debug_train_only:
            assert args.eval_function_path != args.rollout_function_path, (
                "Snapshot eval during --debug-train-only requires an explicit --eval-function-path; "
                "the training rollout function cannot evaluate snapshots."
            )
        if args.eval_hf_dir is None:
            if not any(field == "rollout_id" for _, field, _, _ in Formatter().parse(args.save_hf)):
                args.save_hf = os.path.join(args.save_hf, "step_{rollout_id}")
                logger.info(f"Using per-step checkpoints for snapshot eval: --save-hf={args.save_hf}")
            assert args.save_interval is not None and args.eval_interval % args.save_interval == 0, (
                "Reusing --save-hf checkpoints for eval requires eval_interval to be a "
                f"multiple of save_interval (got eval_interval={args.eval_interval}, "
                f"save_interval={args.save_interval}). Set --eval-hf-dir for independent snapshots."
            )

    if args.num_steps_per_rollout is not None:
        global_batch_size = args.rollout_batch_size * args.n_samples_per_prompt // args.num_steps_per_rollout
        if args.global_batch_size is not None:
            assert args.global_batch_size == global_batch_size, (
                f"global_batch_size {args.global_batch_size} is not equal to "
                f"rollout_batch_size {args.rollout_batch_size} * n_samples_per_prompt {args.n_samples_per_prompt} "
                f"// num_steps_per_rollout {args.num_steps_per_rollout}"
            )
        args.global_batch_size = global_batch_size

    if args.async_submit_within_staleness:
        assert (
            args.fully_async and args.max_weight_staleness is not None and args.max_weight_staleness >= 0
        ), "--async-submit-within-staleness requires --fully-async and --max-weight-staleness >= 0"
        assert args.update_weights_interval == 1 and (
            args.dynamic_global_batch_steps == 1
            if args.use_dynamic_global_batch_size
            else args.global_batch_size == args.rollout_batch_size * args.n_samples_per_prompt
        ), (
            "--async-submit-within-staleness requires one weight version per step: --update-weights-interval 1 and "
            "one optimizer step per rollout"
        )

    # Multi-LoRA adapters carry their own n_samples_per_prompt; the per-group
    # normalization path already skips std for singleton groups.
    if args.n_samples_per_prompt == 1 and not args.multi_lora:
        args.grpo_std_normalization = False
        logger.info("n_samples_per_prompt is set to 1, grpo_std_normalization will be set to False.")

    if args.entry == "train":
        assert args.rollout_batch_size is not None, "please set --rollout-batch-size"

        if args.over_sampling_batch_size is None:
            args.over_sampling_batch_size = args.rollout_batch_size

        # a value below rollout_batch_size only refills in smaller steps: the rollout loops keep submitting
        # over_sampling_batch_size groups until enough are in flight
        assert (
            args.over_sampling_batch_size > 0
        ), f"over_sampling_batch_size must be positive, got {args.over_sampling_batch_size}"

        if args.num_epoch is not None:
            if args.num_rollout is not None:
                logger.info("Both num_epoch and num_rollout are set, num_epoch will be ignored.")
            else:
                assert args.rollout_global_dataset, (
                    "num_epoch is set, but rollout_global_dataset is not set, "
                    "please remove --disable-rollout-global-dataset to use num_epoch"
                )
        else:
            # if num_epoch is not set, we should set num_rollout
            assert args.num_rollout is not None, (
                "num_epoch is not set, but num_rollout is not set, " "please set --num-rollout or --num-epoch"
            )

    if args.enable_mtp_training:
        assert (
            args.train_backend == "megatron"
        ), f"--enable-mtp-training is megatron-only: the {args.train_backend} backend builds no MTP layers"
        if not args.mtp_detach_heads:
            logger.warning(
                "--no-mtp-detach-heads: MTP loss gradients flow back into the main model's embedding, "
                "output layer and hidden states, so the MTP loss also trains the policy"
            )
    resolve_mtp_num_layers(args)

    if args.use_rollout_routing_replay:
        args.use_routing_replay = True
    _validate_rollout_routing_replay_forcing(args)

    args.rollout_external = _compute_rollout_external(args)
    args.custom_inference_engine_provider_path = _compute_custom_inference_engine_provider_path(args)

    args.worker_comm_backend = resolve_worker_comm_backend(
        cluster_backend=ClusterBackend(args.cluster_backend), requested=args.worker_comm_backend
    ).value
    validate_external_engine_discovery_timeout(args)

    _resolve_cluster_backend(args)

    args.run_uuid = _resolve_run_uuid(args)

    _resolve_event_logging(args)
    _resolve_sample_ownership_check(args)
    # after the ownership checker is resolved, which they read; the rollout side splits every trainer's data with
    # these, so they must hold under each trainer's overrides
    trainer_args = _trainer_args(args)
    args.sample_without_loss_has_no_gradient = all(map(_sample_without_loss_has_no_gradient, trainer_args))
    args.zero_advantage_has_no_gradient = all(map(_zero_advantage_has_no_gradient, trainer_args))

    if args.use_rollout_indexer_replay:
        args.use_indexer_replay = True
        # indices are rebased onto the global packed stream only for Megatron zigzag-CP THD batches
        assert args.context_parallel_size == 1 or (
            args.train_backend == "megatron" and args.qkv_format == "thd" and not args.allgather_cp
        ), "rollout indexer replay under context parallelism needs Megatron zigzag CP (no --allgather-cp) on THD"
        if args.train_backend == "megatron" and any(t.spec and t.spec[0] == DSV4_SPEC_MODULE for t in trainer_args):
            # THD rebases rollout picks by token count, but V4 picks index compressed keys.
            assert args.qkv_format != "thd" or (not args.use_dynamic_batch_size and args.micro_batch_size == 1), (
                "DeepSeek-V4 rollout indexer replay needs --micro-batch-size 1 without --use-dynamic-batch-size "
                "under --qkv-format thd, or use --qkv-format bshd."
            )

    if args.max_seq_len is not None:
        if args.rollout_max_prompt_len is None:
            args.rollout_max_prompt_len = args.max_seq_len - 1
            logger.info(
                f"args.rollout_max_prompt_len is not set. Use args.max_seq_len - 1 ({args.max_seq_len} - 1) as default value so that there is at least one generated token to compute loss."
            )
        assert (
            args.rollout_max_prompt_len <= args.max_seq_len - 1
        ), f"args.rollout_max_prompt_len ({args.rollout_max_prompt_len}) must be smaller than args.max_seq_len ({args.max_seq_len}) so that there is at least one generated token to compute loss."

    _validate_rollout_data_yaml_config(args)

    assert not (
        args.prefill_num_servers is not None and args.rollout_external
    ), "prefill_num_servers cannot be set with external rollout engines; use --rollout-external-router-pd."

    assert not (
        args.sglang_config is not None and args.rollout_external
    ), "sglang_config cannot be set with external rollout engines; the topology comes from discovery."

    assert not (
        args.rollout_external_router_pd and not args.rollout_external
    ), "--rollout-external-router-pd only applies to external rollout engines; internally launched engines infer PD from the sglang config."

    assert not (
        args.sglang_config is not None and args.prefill_num_servers is not None
    ), "sglang_config and prefill_num_servers are mutually exclusive. Use server_groups in the YAML config instead."

    if args.qkv_format == "bshd":
        assert args.train_backend == "megatron", "bshd format is only supported for megatron backend."
        assert (
            args.use_dynamic_batch_size is False
        ), "Dynamic batch size is not supported for bshd format. Please specify --micro-batch-size instead."

    args.skip_actor_forward_only = _resolve_skip_actor_forward_only(args)
    if args.get_mismatch_metrics and args.use_rollout_logprobs and not args.skip_actor_forward_only:
        logger.info(
            "get_mismatch_metrics is set; For metrics calculation, the log probs will still be recomputed by training engine. One more forward pass will be applied."
        )

    if args.compile_warmup:
        validate_compile_warmup(args)

    if args.trie_packing:
        validate_trie_packing_args(args)
    elif args.response_only_logits:
        validate_response_only_logits_args(args)
    _maybe_apply_dumper_overrides(args)
    _validate_store_survives_a_lost_trainer(args)

    args.api_server_port = _resolve_api_server_port(args)
    args.mini_ft_controller_enable = _resolve_mini_ft_controller_enable(args)

    if args.mini_ft_controller_enable and args.api_server_port == 0:
        raise ValueError("--mini-ft-controller-enable requires --api-server-port to be set (non-zero)")

    _validate_deploy_component(args)


def validate_skip_actor_forward_only(args) -> None:
    blockers = _compute_skip_actor_forward_only_blockers(args)
    assert not blockers, blockers[0]


def _resolve_skip_actor_forward_only(args) -> bool:
    """Whether the run drops the actor's forward-only scoring pass. An explicit choice is kept (and a requested skip
    validated); left unset, the pass is dropped when these arguments show it recomputes what the training forward
    already yields."""
    if args.skip_actor_forward_only is None:
        # short-circuit: a rollout-only run has no trainer arguments to ask about
        blockers = _compute_unrequested_skip_blockers(args) or _compute_skip_actor_forward_only_blockers(args)
        logger.info(
            "--skip-actor-forward-only unset: "
            + (f"the actor's forward-only pass runs: {blockers[0]}" if blockers else "the redundant pass is skipped")
        )
        return not blockers
    if args.skip_actor_forward_only:
        validate_skip_actor_forward_only(args)
    return args.skip_actor_forward_only


def _compute_unrequested_skip_blockers(args) -> list[str]:
    """What keeps the pass in a run that did not ask to skip it, beyond what rejects an explicit request."""
    blockers = []
    if args.train_backend == "torchtitan":
        if not current_platform.titan_auto_skip_actor_forward_only:
            blockers.append("TorchTitan requires an explicit --skip-actor-forward-only on this platform")
        if args.use_pytorch_profiler and "train_log_probs" in args.profile_target:
            blockers.append("--profile-target train_log_probs needs the scoring pass")
    if args.debug_rollout_only:
        blockers.append("a rollout-only run has no trainer, so no pass to skip")
    # An explicit request trusts the rollout to fill one step and asserts it in the trainer; nobody asked here.
    if (
        args.use_dynamic_global_batch_size
        or args.multi_lora
        # both exist for a rollout whose row count is not one global batch, which trains as more than one step
        or args.allow_partial_train_step
        or args.disable_rollout_trim_samples
    ):
        blockers.append("the arguments do not fix one optimizer step per rollout")
    # The CI log-prob checker compares the pass's rollout/log_probs metric and is silent without it.
    if args.ci_test and not args.ci_disable_logprobs_checker:
        blockers.append("the CI log-prob checker reads the pass's metric")
    # An explicit request vouches that this code runs the training forward like the skipped one; nobody did here.
    if args.custom_model_provider_path is not None or args.custom_megatron_before_train_step_hook_path is not None:
        blockers.append("a custom model provider or before-train-step hook may make the two forwards differ")
    # megatron hands the hook the batch after the pass, log_probs included
    if args.rollout_data_postprocess_path is not None:
        blockers.append("the rollout data postprocess hook may read the pass's log-probs")
    return blockers


def _compute_skip_actor_forward_only_blockers(args) -> list[str]:
    """Why these arguments cannot skip the actor's forward-only pass; empty when they can."""
    option = "--skip-actor-forward-only"
    if args.train_backend not in ("megatron", "torchtitan"):
        return [f"{option} only supports --train-backend megatron or torchtitan"]
    blockers = []
    if args.loss_type != "policy_loss":
        blockers.append(f"{option} only supports --loss-type policy_loss")
    if not args.compute_advantages_and_returns:
        blockers.append(f"{option} requires actor advantage computation")

    megatron_checks = ()
    if args.train_backend == "megatron":
        megatron_checks = (
            ("--hidden-dropout", args.hidden_dropout != 0),
            ("--attention-dropout", args.attention_dropout != 0),
            ("--moe-input-jitter-eps", args.moe_input_jitter_eps not in (None, 0)),
            ("--moe-router-force-load-balancing", args.moe_router_force_load_balancing),
            ("--moe-router-force-biased", args.moe_router_force_biased is not None),
            (
                "--moe-router-load-balancing-type sinkhorn",
                "sinkhorn" in (args.moe_router_load_balancing_type or ()),
            ),
        )
    incompatible_options = [
        name
        for name, enabled in (
            ("--keep-old-actor", args.keep_old_actor),
            ("--kl-coef", args.kl_coef != 0),
            ("--use-opd", args.use_opd),
            *megatron_checks,
            ("--lora-dropout", args.lora_dropout != 0),
            ("--use-rollout-entropy", args.use_rollout_entropy),
            # only the forward-only pass scores the rows left out of training
            ("--score-untrained-samples", args.score_untrained_samples),
            ("--true-on-policy-mode", args.true_on_policy_mode),
            ("--log-correct-samples", args.log_correct_samples),
            (
                "--custom-megatron-before-log-prob-hook-path",
                args.custom_megatron_before_log_prob_hook_path is not None,
            ),
            (
                "--dumper-source-patcher-config-train",
                args.dumper_source_patcher_config_train is not None,
            ),
            ("--save-debug-train-data", args.save_debug_train_data is not None and args.dump_details is None),
            (
                "--use-routing-replay",
                args.use_routing_replay and not args.use_rollout_routing_replay,
            ),
            (
                "--use-indexer-replay",
                args.use_indexer_replay and not args.use_rollout_indexer_replay,
            ),
        )
        if enabled
    ]
    if incompatible_options:
        blockers.append(f"{option} is incompatible with: {', '.join(incompatible_options)}")

    if args.num_steps_per_rollout not in (None, 1):
        blockers.append(
            f"{option} requires exactly one optimizer step per rollout; "
            f"got --num-steps-per-rollout {args.num_steps_per_rollout}"
        )
    if args.dynamic_global_batch_steps != 1:
        blockers.append(
            f"{option} requires exactly one optimizer step per rollout; "
            f"got --dynamic-global-batch-steps {args.dynamic_global_batch_steps}"
        )
    if not args.use_dynamic_global_batch_size and not args.multi_lora:
        samples_per_rollout = args.rollout_batch_size * args.n_samples_per_prompt
        if args.global_batch_size != samples_per_rollout:
            blockers.append(
                f"{option} requires exactly one optimizer step for {samples_per_rollout} rollout samples; "
                f"got --global-batch-size {args.global_batch_size}"
            )
    return blockers


def validate_response_only_logits_args(args, option: str = "--response-only-logits") -> None:
    """Response-only logits: the rows of one thd micro-batch that predict a response, which FSDP's HF models compute
    alone (logits_to_keep); FSDP runs no context parallelism, so each sample's rows are all on one rank."""
    if args.train_backend != "fsdp":
        raise ValueError(f"{option} only supports --train-backend fsdp")
    if args.qkv_format != "thd":
        raise ValueError(f"{option} keeps rows of a micro-batch packed as one row: it requires --qkv-format thd")
    incompatible_options = [
        name
        for name, enabled in (
            # the training forward must match the rollout bitwise, and an output layer over fewer rows may round apart
            ("--true-on-policy-mode", args.true_on_policy_mode),
            ("--multi-lora-n-adapters", args.multi_lora),
            ("--enable-witness", args.enable_witness),
            # a user loss cannot be assumed to read response-only logits
            ("--loss-type custom_loss", args.loss_type == "custom_loss"),
        )
        if enabled
    ]
    if incompatible_options:
        raise ValueError(f"{option} is incompatible with: {', '.join(incompatible_options)}")


def validate_trie_packing_args(args) -> None:
    """Trie rows are FSDP thd micro-batches; the FSDP actor checks the model once its HF config is loaded."""
    option = "--trie-packing"
    # a trie row holds only the rows that predict a response for the model to score: --trie-packing turns on
    # --response-only-logits, whose checks apply under its name
    args.response_only_logits = True
    validate_response_only_logits_args(args, option)
    if not args.use_dynamic_batch_size or args.max_tokens_per_gpu is None:
        raise ValueError(
            f"{option} bounds each trie by --max-tokens-per-gpu: it requires --use-dynamic-batch-size and "
            "--max-tokens-per-gpu"
        )
    if args.balance_by_flops:
        raise ValueError(f"{option} is incompatible with: --balance-by-flops")
    if args.multimodal_keys is not None and not args.multimodal_token_space_processing:
        raise ValueError(
            f"{option} takes each sample's images and videos from the trainer's token-space processor, one item at "
            "a time: with --multimodal-keys it requires --multimodal-token-space-processing"
        )
    if args.use_rollout_routing_replay and args.use_output_store:
        raise ValueError(f"{option} needs inline routing for replay and cannot use --use-output-store")


def validate_compile_warmup(args) -> None:
    """The warmup batch is plain text that each DP rank packs into one microbatch of a separate trainer."""
    option = "--compile-warmup"
    if args.train_backend != "torchtitan":
        raise ValueError(f"{option} only supports --train-backend torchtitan")
    if not args.use_dynamic_batch_size:
        raise ValueError(
            f"{option} packs each DP rank's samples into one microbatch: it needs --use-dynamic-batch-size"
        )
    incompatible_options = [
        name
        for name, enabled in (
            ("--colocate", args.colocate),
            ("--pipeline-model-parallel-size", args.pipeline_model_parallel_size > 1),
            ("--context-parallel-size", args.context_parallel_size > 1),
            ("--multimodal-keys", args.multimodal_keys is not None),
            ("--multimodal-token-space-processing", args.multimodal_token_space_processing),
            ("--use-opd", args.use_opd),
            ("--use-critic", args.use_critic),
            ("--enable-witness", args.enable_witness),
            ("--enable-sample-ownership-checker", args.enable_sample_ownership_checker),
            ("--use-dynamic-global-batch-size", args.use_dynamic_global_batch_size),
            ("--rollout-top-logprobs-num", args.rollout_top_logprobs_num > 0),
            ("--rollout-top-p below 1 or a positive --rollout-top-k", args.use_sampling_support_replay),
            (
                "--custom-convert-samples-to-train-data-path",
                args.custom_convert_samples_to_train_data_path is not None,
            ),
            ("--custom-reward-post-process-path", args.custom_reward_post_process_path is not None),
            (
                "--use-routing-replay without --use-rollout-routing-replay",
                args.use_routing_replay and not args.use_rollout_routing_replay,
            ),
        )
        if enabled
    ]
    if incompatible_options:
        raise ValueError(f"{option} is incompatible with: {', '.join(incompatible_options)}")


def validate_async_off_policy_correction(args) -> None:
    """Require an explicit behavior-policy choice for async PPO training.

    In the async train loop the next rollout is generated before the current
    weight update is published, so samples can come from a stale policy. With
    the default flags the PPO ratio denominator (``log_probs``) is recomputed
    by the *current* actor, silently anchoring clipping (and KL-shaped
    advantages) to a policy that never generated the trajectory; the recorded
    ``weight_versions`` are a metric, not an enforcement mechanism.
    """
    if not args.use_critic:
        return
    assert args.use_rollout_logprobs or args.use_tis or args.keep_old_actor, (
        "Async PPO training requires an explicit behavior-policy correction, because rollouts are "
        "generated before the current weight update while log probs are recomputed by the current "
        "actor by default. Pass one of: --use-rollout-logprobs (use the rollout engine's log probs "
        "as the ratio denominator), --use-tis (truncated importance sampling correction), or "
        "--keep-old-actor (recompute the denominator with the weights the rollout engines used)."
    )


def _maybe_apply_dumper_overrides(args: argparse.Namespace) -> None:
    if not args.dumper_enable:
        return

    if args.use_fault_tolerance:
        logger.info("Dumper mode: disabling --use-fault-tolerance to suppress fault tolerance heartbeats")
        args.use_fault_tolerance = False
        args.ft_components = []

    logger.info("Dumper mode: all heartbeat mechanisms disabled")
    args.router_disable_health_check = True

    if args.start_rollout_id is None:
        args.start_rollout_id = 0

    args.num_rollout = (args.start_rollout_id or 0) + 1
    logger.info(
        "Dumper mode: forced rollout range [%d, %d), disabled eval and save",
        args.start_rollout_id,
        args.num_rollout,
    )
    args.eval_interval = None
    args.save = None
    args.save_interval = None
    # the engine weights export is a part of a save
    args.save_engine_weights_interval = None
    if args.train_backend == "megatron":
        args.save_retain_interval = None


def resolve_fsdp_num_layers(hf_config) -> int | None:
    """Decoder-layer count for the FSDP path.

    ``num_layers`` comes from the Megatron parser, but backend-agnostic code reads it:
    ``sglang_rollout`` reshapes the R3 routing buffer as ``[num_tokens, num_layers, topk]``. The
    text config wins when present, since a top-level ``num_hidden_layers`` may describe a vision
    tower instead.
    """
    getter = getattr(
        hf_config, "get_text_config", None
    )  # config-access-exempt: model-family schemas differ in optional get_text_config metadata
    text_config = (
        getter() if callable(getter) else getattr(hf_config, "text_config", None)
    ) or hf_config  # config-access-exempt: model-family schemas differ in optional text_config metadata

    num_layers = getattr(
        text_config, "num_hidden_layers", None
    )  # config-access-exempt: model-family schemas differ in optional num_hidden_layers metadata
    if num_layers is None:
        num_layers = getattr(
            hf_config, "num_hidden_layers", None
        )  # config-access-exempt: model-family schemas differ in optional num_hidden_layers metadata
    return num_layers


def validate_routed_expert_quantization_args(args, hf_config) -> None:
    """Reject routed-expert quantization flags that no code path would apply."""
    if args.routed_expert_qat is not None:
        _validate_routed_expert_qat_args(args, hf_config)
    if args.rollout_routed_expert_format is not None:
        quantization_config = (
            getattr(hf_config, "quantization_config", None) or {}
        )  # config-access-exempt: unquantized HF checkpoints omit quantization_config
        if hasattr(
            quantization_config, "to_dict"
        ):  # config-access-exempt: HF configs hold quantization_config as a dict or a QuantizationConfig
            quantization_config = quantization_config.to_dict()
        if quantization_config.get("quant_method") != "fp8":
            raise ValueError(
                "--rollout-routed-expert-format overrides the routed experts of a block-wise FP8 rollout "
                f"checkpoint, but --hf-checkpoint has quantization_config={quantization_config}."
            )


# Models whose routed-expert layout keeps each 1x32 MXFP4 block of the trained weight intact through
# the conversion to the rollout checkpoint, so that rounding in training matches the rollout encoding.
_ROUTED_EXPERT_QAT_MODEL_TYPES = ("deepseek_v4",)


def _validate_routed_expert_qat_args(args, hf_config) -> None:
    if args.megatron_to_hf_mode != "bridge":
        raise ValueError(
            "--routed-expert-qat is configured through the Megatron-Bridge provider; use --megatron-to-hf-mode bridge."
        )
    if args.custom_model_provider_path is not None:
        raise ValueError(
            "--routed-expert-qat is configured through the Megatron-Bridge provider, which "
            "--custom-model-provider-path replaces."
        )
    # Whether to round is decided in Python on each forward, which a captured graph does not re-evaluate.
    if (
        args.cuda_graph_impl != "none"
        or getattr(args, "enable_cuda_graph", False)
        or getattr(args, "external_cuda_graph", False)
    ):  # config-access-exempt: Megatron's validate_args maps these deprecated flags to cuda_graph_impl and deletes them
        raise ValueError("--routed-expert-qat does not support Megatron CUDA graphs (--cuda-graph-impl).")
    if hf_config.model_type not in _ROUTED_EXPERT_QAT_MODEL_TYPES:
        raise ValueError(
            f"--routed-expert-qat supports model types {_ROUTED_EXPERT_QAT_MODEL_TYPES}, "
            f"not {hf_config.model_type!r}."
        )
    # The routed-expert weights are rounded in place, which is only straight-through when an optimizer
    # keeps separate fp32 master weights and overwrites the rounded copies after every step.
    if not (args.bf16 or args.fp16):
        raise ValueError("--routed-expert-qat requires --bf16 or --fp16 training with fp32 master weights.")
    if args.use_precision_aware_optimizer and str(args.main_params_dtype) not in ("fp32", "torch.float32"):
        raise ValueError("--routed-expert-qat requires fp32 master weights (--main-params-dtype fp32).")
    if args.fp8_param_gather:
        raise ValueError("--routed-expert-qat does not support FP8 primary weights (--fp8-param-gather).")
    if is_lora_enabled(args):
        raise ValueError("--routed-expert-qat does not support LoRA.")


def hf_validate_args(args, hf_config):
    def equal(x, y):
        return x == y

    errors = []

    # multimodal models have different config structure
    if hasattr(
        hf_config, "text_config"
    ):  # config-access-exempt: model-family schemas differ in optional text_config metadata
        hf_config = hf_config.text_config

    if hasattr(hf_config, "rope_parameters") and isinstance(
        hf_config.rope_parameters, dict
    ):  # config-access-exempt: model-family schemas differ in optional rope_parameters metadata
        if "rope_theta" in hf_config.rope_parameters:
            hf_config.rope_theta = hf_config.rope_parameters["rope_theta"]
        else:
            # Gemma-4 nests rope_theta per attention type; take the first.
            for _entry in hf_config.rope_parameters.values():
                if isinstance(_entry, dict) and "rope_theta" in _entry:
                    hf_config.rope_theta = _entry["rope_theta"]
                    break

    model_name = (args.model_name or "").lower().replace("-", "").replace("_", "")
    if (hf_config.model_type == "deepseek_v4" or "deepseekv4" in model_name) and args.context_parallel_size > 1:
        assert args.allgather_cp, "zigzag CP is not supported for DeepSeek V4."
    if ("deepseek_v41" in hf_config.model_type or "deepseekv41" in model_name) and args.qkv_format == "thd":
        # One indexer replay entry covers a micro-batch's rows, while the attention selects each sample packed into
        # a THD micro-batch on its own.
        packs = args.use_dynamic_batch_size or args.micro_batch_size > 1
        assert not (packs and (args.use_indexer_replay or args.use_rollout_indexer_replay)), (
            "DeepSeek-V4.1 indexer replay cannot run on packed samples under --qkv-format thd: use "
            "--micro-batch-size 1 without --use-dynamic-batch-size, or --qkv-format bshd."
        )

    # MiniMax-M3 names the dense width dense_intermediate_size and the expert width intermediate_size
    if hasattr(hf_config, "dense_intermediate_size"):  # config-access-exempt: model-specific key
        dense_ffn_key, moe_ffn_key = "dense_intermediate_size", "intermediate_size"
    # Ergo's intermediate_size is the SwiGLU width of its dense flavor; the MoE flavor's dense block has its own
    elif hf_config.model_type == "ergo":
        dense_ffn_key, moe_ffn_key = "first_dense_intermediate_size", "moe_intermediate_size"
    else:
        dense_ffn_key, moe_ffn_key = "intermediate_size", "moe_intermediate_size"
    for hf_config_name, megatron_config_name, compare_fn in [
        ("hidden_size", "hidden_size", equal),
        ("num_attention_heads", "num_attention_heads", equal),
        ("num_hidden_layers", "num_layers", equal),
        (dense_ffn_key, "ffn_hidden_size", equal),
        (moe_ffn_key, "moe_ffn_hidden_size", equal),
        ("tie_word_embeddings", "untie_embeddings_and_output_weights", lambda x, y: not x == y),
        (
            "rms_norm_eps",
            "norm_epsilon" if os.getenv("DEPRECATED_MEGATRON_COMPATIBLE", "0") == "1" else "layernorm_epsilon",
            equal,
        ),
        ("rope_theta", "rotary_base", equal),
    ]:
        # FIXME: Qwen3.5 transfomers has bug.
        if (
            getattr(hf_config, "model_type", "") == "qwen3_5_moe_text" and hf_config_name == "intermediate_size"
        ):  # config-access-exempt: model-family schemas differ in optional model_type metadata
            continue
        if (
            getattr(hf_config, "model_type", "") in ("deepseek_v4", "deepseek_v41")
            and hf_config_name == "intermediate_size"
        ):  # config-access-exempt: model-family schemas differ in optional model_type metadata
            continue
        if hasattr(
            hf_config, hf_config_name
        ):  # config-access-exempt: attribute selected at runtime from hf_config_name
            if not compare_fn(
                getattr(hf_config, hf_config_name), getattr(args, megatron_config_name)
            ):  # config-access-exempt: attribute selected at runtime from hf_config_name; attribute selected at runtime from megatron_config_name
                errors.append(
                    f"{hf_config_name} in hf config {getattr(hf_config, hf_config_name)} is not equal to "  # config-access-exempt: attribute selected at runtime from hf_config_name
                    f"{megatron_config_name} {getattr(args, megatron_config_name)}, please check the config."  # config-access-exempt: attribute selected at runtime from megatron_config_name
                )

    if len(errors) > 0:
        raise AssertionError("hf_validate_args failed: " + "; ".join(errors))


def _resolve_data_source_path(args: argparse.Namespace) -> None:
    if args.partial_rollout and args.data_source_path == _DEFAULT_DATA_SOURCE_PATH:
        args.data_source_path = "miles.rollout.data_source.LegacyRolloutDataSourceWithBuffer"
        logger.info("Partial rollout uses the legacy buffered data source by default")


def _trainer_args(args) -> list[argparse.Namespace]:
    if args.train_backend != "megatron" or args.megatron_config is None:
        return [args]
    return [
        argparse.Namespace(**{**vars(args), **trainer.overrides})
        for trainer in resolve_megatron_config(args, base_args={}).trainers
    ]


def _sample_without_loss_has_no_gradient(args) -> bool:
    """Whether a sample whose loss is identically zero contributes exactly nothing to the update, so the trainer
    can leave it out. Each condition below names something outside the loss that the sample's forward feeds, or
    a count that leaving it out would change."""
    if (
        # the MTP heads train on every forwarded token, whatever its advantage or loss mask
        args.enable_mtp_training
        # a custom model or loss may add such terms
        or args.custom_model_provider_path is not None
        or args.loss_type == "custom_loss"
        # the per-token loss is normalized by the tokens the trainer sees, and a fully masked sample counts as one
        or args.calculate_per_token_loss
        # witness ids and sample ownership are allocated for every row before the delayed split
        or (args.delay_split_train_data_by_dp and (args.enable_witness or args.enable_sample_ownership_checker))
    ):
        return False
    if args.train_backend != "megatron":
        return True
    aux_loss_coeffs = (
        args.moe_aux_loss_coeff if isinstance(args.moe_aux_loss_coeff, list) else [args.moe_aux_loss_coeff]
    )
    # the router's auxiliary losses, its expert-bias update and the DSA indexer's KL loss count every
    # forwarded token
    return (
        all(coeff == 0 for coeff in aux_loss_coeffs)
        and not args.moe_z_loss_coeff
        and not (args.moe_router_enable_expert_bias and args.moe_router_bias_update_rate != 0)
        and not args.dsa_indexer_loss_coeff
    )


def _zero_advantage_has_no_gradient(args) -> bool:
    """Whether a sample whose advantage is exactly zero contributes exactly nothing to the gradient, so the trainer
    can leave it out. That holds only while the advantage is the per-sample reward itself and multiplies every
    term of the loss; each condition below names a term or a rescaling that would break it."""
    return (
        _sample_without_loss_has_no_gradient(args)
        and args.loss_type == "policy_loss"
        # the advantage of every token is the sample's normalized reward
        and args.advantage_estimator in ("grpo", "gspo")
        and args.kl_coef == 0
        and not args.use_opd
        and not args.normalize_advantages
        # loss terms that do not carry the advantage
        and args.entropy_coef == 0
        and not args.use_kl_loss
        # user functions may add such terms
        and args.custom_tis_function_path is None
        and args.custom_pg_loss_reducer_function_path is None
    )
