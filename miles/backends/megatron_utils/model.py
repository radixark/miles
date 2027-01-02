from __future__ import annotations

import dataclasses
import gc
import logging
import math
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from functools import partial

import torch
from megatron.core import mpu
from megatron.core.distributed import DistributedDataParallel as DDP
from megatron.core.distributed import finalize_model_grads
from megatron.core.enums import ModelType
from megatron.core.models.gpt import GPTModel
from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer
from megatron.core.optimizer.muon import get_megatron_muon_optimizer
from megatron.core.optimizer.optimizer import MegatronOptimizer
from megatron.core.optimizer_param_scheduler import OptimizerParamScheduler
from megatron.core.pipeline_parallel import get_forward_backward_func
from megatron.core.utils import get_model_config
from megatron.training.training import get_model

from miles.backends.megatron_utils.ft.indep_dp import allreduce_grads_and_losses_across_replicas
from miles.backends.megatron_utils.lm_head import (
    check_model_takes_output_processor,
    lm_head_forward_kwargs,
    tile_mtp_loss,
)
from miles.backends.megatron_utils.local_weight_checksum import dump_local_weight_checksums
from miles.backends.megatron_utils.lora.native import wrap_model_provider_with_lora
from miles.backends.megatron_utils.optimizer_state_reset import reset_optimizer_states
from miles.backends.training_utils.data.rollout import DataIterator, get_batch
from miles.backends.training_utils.data.sampling_mask import get_rollout_sampling_masks
from miles.backends.training_utils.loss.objective import loss_function
from miles.backends.training_utils.metrics.checks import check_grad_norm, check_kl
from miles.backends.training_utils.metrics.log_utils import (
    aggregate_forward_results,
    aggregate_train_losses,
    compute_accumulated_step_id,
    log_train_step,
)
from miles.backends.training_utils.model_companion import (
    ModelCompanionSampleConsumptionUtils,
    ModelCompanionWeightVersionUtils,
    SampleIdentityExtractor,
)
from miles.backends.training_utils.types import TrainStepOutcome
from miles.utils.args.runtime import TrainerConfig
from miles.utils.audit_utils.witness.allocator import WitnessInfo
from miles.utils.audit_utils.witness.module import witness_dump_and_clear_stale
from miles.utils.bf16_stochastic_rounding import (
    is_bf16_stochastic_rounding_enabled,
    validate_bf16_stochastic_rounding_optimizer,
)
from miles.utils.dp_schedule import compute_dynamic_global_batch
from miles.utils.dumper_utils import DumperMegatronUtil, DumperPhase
from miles.utils.lora.utils import is_multi_lora_enabled, lora_rollout_enabled
from miles.utils.memory_utils import clear_memory
from miles.utils.msc_utils import is_msc_path
from miles.utils.nvfp4_fake_qat import nvfp4_fake_qat_amax_cache
from miles.utils.test_utils.fault_injector.controller import reach_fault_hook
from miles.utils.test_utils.fault_injector.models import FaultHookName
from miles.utils.tracking_utils.structured_log import log_structured
from miles.utils.types import SampleLineage

from ...utils.misc import filter_keys
from ..training_utils.parallel import get_parallel_state
from .checkpoint import has_checkpoint_files, load_checkpoint, save_checkpoint
from .ci_utils import (
    check_model_hashes,
    check_peak_gpu_memory_after_load,
    compute_model_hashes_by_layer,
    save_model_hashes,
)
from .initialize import is_first_replica_megatron_main_rank
from .lora.bridge_adapter_slots import BridgeAdapterSlots
from .lora.checkpoint import restore_single_lora, save_single_lora
from .lora.native.checkpoint import NativeAdapterSlots
from .lora.utils import (
    freeze_router_expert_bias,
    is_lora_enabled,
    is_lora_model,
    keep_adapter_params_resident,
    patch_param_grad_buffer_for_colocate_mode_lora,
)
from .model_provider import get_model_provider_func
from .optimizer_utils import is_chunked_optimizer_state_offload_enabled
from .parallel import get_packed_seq_params

logger = logging.getLogger(__name__)


from .fp32_param_utils import enforce_marked_param_dtypes
from .lora.bridge import _ensure_model_list, _setup_lora_model_via_bridge  # noqa: F401


def get_optimizer_param_scheduler(args: TrainerConfig, optimizer: MegatronOptimizer) -> OptimizerParamScheduler | None:
    """Create and configure the optimizer learning-rate/weight-decay scheduler.

    This configures iteration-based schedules derived from the global batch size
    and run-time arguments.

    Args:
        args (Namespace): Training/runtime arguments (argparse namespace).
        optimizer (MegatronOptimizer): Megatron optimizer bound to the model.

    Returns:
        OptimizerParamScheduler | None: None when the run trains no step.
    """
    # Iteration-based training.
    with args.backend.mutable():
        args.backend.train_iters = (
            args.num_rollout * args.rollout_batch_size * args.n_samples_per_prompt // args.backend.global_batch_size
        )
        # a convert-save (--num-rollout 0) trains no step: no schedule, and a loaded one passes through untouched
        if args.backend.train_iters == 0 and args.lora_adapter_convert_save is not None:
            return None
        if args.backend.lr_decay_iters is None:
            args.backend.lr_decay_iters = args.backend.train_iters
    lr_decay_steps = args.backend.lr_decay_iters * args.backend.global_batch_size
    wd_incr_steps = args.backend.train_iters * args.backend.global_batch_size
    wsd_decay_steps = None
    if args.backend.lr_wsd_decay_iters is not None:
        wsd_decay_steps = args.backend.lr_wsd_decay_iters * args.backend.global_batch_size
    if args.backend.lr_warmup_fraction is not None:
        lr_warmup_steps = args.backend.lr_warmup_fraction * lr_decay_steps
    else:
        lr_warmup_steps = args.backend.lr_warmup_iters * args.backend.global_batch_size

    opt_param_scheduler = OptimizerParamScheduler(
        optimizer,
        init_lr=args.backend.lr_warmup_init,
        max_lr=args.backend.lr,
        min_lr=args.backend.min_lr,
        lr_warmup_steps=lr_warmup_steps,
        lr_decay_steps=lr_decay_steps,
        lr_decay_style=args.backend.lr_decay_style,
        start_wd=args.backend.start_weight_decay,
        end_wd=args.backend.end_weight_decay,
        wd_incr_steps=wd_incr_steps,
        wd_incr_style=args.backend.weight_decay_incr_style,
        use_checkpoint_opt_param_scheduler=args.backend.use_checkpoint_opt_param_scheduler,
        override_opt_param_scheduler=args.backend.override_opt_param_scheduler,
        wsd_decay_steps=wsd_decay_steps,
        lr_wsd_decay_style=args.backend.lr_wsd_decay_style,
    )

    return opt_param_scheduler


# ---------------------------------------------------------------------------
# Model + Optimizer setup
# ---------------------------------------------------------------------------


def _is_muon_optimizer(optimizer: str | None) -> bool:
    return optimizer is not None and "muon" in optimizer.lower()


def setup_model_and_optimizer(
    args: TrainerConfig,
    role: str = "actor",
) -> tuple[list[DDP], MegatronOptimizer | None, OptimizerParamScheduler | None]:
    """Build model(s), wrap with DDP, and construct optimizer and scheduler.

    Args:
        args (Namespace): Training/runtime arguments (argparse namespace).
        role (str): Logical role of the model (e.g., "actor", "critic").

    Returns:
        tuple[list[DDP], MegatronOptimizer, OptimizerParamScheduler]:
            - List of model chunks wrapped by ``DDP``.
            - The constructed ``MegatronOptimizer`` instance, or ``None`` when
              ``--debug-disable-optimizer`` is set.
            - The learning-rate/weight-decay scheduler tied to the optimizer, or
              ``None`` when ``--debug-disable-optimizer`` is set.
    """
    assert isinstance(args, TrainerConfig)
    assert not args.backend.moe_use_upcycling

    lora_attached = is_multi_lora_enabled(args) or (is_lora_enabled(args) and role == "actor")
    # Multi-LoRA and single-LoRA (actor, bridge) both build via the bridge helper,
    # which picks the adapter type internally.
    if lora_attached and args.megatron_to_hf_mode == "bridge":
        model = _setup_lora_model_via_bridge(args)
        enforce_marked_param_dtypes(model)
    else:
        provider_func = get_model_provider_func(args, role)
        if lora_attached:
            provider_func = wrap_model_provider_with_lora(provider_func, args)
            if args.offload_train:
                patch_param_grad_buffer_for_colocate_mode_lora()
        with args.backend.mutable():
            model = get_model(provider_func, ModelType.encoder_or_decoder)
    # --lora-train-only has no weight sync and sleep() pauses every region, so the adapter needs the host backup.
    if (
        lora_attached
        and lora_rollout_enabled(args)
        and args.offload_train
        and not args.backend.use_distributed_optimizer
    ):
        keep_adapter_params_resident(model)
    for model_chunk in model:
        model_chunk.lora_attached = lora_attached
    if lora_attached:
        freeze_router_expert_bias(model)

    if args.debug_disable_optimizer:
        if is_first_replica_megatron_main_rank():
            logger.warning(
                "Skipping Megatron optimizer and LR scheduler initialization "
                "because --debug-disable-optimizer is set."
            )
        return model, None, None

    # Optimizer
    kwargs = {}
    for f in dataclasses.fields(OptimizerConfig):
        if hasattr(args.backend, f.name):  # config-access-exempt: attribute selected at runtime from f.name
            kwargs[f.name] = getattr(
                args.backend, f.name
            )  # config-access-exempt: attribute selected at runtime from f.name
    config = OptimizerConfig(**kwargs)
    if args.stream_optimizer_state_to_disk and not _is_muon_optimizer(config.optimizer):
        config.defer_main_param_initialization = True
    config.timers = None

    if _is_muon_optimizer(config.optimizer):
        if args.stream_optimizer_state_to_disk:
            from miles_plugins.optimizers.nvme_stream import setup_muon_state_on_disk

            setup_muon_state_on_disk(args)
        if (
            config.muon_split_qkv
            and (provider := args.custom_model_provider_path) is not None
            and "inkling" in provider.path
        ):
            if is_first_replica_megatron_main_rank():
                logger.info(
                    "Inkling fused qkvr detected: forcing muon_split_qkv=False " "(whole-matrix orthogonalization)."
                )
            config.muon_split_qkv = False
        optimizer = get_megatron_muon_optimizer(
            config=config,
            model_chunks=model,
            use_gloo_process_groups=args.backend.use_gloo_process_groups,
            layer_wise_distributed_optimizer="dist" in config.optimizer.lower(),
        )
    elif is_multi_lora_enabled(args):
        from miles.backends.megatron_utils.lora.optimizer import validate_multi_lora_optimizer_args

        # per-tenant SlotOptimizers are built at load_slot; there is no pool optimizer
        validate_multi_lora_optimizer_args(args)
        return model, None, None
    else:
        optimizer = get_megatron_optimizer(
            config=config,
            model_chunks=model,
            use_gloo_process_groups=args.backend.use_gloo_process_groups,
        )

    if is_bf16_stochastic_rounding_enabled():
        # The flag acts at Megatron's master-to-BF16 cast sites; refuse an optimizer that casts elsewhere.
        validate_bf16_stochastic_rounding_optimizer(optimizer)

    if args.stream_optimizer_state_to_disk and not _is_muon_optimizer(config.optimizer):
        # Muon took the chunked-offloader route above; this store is DistOpt-only.
        from miles_plugins.optimizers.nvme_stream import setup_optimizer_state_streaming

        setup_optimizer_state_streaming(args, optimizer)

    opt_param_scheduler = get_optimizer_param_scheduler(args, optimizer)
    return model, optimizer, opt_param_scheduler


# ---------------------------------------------------------------------------
# Forward pre-hook helpers
# ---------------------------------------------------------------------------


def enable_forward_pre_hook(model_chunks: Sequence[DDP]) -> None:
    """Enable forward pre-hooks for provided DDP-wrapped model chunks.

    Args:
        model_chunks (Sequence[DDP]): Sequence of DDP modules to enable hooks on.
    """
    for model_chunk in model_chunks:
        assert isinstance(model_chunk, DDP)
        model_chunk.enable_forward_pre_hook()


def disable_forward_pre_hook(model_chunks: Sequence[DDP], param_sync: bool = True) -> None:
    """Disable forward pre-hooks for provided DDP-wrapped model chunks.

    Args:
        model_chunks (Sequence[DDP]): Sequence of DDP modules to disable hooks on.
        param_sync (bool): Whether to synchronize parameters when disabling.
    """
    for model_chunk in model_chunks:
        assert isinstance(model_chunk, DDP)
        model_chunk.disable_forward_pre_hook(param_sync=param_sync)


def should_disable_forward_pre_hook(args: TrainerConfig) -> bool:
    """Block forward pre-hook for certain configurations."""
    return args.backend.use_distributed_optimizer and args.backend.overlap_param_gather


# ---------------------------------------------------------------------------
# Forward-only inference
# ---------------------------------------------------------------------------


@torch.no_grad()
def forward_only(
    f: Callable[..., dict[str, list[torch.Tensor]]],
    args: TrainerConfig,
    model_chunks: Sequence[DDP],
    data_iterator: Sequence[DataIterator],
    num_microbatches: Sequence[int],
    rollout_id: int,
    store_prefix: str = "",
    fp32_output: bool = True,
    use_rollout_sampling_mask: bool = False,
) -> dict[str, list[torch.Tensor]]:
    """Run forward passes only and collect non-loss outputs (e.g., logprobs).

    Runs a forward-only pipeline pass (in train mode unless the model has
    dropout) and aggregates and returns the relevant outputs.

    Args:
        f: Post-forward callback used to compute and package outputs to collect.
        args: Runtime arguments.
        model_chunks: Sequence of DDP-wrapped model chunks.
        data_iterator: Iterable(s) yielding batches for inference.
        num_microbatches: Number of microbatches per rollout step.
        rollout_id: Rollout identifier (selects the per-rollout dump subdirectory).
        store_prefix: Prefix to prepend to stored output keys.
        fp32_output: Whether Megatron should upcast the complete model output to FP32.
        use_rollout_sampling_mask: Whether to score over each rollout token's
            captured sampling support.

    Returns:
        Aggregated outputs keyed by ``store_prefix + key``.
    """

    dumper_phase_util = DumperMegatronUtil(
        args, model_chunks, DumperPhase.FWD_ONLY, rollout_id=rollout_id, store_prefix=store_prefix
    )

    # reset data iterator
    for iterator in data_iterator:
        iterator.reset()

    config = get_model_config(model_chunks[0])

    @dumper_phase_util.wrap_forward_step
    def forward_step(
        data_iterator: DataIterator, model: GPTModel, return_schedule_plan: bool = False
    ) -> tuple[torch.Tensor, Callable[[torch.Tensor], dict[str, list[torch.Tensor]]]]:
        """Return the model output and its batch-bound loss callback."""

        forward_only_keys = [
            "tokens",
            "loss_masks",
            "multimodal_train_inputs",
            "mrope_position_ids",
            "total_lengths",
            "response_lengths",
            "max_seq_lens",
            "witness_ids",
        ]
        if use_rollout_sampling_mask:
            forward_only_keys.extend(["rollout_sampling_mask_ids", "rollout_sampling_mask_offsets"])
        batch = get_batch(
            data_iterator,
            forward_only_keys,
            args.data_pad_size_multiplier,
            args.qkv_format,
            allgather_cp=args.allgather_cp,
        )
        unconcat_tokens = batch["unconcat_tokens"]
        tokens = batch["tokens"]
        packed_seq_params = get_packed_seq_params(batch, args)
        total_lengths = batch["total_lengths"]
        response_lengths = batch["response_lengths"]
        rollout_sampling_mask = get_rollout_sampling_masks(batch) if use_rollout_sampling_mask else None

        assert "adapter_token_counts" not in batch, "multi-LoRA forwards run through run_forward_backward_pass"

        lm_head_kwargs, lm_head = lm_head_forward_kwargs(args, model_chunks)
        output_tensor = model(
            input_ids=tokens,
            position_ids=batch.get("position_ids"),
            attention_mask=None,
            labels=None,
            packed_seq_params=packed_seq_params,
            loss_mask=batch["input_loss_masks"],
            **(filter_keys(batch, ["witness_ids"]) if args.enable_witness else {}),
            **(batch["multimodal_train_inputs"] if batch["multimodal_train_inputs"] is not None else {}),
            **lm_head_kwargs,
            fp32_output=fp32_output,
        )

        callback_kwargs = dict(
            args=args,
            unconcat_tokens=unconcat_tokens,
            total_lengths=total_lengths,
            response_lengths=response_lengths,
            with_entropy=args.use_rollout_entropy,
            max_seq_lens=batch.get("max_seq_lens", None),
        )
        if use_rollout_sampling_mask:
            callback_kwargs["rollout_sampling_mask"] = rollout_sampling_mask
        if lm_head is not None:
            callback_kwargs["lm_head"] = lm_head

        return output_tensor, partial(f, **callback_kwargs)

    # eval() switches off dropout but also selects inference kernels (TE attention), so the log probs
    # would come from a different function than the training forward; call it only for dropout
    if config.hidden_dropout or config.attention_dropout or args.lora_dropout:
        for model_module in model_chunks:
            model_module.eval()

    if (x := args.custom_megatron_before_log_prob_hook_path) is not None:
        from miles.utils.args.custom_view import compute_custom_function_config
        from miles.utils.function_registry import load_function

        custom_before_log_prob_hook = load_function(x)
        fn_args = compute_custom_function_config(args, x)
        custom_before_log_prob_hook(fn_args, model_chunks, store_prefix)

    forward_backward_func = get_forward_backward_func()
    # Don't care about timing during evaluation
    config.timers = None
    forward_data_store = []
    num_steps_per_rollout = len(num_microbatches)
    with nvfp4_fake_qat_amax_cache():
        for step_id in range(num_steps_per_rollout):
            # collect_non_loss_data
            forward_data_store += forward_backward_func(
                forward_step_func=forward_step,
                data_iterator=data_iterator,
                model=model_chunks,
                num_microbatches=num_microbatches[step_id],
                seq_length=args.backend.seq_length,
                micro_batch_size=args.backend.micro_batch_size,
                forward_only=True,
                collect_non_loss_data=True,
            )

    # Move model back to the train mode.
    for model_module in model_chunks:
        model_module.train()

    dumper_phase_util.finalize(model_chunks)

    rollout_data = {}
    # Store the results on the last stage
    if mpu.is_pipeline_last_stage():
        aggregated = aggregate_forward_results(forward_data_store, data_iterator[0], args, store_prefix="")
        for key, value in aggregated.items():
            rollout_data[f"{store_prefix}{key}"] = value
    return rollout_data


def _zero_grads(model: Sequence[DDP], optimizer: MegatronOptimizer | None, disable_optimizer: bool) -> None:
    for model_chunk in model:
        model_chunk.zero_grad_buffer()
    if not disable_optimizer:
        optimizer.zero_grad()


def run_forward_backward_pass(
    args,
    dumper_phase_util,
    data_iterator,
    model_chunks,
    num_microbatches,
    num_rollouts,
    forward_only=False,
    adapter_slots: BridgeAdapterSlots | None = None,
):
    """One pipeline forward/backward pass over the microbatches; no optimizer interaction."""

    sampling_mask_keys = (
        ("rollout_sampling_mask_ids", "rollout_sampling_mask_offsets")
        if args.use_sampling_support_replay and args.loss_type in ("policy_loss", "score_centering", "custom_loss")
        else ()
    )

    @dumper_phase_util.wrap_forward_step
    def forward_step(data_iterator: DataIterator, model: GPTModel, return_schedule_plan: bool = False) -> tuple[
        torch.Tensor,
        Callable[[torch.Tensor], tuple[torch.Tensor, int, dict]],
    ]:
        """Forward step used by Megatron's pipeline engine during training.

        Args:
            data_iterator (DataIterator): Input data iterator.
            model (GPTModel): The GPT model chunk to execute.

        Returns:
            tuple[torch.Tensor, Callable[[torch.Tensor], tuple[torch.Tensor, int, dict]]]:
            Output tensor(s) and the loss function, which returns
            (loss, num_elems, {"keys": list[str], "values": torch.Tensor}).
        """

        # Get the batch.
        batch = get_batch(
            data_iterator,
            [
                "tokens",
                "multimodal_train_inputs",
                "mrope_position_ids",
                "packed_seq_params",
                "total_lengths",
                "response_lengths",
                "loss_masks",
                "log_probs",
                "ref_log_probs",
                "values",
                "advantages",
                "returns",
                "rollout_log_probs",
                "rollout_topk_token_ids",
                "rollout_topk_lengths",
                "rollout_topk_log_probs",
                "max_seq_lens",
                "witness_ids",
                "opd_reverse_kl",
                "rollout_mask_sums",
                "loss_weights",
                "token_loss_weights",
                "target_tokens",
                "sample_indices",
                *sampling_mask_keys,
            ],
            args.data_pad_size_multiplier,
            args.qkv_format,
            allgather_cp=args.allgather_cp,
        )

        if "adapter_token_counts" in batch:
            assert adapter_slots is not None, "a multi-LoRA micro-batch is routed by the model's AdapterSlots"
            adapter_slots.route_tokens(batch["adapter_token_counts"])

        from miles.utils.replay_base import all_replay_managers

        old_stages = [m.stage for m in all_replay_managers]
        for m in all_replay_managers:
            m.stage = "replay_forward"

        lm_head_kwargs, lm_head = lm_head_forward_kwargs(args, model_chunks)
        if return_schedule_plan:
            assert not args.enable_mtp_training, "MTP training should not be enabled when using combined 1f1b"
            assert lm_head is None, "--log-probs-backend fused_lm_head is not supported with combined 1f1b"
            assert not args.enable_witness, "Witness is not supported with combined 1f1b (build_schedule_plan)"
            output_tensor = model.build_schedule_plan(
                input_ids=batch["tokens"],
                position_ids=batch.get("position_ids"),
                attention_mask=None,
                labels=None,
                packed_seq_params=get_packed_seq_params(batch, args),
                loss_mask=batch["input_loss_masks"],
            )
        else:
            forward_kwargs = {
                "input_ids": batch["tokens"],
                "position_ids": batch.get("position_ids"),
                "attention_mask": None,
                "labels": None,
                "packed_seq_params": get_packed_seq_params(batch, args),
                # Aligned with input_ids. With labels=None, Megatron derives the MTP labels
                # from input_ids and shifts this mask itself; without MTP it never reads it.
                "loss_mask": batch["input_loss_masks"],
                **(filter_keys(batch, ["witness_ids"]) if args.enable_witness else {}),
            }

            if (x := batch["multimodal_train_inputs"]) is not None:
                forward_kwargs.update(x)
            forward_kwargs.update(lm_head_kwargs)

            output_tensor = model(
                **forward_kwargs, fp32_output=args.loss_type not in ("policy_loss", "sft_loss", "score_centering")
            )
            if lm_head is not None:
                batch["lm_head"] = lm_head

        for m, old_stage in zip(all_replay_managers, old_stages, strict=True):
            m.stage = old_stage

        return output_tensor, partial(
            loss_function,
            args,
            batch,
            num_microbatches,
            apply_megatron_loss_scaling=True,
            num_rollouts=num_rollouts,
        )

    # Forward pass.
    forward_backward_func = get_forward_backward_func()
    with torch.no_grad() if forward_only else nullcontext(), nvfp4_fake_qat_amax_cache():
        return forward_backward_func(
            forward_step_func=forward_step,
            data_iterator=data_iterator,
            model=model_chunks,
            num_microbatches=num_microbatches,
            seq_length=args.backend.seq_length,
            micro_batch_size=args.backend.micro_batch_size,
            decoder_seq_length=args.backend.decoder_seq_length,
            forward_only=forward_only,
        )


def train_one_step(
    args: TrainerConfig,
    rollout_id: int,
    step_id: int,
    data_iterator: Sequence[DataIterator],
    model: Sequence[DDP],
    optimizer: MegatronOptimizer | None,
    opt_param_scheduler: OptimizerParamScheduler | None,
    num_microbatches: int,
    num_rollouts: int,
    witness_info: WitnessInfo | None,
    attempt: int,
) -> tuple[dict[str, float], float, TrainStepOutcome]:
    """Run pipeline forward/backward, then step the optimizer and scheduler when gradients are valid."""
    parallel_state = get_parallel_state()
    dumper_phase_util = DumperMegatronUtil(args, model, DumperPhase.FWD_BWD, rollout_id=rollout_id)
    disable_optimizer = args.debug_disable_optimizer or optimizer is None
    if args.enable_sample_ownership_checker:
        sample_consumption_start = data_iterator[0].offset
    chunked_offload = not disable_optimizer and is_chunked_optimizer_state_offload_enabled(args)
    pre_forward_param_sync = chunked_offload and optimizer.optimizer_state_offload_requires_pre_forward_param_sync()
    if chunked_offload and not pre_forward_param_sync:
        optimizer.offload_optimizer_state_for_forward()
    _zero_grads(model, optimizer, disable_optimizer)
    if pre_forward_param_sync:
        optimizer.ensure_master_weights_for_pre_forward_param_sync()
        optimizer.start_param_sync_for_bucket_group_subset(force_sync=True)
        optimizer.offload_optimizer_state_for_forward()
    # Absent only from a training-side split that left no row out; per-rollout metric means are taken over the
    # trained rollouts.
    num_trained_rollouts = data_iterator[0].rollout_data.get("num_trained_rollouts")
    metric_num_rollouts = (
        None
        if args.backend.calculate_per_token_loss
        else num_rollouts if num_trained_rollouts is None else num_trained_rollouts[step_id]
    )

    if (x := args.custom_megatron_before_train_step_hook_path) is not None:
        from miles.utils.args.custom_view import compute_custom_function_config
        from miles.utils.function_registry import load_function

        custom_before_train_step_hook = load_function(x)
        fn_args = compute_custom_function_config(args, x)
        custom_before_train_step_hook(fn_args, rollout_id, step_id, model, optimizer, opt_param_scheduler)

    losses_reduced = run_forward_backward_pass(
        args, dumper_phase_util, data_iterator, model, num_microbatches, num_rollouts
    )
    if args.enable_sample_ownership_checker:
        local_consumed_identities = SampleIdentityExtractor.get_consumed_sample_identities(
            start_offset=sample_consumption_start,
            end_offset=data_iterator[0].offset,
            data=data_iterator[0].rollout_data,
            micro_batch_indices=data_iterator[0].micro_batch_indices,
        )
        consumed_identities: list[SampleLineage] = []

    outcome = TrainStepOutcome.NORMAL
    grad_norm = 0.0
    valid_step = True
    indep_dp_loss_reduced: dict[str, float] = {}

    if parallel_state.indep_dp.size > 1:
        assert step_id == 0, "indep-dp does not support multi step per train yet"

        reach_fault_hook(FaultHookName.TRAINER_STEP_BEFORE_ALLREDUCE, rollout_id=rollout_id, attempt=attempt)

        ok, indep_dp_loss_reduced = allreduce_grads_and_losses_across_replicas(
            args,
            model,
            parallel_state,
            losses_reduced=losses_reduced,
            num_rollouts=metric_num_rollouts,
            collect_training_metadata=(
                (
                    lambda: consumed_identities.extend(
                        SampleIdentityExtractor.gather_sample_identities(local_consumed_identities)
                    )
                )
                if args.enable_sample_ownership_checker
                else None
            ),
        )
        if not ok:
            outcome = TrainStepOutcome.DISCARDED_SHOULD_RETRY
            valid_step = False

    if (not disable_optimizer) and (not args.backend.check_for_nan_in_loss_and_grad):
        found_inf_flag = optimizer.prepare_grads()
        if found_inf_flag:
            valid_step = False
        else:
            grad_norm = optimizer.get_grad_norm()
            if isinstance(grad_norm, torch.Tensor):
                valid_step &= not (torch.isnan(grad_norm) or torch.isinf(grad_norm))
            else:
                valid_step &= not (math.isnan(grad_norm) or math.isinf(grad_norm))

    # CI check: verify only MTP parameters have non-zero gradients when truncation happens
    # This check must happen before optimizer.step() as gradients may be modified during step
    if (
        args.ci_test
        and args.enable_mtp_training
        and args.backend.mtp_detach_heads
        and args.rollout_max_response_len <= 128
    ):
        # under response length <= 128, all outputs are truncated and loss mask is all zeros, so only MTP parameters have non-zero gradients
        from miles.backends.megatron_utils.ci_utils import check_mtp_only_grad

        check_mtp_only_grad(model, step_id)

    # Dump backward tensors while gradients are still attached. The optimizer
    # step and subsequent zero_grad release them.
    if outcome == TrainStepOutcome.NORMAL:
        dumper_phase_util.finalize(model)

    if not disable_optimizer and valid_step:
        update_successful, grad_norm, num_zeros_in_grad = optimizer.step()
        assert update_successful
        ModelCompanionWeightVersionUtils.bump_weight_version(model)
        opt_param_scheduler.step(increment=num_rollouts)

    if args.enable_sample_ownership_checker:
        if parallel_state.indep_dp.size == 1:
            consumed_identities = SampleIdentityExtractor.gather_sample_identities(local_consumed_identities)
        if outcome == TrainStepOutcome.NORMAL:
            ModelCompanionSampleConsumptionUtils.record(
                model=model, samples=consumed_identities, is_skipped=not valid_step
            )

    _zero_grads(model, optimizer, disable_optimizer)

    log_structured(
        logger.info,
        tag="train",
        op="train_step",
        rollout=rollout_id,
        step=step_id,
        attempt=attempt,
        outcome=outcome.name,
        valid_step=valid_step,
    )

    if outcome == TrainStepOutcome.NORMAL:
        if chunked_offload and args.save_local_weight_checksum:
            optimizer.synchronize_optimizer_state_for_checkpoint()
        dump_local_weight_checksums(args=args, model=model, optimizer=optimizer)
        if args.enable_witness:
            witness_dump_and_clear_stale(model=model, witness_info=witness_info, optimizer=optimizer)

        if mpu.is_pipeline_last_stage(ignore_virtual=True):
            loss_reduced = (
                indep_dp_loss_reduced
                if parallel_state.indep_dp.size > 1
                else aggregate_train_losses(losses_reduced, metric_num_rollouts)
            )
            return loss_reduced, grad_norm, outcome

    return {}, grad_norm, outcome


def finalize_model_grads_with_empty_cache(
    *args, finalize=finalize_model_grads, chunked_offload_optimizer: MegatronOptimizer | None = None, **kwargs
):
    # TODO: this is an ad-hoc method and we should figure out why the oom happens in the first place.
    device = torch.cuda.current_device()
    free, total = torch.cuda.mem_get_info(device)
    if free / total < 0.1:
        clear_memory()
    if chunked_offload_optimizer is not None:
        chunked_offload_optimizer.prefetch_optimizer_state_for_gradient_finalization()
    from .lora.utils import reduce_marked_lora_grads

    reduce_marked_lora_grads(args[0])
    return finalize(*args, **kwargs)


_MOE_AUX_LOSS_OF_BALANCING_TYPE = {
    "aux_loss": "load_balancing_loss",
    "seq_aux_loss": "seq_load_balancing_loss",
    "global_aux_loss": "global_load_balancing_loss",
}


def _reduce_moe_aux_losses(config, num_microbatches: int) -> dict[str, torch.Tensor]:
    """The step's router auxiliary losses, averaged over the MoE layers, which Megatron records but only its own
    training loop reports. Collective when the config enables any, so every rank must call it."""
    if config.num_moe_experts is None:
        return {}
    balancing, coeffs = config.moe_router_load_balancing_type, config.moe_aux_loss_coeff
    if not isinstance(balancing, list):
        balancing, coeffs = [balancing], [coeffs]
    names = [
        _MOE_AUX_LOSS_OF_BALANCING_TYPE[kind]
        for kind, coeff in zip(balancing, coeffs, strict=True)
        if coeff and kind in _MOE_AUX_LOSS_OF_BALANCING_TYPE
    ]
    if config.moe_z_loss_coeff is not None:
        names.append("z_loss")
    if not names:
        return {}

    from megatron.core.transformer.moe.moe_logging import get_moe_metrics_tracker

    losses: dict[str, torch.Tensor] = {}
    get_moe_metrics_tracker().report(
        loss_scale=1 / num_microbatches,
        iteration=0,
        force_initialize=True,
        track_names=names,
        num_layers=config.num_layers,
        moe_layer_freq=config.moe_layer_freq,
        mtp_num_layers=config.mtp_num_layers,
        total_loss_dict=losses,
    )
    return losses


def setup_train_iteration_config(args, model, optimizer, disable_optimizer):
    """Set the DDP gradient and parameter sync hooks for this training iteration."""
    config = get_model_config(model[0])
    config.grad_scale_func = None if disable_optimizer else optimizer.scale_loss
    config.timers = None
    if isinstance(model[0], DDP) and args.backend.overlap_grad_reduce:
        no_sync_funcs = [model_chunk.no_sync for model_chunk in model]
        config.no_sync_func = no_sync_funcs[0] if len(model) == 1 else no_sync_funcs
        if args.backend.align_grad_reduce:
            grad_sync_funcs = [model_chunk.start_grad_sync for model_chunk in model]
            config.grad_sync_func = grad_sync_funcs[0] if len(model) == 1 else grad_sync_funcs
    if args.backend.overlap_param_gather and args.backend.align_param_gather:
        param_sync_funcs = [model_chunk.start_param_sync for model_chunk in model]
        config.param_sync_func = param_sync_funcs[0] if len(model) == 1 else param_sync_funcs
    finalize = finalize_model_grads
    if is_lora_enabled(args) and args.megatron_to_hf_mode == "bridge":
        # Bridge expert adapters sum their EP-replicated grads in finalize; other runs need no Bridge
        from megatron.bridge.peft.utils import finalize_model_grads_with_expert_adapter_sync as finalize
    finalize_kwargs = {"finalize": finalize}
    if not disable_optimizer and is_chunked_optimizer_state_offload_enabled(args):
        finalize_kwargs["chunked_offload_optimizer"] = optimizer
    config.finalize_model_grads_func = partial(
        finalize_model_grads_with_empty_cache,
        **finalize_kwargs,
    )
    return config


def _mtp_depth_losses(tracker: dict, scale: float) -> list[float]:
    """One loss per MTP depth from Megatron's reduced tracker; empty when it tracked none."""
    for key in ("values", "loss_values"):
        if key in tracker:
            return (tracker[key] * scale).reshape(-1).tolist()
    return []


def train(
    args: TrainerConfig,
    rollout_id: int,
    model: Sequence[DDP],
    optimizer: MegatronOptimizer | None,
    opt_param_scheduler: OptimizerParamScheduler | None,
    data_iterator: Sequence[DataIterator],
    num_microbatches: Sequence[int],
    num_rollouts: Sequence[int],
    witness_info: WitnessInfo | None,
    attempt: int,
) -> TrainStepOutcome:
    """Run training over a rollout consisting of multiple steps.

    The model is switched to train mode, training hooks are configured, and
    ``train_one_step`` is invoked for each step in the rollout.

    Args:
        rollout_id (int): Rollout identifier.
        model (Sequence[DDP]): Sequence of DDP-wrapped model chunks.
        optimizer (MegatronOptimizer): Optimizer instance.
        opt_param_scheduler (OptimizerParamScheduler): LR/WD scheduler.
        data_iterator (Sequence[DataIterator]): Iterable(s) yielding training batches.
        num_microbatches (Sequence[int]): Microbatches per step in the rollout.
        num_rollouts (Sequence[int]): Rollout count per step (total across DP).
    """
    parallel_state = get_parallel_state()
    disable_optimizer = args.debug_disable_optimizer or optimizer is None

    assert len(num_microbatches) == len(num_rollouts), (
        f"num_microbatches and num_rollouts must have the same length, "
        f"got {len(num_microbatches)} vs {len(num_rollouts)}"
    )

    for iterator in data_iterator:
        iterator.reset()

    # Turn on training mode which enables dropout.
    for model_module in model:
        model_module.train()

    config = setup_train_iteration_config(args, model, optimizer, disable_optimizer)

    pre_hook_enabled = False

    if args.reset_optimizer_states and not disable_optimizer:
        if is_first_replica_megatron_main_rank():
            logger.info("Reset optimizer states")
        if is_chunked_optimizer_state_offload_enabled(args):
            optimizer.synchronize_optimizer_state_for_checkpoint()
        reset_optimizer_states(optimizer)

    if args.backend.manual_gc:
        # Disable the default garbage collector and perform the collection manually.
        # This is to align the timing of garbage collection across ranks.
        assert (
            args.backend.manual_gc_interval >= 0
        ), "Manual garbage collection interval should be larger than or equal to 0"
        gc.disable()
        gc.collect()

    # Disable forward pre-hook to start training to ensure that errors in checkpoint loading
    # or random initialization don't propagate to all ranks in first all-gather (which is a
    # no-op if things work correctly).
    if should_disable_forward_pre_hook(args):
        disable_forward_pre_hook(model, param_sync=False)
        # Also remove param_sync_func temporarily so that sync calls made in
        # `forward_backward_func` are no-ops.
        param_sync_func = config.param_sync_func
        config.param_sync_func = None
        pre_hook_enabled = False

    num_steps_per_rollout = len(num_microbatches)
    if parallel_state.indep_dp.size > 1:
        assert num_steps_per_rollout == 1, "indep_dp is incompatible with num_steps_per_rollout>1 currently"

    train_step_log_function = _load_train_step_log_function(args)

    # Run training iterations till done.
    for step_id in range(num_steps_per_rollout):

        # Run training step.
        loss_dict, grad_norm, train_step_outcome = train_one_step(
            args,
            rollout_id,
            step_id,
            data_iterator,
            model,
            optimizer,
            opt_param_scheduler,
            num_microbatches[step_id],
            num_rollouts[step_id],
            witness_info=witness_info,
            attempt=attempt,
        )

        if step_id == 0:
            # Enable forward pre-hook after training step has successfully run. All subsequent
            # forward passes will use the forward pre-hook / `param_sync_func` in
            # `forward_backward_func`.
            if should_disable_forward_pre_hook(args):
                enable_forward_pre_hook(model)
                config.param_sync_func = param_sync_func
                pre_hook_enabled = True

        moe_aux_losses = _reduce_moe_aux_losses(get_model_config(model[0]), num_microbatches[step_id])

        mtp_losses = None
        mtp_depth_losses: list[float] = []
        if args.enable_mtp_training:
            from megatron.core.transformer.multi_token_prediction import MTPLossLoggingHelper

            mtp_loss_scale = 1.0 if args.backend.calculate_per_token_loss else 1 / num_microbatches[step_id]
            MTPLossLoggingHelper.reduce_loss_in_tracker()
            mtp_depth_losses = _mtp_depth_losses(MTPLossLoggingHelper.tracker, mtp_loss_scale)
            if mtp_depth_losses:
                # `mtp_loss` is the mean over depths.
                mtp_losses = sum(mtp_depth_losses) / len(mtp_depth_losses)

            if mtp_losses is not None:
                MTPLossLoggingHelper.clean_loss_in_tracker()

                # CI check: the bound is for the first depth; a repeated layer's later depths sit far higher
                if args.ci_test:
                    from miles.backends.megatron_utils.ci_utils import check_mtp_loss

                    check_mtp_loss(mtp_depth_losses[0])

        # On every rank and every step, since the function may run collectives; the rank that logs the step logs what
        # it adds.
        log_function_metrics: dict[str, float] = {}
        if train_step_log_function is not None:
            train_step_log_function(
                rollout_id,
                step_id,
                model,
                optimizer,
                opt_param_scheduler,
                num_microbatches[step_id],
                log_function_metrics,
            )

        # per train step log.
        if (train_step_outcome == TrainStepOutcome.NORMAL) and is_first_replica_megatron_main_rank():
            accumulated_step_id = compute_accumulated_step_id(
                args, rollout_id=rollout_id, step_id=step_id, num_steps_per_rollout=num_steps_per_rollout
            )
            role = getattr(
                model[0], "role", "actor"
            )  # config-access-exempt: upstream model wrappers do not carry Miles actor/critic roles
            role_tag = "" if role == "actor" else f"{role}-"

            extra_metrics = {name: loss.item() for name, loss in moe_aux_losses.items()}
            if args.enable_mtp_training and mtp_losses is not None:
                extra_metrics["mtp_loss"] = mtp_losses
                if len(mtp_depth_losses) > 1:
                    for depth, depth_loss in enumerate(mtp_depth_losses, start=1):
                        extra_metrics[f"mtp_loss_depth_{depth}"] = depth_loss

            if not disable_optimizer:
                for param_group_id, param_group in enumerate(optimizer.param_groups):
                    extra_metrics[f"lr-pg_{param_group_id}"] = opt_param_scheduler.get_lr(param_group)
            if clash := log_function_metrics.keys() & (
                loss_dict.keys() | extra_metrics.keys() | {"grad_norm", "step"}
            ):
                raise ValueError(
                    f"--custom-megatron-train-step-log-function-path logged metrics miles logs: {sorted(clash)}"
                )
            extra_metrics.update(log_function_metrics)

            log_dict = log_train_step(
                args=args,
                loss_dict=loss_dict,
                grad_norm=grad_norm,
                rollout_id=rollout_id,
                step_id=step_id,
                num_steps_per_rollout=num_steps_per_rollout,
                role=role,
                extra_metrics=extra_metrics,
                should_log=True,
            )

            if args.ci_test and not args.ci_disable_kl_checker:
                check_kl(args, log_dict, step_id, accumulated_step_id)

            logger.info(f"{role_tag}step {accumulated_step_id}: {log_dict}")

            if args.ci_test:
                check_grad_norm(
                    args=args,
                    grad_norm=grad_norm,
                    rollout_id=rollout_id,
                    step_id=step_id,
                    role=role,
                    rank=parallel_state.effective_dp.rank,
                )

    # Close out pre-hooks if using distributed optimizer and overlapped param gather.
    if pre_hook_enabled:
        disable_forward_pre_hook(model)

    if not disable_optimizer and is_chunked_optimizer_state_offload_enabled(args):
        optimizer.offload_optimizer_state_for_forward()

    return train_step_outcome


def _load_train_step_log_function(args: TrainerConfig) -> Callable[..., None] | None:
    if (x := args.custom_megatron_train_step_log_function_path) is None:
        return None
    from miles.utils.args.custom_view import compute_custom_function_config
    from miles.utils.function_registry import load_function

    log_function = load_function(x)
    fn_args = compute_custom_function_config(args, x)

    def call(rollout_id: int, step_id: int, *operands: object) -> None:
        log_function(rollout_id, step_id, fn_args, *operands)

    return call


def save(
    args: TrainerConfig,
    iteration: int,
    model: Sequence[DDP],
    optimizer: MegatronOptimizer | None,
    opt_param_scheduler: OptimizerParamScheduler | None,
    checkpointing_context: dict | None = None,
    non_persistent_ckpt: bool = False,
    *,
    adapter_slots: BridgeAdapterSlots | NativeAdapterSlots | None = None,
    schedule_first_rollout: int | None = None,
) -> None:
    """Persist a training checkpoint safely with forward hooks disabled.

    Args:
        iteration (int): Current global iteration number.
        model (Sequence[DDP]): Sequence of DDP-wrapped model chunks.
        optimizer (MegatronOptimizer): Optimizer instance.
        opt_param_scheduler (OptimizerParamScheduler): LR/WD scheduler.
        checkpointing_context (dict | None): Context passed to Megatron's save_checkpoint
            (e.g. ``{'local_checkpoint_manager': manager}`` for in-memory checkpoints).
        non_persistent_ckpt (bool): If True, save a non-persistent (in-memory) checkpoint.
    """
    hashes = None
    if args.ci_test and args.ci_save_model_hash:
        hashes = compute_model_hashes_by_layer(model)
    if should_disable_forward_pre_hook(args):
        disable_forward_pre_hook(model)
    if optimizer is not None and is_chunked_optimizer_state_offload_enabled(args):
        optimizer.synchronize_optimizer_state_for_checkpoint()

    if is_lora_model(model):
        assert adapter_slots is not None, "a LoRA --save needs the model's adapter slots"
        assert schedule_first_rollout is not None, "a LoRA --save records the rollout its schedule counts from"
        save_single_lora(model, optimizer, opt_param_scheduler, adapter_slots, args, iteration, schedule_first_rollout)
    else:
        save_checkpoint(
            iteration,
            model,
            optimizer,
            opt_param_scheduler,
            num_floating_point_operations_so_far=0,
            train_data_iterator=None,
            preprocess_common_state_dict_fn=None,
            checkpointing_context=checkpointing_context,
            non_persistent_ckpt=non_persistent_ckpt,
        )

    if hashes is not None:
        save_model_hashes(args, model, iteration, hashes)
    if should_disable_forward_pre_hook(args):
        enable_forward_pre_hook(model)


def initialize_model_and_optimizer(
    args: TrainerConfig,
    role: str = "actor",
    checkpointing_context=None,
    *,
    resume_from_ckpt: bool,
) -> tuple[list[DDP], MegatronOptimizer | None, OptimizerParamScheduler | None, LoadCheckpointOutput]:
    """Initialize model(s), optimizer, scheduler, and load from checkpoint.

    Args:
        args (Namespace): Runtime arguments.
        role (str): Logical role of the model (e.g., "actor", "critic").
        checkpointing_context: pass-through checkpointing context

    Returns:
        tuple[list[DDP], MegatronOptimizer, OptimizerParamScheduler, LoadCheckpointOutput]:
            DDP-wrapped model chunks, optimizer, scheduler, and what the load answered.
    """
    assert isinstance(args, TrainerConfig)
    model, optimizer, opt_param_scheduler = build_model_and_optimizer(args, role=role)

    load_output = load_model_state(
        args,
        model=model,
        optimizer=optimizer,
        opt_param_scheduler=opt_param_scheduler,
        role=role,
        checkpointing_context=checkpointing_context,
        resume_from_ckpt=resume_from_ckpt,
        adapter_no_load_optim=bool(args.backend.no_load_optim),
    )
    return model, optimizer, opt_param_scheduler, load_output


def build_model_and_optimizer(
    args: TrainerConfig, *, role: str
) -> tuple[list[DDP], MegatronOptimizer | None, OptimizerParamScheduler | None]:
    model, optimizer, opt_param_scheduler = setup_model_and_optimizer(args, role)
    model[0].role = role
    if args.log_probs_backend == "fused_lm_head":
        check_model_takes_output_processor(model)
    if args.enable_mtp_training:
        tile_mtp_loss(args, model)
    clear_memory()
    return model, optimizer, opt_param_scheduler


@dataclasses.dataclass(frozen=True)
class LoadCheckpointOutput:
    loaded_rollout_id: int
    start_rollout_id: int
    # the rollout the LR schedule counts from: --start-rollout-id less the rollouts it completed, else a restored
    # adapter's, else 0
    schedule_first_rollout: int


def load_model_state(
    args: TrainerConfig,
    *,
    model: list[DDP],
    optimizer: MegatronOptimizer | None,
    opt_param_scheduler: OptimizerParamScheduler | None,
    role: str,
    checkpointing_context: dict | None,
    resume_from_ckpt: bool,
    adapter_slots: BridgeAdapterSlots | NativeAdapterSlots | None = None,
    adapter_no_load_optim: bool,
) -> LoadCheckpointOutput:
    if is_multi_lora_enabled(args) and args.megatron_to_hf_mode == "bridge":
        # Hide adapter params so the bridge's conversion-task walk doesn't see them
        # while loading the base checkpoint; native adapters hold no checkpoint state.
        # A mode check, not AdapterSlots.adapters_hidden_context: the slots are built after this load.
        from megatron.bridge.peft.multi_lora_layers import hide_adapters

        load_ctx = hide_adapters(model)
    else:
        load_ctx = nullcontext()

    load_dir = args.backend.load
    # --load may be unset when pretrained weights or an in-memory checkpoint supplies the state.
    assert (
        load_dir is not None
        or args.backend.pretrained_checkpoint is not None
        or "local_checkpoint_manager" in (checkpointing_context or {})
    )
    explicit_selection = args.backend.ckpt_step is not None or args.backend.exit_on_missing_checkpoint
    # An empty local resume directory can mean a fresh run. An MSC reference is always required.
    if load_dir is None or explicit_selection or is_msc_path(load_dir) or has_checkpoint_files(load_dir):
        with load_ctx:
            iteration, restored_trained_iteration = load_checkpoint(
                model,
                optimizer,
                opt_param_scheduler,
                checkpointing_context=checkpointing_context,
                args=args,
                skip_load_to_model_and_opt=False,
            )
        # MCore loads scheduler state with the optimizer state, and its load_state_dict
        # replays the saved step count whatever use_checkpoint_opt_param_scheduler says;
        # that flag only picks which scheduler settings win. A release checkpoint returns
        # iteration 0 without scheduler state, so it still needs the step(0) refresh below.
        scheduler_restored = restored_trained_iteration and iteration > 0 and not args.backend.no_load_optim
    else:
        if is_first_replica_megatron_main_rank():
            logger.warning("--load %r is empty; starting from model_provider-initialized weights", load_dir)
        iteration = 0
        restored_trained_iteration = not args.backend.finetune
        scheduler_restored = False

    adapter_iteration, adapter_first_rollout = None, 0
    if is_lora_enabled(args) and role == "actor" and args.lora_adapter_path is not None:
        restored = restore_single_lora(
            model,
            args,
            adapter_slots=adapter_slots,
            optimizer=optimizer,
            opt_param_scheduler=opt_param_scheduler,
            adapter_no_load_optim=adapter_no_load_optim,
        )
        adapter_iteration, adapter_first_rollout = restored.iteration, restored.first_rollout
        if adapter_iteration is not None:
            iteration = adapter_iteration
            restored_trained_iteration = True
            scheduler_restored = restored.scheduler_restored

    if optimizer is not None and is_chunked_optimizer_state_offload_enabled(args):
        optimizer.offload_optimizer_state_for_forward()
    check_peak_gpu_memory_after_load(args)
    clear_memory()

    check_model_hashes(args, model, iteration)

    if opt_param_scheduler is not None and not scheduler_restored:
        if adapter_iteration is not None:
            # the scheduler counts trained samples: a rollout trains whole global batches and trims the rest
            rollout_samples = args.rollout_batch_size * args.n_samples_per_prompt
            if args.use_dynamic_global_batch_size:
                # the batch and step count the rollout side trimmed each rollout to
                batch_size, num_steps = compute_dynamic_global_batch(
                    num_samples=rollout_samples,
                    dp_size=get_parallel_state().effective_dp.size,
                    steps=args.dynamic_global_batch_steps,
                )
            else:
                batch_size = args.backend.global_batch_size
                num_steps = rollout_samples // batch_size
            # an adapter's iteration is its last completed rollout; its run trained from its first rollout on
            increment = (adapter_iteration + 1 - adapter_first_rollout) * (num_steps * batch_size)
        else:
            increment = iteration * args.backend.global_batch_size
        opt_param_scheduler.step(increment=increment)

    schedule_first_rollout = adapter_first_rollout
    if args.start_rollout_id is not None:
        # the run starts at --start-rollout-id, not after the restored rollout: the schedule's origin moves with it
        completed_rollouts = 0 if adapter_iteration is None else adapter_iteration + 1 - adapter_first_rollout
        schedule_first_rollout = args.start_rollout_id - completed_rollouts

    if not restored_trained_iteration:
        assert iteration == 0, f"Weight initialization returned a trained iteration: {iteration}"
        start_rollout_id = 0
    elif resume_from_ckpt or explicit_selection or adapter_iteration is not None:
        start_rollout_id = iteration + 1
    else:
        start_rollout_id = 0

    return LoadCheckpointOutput(
        loaded_rollout_id=iteration, start_rollout_id=start_rollout_id, schedule_first_rollout=schedule_first_rollout
    )
