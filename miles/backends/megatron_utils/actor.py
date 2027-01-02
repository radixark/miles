import atexit
import gc
import logging
import os
import shutil
from contextlib import ExitStack, contextmanager, nullcontext

import torch
import torch.distributed as dist
from megatron.training.async_utils import is_empty_async_queue, maybe_finalize_async_save
from torch_memory_saver import torch_memory_saver

from miles.backends.megatron_utils.checkpoint import fsync_save_metadata
from miles.backends.megatron_utils.checkpoint_request import MegatronCkptLoadConfig
from miles.backends.megatron_utils.hf_export import save_hf_model
from miles.backends.megatron_utils.lora.bridge_adapter_slots import BridgeAdapterSlots
from miles.backends.megatron_utils.lora.checkpoint import build_adapter_slots
from miles.backends.megatron_utils.lora.native.checkpoint import NativeAdapterSlots
from miles.backends.megatron_utils.lora.utils import is_lora_enabled, is_lora_model, lora_rollout_enabled
from miles.backends.megatron_utils.megatron_config import has_megatron_checkpoint
from miles.backends.megatron_utils.megatron_to_hf import converter_model_name
from miles.backends.megatron_utils.megatron_to_hf.inkling2 import inkling2_quantization_config
from miles.backends.megatron_utils.rematerialize_utils import build_main_cast_context
from miles.backends.megatron_utils.update_weight.hf_weight_iterator import get_hf_weight_iterator
from miles.backends.training_utils.data.rollout import (
    DataIterator,
    get_data_iterator,
    get_num_rollouts,
    get_rollout_data,
)
from miles.backends.training_utils.loss.objective import (
    compute_advantages_and_returns,
    get_log_probs_and_entropy,
    get_values,
    log_train_advantage_computation_event,
)
from miles.backends.training_utils.metrics import train_dump, train_token_reporter
from miles.backends.training_utils.metrics.log_utils import (
    log_cpu_memory,
    log_perf_data,
    log_rollout_data,
    train_rollout_logprob_abs_diffs,
)
from miles.backends.training_utils.model_companion import (
    ModelCompanionInstallationUtils,
    ModelCompanionWeightVersionUtils,
)
from miles.backends.training_utils.replay.data import (
    attach_replay_data,
    register_replay_list_sequential,
    stream_blocks,
    validate_zigzag_cp_replays,
)
from miles.backends.training_utils.types import TrainStepOutput
from miles.backends.training_utils.weight_update.hf_weight_iterator import WeightUpdatePlacement
from miles.backends.training_utils.weight_update.snapshot_publisher import SnapshotPublisher
from miles.backends.training_utils.weight_update.updater import WeightUpdater
from miles.ray.rollout.inference_controller import UpdatableEngines
from miles.ray.specs.train import compute_trainer_pool_id
from miles.ray.train_actor import TrainRayActor, WeightUpdateOutput
from miles.utils import object_store
from miles.utils.argparse_utils import inplace_modify_args
from miles.utils.args.custom_view import compute_custom_function_config
from miles.utils.audit_utils.config_snapshot.dumper import ConfigSnapshotDumper
from miles.utils.audit_utils.config_snapshot.enabled import SNAPSHOT_TESTING_ENABLED
from miles.utils.audit_utils.event_logger.logger import event_logger_context
from miles.utils.audit_utils.sample_ownership.recorder import SampleOwnershipRecorder
from miles.utils.audit_utils.witness.allocator import WitnessInfo
from miles.utils.context_utils import with_defer
from miles.utils.distributed_utils import get_gloo_group
from miles.utils.ft_utils.indep_dp import IndepDPInfo
from miles.utils.logging_utils import rebind_env_reporting
from miles.utils.lora.hf_lora_targets import get_hf_lora_targets
from miles.utils.lora.utils import build_lora_config, exports_hf_snapshots, is_multi_lora_enabled, reads_adapter_slots
from miles.utils.memory_utils import clear_memory, print_memory
from miles.utils.misc import partition
from miles.utils.object_store import StoreObjectRef, ValueSpec
from miles.utils.reloadable_process_group import destroy_process_groups, monkey_patch_torch_dist, reload_process_groups
from miles.utils.replay_base import all_replay_managers, indexer_replay_manager, routing_replay_manager
from miles.utils.test_utils.fault_injector.actions.base import FaultHookContext, FaultHookResources
from miles.utils.test_utils.fault_injector.controller import fault_hook_controller
from miles.utils.test_utils.fault_injector.models import FaultHookOwner
from miles.utils.timer import Timer, inverse_timer, timer
from miles.utils.tracking_utils.structured_log import with_logs
from miles.utils.tracking_utils.tracking import init_tracking
from miles.utils.types import RolloutBatch, WeightVersionsPerCall, compute_numeric_versions_of_spans
from miles.utils.workers.naming import compute_cell_id
from miles.utils.workers.rpc.common.wire_types import Pickled

from ...utils.profile_utils import TrainProfiler
from ...utils.tensor_backper import TensorBackuper
from ..training_utils.parallel import get_parallel_state
from .checkpoint import load_checkpoint
from .ft.checkpoint_transfer import recv_ckpt
from .ft.checkpoint_transfer import send_ckpt as _send_ckpt
from .ft.in_memory_checkpoint import InMemoryCheckpointManager
from .ft.indep_dp import reconfigure_indep_dp_group
from .initialize import RandomState, init, is_first_replica_megatron_main_rank, is_local_replica_megatron_main_rank
from .model import (
    LoadCheckpointOutput,
    TrainStepOutcome,
    build_model_and_optimizer,
    forward_only,
    load_model_state,
    save,
    train,
)
from .named_weights import named_params_and_buffers
from .optimizer_utils import is_chunked_optimizer_state_offload_enabled, reset_optimizer_state
from .parallel import verify_megatron_parallel_state
from .replay_utils import assign_routed_experts_streams

logging.getLogger("megatron").setLevel(logging.WARNING)

logger = logging.getLogger(__name__)

CRITIC_VALUES_VALUE_SPEC: dict[str, ValueSpec] = {"values": ValueSpec(codec="typed_ragged")}


def _setup_disk_offload_reclaim(disk_dir: str) -> None:
    """Wipe this rank's train disk-offload dir on startup and re-arm the atexit wipe.

    torch_memory_saver unlinks each backup file as its allocation is freed on a
    graceful teardown, but a SIGKILL'd run leaves stale files behind. The dir is
    per-rank (see actor_factory), so clearing it wholesale touches nobody else.
    """
    if not disk_dir:
        return
    shutil.rmtree(disk_dir, ignore_errors=True)
    os.makedirs(disk_dir, exist_ok=True)
    atexit.register(shutil.rmtree, disk_dir, ignore_errors=True)
    logger.info(f"Train disk-offload reclaim armed for {disk_dir} (startup wipe + atexit)")


class MegatronTrainRayActor(TrainRayActor):
    _old_actor_queue_versions: dict[str, int | None] | None = None

    @property
    def _trains_indexers(self) -> bool:
        # Megatron leaves --dsa-indexer-loss-coeff None unless set, which like 0 means no indexer loss
        return (self.args.backend.dsa_indexer_loss_coeff or 0) > 0

    @with_logs
    @with_defer(lambda: Timer().start("train_wait"))
    def init(
        self,
        args: Pickled,
        role: str,
        *,
        ckpt_load_config: MegatronCkptLoadConfig | None = None,
        with_ref: bool = False,
        with_opd_teacher: bool = False,
        recv_ckpt_src_rank: int | None = None,
        indep_dp_info: IndepDPInfo,
        indep_dp_store_addr: str | None,
    ) -> int | None:
        if recv_ckpt_src_rank is not None:
            assert ckpt_load_config is None, "Peer recovery does not use disk checkpoint load inputs"
            ckpt_load_config = MegatronCkptLoadConfig.for_peer_recovery()
        assert ckpt_load_config is not None, "Megatron initialization requires checkpoint load inputs"
        self.weight_updater: WeightUpdater | None = None
        self.snapshot_publisher: SnapshotPublisher | None = None
        self.adapter_slots: BridgeAdapterSlots | NativeAdapterSlots | None = None
        monkey_patch_torch_dist()

        self._last_rollout_id: int | None = None
        self._cell_index = indep_dp_info.cell_index
        super()._init_common(args, role, with_ref, with_opd_teacher=with_opd_teacher)

        for m in all_replay_managers:
            m.register_replay_list_func = register_replay_list_sequential

        init(
            args,
            indep_dp_store_addr=indep_dp_store_addr,
            indep_dp_info=indep_dp_info,
            ckpt_load_config=ckpt_load_config,
        )

        trainer_pool_id = compute_trainer_pool_id(args.trainer_id)
        fault_hook_controller.configure(
            resources=FaultHookResources(args=args),
            owner=FaultHookOwner.TRAINER_ACTOR,
            cell_id=compute_cell_id(pool_id=trainer_pool_id, cell_index=indep_dp_info.cell_index),
            rank=self._rank,
        )

        if args.dumper_enable:
            from sglang.srt.debug_utils.dumper import dumper

            dumper.apply_source_patches()

        self._is_first_replica_megatron_main_rank = is_first_replica_megatron_main_rank()

        if self._is_first_replica_megatron_main_rank:
            init_tracking(args, primary=False)

        unsupported = {"train_actor", "train_log_probs"} & set(args.profile_target)
        if unsupported and args.backend.use_pytorch_profiler:
            raise NotImplementedError(
                f"--profile-target {' '.join(sorted(unsupported))} is not supported for Megatron backend"
            )
        self.prof = TrainProfiler(args)

        self.load_hf_assets()

        self.train_parallel_config = (
            None if args.indep_dp else get_parallel_state().train_parallel_config(supports_precomputed_schedule=True)
        )
        dist.barrier(group=get_gloo_group())

        if args.offload_train:
            if (x := args.train_memory_margin_bytes) > 0:
                # --train-memory-margin-bytes can tune this
                logger.info(f"Set torch_memory_saver.memory_margin_bytes to {x}")
                torch_memory_saver.memory_margin_bytes = x
            if args.offload_train_target == "disk":
                _setup_disk_offload_reclaim(os.environ.get("TMS_DISK_BACKUP_DIR"))
            elif args.offload_train_retain_host_backup:
                torch_memory_saver.retain_cpu_backup = True

        if self.args.debug_rollout_only:
            return 0

        if role != "critic":
            for m in all_replay_managers:
                m.enabled = getattr(
                    self.args, f"use_{m.name}_replay", False
                )  # config-access-exempt: attribute selected at runtime from f'use_{m.name}_replay'
                m.enable_check_replay_result = m.enabled and self.args.ci_test

        checkpointing_context = None
        if recv_ckpt_src_rank is not None:
            ckpt_manager = recv_ckpt(
                indep_dp=get_parallel_state().indep_dp,
                src_rank=recv_ckpt_src_rank,
            )
            checkpointing_context = {"local_checkpoint_manager": ckpt_manager}
        elif args.backend.non_persistent_ckpt_type == "local":
            checkpointing_context = {"local_checkpoint_manager": InMemoryCheckpointManager()}

        # Peer recovery loads the received state, not a startup checkpoint or disk fallback.
        heal_load_overrides: dict[str, object] = (
            dict(pretrained_checkpoint=None) if recv_ckpt_src_rank is not None else {}
        )
        with ckpt_load_config.apply(args.backend):
            self.model, self.optimizer, self.opt_param_scheduler = build_model_and_optimizer(args, role=role)
        if routing_replay_manager.enabled and args.use_rollout_routing_replay:
            assign_routed_experts_streams(routing_replay_manager.replays, self.model)
        self._post_init_random_state = RandomState.capture()

        parallel_state = get_parallel_state()
        if indexer_replay_manager.enabled and args.use_rollout_indexer_replay:
            validate_zigzag_cp_replays(indexer_replay_manager)
        if parallel_state.cp.size > 1:
            from miles_plugins.models.hf_attention import detect_and_setup_hybrid_cp

            for model_chunk in self.model:
                detect_and_setup_hybrid_cp(
                    model_chunk, parallel_state.cp.group, parallel_state.cp.rank, parallel_state.cp.size
                )

        verify_megatron_parallel_state(self.model)

        self._asleep = False
        self._grad_buffer_paused = False
        # where the pending async save writes; None: the save root
        self._async_save_root: str | None = None
        # (save root, rollout id) of the save whose Megatron metadata rank 0 has not fsynced yet
        self._unsynced_save: tuple[str, int] | None = None

        if role == "critic":
            with ckpt_load_config.apply(args.backend):
                load_output = self._load_state_core(
                    checkpointing_context=checkpointing_context,
                    overrider_for_loading=heal_load_overrides,
                    resume_from_ckpt=ckpt_load_config.resume_from_ckpt,
                    adapter_no_load_optim=ckpt_load_config.adapter_no_load_optim,
                )
            self._maybe_freeze_init_objects()
            if self.args.offload_train:
                self.sleep()
            return load_output.start_rollout_id

        main_cast_ctx = None
        if args.rematerialize_param_from_master_weight:
            main_cast_ctx = build_main_cast_context(args, model=self.model, optimizer=self.optimizer)

        self.weights_backuper = TensorBackuper.create(
            source_getter=self._actor_weights_to_back_up,
            main_cast_ctx=main_cast_ctx,
        )
        self._active_model_tag: str | None = "actor"

        if self.args.backend.vocab_size is None:
            with self.args.backend.mutable():
                self.args.backend.vocab_size = self.tokenizer.vocab_size

        if is_lora_enabled(args) and args.lora_adapter_path is not None:
            self._build_adapter_slots(
                get_hf_weight_iterator(
                    args,
                    self.model,
                    required_placement=WeightUpdatePlacement(gather_pp=True),
                    model_name=converter_model_name(args, self.hf_config),
                    quantization_config=None,
                )
            )

        with ckpt_load_config.apply(args.backend):
            load_output = self._load_state_core(
                checkpointing_context=checkpointing_context,
                overrider_for_loading=heal_load_overrides,
                resume_from_ckpt=ckpt_load_config.resume_from_ckpt,
                adapter_no_load_optim=ckpt_load_config.adapter_no_load_optim,
            )

        self._init_training_state()

        self.rollout_data_postprocess = None
        if (x := self.args.rollout_data_postprocess_path) is not None:
            from miles.utils.function_registry import load_function

            self.rollout_data_postprocess = load_function(x)

        self._maybe_freeze_init_objects()

        if self.args.offload_train:
            self.sleep()

        self.prof.on_init_end()

        return load_output.start_rollout_id

    def _maybe_freeze_init_objects(self) -> None:
        if self.args.train_gc_freeze:
            gc.collect()
            gc.freeze()

    def _init_training_state(self) -> None:
        args = self.args
        self._init_weight_updater_and_publisher(
            update_weights=not args.debug_train_only,
            publish_snapshots=exports_hf_snapshots(args),
        )

    def _init_weight_updater_and_publisher(self, *, update_weights: bool, publish_snapshots: bool) -> None:
        args = self.args
        model_name = converter_model_name(args, self.hf_config)
        quantization_config = getattr(
            self.hf_config, "quantization_config", None
        )  # config-access-exempt: model-family schemas differ in optional quantization_config metadata
        if "inkling2" in model_name.lower():
            # The engine serves the experts in the checkpoint's precision (hf_quant_config.json).
            quantization_config = inkling2_quantization_config(args.hf_checkpoint)
        self.weight_updater = None
        self.snapshot_publisher = None

        if update_weights:
            is_lora = lora_rollout_enabled(args)
            self.weight_updater = WeightUpdater(
                args,
                self.model,
                weights_getter=self._get_actor_weights,
                model_name=model_name,
                quantization_config=quantization_config,
                iterator_factory=get_hf_weight_iterator,
                parallel_state=get_parallel_state(),
                is_lora=is_lora,
                lora_sync_config=(
                    build_lora_config(args, target_modules=args.lora_adapter_targets) if is_lora else None
                ),
            )

        is_lora = is_lora_enabled(args)
        # building the slots probes collectively; build them only for what reads them
        builds_slots = is_lora and reads_adapter_slots(args, args.backend.save)
        if publish_snapshots or builds_slots:
            iterator = get_hf_weight_iterator(
                args,
                self.model,
                required_placement=WeightUpdatePlacement(gather_pp=True),
                model_name=model_name,
                quantization_config=None if is_lora else quantization_config,
            )
            if publish_snapshots:
                self.snapshot_publisher = SnapshotPublisher(iterator)
            if builds_slots:
                self._build_adapter_slots(iterator)

    def _build_adapter_slots(self, iterator) -> None:
        # each build probes by exporting the whole adapter in float64; the restore and every save share one
        if self.adapter_slots is None:
            self.adapter_slots = build_adapter_slots(
                self.args, self.model, iterator, get_hf_lora_targets(self.hf_config.to_dict())
            )

    def _clear_quantized_weight_workspaces(self) -> None:
        if not (
            self.args.clear_quantized_weight_workspaces_on_offload
            and self.args.backend.transformer_impl == "transformer_engine"
            # A captured CUDA graph replays with the workspace address baked in.
            and self.args.backend.cuda_graph_impl == "none"
        ):
            return
        from transformer_engine.pytorch.module.base import TransformerEngineBaseModule

        for model_chunk in self.model:
            for module in model_chunk.modules():
                if isinstance(module, TransformerEngineBaseModule):
                    module._fp8_workspaces.clear()

    @with_logs
    def load_state(self, ckpt_load_config: MegatronCkptLoadConfig | None) -> int:
        assert ckpt_load_config is not None, "Megatron reload requires checkpoint load inputs"
        resume_from_ckpt = ckpt_load_config.resume_from_ckpt
        assert self.is_initialized()

        # reloading does not support things like these
        assert not self.args.debug_rollout_only
        assert not is_lora_enabled(self.args)
        assert not is_multi_lora_enabled(self.args)
        assert not self.args.colocate
        assert not self.args.rematerialize_param_from_master_weight
        assert self.args.backend.non_persistent_ckpt_type != "local"
        assert not self.args.offload_train
        assert not self.args.backend.use_pytorch_profiler
        assert not self.args.backend.record_memory_history
        assert not self.args.keep_old_actor, (
            "--keep-old-actor holds a second copy of the actor this reload does not roll back, so the run would "
            "compare the reloaded actor against weights of a rollout it no longer stands at"
        )
        assert not (
            self.with_ref and self.args.ref_update_interval is not None
        ), "--ref-update-interval keeps the reference in memory only, and no checkpoint holds it"

        self._finalize_pending_async_save()

        if not resume_from_ckpt and not (
            ckpt_load_config.ckpt_step is not None
            and has_megatron_checkpoint(ckpt_load_config.load, ckpt_step=ckpt_load_config.ckpt_step)
        ):
            assert self.args.megatron_to_hf_mode != "bridge", "bridge mode unsupported"
            assert ckpt_load_config.finetune
            assert ckpt_load_config.no_load_optim
            assert ckpt_load_config.no_load_rng
            assert ckpt_load_config.ckpt_step == self.args.ref_ckpt_step

        if self.opt_param_scheduler is not None:
            self.opt_param_scheduler.num_steps = 0

        if resume_from_ckpt:
            overrider_for_loading: dict[str, object] = dict(
                load=ckpt_load_config.load, ckpt_step=None, finetune=False, no_load_optim=False, no_load_rng=False
            )
        else:
            logger.info("No checkpoint to resume; loading initial weights from %r", ckpt_load_config.load)
            overrider_for_loading = {}
            reset_optim = ckpt_load_config.finetune or ckpt_load_config.no_load_optim
            if reset_optim:
                assert not self.args.backend.fp16
                assert not self.args.backend.use_precision_aware_optimizer
                assert not self.args.backend.optimizer_cpu_offload
                assert not self.args.backend.offload_optimizer_states
            if ckpt_load_config.finetune or ckpt_load_config.no_load_rng:
                self._post_init_random_state.restore()
            if reset_optim and self.optimizer is not None:
                reset_optimizer_state(
                    self.optimizer,
                    stream_optimizer_state_to_disk=self.args.stream_optimizer_state_to_disk,
                    chunked_optimizer_state_offload=self.args.backend.chunked_optimizer_state_offload,
                )

        with ckpt_load_config.apply(self.args.backend):
            load_output = self._load_state_core(
                checkpointing_context=None,
                overrider_for_loading=overrider_for_loading,
                resume_from_ckpt=resume_from_ckpt,
                adapter_no_load_optim=ckpt_load_config.adapter_no_load_optim,
            )
        self._last_rollout_id = None

        rebind_env_reporting(self.args)
        logger.info(f"load_state rolled this trainer back to checkpoint iteration {load_output.loaded_rollout_id}")
        return load_output.start_rollout_id

    def _load_state_core(
        self,
        *,
        checkpointing_context: dict | None,
        overrider_for_loading: dict[str, object],
        resume_from_ckpt: bool,
        adapter_no_load_optim: bool,
    ) -> LoadCheckpointOutput:
        with self.args.backend.mutable(), inplace_modify_args(self.args.backend, overrider_for_loading):
            load_output = load_model_state(
                self.args,
                model=self.model,
                optimizer=self.optimizer,
                opt_param_scheduler=self.opt_param_scheduler,
                role=self.role,
                checkpointing_context=checkpointing_context,
                resume_from_ckpt=resume_from_ckpt,
                adapter_slots=self.adapter_slots,
                adapter_no_load_optim=adapter_no_load_optim,
            )

        if self.role != "critic":
            self._load_auxiliary_checkpoints()
            self._switch_model("actor")

        # empty cache after initialization
        clear_memory()

        self._schedule_first_rollout = load_output.schedule_first_rollout
        return load_output

    def _load_auxiliary_checkpoints(self) -> None:
        if self._enable_weight_backup:
            self.weights_backuper.backup("actor")

        if self.with_ref:
            self.load_other_checkpoint("ref", self.args.ref_load)

        # Load teacher model for Megatron-based on-policy distillation
        if self.with_opd_teacher:
            self.load_other_checkpoint("teacher", self.args.opd_teacher_load)

        if self.args.keep_old_actor:
            # Load old_actor checkpoint
            self.load_other_checkpoint("old_actor", self.args.backend.load)
            # Create rollout_actor as a copy of current actor
            self.weights_backuper.backup("rollout_actor")
            self._init_old_actor_weight_versions()

    def finalize_save(self, wait: bool = False) -> bool:
        if not self.args.backend.async_save:
            return True
        with self._awake_for_collectives():
            self._finalize_pending_async_save(blocking=wait)
            return is_empty_async_queue()

    @contextmanager
    def _awake_for_collectives(self):
        # asleep, the process groups are destroyed and the allocator would hand out offloaded blocks
        if not self._asleep:
            yield
            return
        reload_process_groups()
        try:
            with torch_memory_saver.disable():
                yield
        finally:
            destroy_process_groups()

    def _finalize_pending_async_save(self, blocking: bool = True) -> None:
        if not self.args.backend.async_save:
            return

        # finalize reads args.save (progress log, --save-retain-interval)
        with _megatron_saving_into(self.args.backend, self._async_save_root or self.args.backend.save):
            maybe_finalize_async_save(blocking=blocking)
        if is_empty_async_queue():
            self._fsync_finished_save()

    def _fsync_finished_save(self) -> None:
        # a save reports finished only once durable; another node's commit cannot fsync this node's writes
        if self._unsynced_save is not None and dist.get_rank() == 0:
            fsync_save_metadata(*self._unsynced_save)
        self._unsynced_save = None

    @with_logs
    @timer
    def sleep(self) -> None:
        assert self.args.offload_train
        if self._asleep:
            logger.info("sleep() called while already offloaded; skipping")
            return

        self._clear_quantized_weight_workspaces()
        if is_chunked_optimizer_state_offload_enabled(self.args) and self.optimizer is not None:
            self.optimizer.synchronize_optimizer_state_for_checkpoint()
        clear_memory(clear_host_memory=True)
        print_memory("before offload model")
        should_log_cpu_memory = is_first_replica_megatron_main_rank() and self._last_rollout_id is not None

        destroy_process_groups()

        if self.args.rematerialize_param_from_master_weight and self.role == "actor":
            # Params stay resident for update_weights, which pauses them afterwards.
            torch_memory_saver.pause(tag="grad_buffer")
            torch_memory_saver.pause(tag="default")
        elif lora_rollout_enabled(self.args):
            # adapter params keep their host backup in "default"; the grad buffers have none
            if not self._grad_buffer_paused:
                torch_memory_saver.pause(tag="grad_buffer")
                self._grad_buffer_paused = True
            torch_memory_saver.pause(tag="default")
        else:
            torch_memory_saver.pause(tag=None)

        self._asleep = True
        print_memory("after offload model")

        if should_log_cpu_memory:
            log_cpu_memory(self._last_rollout_id, self.args, "after_offload_train")

    @with_logs
    @timer
    def offload_grad_buffer(self) -> None:
        """Free the LoRA grad buffers ahead of sleep(), so the engine can resume its weights first."""
        assert self.args.offload_train
        assert lora_rollout_enabled(self.args), "only LoRA keeps its grad buffers in a no-backup region"
        if self._asleep or self._grad_buffer_paused:
            return
        print_memory("before offload grad buffer")
        torch_memory_saver.pause(tag="grad_buffer")
        self._grad_buffer_paused = True
        print_memory("after offload grad buffer")

    @with_logs
    @timer
    def wake_up(self) -> None:
        assert self.args.offload_train
        if not self._asleep:
            logger.info("wake_up() called while already resident; ensuring process groups only")
            reload_process_groups()
            return
        print_memory("before wake_up model")

        if lora_rollout_enabled(self.args):
            torch_memory_saver.resume(tag="default")
            torch_memory_saver.resume(tag="grad_buffer")
            self._grad_buffer_paused = False
        else:
            torch_memory_saver.resume(tag=None)

        clear_memory()
        reload_process_groups()
        self._asleep = False
        print_memory("after wake_up model")

    @property
    def _weight_sync_reads_tms_backup(self) -> bool:
        """Under colocated LoRA the frozen base already has a memory-saver host backup; a
        pinned "actor" copy of it would duplicate the whole base per rank. Model switching
        still needs the real backups, and a disk offload target leaves no host backup to read."""
        return (
            self.args.colocate
            and is_lora_enabled(self.args)
            # without --offload-train the trainer runs without the memory saver, so there is no backup
            and self.args.offload_train
            and self.args.offload_train_target == "cpu"
            and not self._switches_models
        )

    @property
    def _switches_models(self) -> bool:
        """Restoring another model's weights needs a full host backup of every model."""
        return self.with_ref or self.with_opd_teacher or self.args.keep_old_actor

    @property
    def _host_backup_skips_frozen_params(self) -> bool:
        """Colocated LoRA whose sync never sends the frozen base (the engines keep it) and that
        switches no models: a host copy of frozen params is never read, and costs the whole
        base per rank, which is what an --offload-train-target=disk run cannot afford."""
        return (
            self.args.colocate
            and is_lora_enabled(self.args)
            and not self.args.lora_sync_sends_base
            and not self._switches_models
        )

    def _actor_weights_to_back_up(self):
        weights = self._named_actor_weights(include_model_companion=True)
        if not self._host_backup_skips_frozen_params:
            return weights
        return (
            (name, tensor)
            for name, tensor in weights
            if tensor.requires_grad or ModelCompanionInstallationUtils.is_companion_parameter(name)
        )

    @property
    def _enable_weight_backup(self) -> bool:
        """Keep host weights for model switching and weight sync while offloaded."""
        if self._weight_sync_reads_tms_backup:
            return False
        return (
            self.with_ref
            or self.with_opd_teacher
            or self.args.keep_old_actor
            or self.args.colocate
            or self.args.offload_train
        )

    def _switch_model(self, target_tag: str) -> None:
        if not self._enable_weight_backup:
            return
        if target_tag not in self.weights_backuper.backup_tags:
            raise ValueError(f"Cannot switch to unknown model tag: {target_tag}")
        self.weights_backuper.restore(target_tag)
        self._active_model_tag = target_tag

    def _backup_weight_version(self, tag: str) -> int | None:
        try:
            params = self.weights_backuper.get(tag)
        except (AssertionError, KeyError):
            return None
        if not isinstance(params, dict):
            return None
        versions = {
            int(parameter.item()) for name, parameter in params.items() if name.split(".")[-1] == "weight_version"
        }
        return versions.pop() if len(versions) == 1 else None

    def _init_old_actor_weight_versions(self) -> None:
        self._old_actor_queue_versions = {
            "old_actor": self._backup_weight_version("old_actor"),
            "rollout_actor": self._backup_weight_version("rollout_actor"),
        }

    def _rotate_old_actor_weight_versions(self, published_version: int) -> None:
        if self._old_actor_queue_versions is None:
            self._old_actor_queue_versions = {}
        prev_rollout = self._old_actor_queue_versions.get("rollout_actor")
        if prev_rollout is None:
            prev_rollout = self._backup_weight_version("old_actor")
        self._old_actor_queue_versions["old_actor"] = published_version if prev_rollout is None else prev_rollout
        self._old_actor_queue_versions["rollout_actor"] = published_version

    def _select_old_actor_model_tag(self, rollout_data: RolloutBatch) -> str:
        batch_versions = _extract_batch_weight_versions(rollout_data)
        if not batch_versions:
            return "old_actor"

        backup_tags = set(self.weights_backuper.backup_tags)
        tracked = self._old_actor_queue_versions or {}
        slot_versions = {
            tag: (tracked[tag] if tracked.get(tag) is not None else self._backup_weight_version(tag))
            for tag in ("old_actor", "rollout_actor")
            if tag in backup_tags
        }

        if len(batch_versions) == 1:
            (batch_version,) = batch_versions
            for tag in ("old_actor", "rollout_actor"):
                if tag in slot_versions and slot_versions[tag] == batch_version:
                    return tag

        if not dist.is_initialized() or dist.get_rank() == 0:
            logger.warning(
                "Batch weight versions %s do not uniquely match retained --keep-old-actor slots %s; "
                "falling back to 'old_actor'.",
                sorted(batch_versions),
                slot_versions,
            )
        return "old_actor"

    def _set_replay_stage(self, stage: str) -> None:
        for m in all_replay_managers:
            m.stage = stage

    def _clear_replays(self) -> None:
        """Drop this step's replay entries, stopping the fills still running."""
        for m in all_replay_managers:
            if m.enabled:
                m.clear_all()

    @with_logs
    def _compute_log_prob(
        self,
        data_iterator: list[DataIterator],
        num_microbatches: list[int],
        rollout_id: int,
        store_prefix: str = "",
    ) -> dict[str, list[torch.Tensor]]:

        with timer(f"{store_prefix}log_probs"):
            return forward_only(
                get_log_probs_and_entropy,
                self.args,
                self.model,
                data_iterator,
                num_microbatches,
                rollout_id=rollout_id,
                store_prefix=store_prefix,
                fp32_output=False,
                use_rollout_sampling_mask=store_prefix == "" and self.args.use_sampling_support_replay,
            )

    @with_logs
    @event_logger_context(
        lambda _self, rollout_id, rollout_data_ref, witness_info=None, attempt=0, external_data=None: dict(
            rollout_id=rollout_id, attempt=attempt
        )
    )
    def train(
        self,
        rollout_id: int,
        rollout_data_ref: StoreObjectRef | list[StoreObjectRef],
        witness_info: WitnessInfo | None = None,
        attempt: int = 0,
        external_data: TrainStepOutput | None = None,
    ) -> TrainStepOutput:
        self._heartbeat.bump()
        self._last_rollout_id = rollout_id
        if self.args.offload_train and self._asleep:
            self.wake_up()

        with ExitStack() as stack:
            with timer("data_preprocess"):
                rollout_data, store_get_result = get_rollout_data(
                    args=self.args,
                    rollout_data_ref=rollout_data_ref,
                    output_store=self.output_store,
                    witness_info=witness_info,
                    token_space_processor=self.token_space_processor,
                    train_parallel_config=get_parallel_state().train_parallel_config(
                        supports_precomputed_schedule=True
                    ),
                )
                stack.enter_context(store_get_result)
                # Before the shard is released, on failure too: the replay fills still read it.
                stack.callback(self._clear_replays)
                if self.args.debug_rollout_only:
                    log_rollout_data(rollout_id, self.args, rollout_data)
                    return TrainStepOutput(outcome=TrainStepOutcome.NORMAL)

            if self.role == "critic":
                with timer("critic_train"):
                    result = self._train_critic(rollout_id, rollout_data)
            else:
                result = self._train_actor(
                    rollout_id,
                    rollout_data,
                    external_data=external_data,
                    witness_info=witness_info,
                    attempt=attempt,
                )

            self._publish_model_companion_info(rollout_id=rollout_id, attempt=attempt, result=result)
            return result

    @with_logs
    def _train_critic(self, rollout_id: int, rollout_data: RolloutBatch) -> TrainStepOutput:
        # Create data iterator for log_probs and train.
        data_iterator, num_microbatches = get_data_iterator(self.args, self.model, rollout_data)
        rollout_data.update(
            forward_only(
                get_values,
                self.args,
                self.model,
                data_iterator,
                num_microbatches,
                rollout_id=rollout_id,
            )
        )

        compute_advantages_and_returns(self.args, rollout_data)

        assert self.args.loss_type == "value_loss"
        self._log_first_train_config()
        train_step_outcome: TrainStepOutcome = train(
            self.args,
            rollout_id,
            self.model,
            self.optimizer,
            self.opt_param_scheduler,
            data_iterator,
            num_microbatches,
            get_num_rollouts(self.args, rollout_data, len(num_microbatches)),
            witness_info=None,
            attempt=0,
        )

        self._heartbeat.bump()
        values = None
        if get_parallel_state().is_pp_last_stage and "values" in rollout_data:
            # Ship by object reference
            values = object_store.get_instance().put(
                value={"values": [value.detach().cpu() for value in rollout_data["values"]]},
                value_spec=CRITIC_VALUES_VALUE_SPEC,
            )
        return TrainStepOutput(outcome=train_step_outcome, values=values)

    def _use_rollout_replay(self, m) -> bool:
        return getattr(
            self.args, f"use_rollout_{m.name}_replay", False
        )  # config-access-exempt: attribute selected at runtime from f'use_rollout_{m.name}_replay'

    @with_logs
    def _train_actor(
        self,
        rollout_id: int,
        rollout_data: RolloutBatch,
        external_data=None,
        *,
        witness_info: WitnessInfo | None,
        attempt: int,
    ) -> TrainStepOutput:
        # Create data iterator for log_probs and train.
        data_iterator, num_microbatches = get_data_iterator(self.args, self.model, rollout_data)
        num_optimizer_steps = len(num_microbatches)
        skip_actor_forward_only = self.args.skip_actor_forward_only
        if skip_actor_forward_only:
            option = "--skip-actor-forward-only"
            assert num_optimizer_steps == 1, f"{option} requires 1 optimizer step, got {num_optimizer_steps}"
            assert rollout_data.get("log_probs") is None, f"{option} requires rollout data without actor log probs"

        for m in all_replay_managers:
            if self._use_rollout_replay(m):
                attach_replay_data(
                    m,
                    args=self.args,
                    data_iterator=data_iterator,
                    num_microbatches=num_microbatches,
                    rollout_data=rollout_data,
                    output_store=self.output_store,
                    sequence_first=m is routing_replay_manager,
                    blocks=stream_blocks(m.replays),
                )

        # Rows the schedule left out of training are scored after the trained ones (--score-untrained-samples).
        num_score_only_microbatches = rollout_data.get("num_score_only_microbatches", 0)
        scored_microbatches = num_microbatches + ([num_score_only_microbatches] if num_score_only_microbatches else [])

        with inverse_timer("train_wait"), timer("train"):
            if self.args.compute_advantages_and_returns:
                if "ref" in self.weights_backuper.backup_tags:
                    self._set_replay_stage("fallthrough")
                    self._switch_model("ref")
                    rollout_data.update(
                        self._compute_log_prob(
                            data_iterator,
                            scored_microbatches,
                            rollout_id=rollout_id,
                            store_prefix="ref_",
                        )
                    )
                # Forward teacher model to get teacher_log_probs for Megatron-based OPD
                if "teacher" in self.weights_backuper.backup_tags:
                    self._set_replay_stage("fallthrough")
                    self._switch_model("teacher")
                    rollout_data.update(
                        self._compute_log_prob(
                            data_iterator,
                            scored_microbatches,
                            rollout_id=rollout_id,
                            store_prefix="teacher_",
                        )
                    )
                target_tag = self._select_old_actor_model_tag(rollout_data) if self.args.keep_old_actor else "actor"
                self._switch_model(target_tag)
                if not skip_actor_forward_only and (
                    not self.args.use_rollout_logprobs or self.args.get_mismatch_metrics
                ):
                    for m in all_replay_managers:
                        if m.enabled:
                            if self._use_rollout_replay(m):
                                m.stage = "replay_forward"
                            else:
                                m.stage = "record"
                    rollout_data.update(
                        self._compute_log_prob(
                            data_iterator,
                            scored_microbatches,
                            rollout_id=rollout_id,
                            store_prefix="",
                        )
                    )
                    for m in all_replay_managers:
                        if self._use_rollout_replay(m):
                            m.clear_all_forward()
                    # rollout log-probs are optional (a custom generate may return none)
                    if self.args.score_untrained_samples and "rollout_log_probs" in rollout_data:
                        rollout_data["train_rollout_logprob_abs_diff"] = train_rollout_logprob_abs_diffs(rollout_data)

                if self.args.use_critic:
                    if external_data is not None and get_parallel_state().is_pp_last_stage:
                        values_ref = external_data.values
                        assert values_ref is not None, (
                            "actor and critic share the same parallel topology, so the critic rank "
                            "paired with a pp-last-stage actor rank must have shipped 'values'"
                        )
                        with object_store.get_instance().get(values_ref) as shipped:
                            rollout_data["values"] = _materialize_critic_values(
                                values=shipped["values"], device=torch.cuda.current_device()
                            )
                if self._active_model_tag != "actor":
                    self._switch_model("actor")

                # Calculate adv and returns. Need to performed before training (instead of on the fly),
                # because we may need normalize the whole rollout.
                compute_advantages_and_returns(self.args, rollout_data)
                log_train_advantage_computation_event(rollout_data)

            if self.rollout_data_postprocess is not None:
                fn_args = compute_custom_function_config(self.args, self.args.rollout_data_postprocess_path)
                self.rollout_data_postprocess(fn_args)

            log_rollout_data(rollout_id, self.args, rollout_data)

            # Train
            num_rollouts = get_num_rollouts(self.args, rollout_data, num_optimizer_steps)
            self._set_replay_stage("replay_backward")
            with timer("actor_train"):
                self._log_first_train_config()
                train_step_outcome = train(
                    self.args,
                    rollout_id,
                    self.model,
                    self.optimizer,
                    self.opt_param_scheduler,
                    data_iterator,
                    num_microbatches,
                    num_rollouts,
                    witness_info=witness_info,
                    attempt=attempt,
                )

            self.prof.step(rollout_id=rollout_id)

        train_dump.save_debug_train_data(self.args, rollout_id=rollout_id, rollout_data=rollout_data)

        if train_step_outcome == TrainStepOutcome.NORMAL:
            # a discarded attempt is retried under the same rollout_id; only the applied one is reported
            train_token_reporter.report_train_tokens(self.args, rollout_id=rollout_id, rollout_data=rollout_data)
            # update the cpu actor weight to the latest model
            if self._enable_weight_backup:
                self.weights_backuper.backup("actor")
            else:
                torch.cuda.synchronize()

            # Update ref model if needed
            if (
                self.args.ref_update_interval is not None
                and (rollout_id + 1) % self.args.ref_update_interval == 0
                and "ref" in self.weights_backuper.backup_tags
            ):
                with timer("ref_model_update"):
                    if is_first_replica_megatron_main_rank():
                        logger.info(f"Updating ref model at rollout_id {rollout_id}")
                    self.weights_backuper.backup("ref")

        log_perf_data(
            rollout_id,
            self.args,
            compute_total_fwd_flops=self._fwd_tflops,
            compute_total_train_flops=self._train_tflops,
            extra_metrics=self.weight_updater.pop_metrics() if self.weight_updater is not None else {},
        )

        self._heartbeat.bump()
        return TrainStepOutput(outcome=train_step_outcome)

    def _log_first_train_config(self) -> None:
        if SNAPSHOT_TESTING_ENABLED and not self._config_snapshot_train_recorded:
            ConfigSnapshotDumper.dump(stage="train_first_step", config={"args": self.args, "role": self.role})
            self._config_snapshot_train_recorded = True

    def _publish_model_companion_info(self, *, rollout_id: int, attempt: int, result: TrainStepOutput) -> None:
        if (
            not self.args.enable_sample_ownership_checker
            or self.role != "actor"
            or result.outcome != TrainStepOutcome.NORMAL
            or not is_local_replica_megatron_main_rank()
        ):
            return

        SampleOwnershipRecorder.publish_model_companion_info(
            self.model,
            rollout_id=rollout_id,
            attempt=attempt,
            cell_index=self._cell_index,
        )

    @timer
    def save_model(self, rollout_id: int, force_sync: bool = False, save_subdir: str | None = None) -> None:
        self._heartbeat.bump()
        if self.args.debug_rollout_only:
            return

        self._finalize_pending_async_save()

        save_root = self._async_save_root = self._save_root(save_subdir)
        with _megatron_saving_into(self.args.backend, save_root):
            save(
                self.args,
                rollout_id,
                self.model,
                self.optimizer,
                self.opt_param_scheduler,
                adapter_slots=self.adapter_slots,
                schedule_first_rollout=self._schedule_first_rollout,
            )
        if not is_lora_model(self.model):
            self._unsynced_save = (save_root, rollout_id)
        if not self.args.backend.async_save:
            self._fsync_finished_save()

        if self.args.save_hf is not None and self.role == "actor":
            assert self.snapshot_publisher is not None, "HF export requires a snapshot publisher"
            save_hf_model(
                self.args,
                rollout_id,
                self.model,
                publisher=self.snapshot_publisher,
                adapter_slots=self.adapter_slots,
            )

        # Megatron's async-save finalize is collective, so every rank must call it before rank 0 runs the hook.
        if force_sync or self.args.custom_megatron_post_save_hook_path is not None:
            self._finalize_pending_async_save()

        if (x := self.args.custom_megatron_post_save_hook_path) is not None and dist.get_rank() == 0:
            from megatron.training.checkpointing import get_checkpoint_name

            from miles.utils.function_registry import load_function

            checkpoint_dir = get_checkpoint_name(save_root, rollout_id, return_base_dir=True)
            hf_checkpoint_dir = (
                self.args.save_hf.format(rollout_id=rollout_id)
                if self.args.save_hf is not None and self.role == "actor"
                else None
            )
            post_save_hook = load_function(x)
            fn_args = compute_custom_function_config(self.args, x)
            post_save_hook(fn_args, rollout_id, checkpoint_dir, hf_checkpoint_dir)

    @with_logs
    @timer
    def export_hf(self, rollout_id: int, path: str) -> None:
        """Export current weights as an HF checkpoint to ``path`` (collective).

        Uses the direct megatron->HF converters (the weight updater's machinery), so
        export coverage matches weight-sync coverage. Unlike the periodic --save-hf
        path inside save_model, failures propagate to the caller so an eval snapshot
        that failed to export can be skipped loudly.
        """
        self._heartbeat.bump()
        assert self.snapshot_publisher is not None, "HF export requires a snapshot publisher"
        save_hf_model(
            self.args,
            rollout_id,
            self.model,
            publisher=self.snapshot_publisher,
            adapter_slots=self.adapter_slots,
            path=path,
            raise_on_error=True,
        )

    def _named_actor_weights(self, *, translate_gpu_to_cpu: bool = False, include_model_companion: bool = False):
        return named_params_and_buffers(
            self.args,
            self.model,
            convert_to_global_name=self.args.megatron_to_hf_mode == "raw",
            translate_gpu_to_cpu=translate_gpu_to_cpu,
            include_model_companion=include_model_companion,
        )

    def _get_actor_weights(self, *, include_model_companion: bool = False) -> dict[str, torch.Tensor]:
        if self._weight_sync_reads_tms_backup:
            return dict(
                self._named_actor_weights(translate_gpu_to_cpu=True, include_model_companion=include_model_companion)
            )
        # use cpu backup only when weight is not live on gpu
        if self.args.colocate or self._asleep or self._active_model_tag != "actor":
            return {
                name: tensor
                for name, tensor in self.weights_backuper.get("actor").items()
                if include_model_companion or not ModelCompanionInstallationUtils.is_companion_parameter(name)
            }
        return dict(self._named_actor_weights(include_model_companion=include_model_companion))

    def _get_actor_weight_version(self) -> int:
        return ModelCompanionWeightVersionUtils.from_params(
            self._get_actor_weights(include_model_companion=True).items()
        )

    @with_logs
    @timer
    def update_weights(
        self,
        info: UpdatableEngines,
        debug_weight_update_id: str,
        rollout_id: int | None,
        export_dir: str | None = None,
    ) -> WeightUpdateOutput:
        self._heartbeat.bump()
        if self.args.debug_train_only or self.args.debug_rollout_only:
            return WeightUpdateOutput(weight_version=None, failed_cell_ids=())

        assert self.weight_updater is not None, "weight update requires a weight updater"
        with self.weight_updater.receiver_pool(info.receiver_pool):
            return self._update_receiver_weights(info, debug_weight_update_id, rollout_id, export_dir)

    def _update_receiver_weights(
        self, info: UpdatableEngines, debug_weight_update_id: str, rollout_id: int | None, export_dir: str | None
    ) -> WeightUpdateOutput:
        rollout_engines = info.rollout_engines

        process_groups_are_temporary = self.args.offload_train and self._asleep
        if process_groups_are_temporary:
            reload_process_groups()

        needs_reconnect = self.weight_updater.conn_status.needs_reconnect(info.snapshot_cell_id_to_hashes)
        if needs_reconnect:
            # Connection setup also allocates CUDA tensors (e.g. NCCL object
            # collectives). Do not reuse unmapped, offloaded allocator blocks.
            with torch_memory_saver.disable() if self.args.offload_train else nullcontext():
                self.weight_updater.reconnect(info)

        if self.args.debug_skip_weight_update:
            if dist.get_rank() == 0:
                logger.warning("Skipping actor-to-rollout weight update because " "--debug-skip-weight-update is set.")
            if self.args.rematerialize_param_from_master_weight:
                torch_memory_saver.pause(tag="param_buffer")
            if process_groups_are_temporary:
                destroy_process_groups()
            return WeightUpdateOutput(weight_version=None, failed_cell_ids=())

        with torch_memory_saver.disable() if self.args.offload_train else nullcontext():
            print_memory("before update_weights")
            weight_version = self._get_actor_weight_version()
            with fault_hook_controller.with_context(
                FaultHookContext(
                    rollout_id=rollout_id,
                    weight_version=weight_version,
                    debug_weight_update_id=debug_weight_update_id,
                    snapshot_cell_id_to_hashes=info.snapshot_cell_id_to_hashes,
                )
            ):
                self.weight_updater.update_weights(
                    weight_version=weight_version,
                    export_dir=export_dir,
                    kv_offloaded_cell_ids=info.kv_offloaded_cell_ids,
                )
            print_memory("after update_weights")

            cell_updaters = self.weight_updater.protocol.cell_updaters_of_cell_id
            failed_cells, updated_cells = partition(cell_updaters.items(), lambda kv: not kv[1].is_errored)
            updated_cell_ids = tuple(cell_id for cell_id, _ in updated_cells)
            failed_cell_ids = tuple(cell_id for cell_id, _ in failed_cells)

            updated_engines = [
                e for e, c in zip(rollout_engines, info.engine_cell_ids, strict=True) if c in updated_cell_ids
            ]
            if self.args.ci_test and not is_lora_enabled(self.args):
                self.weight_updater.verify_engine_version(updated_engines, weight_version=weight_version)

            if info.receiver_pool == "rollout" and self.args.keep_old_actor:
                logger.info("updating model queue: rollout_actor -> old_actor, actor -> rollout_actor")
                # Queue-style update: rollout_actor params -> old_actor, actor params -> rollout_actor
                # First copy rollout_actor to old_actor
                self.weights_backuper.copy(src_tag="rollout_actor", dst_tag="old_actor")
                # Then copy current actor to rollout_actor
                self.weights_backuper.backup("rollout_actor")
                self._rotate_old_actor_weight_versions(weight_version)

        if self.args.rematerialize_param_from_master_weight:
            torch_memory_saver.pause(tag="param_buffer")
        if process_groups_are_temporary:
            destroy_process_groups()

        return WeightUpdateOutput(weight_version=weight_version, failed_cell_ids=failed_cell_ids)

    @with_logs
    def load_other_checkpoint(self, model_tag: str, path: str) -> None:
        ckpt_step = self.args.backend.ckpt_step
        if model_tag == "ref":
            ckpt_step = self.args.ref_ckpt_step
        elif model_tag == "teacher":
            ckpt_step = self.args.opd_teacher_ckpt_step

        with self.args.backend.mutable(), inplace_modify_args(
            self.args.backend,
            dict(load=path, no_load_optim=True, no_load_rng=True, finetune=True, ckpt_step=ckpt_step),
        ):
            load_checkpoint(
                self.model,
                None,
                None,
                checkpointing_context={},
                args=self.args,
                skip_load_to_model_and_opt=False,
            )

        self.weights_backuper.backup(model_tag)
        self._active_model_tag = model_tag

    @with_logs
    def send_ckpt(self, dst_rank: int) -> None:
        # These states are not handled
        assert not self.args.keep_old_actor
        assert self._last_rollout_id is not None, "healing before the first train step is unsupported"

        _send_ckpt(
            args=self.args,
            indep_dp=get_parallel_state().indep_dp,
            model=self.model,
            optimizer=self.optimizer,
            opt_param_scheduler=self.opt_param_scheduler,
            iteration=self._last_rollout_id,
            dst_rank=dst_rank,
        )

    @with_logs
    def reconfigure_indep_dp(self, indep_dp_info: IndepDPInfo, indep_dp_store_addr: str | None) -> None:
        reconfigure_indep_dp_group(
            parallel_state=get_parallel_state(),
            store_addr=indep_dp_store_addr,
            indep_dp_info=indep_dp_info,
            megatron_rank=dist.get_rank(),
            megatron_world_size=dist.get_world_size(),
        )
        if self.weight_updater is not None:
            self.weight_updater.mark_trainer_stale()


def _extract_batch_weight_versions(rollout_data: RolloutBatch) -> set[int]:
    raw_weight_versions = rollout_data.get("weight_versions")
    if not raw_weight_versions:
        return set()
    versions: set[int] = set()
    for sample_calls in raw_weight_versions:
        for raw_call in sample_calls:
            call = (
                raw_call if isinstance(raw_call, WeightVersionsPerCall) else WeightVersionsPerCall.from_dict(raw_call)
            )
            versions.update(compute_numeric_versions_of_spans(call.spans))
    return versions


def _materialize_critic_values(
    values: list[list[float] | torch.Tensor], device: torch.device | int
) -> list[torch.Tensor]:
    return [torch.as_tensor(value, dtype=torch.float32, device=device).clone() for value in values]


@contextmanager
def _megatron_saving_into(backend_args, save_root: str):
    """Megatron reads its save directory from its global args, which are ``backend_args``; point them at
    ``save_root`` for one save, or for the finalize step of an async save into it."""
    previous_save = backend_args.save
    with backend_args.mutable():
        backend_args.save = save_root
    try:
        yield
    finally:
        with backend_args.mutable():
            backend_args.save = previous_save
