import logging
import os
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.distributed as dist
from huggingface_hub import snapshot_download

from miles.backends.megatron_utils.checkpoint_request import MegatronCkptLoadConfig
from miles.backends.torchtitan_utils import compat
from miles.backends.torchtitan_utils.args_namespace import TorchtitanArgsNamespace
from miles.backends.torchtitan_utils.compile_warmup import warmup_shard
from miles.backends.torchtitan_utils.config import build_trainer_config
from miles.backends.torchtitan_utils.hf_weight_iterator import TitanHfWeightIterator
from miles.backends.torchtitan_utils.lora_checkpoint import TorchtitanLoraCheckpoint
from miles.backends.torchtitan_utils.optimizer_state_on_disk import setup_adam_state_on_disk
from miles.backends.torchtitan_utils.parallel import create_titan_parallel_state, parallelism_context_from_config
from miles.backends.torchtitan_utils.routing_replay import install as install_routing_replay
from miles.backends.torchtitan_utils.routing_replay import router_top_k
from miles.backends.torchtitan_utils.trainer import TitanTrainer
from miles.backends.training_utils.checkpoint.adapter.adapter_dir import read_training_state
from miles.backends.training_utils.checkpoint.pending_save import PendingSave
from miles.backends.training_utils.loss.hub.response_layout import response_layout_type
from miles.backends.training_utils.parallel import get_parallel_state, set_parallel_state
from miles.backends.training_utils.replay.routing_replay import enable as enable_routing_replay
from miles.backends.training_utils.torch_native.actor import TorchNativeTrainRayActor
from miles.backends.training_utils.torch_native.step_runner import StepRunner
from miles.platforms import current_platform
from miles.utils.args.runtime import TrainerConfig
from miles.utils.context_utils import with_defer
from miles.utils.disk_backed_tensor import optimizer_state_dir_root
from miles.utils.distributed_utils import get_gloo_group, one_rank_per_node_at_a_time, raise_if_any_rank_failed
from miles.utils.ft_utils.indep_dp import IndepDPInfo
from miles.utils.lora.utils import is_lora_enabled
from miles.utils.memory_utils import clear_memory, print_memory
from miles.utils.profile_utils import TrainProfiler
from miles.utils.timer import Timer
from miles.utils.tracking_utils.tracking import init_tracking
from miles.utils.workers.rpc.common.wire_types import Pickled

logger = logging.getLogger(__name__)


def _steps_per_rollout(args: TrainerConfig) -> int:
    return max(args.rollout_batch_size * args.n_samples_per_prompt // args.global_batch_size, 1)


class TorchtitanTrainRayActor(TorchNativeTrainRayActor):
    backend_name = "torchtitan"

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
    ) -> int | None:  # type: ignore[override]
        assert ckpt_load_config is None, "torchtitan backend does not support checkpoint healing"
        assert isinstance(args.backend, TorchtitanArgsNamespace)
        compat.install()
        super()._init_common(args, role, with_ref, with_opd_teacher=with_opd_teacher)
        assert indep_dp_info.quorum_id == 0
        assert indep_dp_store_addr is None

        assert recv_ckpt_src_rank is None, "torchtitan backend does not support checkpoint healing"
        assert not with_opd_teacher, "torchtitan backend does not support on-policy distillation yet"

        if args.hf_checkpoint_revision is not None:
            # Even on resume the HF iterator reads shard dtypes. Rollout-only debug just builds the config.
            error = None
            with one_rank_per_node_at_a_time(per_node=False):
                try:
                    snapshot = snapshot_download(
                        args.hf_checkpoint,
                        revision=args.hf_checkpoint_revision,
                        allow_patterns=["*.json", "*.py"] if args.debug_rollout_only else None,
                    )
                    if not args.debug_rollout_only and not any(Path(snapshot).glob("*.safetensors")):
                        raise FileNotFoundError(
                            f"No TorchTitan weights in {snapshot}. Cache the complete HF snapshot."
                        )
                    args = args.model_copy(update={"hf_checkpoint": snapshot, "hf_checkpoint_revision": None})
                except Exception as exc:
                    # Finish every turn's barrier before propagating a node-local download failure.
                    error = exc
            raise_if_any_rank_failed(error, context="TorchTitan Hub snapshot")
            self.args = args

        config = build_trainer_config(
            args,
            hf_assets_path=args.hf_checkpoint,
            lr_total_steps=args.num_rollout * _steps_per_rollout(args),
            dump_subdir="actor",
            with_lora=is_lora_enabled(args),
        )

        enable_routing_replay(args)

        if args.debug_rollout_only:
            set_parallel_state(
                create_titan_parallel_state(
                    parallelism_context_from_config(config.parallelism, output_dir=config.output_dir)
                )
            )
            return 0

        self.prof = TrainProfiler(args)
        self.load_hf_assets()

        self.trainer = TitanTrainer(config)
        self.model_parts = self.trainer.model_parts
        self.optimizers = self.trainer.optimizers.optimizers
        self.align_token_side_channel = self.trainer.align_token_side_channel
        # a layout that scores each CP rank's own logit rows needs no [T, V] gather
        self._gather_cp_logits = not response_layout_type(args).scores_logit_row_shards
        self.trainer.configure_loss_reduction(gather_cp_logits=self._gather_cp_logits)
        # actor train and actor log-probs differ in grad mode; the frozen ref model differs in requires_grad
        actor_passes = 1 if args.skip_actor_forward_only else 2
        self.trainer.configure_fixed_shape_compile(num_passes=actor_passes + int(with_ref))
        set_parallel_state(
            create_titan_parallel_state(self.trainer.parallelism, is_pp_last_stage=self.trainer.has_last_stage())
        )
        install_routing_replay(self.trainer.model_parts)

        # torchtitan shards sequences inside the model, so CP peers hold the same rollout data
        cp_mesh = self.trainer.parallelism.get_optional_mesh("cp")
        cp_rank0 = cp_mesh is None or dist.get_rank(cp_mesh.get_group()) == 0
        self.dumps_train_data = cp_rank0
        if args.true_on_policy_mode:
            from miles.backends.torchtitan_utils import true_on_policy

            # the trainer pads each microbatch's tail, which is one more sequence
            self.max_samples_per_microbatch = true_on_policy.MAX_SEQUENCES - 1
        if cp_rank0 and get_parallel_state().is_metrics_rank:
            init_tracking(args, primary=False)

        _load_initial_checkpoint(self.trainer.engine, load=args.backend.load)
        iteration = None
        # only saves and --lora-adapter-path use it, and building it probes the layout collectively
        if is_lora_enabled(args) and (args.backend.save is not None or args.lora_adapter_path is not None):
            self._lora_checkpoint = TorchtitanLoraCheckpoint(self.trainer, args, _steps_per_rollout(args))
            if args.lora_adapter_path is not None:
                iteration = self._lora_checkpoint.restore()
        # after the restore, which may set the step
        start_rollout_id = self.trainer.step // _steps_per_rollout(args) if iteration is None else iteration + 1
        # after the restore: setup keeps the moments it wrote
        if args.stream_optimizer_state_to_disk:
            setup_adam_state_on_disk(self.optimizers, state_dir_root=optimizer_state_dir_root(args))

        if with_ref:
            self.ref_runner = self._build_ref_runner(args)

        self.weight_updater = self._build_weight_updater(self.trainer, TitanHfWeightIterator.build)

        if args.compile_warmup:
            self._compile_warmup()

        clear_memory()
        if args.offload_train:
            self.sleep()
        start_rollout_id = args.start_rollout_id if args.start_rollout_id is not None else start_rollout_id
        self._restore_published_weight_version(start_rollout_id)
        self.prof.on_init_end()
        return start_rollout_id

    def _move_train_state(self, *, to_host: bool) -> None:
        if not self.args.backend.optimizer_cpu_offload:
            super()._move_train_state(to_host=to_host)
            return
        # the training state already lives on the host; moving it would pull it all onto the GPU on wake
        where = "host" if to_host else "device"
        print_memory(f"before releasing the GPU cache for {where}")
        clear_memory()
        dist.barrier(group=get_gloo_group())
        print_memory(f"after releasing the GPU cache for {where}")

    def _compile_warmup(self) -> None:
        """Compile the first step's programs on a synthetic batch, before the engines are up."""
        start = time.monotonic()
        num_samples = self.args.backend.global_batch_size // get_parallel_state().effective_dp.size
        # the engine's rows: a stream per decoder layer (as rollout decodes them), top-k wide
        routed_experts_shape = (
            (self.args.backend.num_layers, router_top_k(self.model_parts))
            if self.args.use_rollout_routing_replay
            else None
        )
        self._compile_warmup_passes(warmup_shard(num_samples, routed_experts_shape=routed_experts_shape))
        logger.info(f"Compiled the first step's programs in {time.monotonic() - start:.1f} s")

    def _step_runner(self):
        return self.trainer.step_runner()

    def _build_ref_runner(self, args: TrainerConfig) -> StepRunner:
        if not args.ref_load:
            raise ValueError("--ref-load is required to build a torchtitan reference model")
        ref_config = build_trainer_config(args, hf_assets_path=args.ref_load, lr_total_steps=1, dump_subdir="ref")
        ref_trainer = TitanTrainer(ref_config, parallelism=self.trainer.parallelism)
        ref_trainer.configure_loss_reduction(gather_cp_logits=self._gather_cp_logits)
        ref_trainer.engine.load_checkpoint()
        for part in ref_trainer.model_parts:
            part.eval()
            part.requires_grad_(False)
            part.cpu()
        torch.accelerator.empty_cache()
        self._ref_parts = ref_trainer.model_parts
        logger.info(f"Built a torchtitan reference trainer from {args.ref_load}; it lives on the host between passes")
        return ref_trainer.step_runner()

    @contextmanager
    def _ref_context(self):
        for part in self._ref_parts:
            part.to(current_platform.current_device())
        try:
            yield
        finally:
            for part in self._ref_parts:
                part.cpu()
            torch.accelerator.empty_cache()

    def _restore_published_weight_version(self, start_rollout_id: int) -> None:
        # the rollout side resumes from the adapter's save, which --load may not be
        training_state = (
            None if self.args.lora_adapter_path is None else read_training_state(self.args.lora_adapter_path)
        )
        # adapters saved before the version was recorded lack it
        if (
            training_state is not None
            and "weight_version" in training_state
            and training_state["iteration"] == start_rollout_id - 1
        ):
            self._published_weight_version = training_state["weight_version"]
            return
        super()._restore_published_weight_version(start_rollout_id)

    def _save_checkpoint(self, rollout_id: int, *, save_root: str) -> PendingSave | None:
        if is_lora_enabled(self.args):
            self._lora_checkpoint.save(rollout_id, save_root=save_root, weight_version=self._published_weight_version)
            return None
        checkpointer = self.trainer.engine.checkpointer
        # save_root holds the layout --save would: <root>/torchtitan/<role>/checkpoint/step-N
        folder = os.path.join(save_root, os.path.relpath(checkpointer.folder, self.args.backend.save))
        with _checkpointer_folder(checkpointer, folder):
            self.trainer.engine.save_checkpoint(last_step=not self.args.backend.async_save)
        if checkpointer.save_future is None:
            return None
        # else torchtitan's next save re-raises a failure finalize_save already reported
        future, checkpointer.save_future = checkpointer.save_future, None
        return PendingSave(futures=[future], publish=lambda: None)


def _load_initial_checkpoint(engine, *, load: str | None) -> None:
    if load is None:
        engine.load_checkpoint()
        return
    # empty folder: torchtitan loads the step --load names, not the newest step under --save
    with tempfile.TemporaryDirectory() as empty_folder, _checkpointer_folder(engine.checkpointer, empty_folder):
        engine.load_checkpoint()


@contextmanager
def _checkpointer_folder(checkpointer, folder: str):
    """torchtitan's checkpointer reads ``folder`` when a load picks its step and when a save starts (an async write
    keeps the directory it started with)."""
    previous, checkpointer.folder = checkpointer.folder, folder
    try:
        yield
    finally:
        checkpointer.folder = previous
