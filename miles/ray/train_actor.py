import abc
import functools
import logging
import os
import random
from collections.abc import Callable
from dataclasses import dataclass
from datetime import timedelta
from typing import TYPE_CHECKING, Literal

import torch
import torch.distributed as dist

import miles.utils.eval_config
from miles.backends.megatron_utils.checkpoint_request import MegatronCkptLoadConfig
from miles.backends.training_utils.data.token_space_media_process import (
    RolloutEngineProcessorArgs,
    TrainerProcessor,
    build_trainer_processor,
)
from miles.backends.training_utils.types import TrainStepOutput
from miles.backends.training_utils.weight_update.protocol import (
    get_weight_transfer_protocol_class,
    resolve_weight_transfer_protocol_args,
)
from miles.backends.training_utils.weight_update.weights_export import WeightsExport
from miles.platforms import current_platform
from miles.ray.rollout.inference_controller import UpdatableEngines
from miles.utils import object_store, observers
from miles.utils.args.runtime import TrainerConfig
from miles.utils.audit_utils.config_snapshot.enabled import SNAPSHOT_TESTING_ENABLED
from miles.utils.audit_utils.process_identity import TrainProcessIdentity
from miles.utils.audit_utils.witness.allocator import WitnessInfo
from miles.utils.distributed_utils import init_gloo_group, one_rank_per_node_at_a_time
from miles.utils.dp_schedule import TrainParallelConfig
from miles.utils.flops_utils import ModelFlops, model_flops_from_hf_config
from miles.utils.ft_utils.heartbeat_utils import HeartbeatStatus, SimpleHeartbeat
from miles.utils.ft_utils.indep_dp import IndepDPInfo
from miles.utils.hf_utils.config import load_hf_config
from miles.utils.init_once import InitOnce, init_once
from miles.utils.logging_utils import configure_logger, rebind_env_reporting
from miles.utils.memory_utils import clear_memory, print_memory
from miles.utils.misc import NodeProbeMixin, get_current_node_ip, get_free_port, to_local_gpu_id
from miles.utils.object_store import StoreObjectRef
from miles.utils.output_store.config import trainer_output_store
from miles.utils.port_range import service_port_range
from miles.utils.processing_utils import load_processor, load_tokenizer
from miles.utils.test_utils.det_process_group import DET_NCCL_BACKEND_NAME, register_det_nccl_backend
from miles.utils.test_utils.fault_injector.controller import FaultHookCommand, fault_hook_controller
from miles.utils.test_utils.fault_injector.models import FaultHookRecord
from miles.utils.workers.env_vars import CELL_INDEX_ENV_VAR
from miles.utils.workers.rpc.common.metadata import rpc
from miles.utils.workers.rpc.common.wire_types import Pickled
from miles.utils.workers.serving.utils import override_env
from miles.utils.workers.serving.worker_identity import read_worker_in_pod_index

if TYPE_CHECKING:
    from radix_transfer_plugins import OutputStore

    from miles.backends.training_utils.weight_update.updater import WeightUpdater

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class WeightUpdateOutput:
    weight_version: int | None
    failed_cell_ids: tuple[str, ...]
    debug_trainer_load_state_timestamp: float | None = None
    debug_weight_update_id: str | None = None
    published_receipt: object | None = None
    pending_weight_update: bool = False

    @classmethod
    def merge(cls, outputs: list["WeightUpdateOutput"]) -> "WeightUpdateOutput":
        if not outputs:
            return cls(weight_version=None, failed_cell_ids=())
        weight_versions = {output.weight_version for output in outputs if output.weight_version is not None}
        assert len(weight_versions) <= 1, f"trainer cells disagree on the weight version: {weight_versions}"
        failed_cell_ids = [cell_id for output in outputs for cell_id in output.failed_cell_ids]
        assert len(failed_cell_ids) == len(
            set(failed_cell_ids)
        ), f"a cell failed under more than one trainer cell: {failed_cell_ids}"
        assert not any(
            output.pending_weight_update for output in outputs
        ), "cannot merge pending background weight updates across trainer cells"
        [weight_version] = weight_versions or {None}
        published_receipt = (
            outputs[0].published_receipt
            if outputs[0].published_receipt is not None
            and all(output.published_receipt == outputs[0].published_receipt for output in outputs[1:])
            else None
        )
        return cls(
            weight_version=weight_version,
            failed_cell_ids=tuple(failed_cell_ids),
            published_receipt=published_receipt,
        )


def _held_gpu_ids(gpu_ids: list[int]) -> list[int]:
    # a train rank in a Kubernetes pod runs outside any Ray worker, on the pod GPU of its index
    if CELL_INDEX_ENV_VAR in os.environ:
        return [read_worker_in_pod_index(os.environ)]
    return list(gpu_ids)


def get_local_gpu_id(gpu_ids: list[int]) -> int:
    if CELL_INDEX_ENV_VAR in os.environ:
        return read_worker_in_pod_index(os.environ)
    return to_local_gpu_id(gpu_ids[0])


def _get_nvml_pci_bus_id(device: int) -> str:
    props = torch.cuda.get_device_properties(device)
    # NVML's canonical nvmlPciInfo_t.busId form: 8-hex-digit domain, uppercase, function 0
    return f"{props.pci_domain_id:08X}:{props.pci_bus_id:02X}:{props.pci_device_id:02X}.0"


class TrainRayActor(NodeProbeMixin):
    # The trainer's token-space processor, built once in load_hf_assets when --multimodal-token-space-processing is on.
    token_space_processor: TrainerProcessor | None = None
    # This worker's client of the SGLang output store; set in __init__ with --use-output-store.
    output_store: "OutputStore | None" = None
    # built by a backend that pushes weights to rollout engines
    weight_updater: "WeightUpdater | None" = None

    def __init__(
        self,
        *,
        args,
        world_size: int,
        rank: int,
        role: Literal["actor", "critic"],
        cell_index: int,
        gpu_ids: list[int],
    ):
        self._init_once = InitOnce(type(self).__name__)

        self.args = args
        self._heartbeat = SimpleHeartbeat()
        self._world_size = world_size
        self._rank = rank
        if SNAPSHOT_TESTING_ENABLED:
            self._config_snapshot_train_recorded = False

        os.environ["WORLD_SIZE"] = str(self._world_size)
        os.environ["RANK"] = str(self._rank)
        os.environ["LOCAL_RANK"] = str(get_local_gpu_id(gpu_ids))
        # At construction, not in init(): a protocol that shares devices with an engine must join before discovery.
        get_weight_transfer_protocol_class(args).before_distributed_init(
            resolve_weight_transfer_protocol_args(args), job_rank=self._rank, job_size=self._world_size
        )

        configure_logger(
            args,
            source=TrainProcessIdentity(
                component=role,
                model_id=args.trainer_model_id,
                cell_index=cell_index,
                rank_within_cell=rank,
            ),
        )

        object_store.init_instance(args)
        self.output_store = trainer_output_store(args)
        observers.start_process("train", rank=rank, gpus=lambda: _held_gpu_ids(gpu_ids))

    @functools.cached_property
    def _model_flops(self) -> ModelFlops | None:
        """The FLOPs model of the trained HF config, for MFU; None when the config cannot be sized."""
        try:
            return model_flops_from_hf_config(self.hf_config)
        except Exception as e:
            logger.warning(f"MFU will not be reported, the HF config could not be sized: {e!r}")
            return None

    @property
    def _trains_indexers(self) -> bool:
        return False

    @property
    def _fwd_tflops(self) -> Callable[[list[int]], float] | None:
        """Per-GPU forward TFLOPs of a list of sequence lengths."""
        model_flops = self._model_flops
        if model_flops is None:
            return None
        return lambda seq_lens: model_flops.fwd_flops(seq_lens) / dist.get_world_size() / 1e12

    @property
    def _train_tflops(self) -> Callable[[list[int]], float] | None:
        """Per-GPU forward-plus-backward TFLOPs of a list of sequence lengths."""
        model_flops = self._model_flops
        if model_flops is None:
            return None
        trains_indexers = model_flops.has_indexers and self._trains_indexers
        return lambda seq_lens: model_flops.train_flops(seq_lens, trains_indexers) / dist.get_world_size() / 1e12

    def load_hf_assets(self, *, with_processor: bool = False) -> None:
        # A hub id downloads into a cache that may be shared across nodes, so it keeps one global turn per rank.
        # A local directory usually downloads nothing (an `auto_map` naming another hub repo still does), so only
        # ranks on one node, which share its Hugging Face modules cache, take turns.
        with one_rank_per_node_at_a_time(per_node=os.path.isdir(self.args.hf_checkpoint)):
            self.hf_config = load_hf_config(self.args.hf_checkpoint)
            self.tokenizer = load_tokenizer(
                self.args.hf_checkpoint, chat_template_path=self.args.chat_template_path, trust_remote_code=True
            )
            if with_processor and hasattr(
                self.hf_config, "vision_config"
            ):  # config-access-exempt: HF text-only configurations omit vision_config
                self.processor = load_processor(self.args.hf_checkpoint, trust_remote_code=True)
        # Built once per rank: it carries the processor clones and I/O threads every rebuild shares.
        self.token_space_processor = (
            build_trainer_processor(
                RolloutEngineProcessorArgs.from_sglang_config(self.args.sglang, hf_checkpoint=self.args.hf_checkpoint),
                mm_processor_worker_num=self.args.trainer_mm_processor_worker_num,
                mm_io_worker_num=self.args.trainer_mm_io_worker_num,
                device=current_platform.current_device(),
            )
            if self.args.multimodal_token_space_processing
            else None
        )

    def propose_master_addr_and_port(self) -> tuple[str, int]:
        low, high = service_port_range()
        start_port = random.randint(low, min(low + 1000, high))
        return get_current_node_ip(), get_free_port(start_port=start_port, port_range=(low, high))

    def configure_master_addr_and_port(self, *, master_addr: str, master_port: int) -> None:
        os.environ["MASTER_ADDR"] = master_addr
        os.environ["MASTER_PORT"] = str(master_port)

    # TODO mv the args into ctor
    @abc.abstractmethod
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
        raise NotImplementedError

    @init_once
    def _init_common(
        self, args: TrainerConfig, role: str, with_ref: bool = False, with_opd_teacher: bool = False
    ) -> None:
        assert isinstance(args, TrainerConfig)
        self.args = args
        self.role = role
        self.with_ref = with_ref
        self.with_opd_teacher = with_opd_teacher

        torch.serialization.add_safe_globals([miles.utils.eval_config.EvalDatasetConfig])

        current_platform.bind_device_before_process_group(int(os.environ.get("LOCAL_RANK", 0)))

        backend = args.backend.distributed_backend or current_platform.dist_backend
        if args.debug_deterministic_collective:
            register_det_nccl_backend()
            assert backend == DET_NCCL_BACKEND_NAME
            logger.info("Deterministic collectives: training world uses the det_nccl backend")

        # FSDP2's CPU offload steps the optimizer on host tensors, which needs a CPU backend alongside the device's
        if (
            args.train_backend in ("fsdp", "torchtitan")
            and args.backend.optimizer_cpu_offload
            and args.backend.fsdp_cpu_backend
        ):
            backend = f"cpu:{args.backend.fsdp_cpu_backend},{current_platform.device_type}:{backend}"
            logger.info(f"FSDP CPU offload enabled, using hybrid backend: {backend}")

        with override_env({"TORCH_NCCL_DUMP_ON_TIMEOUT": "0"} if args.indep_dp else {}):
            dist.init_process_group(
                backend=backend,
                timeout=timedelta(minutes=args.backend.distributed_timeout_minutes),
            )
        current_platform.bind_device_after_process_group()
        init_gloo_group()

        with args.backend.mutable():
            args.backend.rank = dist.get_rank()
            args.backend.world_size = dist.get_world_size()
        rebind_env_reporting(args)

        try:
            if not current_platform.nvml_numa_affinity:
                logger.info(f"{current_platform.device_type} trainer: no NVML device to bind NUMA affinity to")
            elif torch.version.hip is not None:
                logger.info("Detected ROCm/HIP environment, skipping NUMA affinity setup")
                # will find the coresponding API to implement ROCm version as below
            else:
                import pynvml

                pynvml.nvmlInit()

                # NVML indexes GPUs physically and ignores CUDA_VISIBLE_DEVICES, so resolve the device this
                # process bound above by its PCI bus id rather than by a rank-derived index.
                device = torch.cuda.current_device()
                bus_id = _get_nvml_pci_bus_id(device)
                handle = pynvml.nvmlDeviceGetHandleByPciBusId(bus_id)
                nvml_index = pynvml.nvmlDeviceGetIndex(handle)
                pynvml.nvmlDeviceSetCpuAffinity(handle)

                logger.info(f"Set NUMA affinity for cuda:{device} (NVML index {nvml_index}, PCI bus id {bus_id})")
                pynvml.nvmlShutdown()

        except ImportError:
            logger.info("Warning: pynvml not available, skipping NUMA affinity setup")
        except Exception as e:
            logger.info(f"Warning: Failed to set NUMA affinity: {e}")

        self._heartbeat.bump()

    def _check_reference_survives_resume(self, start_rollout_id: int) -> None:
        """Refuse a resume past a --ref-update-interval refresh: that reference lives only in memory, and startup
        rebuilds it from --ref-load, so the KL anchor would silently differ from an uninterrupted run."""
        if not self.with_ref:
            return
        interval = self.args.ref_update_interval
        if interval is not None and start_rollout_id >= interval:
            raise ValueError(
                f"Cannot resume at rollout {start_rollout_id} with --ref-update-interval {interval}: the reference "
                "was refreshed from the actor before this rollout, no checkpoint holds it, and it would be rebuilt "
                "from --ref-load"
            )

    def is_initialized(self) -> bool:
        return self._init_once.is_initialized()

    def load_state(self, ckpt_load_config: MegatronCkptLoadConfig | None) -> int:
        raise NotImplementedError(f"{type(self).__name__} cannot reload its state without restarting")

    @rpc(concurrency_group="heartbeat_status")
    def get_heartbeat_status(self) -> HeartbeatStatus:
        return self._heartbeat.status()

    @rpc(concurrency_group="fault_injector")
    def control_fault_hook(self, command: FaultHookCommand) -> FaultHookRecord:
        return fault_hook_controller.apply(command)

    @rpc(concurrency_group="kill_self")
    def kill_self(self) -> None:
        os._exit(1)

    def clear_memory(self) -> None:
        print_memory("before TrainRayActor.clear_memory")
        clear_memory()
        print_memory("after TrainRayActor.clear_memory")

    @abc.abstractmethod
    def sleep(self) -> None:
        raise NotImplementedError

    @abc.abstractmethod
    def wake_up(self) -> None:
        raise NotImplementedError

    @abc.abstractmethod
    def train(
        self,
        rollout_id: int,
        rollout_data_ref: StoreObjectRef | list[StoreObjectRef],
        witness_info: WitnessInfo | None = None,
        attempt: int = 0,
        external_data: TrainStepOutput | None = None,
    ) -> TrainStepOutput:
        raise NotImplementedError

    @abc.abstractmethod
    def save_model(self, rollout_id: int, force_sync: bool = False, save_subdir: str | None = None) -> None:
        """Save this trainer's state for ``rollout_id`` into its save root, or into ``<save root>/<save_subdir>``."""
        raise NotImplementedError

    def _save_root(self, save_subdir: str | None) -> str:
        save = self.args.backend.save
        return save if save_subdir is None else os.path.join(save, save_subdir)

    def finalize_save(self, wait: bool = False) -> bool:
        """Finish the pending checkpoint save; False while it is still being written. Collective on every rank."""
        return True

    def export_hf(self, rollout_id: int, path: str) -> None:
        """Export current weights as an HF checkpoint to ``path`` (eval snapshots)."""
        raise NotImplementedError(f"{type(self).__name__} does not support HF export")

    @abc.abstractmethod
    def update_weights(
        self,
        info: UpdatableEngines,
        debug_weight_update_id: str,
        rollout_id: int | None,
        export_dir: str | None = None,
    ) -> WeightUpdateOutput:
        """Push the weights to the rollout engines; with ``export_dir``, also write them there as an HF checkpoint
        in the background (finalize_weights_export)."""
        raise NotImplementedError

    def finalize_weights_export(self, export_dir: str, *, wait: bool = False) -> WeightsExport | None:
        """This rank's share of the weights export into ``export_dir``; None when it did not run here."""
        if self.weight_updater is None:
            return None
        return self.weight_updater.finalize_weights_export(export_dir, wait=wait)

    def wait_pending_weight_update(self) -> None:
        """Block until any background weight transfer settles and surface its errors."""
        if self.weight_updater is not None:
            self.weight_updater.wait_pending_sync()

    @abc.abstractmethod
    def _get_parallel_config(self):
        raise NotImplementedError

    def get_train_parallel_config(self) -> TrainParallelConfig | None:
        return self.train_parallel_config
