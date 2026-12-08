import abc
import functools
import logging
import os
import random
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import ray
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
from miles.platforms import current_platform, tpu_shared_slice
from miles.ray.rollout.inference_controller import UpdatableEngines
from miles.utils import object_store, observers
from miles.utils.args.configs.train import parse_train_env_vars
from miles.utils.args.runtime import TrainerConfig
from miles.utils.audit_utils.config_snapshot.enabled import SNAPSHOT_TESTING_ENABLED
from miles.utils.audit_utils.process_identity import TrainProcessIdentity
from miles.utils.audit_utils.witness.allocator import WitnessInfo
from miles.utils.distributed_utils import init_gloo_group, one_rank_at_a_time
from miles.utils.dp_schedule import TrainParallelConfig
from miles.utils.flops_utils import ModelFlops, model_flops_from_hf_config
from miles.utils.ft_utils.heartbeat_utils import HeartbeatStatus, SimpleHeartbeat
from miles.utils.ft_utils.indep_dp import IndepDPInfo
from miles.utils.hf_utils.config import load_hf_config
from miles.utils.init_once import InitOnce, init_once
from miles.utils.logging_utils import configure_logger, rebind_env_reporting
from miles.utils.memory_utils import clear_memory, print_memory
from miles.utils.misc import NodeProbeMixin, get_current_node_ip, get_free_port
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

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class WeightUpdateOutput:
    weight_version: int | None
    failed_cell_ids: tuple[str, ...]
    debug_trainer_load_state_timestamp: float | None = None
    debug_weight_update_id: str | None = None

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
        [weight_version] = weight_versions or {None}
        return cls(weight_version=weight_version, failed_cell_ids=tuple(failed_cell_ids))


def _held_gpu_ids() -> list[int]:
    # a train rank in a Kubernetes pod runs outside any Ray worker, on the pod GPU of its index
    if CELL_INDEX_ENV_VAR in os.environ:
        return [read_worker_in_pod_index(os.environ)]
    return ray.get_gpu_ids()


def get_local_gpu_id():
    if CELL_INDEX_ENV_VAR in os.environ:
        return read_worker_in_pod_index(os.environ)

    cvd = os.environ.get("CUDA_VISIBLE_DEVICES") or os.environ.get("HIP_VISIBLE_DEVICES")
    if not cvd:
        return ray.get_gpu_ids()[0]
    else:
        return cvd.split(",").index(str(ray.get_gpu_ids()[0]))


def _get_nvml_pci_bus_id(device: int) -> str:
    props = torch.cuda.get_device_properties(device)
    # NVML's canonical nvmlPciInfo_t.busId form: 8-hex-digit domain, uppercase, function 0
    return f"{props.pci_domain_id:08X}:{props.pci_bus_id:02X}:{props.pci_device_id:02X}.0"


_MAX_AUTO_TRAINER_CPU_THREADS = 48
_DEFAULT_CGROUP_ROOT = Path("/sys/fs/cgroup")


def _affinity_host_cpus() -> int:
    try:
        count = len(os.sched_getaffinity(0))
        if count > 0:
            return count
    except (AttributeError, OSError):
        pass
    return os.cpu_count() or 1


def _cgroup_cpu_quota(cgroup_root: Path | None = None) -> int | None:
    root = _DEFAULT_CGROUP_ROOT if cgroup_root is None else cgroup_root
    # cgroup v2: "<max> <period>" (e.g. "1600000 100000" -> 16, "max 100000" -> unlimited).
    try:
        parts = (root / "cpu.max").read_text().split()
        if len(parts) >= 2:
            if parts[0] == "max":
                return None
            quota, period = int(parts[0]), int(parts[1])
            if quota > 0 and period > 0:
                return max(1, quota // period)
            return None
    except (OSError, ValueError):
        pass

    # cgroup v1 fallback: cpu.cfs_quota_us / cpu.cfs_period_us (-1 means unlimited).
    try:
        quota = int((root / "cpu" / "cpu.cfs_quota_us").read_text().strip())
        period = int((root / "cpu" / "cpu.cfs_period_us").read_text().strip())
        if quota > 0 and period > 0:
            return max(1, quota // period)
    except (OSError, ValueError):
        pass

    return None


def _available_host_cpus(cgroup_root: Path | None = None) -> int:
    avail = _affinity_host_cpus()
    quota = _cgroup_cpu_quota(cgroup_root)
    if quota is not None:
        return min(avail, quota)
    return avail


def resolve_trainer_cpu_threads(
    *,
    trainer_cpu_threads: int | None,
    optimizer_cpu_offload: bool,
    train_env_vars: Mapping[str, str] | str,
    avail_cpus: int,
    devices_on_node: int,
    numa_cpus: int | None = None,
    current_threads: int | None = None,
    max_auto_threads: int = _MAX_AUTO_TRAINER_CPU_THREADS,
) -> int | None:
    # Ray reserves num_cpus=0.4 per trainer actor so rollout engines can co-schedule, which makes Ray set
    # OMP_NUM_THREADS=1 and leaves torch with 1 intra-op thread. Conversely, when torch sizes its pool for the
    # whole host across multi-rank nodes without OMP_NUM_THREADS pinned, N ranks oversubscribe the host N-fold.
    # Under --optimizer-cpu-offload (or explicit --trainer-cpu-threads), size each rank's intra-op pool explicitly.
    env_vars = parse_train_env_vars(train_env_vars)
    if trainer_cpu_threads is not None:
        if "OMP_NUM_THREADS" in env_vars:
            raise ValueError(
                "Cannot set both --trainer-cpu-threads and OMP_NUM_THREADS in --train-env-vars; pass one or the other."
            )
        return trainer_cpu_threads
    if "OMP_NUM_THREADS" in env_vars:
        return None
    if not optimizer_cpu_offload:
        return None
    divisor = max(1, devices_on_node)
    per_worker_cpus = avail_cpus // divisor
    threads = max(1, min(per_worker_cpus, max_auto_threads))
    effective_avail = min(avail_cpus, numa_cpus) if numa_cpus is not None and numa_cpus > 0 else avail_cpus
    if numa_cpus is not None and numa_cpus > 0:
        threads = max(1, min(threads, numa_cpus))
    # On a non-Ray single-worker pod (e.g. Kubernetes with OMP_NUM_THREADS unset), torch already sizes its pool to the
    # host; avoid lowering it to max_auto_threads while it fits within the available/cgroup/NUMA CPU budget.
    if divisor == 1 and current_threads is not None and threads < current_threads <= effective_avail:
        return None
    return threads


class TrainRayActor(NodeProbeMixin):
    # The trainer's token-space processor, built once in load_hf_assets when --multimodal-token-space-processing is on.
    token_space_processor: TrainerProcessor | None = None
    # This worker's client of the SGLang output store; set in __init__ with --use-output-store.
    output_store: "OutputStore | None" = None

    def __init__(
        self,
        *,
        args,
        world_size: int,
        rank: int,
        role: Literal["actor", "critic"],
        cell_index: int,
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
        # TODO: currently this doesn't work as ray has already set torch.cuda.device_count().
        # os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        # os.environ["LOCAL_RANK"] = str(ray.get_gpu_ids()[0])
        os.environ["LOCAL_RANK"] = str(get_local_gpu_id())
        if args.update_weight_transfer_mode == "ici":
            # at construction, not in init(): the engine sharing the slice cannot finish starting (and be
            # discovered) until the trainer joins it, and init() runs after discovery
            tpu_shared_slice.join(tpu_shared_slice.spec(), job_rank=self._rank, job_size=self._world_size)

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
        observers.start_process("train", rank=rank, gpus=_held_gpu_ids)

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
        with one_rank_at_a_time():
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

        if args.debug_deterministic_collective:
            register_det_nccl_backend()
            assert args.backend.distributed_backend == DET_NCCL_BACKEND_NAME
            logger.info("Deterministic collectives: training world uses the det_nccl backend")

        # FSDP2's CPU offload steps the optimizer on host tensors, which needs a CPU backend alongside the device's
        backend = args.backend.distributed_backend
        if (
            args.train_backend in ("fsdp", "torchtitan")
            and args.backend.optimizer_cpu_offload
            and args.backend.fsdp_cpu_backend
        ):
            backend = (
                f"cpu:{args.backend.fsdp_cpu_backend},"
                f"{current_platform.device_type}:{args.backend.distributed_backend}"
            )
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

        # Sample container/host CPU affinity (and cgroup quota) before NVML pins this process to a single socket's
        # NUMA node, so dividing by the node's device count does not halve the per-worker thread budget on
        # multi-socket hosts.
        host_avail_cpus = _available_host_cpus()
        numa_bound = False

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
                numa_bound = True

                logger.info(f"Set NUMA affinity for cuda:{device} (NVML index {nvml_index}, PCI bus id {bus_id})")
                pynvml.nvmlShutdown()

        except ImportError:
            logger.info("Warning: pynvml not available, skipping NUMA affinity setup")
        except Exception as e:
            logger.info(f"Warning: Failed to set NUMA affinity: {e}")

        # Divide by the node's Ray-visible device count (args.num_gpus_per_node) rather than per-role GPUs per node so
        # critic ranks sharing the actor's placement group and Ray-managed rollout engines on the same node do not
        # oversubscribe host CPUs. Co-located external engines outside Ray are not reserved for unless reflected in
        # --num-gpus-per-node or an explicit --trainer-cpu-threads override.
        devices_on_node = args.num_gpus_per_node
        cpu_threads = resolve_trainer_cpu_threads(
            trainer_cpu_threads=args.trainer_cpu_threads,
            optimizer_cpu_offload=args.backend.optimizer_cpu_offload,
            train_env_vars=args.train_env_vars,
            avail_cpus=host_avail_cpus,
            devices_on_node=devices_on_node,
            numa_cpus=_affinity_host_cpus() if numa_bound else None,
            current_threads=torch.get_num_threads(),
        )
        if cpu_threads is not None:
            torch.set_num_threads(cpu_threads)
            if args.backend.rank == 0:
                source = (
                    "--trainer-cpu-threads"
                    if args.trainer_cpu_threads is not None
                    else f"--optimizer-cpu-offload auto ({host_avail_cpus} host CPUs / {devices_on_node} devices per node)"
                )
                logger.info(f"Configured PyTorch intra-op CPU threads to {cpu_threads} ({source})")

        self._heartbeat.bump()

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
    def save_model(self, rollout_id: int, force_sync: bool = False) -> None:
        raise NotImplementedError

    def export_hf(self, rollout_id: int, path: str) -> None:
        """Export current weights as an HF checkpoint to ``path`` (eval snapshots)."""
        raise NotImplementedError(f"{type(self).__name__} does not support HF export")

    @abc.abstractmethod
    def update_weights(
        self, info: UpdatableEngines, debug_weight_update_id: str, rollout_id: int | None
    ) -> WeightUpdateOutput:
        raise NotImplementedError

    @abc.abstractmethod
    def _get_parallel_config(self):
        raise NotImplementedError

    def get_train_parallel_config(self) -> TrainParallelConfig | None:
        return self.train_parallel_config
