import logging
import sys
import threading
from dataclasses import dataclass
from functools import partial

from typing_extensions import Self

from miles.ray.wiring import compute_backend_capability, launch_worker_manager, shutdown_worker_manager
from miles.utils import object_store, observers
from miles.utils.args.runtime import AllConfig, OrchestratorConfig
from miles.utils.arguments import parse_args
from miles.utils.async_utils import Disposer
from miles.utils.audit_utils.event_logger import checkpoint as event_logger_checkpoint
from miles.utils.audit_utils.process_identity import SimpleProcessIdentity
from miles.utils.debug_utils.periodic_py_spy import maybe_start_periodic_pyspy_dump
from miles.utils.function_registry import load_function
from miles.utils.logging_utils import configure_logger
from miles.utils.test_utils.fault_injector.actions.base import FaultHookResources
from miles.utils.test_utils.fault_injector.controller import fault_hook_controller
from miles.utils.test_utils.fault_injector.models import FaultHookOwner
from miles.utils.tracking_utils.tracking import finish_tracking, init_tracking
from miles.utils.workers.argv_utils import ORCHESTRATOR_CONFIG_FLAG, orchestrator_config_values
from miles.utils.workers.backend_capability import factory
from miles.utils.workers.backend_capability.base import BackendCapability
from miles.utils.workers.connection_config import StaticConnConfig
from miles.utils.workers.serving.utils import parse_orchestrator_argv
from miles.utils.workers.serving.worker_config import OrchestratorWorkerConfig
from miles.utils.workers.types import ClusterBackend

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ArgvOrchestratorStartupInfo:
    args: OrchestratorConfig
    all_args: AllConfig

    @classmethod
    def create(cls, all_args: AllConfig) -> Self:
        return cls(args=OrchestratorConfig.slice_from(all_args), all_args=all_args)


@dataclass(frozen=True)
class PayloadOrchestratorStartupInfo:
    args: OrchestratorConfig
    static_connections: StaticConnConfig

    @classmethod
    def create(cls, payload: OrchestratorWorkerConfig) -> Self:
        args = OrchestratorConfig.model_validate(payload.args)
        cluster_backend = ClusterBackend(args.cluster_backend)
        assert cluster_backend is ClusterBackend.KUBERNETES, (
            f"{ORCHESTRATOR_CONFIG_FLAG} starts an orchestrator whose workers the launcher installed, but a "
            f"{cluster_backend.value} run launches its own workers from the full command line; start it without the "
            f"flag"
        )
        return cls(args=_resolve_load_again(args), static_connections=payload.static_connections)


def _resolve_load_again(args: OrchestratorConfig) -> OrchestratorConfig:
    """The payload froze --load as the launcher resolved it; the run may have saved newer checkpoints since, so the
    installed checkpointer resolves the request again."""
    if args.load_request is None:
        return args
    resolved = load_function(args.custom_checkpointer_path).resolve_load(args.load_request)
    # only the Megatron actor's base load reaches trainers from here; prepare_checkpointer_args refuses the rest
    checkpoint = {"load": resolved.load, "ckpt_step": resolved.ckpt_step}
    raw_megatron = args.raw_megatron.model_copy(update={"base_args": args.raw_megatron.base_args | checkpoint})
    return args.model_copy(update={**checkpoint, "requested_load": resolved.load, "raw_megatron": raw_megatron})


OrchestratorStartupInfo = ArgvOrchestratorStartupInfo | PayloadOrchestratorStartupInfo


def parse_orchestrator_startup_info() -> OrchestratorStartupInfo:
    if orchestrator_config_values(sys.argv[1:]):
        return PayloadOrchestratorStartupInfo.create(parse_orchestrator_argv(sys.argv[1:]))
    return ArgvOrchestratorStartupInfo.create(parse_args())


def init_orchestration_script(startup_info: OrchestratorStartupInfo, *, disposer: Disposer) -> BackendCapability:
    args = startup_info.args
    event_logger_checkpoint.restore(args)
    configure_logger(args, source=SimpleProcessIdentity(component="main"))
    maybe_start_periodic_pyspy_dump()
    disposer.add(finish_tracking)
    init_tracking(args)
    worker_env = observers.start_run(run_uuid=args.run_uuid, args=args)
    if worker_env and not ClusterBackend(args.cluster_backend).launches_workers_from_driver():
        logger.warning(
            f"run observers set {sorted(worker_env)} for the workers, but under --cluster-backend "
            f"{args.cluster_backend} the launcher starts the workers, so they will not see these variables"
        )
    observers.start_process("driver")
    # registered before the worker manager, so it runs after the workers are gone
    disposer.add_exit(_end_observed_run)

    if isinstance(startup_info, ArgvOrchestratorStartupInfo):
        all_args = startup_info.all_args
        all_args.wandb_run_id = args.wandb_run_id
        all_args.mlflow_run_id = args.mlflow_run_id
        worker_manager = launch_worker_manager(
            all_args, worker_env=worker_env, report_process_ends=observers.Observers().hears("end_process")
        )
        disposer.add(partial(shutdown_worker_manager, worker_manager))

    capability = _compute_backend_capability(startup_info)
    object_store.init_instance(args, contribute_segment=False)
    fault_hook_controller.configure(resources=FaultHookResources(args=args), owner=FaultHookOwner.ORCHESTRATOR)
    return capability


def _end_observed_run(succeeded: bool) -> None:
    # a daemon thread, so a hung observer cannot keep the driver from exiting or from finishing its trackers
    ending = threading.Thread(target=_end_observers, args=(succeeded,), name="end-run-observers", daemon=True)
    ending.start()
    ending.join(timeout=observers.END_RUN_TIMEOUT_S)
    if ending.is_alive():
        logger.warning(
            f"The run observers did not end within {observers.END_RUN_TIMEOUT_S:.0f}s; the driver exits without them"
        )


def _end_observers(succeeded: bool) -> None:
    observers.Observers().end_process()
    observers.Observers().end_run(succeeded=succeeded)


def _compute_backend_capability(startup_info: OrchestratorStartupInfo) -> BackendCapability:
    match startup_info:
        case ArgvOrchestratorStartupInfo(all_args=all_args):
            return compute_backend_capability(all_args)
        case PayloadOrchestratorStartupInfo(args=args, static_connections=static_connections):
            return factory.get_backend_capability(
                cluster_backend=ClusterBackend(args.cluster_backend), static_connections=static_connections
            )
