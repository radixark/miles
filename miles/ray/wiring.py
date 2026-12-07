from __future__ import annotations

import ray
from ray.actor import ActorHandle

from miles.ray.specs.entrypoint import compute_specs
from miles.ray.specs.train import TrainerSpec
from miles.utils.args.configs.scaling import ScalingConfig
from miles.utils.args.runtime import AllConfig
from miles.utils.object_store_config import ObjectStoreBackend
from miles.utils.workers.backend_capability import factory
from miles.utils.workers.backend_capability.base import BackendCapability
from miles.utils.workers.connection_config import build_static_conn_config
from miles.utils.workers.ray_worker_manager import RayWorkerManager
from miles.utils.workers.types import ClusterBackend, DeployComponent, WorkerCommBackend
from miles.utils.workers.worker_spec import BaseSpec


def launch_worker_manager(args, *, worker_env: dict[str, str] | None = None, report_process_ends: bool = False):
    """``worker_env`` is set in every worker the manager launches, on top of each spec's own;
    with ``report_process_ends``, the workers still running when the run ends report their end
    to the run observers before they are killed."""
    match ClusterBackend(args.cluster_backend):
        case ClusterBackend.KUBERNETES:
            return None
        case ClusterBackend.RAY:
            return _launch_ray_worker_manager(args, worker_env=worker_env, report_process_ends=report_process_ends)


async def shutdown_worker_manager(worker_manager_handle: ActorHandle | None) -> None:
    if worker_manager_handle is None:
        return
    try:
        await worker_manager_handle.shutdown.remote()
    finally:
        ray.kill(worker_manager_handle)


def compute_backend_capability(args: AllConfig) -> BackendCapability:
    return factory.get_backend_capability(
        static_connections=build_static_conn_config(specs=compute_specs(args), scaling=ScalingConfig.slice_from(args)),
        cluster_backend=ClusterBackend(args.cluster_backend),
    )


def validate_ray_mooncake_store_layout(args, *, specs: list[BaseSpec], pgs: dict) -> None:
    """Verify the realized Ray GPU placement leaves a Mooncake replica outside any lost trainer cell."""
    trainer_specs = [spec for spec in specs if isinstance(spec, TrainerSpec)]
    if not trainer_specs:
        return
    if (
        "train" not in args.ft_components
        or ObjectStoreBackend(args.object_store_backend) is not ObjectStoreBackend.MOONCAKE
    ):
        return

    scaling = ScalingConfig.slice_from(args)
    total_segments = 0
    max_segments_per_cell = 0
    for spec in trainer_specs:
        scheduling = spec.scheduling(scaling)
        gpu_ids = pgs[scheduling.pg_name].pg_reordered_gpu_ids
        gpus_per_cell = scheduling.gpus_per_cell()
        for cell_index in range(scheduling.num_cells):
            cell_start = scheduling.pg_slot_offset + cell_index * gpus_per_cell
            cell_segments = sum(1 for gpu_id in gpu_ids[cell_start : cell_start + gpus_per_cell] if int(gpu_id) == 0)
            total_segments += cell_segments
            max_segments_per_cell = max(max_segments_per_cell, cell_segments)

    if DeployComponent(args.deploy_component) is DeployComponent.ALL:
        assert total_segments > max_segments_per_cell, (
            f"realized Ray GPU placement leaves no Mooncake segment outside a lost trainer cell "
            f"({total_segments} segment(s) total, up to {max_segments_per_cell} per cell): only GPU 0 "
            f"(LOCAL_RANK=0) trainer processes contribute segments, so losing that cell drops every stored "
            f"object (spread trainers across more nodes or use --object-store-backend "
            f"{ObjectStoreBackend.RAY.value})"
        )
    required_replicas = max(2, max_segments_per_cell + 1)
    assert args.mooncake_replica_num >= required_replicas, (
        f"realized Ray GPU placement assigns up to {max_segments_per_cell} Mooncake segment(s) to one "
        f"trainer cell, so --ft-components train needs --mooncake-replica-num {required_replicas} or more "
        f"(got {args.mooncake_replica_num})"
    )


def _launch_ray_worker_manager(args, *, worker_env: dict[str, str] | None, report_process_ends: bool):
    from miles.ray.placement_group import create_placement_groups

    specs = compute_specs(args)
    # TODO: pass in specs instead of args
    pgs = create_placement_groups(args)
    validate_ray_mooncake_store_layout(args, specs=specs, pgs=pgs)
    return RayWorkerManager.launch(
        args,
        specs,
        pgs,
        comm_backend=WorkerCommBackend(args.worker_comm_backend),
        worker_env=worker_env,
        report_process_ends=report_process_ends,
    )
