from __future__ import annotations

import ray
from ray.actor import ActorHandle

from miles.ray.specs.entrypoint import compute_specs
from miles.ray.specs.train import TrainerSpec
from miles.utils.args.configs.scaling import ScalingConfig
from miles.utils.args.runtime import AllConfig
from miles.utils.object_store_config import (
    ObjectStoreBackend,
    assert_mooncake_segments_survive_cell_loss,
    mooncake_trainer_segment_env,
)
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


def validate_ray_mooncake_store_layout(args, *, specs: list[BaseSpec], pgs: dict) -> tuple[int, int] | None:
    """Verify the realized Ray GPU placement leaves a Mooncake replica outside any lost trainer cell.

    Returns ``(total_segments, max_segments_per_cell)`` when checked, or ``None`` when the guard
    does not apply.
    """
    trainer_specs = [spec for spec in specs if isinstance(spec, TrainerSpec)]
    if not trainer_specs:
        return None
    if (
        "train" not in args.ft_components
        or ObjectStoreBackend(args.object_store_backend) is not ObjectStoreBackend.MOONCAKE
    ):
        return None

    scaling = ScalingConfig.slice_from(args)
    total_segments = 0
    max_segments_per_cell = 0
    for spec in trainer_specs:
        scheduling = spec.scheduling(scaling)
        pg = pgs[scheduling.pg_name]
        local_gpu_ids = (
            pg.pg_reordered_local_gpu_ids if pg.pg_reordered_local_gpu_ids is not None else pg.pg_reordered_gpu_ids
        )
        gpus_per_cell = scheduling.gpus_per_cell()
        for cell_index in range(scheduling.num_cells):
            cell_start = scheduling.pg_slot_offset + cell_index * gpus_per_cell
            cell_segments = sum(
                1 for gpu_id in local_gpu_ids[cell_start : cell_start + gpus_per_cell] if int(gpu_id) == 0
            )
            total_segments += cell_segments
            max_segments_per_cell = max(max_segments_per_cell, cell_segments)

    component = DeployComponent(args.deploy_component)
    assert_mooncake_segments_survive_cell_loss(
        mooncake_replica_num=args.mooncake_replica_num,
        total_segments=total_segments if component is DeployComponent.ALL else None,
        max_segments_per_cell=max_segments_per_cell,
        context=f"realized Ray GPU placement for --ft-components train on --object-store-backend {ObjectStoreBackend.MOONCAKE.value}",
        hint=f"spread trainers across more nodes or use --object-store-backend {ObjectStoreBackend.RAY.value}",
    )
    return total_segments, max_segments_per_cell


def _launch_ray_worker_manager(args, *, worker_env: dict[str, str] | None, report_process_ends: bool):
    from miles.ray.placement_group import create_placement_groups

    specs = compute_specs(args)
    # TODO: pass in specs instead of args
    pgs = create_placement_groups(args)
    segment_bounds = validate_ray_mooncake_store_layout(args, specs=specs, pgs=pgs)
    if segment_bounds is not None and DeployComponent(args.deploy_component) is DeployComponent.TRAINER:
        worker_env = {
            **(worker_env or {}),
            **mooncake_trainer_segment_env(
                total_segments=segment_bounds[0],
                max_segments_per_cell=segment_bounds[1],
            ),
        }
    return RayWorkerManager.launch(
        args,
        specs,
        pgs,
        comm_backend=WorkerCommBackend(args.worker_comm_backend),
        worker_env=worker_env,
        report_process_ends=report_process_ends,
    )
