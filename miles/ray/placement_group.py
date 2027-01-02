import asyncio
import logging
import os
import re
import shutil
import socket
from argparse import Namespace
from dataclasses import replace
from pathlib import Path
from typing import NamedTuple

import ray
from ray.util.placement_group import PlacementGroup, placement_group, placement_group_table
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

from miles.backends.megatron_utils.megatron_config import TRAINER_CHECKPOINT_DIRNAME, MegatronTrainerConfig
from miles.backends.training_utils.checkpoint.tracker import read_checkpoint_tracker_iteration
from miles.platforms import current_platform
from miles.ray.placement_group_layout import get_placement_group_layout as _get_placement_group_layout
from miles.ray.placement_group_layout import resolve_non_gpu_bundle_size
from miles.ray.rollout.inference_controller import UpdatableEngines
from miles.ray.rollout.rollout_executor import compute_rollout_checkpoint_dir
from miles.ray.rollout.router_manager import resolve_router_addrs, wait_session_server_ready
from miles.ray.specs.inference import (
    SESSION_SERVER_POOL_ID,
    compute_router_providers,
    create_inference_controller_handle,
)
from miles.ray.specs.rollout import create_rollout_executor_handle
from miles.ray.specs.train import (
    ACTOR_ROLE,
    CRITIC_ROLE,
    TRAINER_CONTROLLER_ADDRS_FLAG,
    TrainerSpec,
    compute_trainer_configs,
    create_trainer_controller_handle,
    external_trainer_controller_addrs,
)
from miles.ray.train.init_request import TrainerControllerInitRequest
from miles.ray.train_actor import WeightUpdateOutput
from miles.ray.utils import NOSET_VISIBLE_DEVICES_ENV_VARS_LIST
from miles.utils.args.configs.scaling import ScalingConfig
from miles.utils.args.runtime import OrchestratorConfig
from miles.utils.async_utils import Disposer, eager_create_task
from miles.utils.audit_utils.checksum_utils import (
    ChecksumCollectionFailure,
    InferenceEngineChecksumSnapshot,
    merge_inference_engine_ranks,
)
from miles.utils.audit_utils.event_logger import checkpoint as event_logger_checkpoint
from miles.utils.audit_utils.event_logger.logger import get_event_logger, is_event_logger_initialized
from miles.utils.audit_utils.event_logger.models import (
    InferenceEngineChecksumCollectionFailedEvent,
    InferenceEngineWeightChecksumEvent,
)
from miles.utils.ft_utils.api_server.server import ApiServerHandle, start_api_server
from miles.utils.hot_restart import (
    init_or_reset_inference_controller,
    trainer_init_or_load_state,
    wait_trainers_idle,
    wait_until_worker_not_initialized,
)
from miles.utils.misc import to_local_gpu_id
from miles.utils.object_store_config import (
    MOONCAKE_GLOBAL_SEGMENT_SIZE_ENV,
    ObjectStoreBackend,
    assert_mooncake_segments_survive_cell_loss,
    mooncake_has_segment_capacity,
)
from miles.utils.test_utils.fault_injector.controller import reach_fault_hook_async
from miles.utils.test_utils.fault_injector.models import FaultHookName
from miles.utils.workers.backend_capability.base import BackendCapability
from miles.utils.workers.types import DeployComponent, DeploymentIdentity
from miles.utils.workers.worker_handle import BaseWorkerHandle
from miles.utils.workers.worker_provider.static import wait_static_addrs_ready
from miles.utils.workers.worker_spec import BaseSpec

logger = logging.getLogger(__name__)

NODE_RANK_ENV_VAR = "MILES_RAY_NODE_RANK"


@ray.remote(num_gpus=1)
class InfoActor:
    def get_ip_and_gpu_id(self, *, probe_local_rank: bool):
        # The trainer may override a node's mask. Its spec is known for a slot only after sorting.
        node_env = {}
        if probe_local_rank:
            keys = ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", MOONCAKE_GLOBAL_SEGMENT_SIZE_ENV)
            node_env = {key: os.environ[key] for key in keys if key in os.environ}
        return ray.util.get_node_ip_address(), os.environ.get(NODE_RANK_ENV_VAR), ray.get_gpu_ids()[0], node_env


def _node_sort_keys(bundle_nodes) -> dict[str, str]:
    """IP -> sort key: its MILES_RAY_NODE_RANK when any node sets one, else the IP."""
    ranks_of_ip: dict[str, set[str | None]] = {}
    for ip, rank in bundle_nodes:
        ranks_of_ip.setdefault(ip, set()).add(rank)
    if all(ranks == {None} for ranks in ranks_of_ip.values()):
        return {ip: ip for ip in ranks_of_ip}
    invalid = {
        ip: ranks
        for ip, ranks in ranks_of_ip.items()
        if len(ranks) != 1 or not re.fullmatch("[0-9]+", next(iter(ranks)) or "")
    }
    if invalid:
        raise RuntimeError(f"{NODE_RANK_ENV_VAR} must be one non-negative integer on every Ray node, got {invalid}")
    rank_of_ip = {ip: str(int(next(iter(ranks)))) for ip, ranks in ranks_of_ip.items()}
    if len(set(rank_of_ip.values())) < len(rank_of_ip):
        raise RuntimeError(f"{NODE_RANK_ENV_VAR} gives several Ray nodes one rank: {rank_of_ip}")
    return rank_of_ip


def sort_key(x):
    index, node_identifier, gpu_id = x
    # Sort by node IP number and then by GPU ID
    try:
        # try to parse it as an IP address.
        ip_address = node_identifier
        node_ip_parts = list(map(int, ip_address.split(".")))
    except ValueError:
        # Try to resolve the hostname to an IP address.
        try:
            ip_address = socket.gethostbyname(node_identifier)
            node_ip_parts = list(map(int, ip_address.split(".")))
        except (socket.gaierror, TypeError):
            # Instead, we convert each character of the original identifier string
            # to its ASCII value. This provides a stable and consistent numerical
            # representation that allows for sorting.
            node_ip_parts = [ord(c) for c in node_identifier]

    return (node_ip_parts, gpu_id)


class PlacementGroupInfo(NamedTuple):
    pg: PlacementGroup | None
    pg_reordered_bundle_indices: list[int]
    pg_reordered_gpu_ids: list[int]
    resource: str = "GPU"
    pg_reordered_node_env: list[dict[str, str]] | None = None


def _create_placement_group(num_gpus, *, probe_local_rank: bool) -> PlacementGroupInfo:
    """Create a placement group with the specified number of GPUs."""
    if num_gpus == 0:
        return PlacementGroupInfo(None, [], [])

    bundles = [{"GPU": 1, "CPU": 1} for _ in range(num_gpus)]
    pg = placement_group(bundles, strategy="PACK")
    num_bundles = len(bundles)

    ray.get(pg.ready())
    # use info actor to get the GPU id and node visibility mask
    info_actors = []
    noset_env = {name: "1" for name in NOSET_VISIBLE_DEVICES_ENV_VARS_LIST}
    for i in range(num_bundles):
        info_actors.append(
            InfoActor.options(
                scheduling_strategy=PlacementGroupSchedulingStrategy(
                    placement_group=pg,
                    placement_group_bundle_index=i,
                ),
                runtime_env={"env_vars": noset_env} if probe_local_rank else None,
            ).remote()
        )
    node_infos = ray.get([actor.get_ip_and_gpu_id.remote(probe_local_rank=probe_local_rank) for actor in info_actors])
    for actor in info_actors:
        ray.kill(actor)

    # sort_key reads a bare integer as a one-field address, so a node rank orders the nodes as given
    node_keys = _node_sort_keys((ip, rank) for ip, rank, _, _ in node_infos)
    gpu_ids = [(node_keys[ip], gpu_id) for ip, _, gpu_id, _ in node_infos]
    bundle_infos = [(i, gpu_ids[i][0], gpu_ids[i][1]) for i in range(num_bundles)]
    sorted_bundle_infos = sorted(bundle_infos, key=sort_key)
    pg_reordered_bundle_indices = [info[0] for info in sorted_bundle_infos]
    # Map from logical index -> physical GPU ID and node visibility
    pg_reordered_gpu_ids = [gpu_ids[info[0]][1] for info in sorted_bundle_infos]
    pg_reordered_node_env = [node_infos[i][3] for i in pg_reordered_bundle_indices] if probe_local_rank else None

    for i in range(num_bundles):
        actual_bundle_index = pg_reordered_bundle_indices[i]
        logger.info(
            f"  bundle {i:4}, actual_bundle_index: {actual_bundle_index:4}, "
            f"node: {gpu_ids[actual_bundle_index][0]}, gpu: {gpu_ids[actual_bundle_index][1]}"
        )

    return PlacementGroupInfo(
        pg, pg_reordered_bundle_indices, pg_reordered_gpu_ids, pg_reordered_node_env=pg_reordered_node_env
    )


def _resolve_accelerator_resource() -> tuple[str, list[dict]]:
    """Return ``(resource_key, alive_node_resources)`` for accelerator placement.

    Legacy single-host TPU launchers pass ``ray start --num-gpus`` (which may coexist with
    Ray auto-detected TPUs on the same node) and stay on the ``"GPU"`` path. Clusters
    mixing GPU nodes with native non-GPU accelerator nodes are rejected. When no node
    advertises GPUs, keep the platform key so whole-slice placement resolves (or requires)
    the advertised host amount.
    """
    key = current_platform.ray_accelerator_resource
    if key == "GPU":
        return "GPU", []
    if not ray.is_initialized():
        ray.init()
    alive_resources = [node.get("Resources", {}) for node in ray.nodes() if node.get("Alive")]
    if any(resources.get("GPU", 0) > 0 for resources in alive_resources):
        if any(resources.get(key, 0) > 0 and resources.get("GPU", 0) <= 0 for resources in alive_resources):
            raise ValueError(
                f"Ray cluster mixes GPU nodes with native {key}-only nodes; "
                f"use a homogeneous {key} cluster or a legacy --num-gpus launcher."
            )
        return "GPU", []
    return key, alive_resources


def _resolve_host_accelerator_amount(resource_key: str, *, alive_resources: list[dict]) -> float:
    """Return the amount of ``resource_key`` that Ray advertises on one whole host.

    Ray's per-host accelerator count is not Miles' per-host device count: stock Ray counts TPU
    chips (4 on a v7x 2x2x1 host) while torch_tpu exposes one device per TensorCore (8 there).
    A whole-host bundle therefore demands what the host advertises, not ``bundle_size``.
    """
    amounts = {resources[resource_key] for resources in alive_resources if resources.get(resource_key, 0) > 0}
    if len(amounts) > 1:
        raise ValueError(
            f"Whole-slice {resource_key} placement requires every {resource_key} host to advertise the same "
            f"{resource_key} amount, got {sorted(amounts)}."
        )
    if not amounts:
        raise ValueError(
            f"No alive Ray node advertises {resource_key}; start the {resource_key} hosts first "
            f"so whole-slice placement can determine the per-host {resource_key} resource amount."
        )
    return amounts.pop()


def _create_non_gpu_placement_group(
    num_devices: int,
    *,
    resource_key: str,
    bundle_size: int,
    alive_resources: list[dict] | None = None,
) -> PlacementGroupInfo:
    """Create a placement group with whole-slice non-GPU accelerator bundles."""
    assert num_devices > 0 and bundle_size > 0 and num_devices % bundle_size == 0, (
        f"Whole-slice {resource_key} placement requires num_devices ({num_devices}) "
        f"to be a positive multiple of bundle_size ({bundle_size})."
    )
    if alive_resources is None:
        alive_resources = [node.get("Resources", {}) for node in ray.nodes() if node.get("Alive")]
    host_amount = _resolve_host_accelerator_amount(resource_key, alive_resources=alive_resources)
    num_bundles = num_devices // bundle_size
    # each bundle reserves a whole host's accelerators, while `bundle_size` worker slots address its devices
    bundles = [{resource_key: host_amount, "CPU": bundle_size} for _ in range(num_bundles)]
    pg = placement_group(bundles, strategy="STRICT_SPREAD")
    ray.get(pg.ready())

    bundles_to_node_id = placement_group_table(pg)["bundles_to_node_id"]
    node_ip_by_id = {node["NodeID"]: node["NodeManagerAddress"] for node in ray.nodes()}
    bundle_nodes = sorted(
        (
            (i, node_ip_by_id.get(node_id, node_id), node_id)
            for i in range(num_bundles)
            for node_id in (bundles_to_node_id[i],)
        ),
        key=lambda entry: (sort_key((0, entry[1], 0)), entry[2]),
    )
    pg_reordered_bundle_indices = [bundle_idx for bundle_idx, _, _ in bundle_nodes for _ in range(bundle_size)]
    pg_reordered_gpu_ids = list(range(bundle_size)) * num_bundles

    for i, (actual_bundle_index, node_ip, _) in enumerate(bundle_nodes):
        logger.info(
            f"  slice {i:4}, actual_bundle_index: {actual_bundle_index:4}, "
            f"node: {node_ip}, {resource_key.lower()}s: 0..{bundle_size - 1}"
        )

    return PlacementGroupInfo(pg, pg_reordered_bundle_indices, pg_reordered_gpu_ids, resource=resource_key)


def create_placement_groups(args) -> dict[str, PlacementGroupInfo]:
    """Create placement groups for actor and rollout engines."""

    num_gpus, rollout_offset = _get_placement_group_layout(args)

    if num_gpus > 0 and (resolved := _resolve_accelerator_resource())[0] != "GPU":
        resource, alive_resources = resolved
        bundle_size = resolve_non_gpu_bundle_size(
            args, num_devices=num_gpus, rollout_offset=rollout_offset, resource_key=resource
        )
        logger.info(f"Creating placement group with {num_gpus} {resource}s...")
        pg_info = _create_non_gpu_placement_group(
            num_gpus, resource_key=resource, bundle_size=bundle_size, alive_resources=alive_resources
        )
    else:
        logger.info(f"Creating placement group with {num_gpus} GPUs...")
        pg_info = _create_placement_group(num_gpus, probe_local_rank=_needs_mooncake_layout(args))

    ans = {
        "actor": pg_info,
        "rollout": PlacementGroupInfo(
            pg_info.pg,
            pg_info.pg_reordered_bundle_indices[rollout_offset:],
            pg_info.pg_reordered_gpu_ids[rollout_offset:],
            pg_info.resource,
            (pg_info.pg_reordered_node_env[rollout_offset:] if pg_info.pg_reordered_node_env is not None else None),
        ),
    }
    if args.use_critic:
        ans["critic"] = ans["actor"]
    return ans


def _needs_mooncake_layout(args) -> bool:
    return (
        "train" in (args.ft_components or ())
        and ObjectStoreBackend(args.object_store_backend) is ObjectStoreBackend.MOONCAKE
    )


def validate_ray_mooncake_store_layout(
    args, *, specs: list[BaseSpec], pgs: dict, worker_env: dict[str, str] | None = None
) -> tuple[int, int] | None:
    """Verify the realized Ray GPU placement leaves a Mooncake replica outside any lost trainer cell.

    Returns ``(total_segments, max_segments_per_cell)`` when checked, or ``None`` when the guard
    does not apply.
    """
    trainer_specs = [spec for spec in specs if isinstance(spec, TrainerSpec)]
    if not trainer_specs:
        return None
    if not _needs_mooncake_layout(args):
        return None

    scaling = ScalingConfig.slice_from(args)
    total_segments = 0
    max_segments_per_cell = 0
    for spec in trainer_specs:
        scheduling = spec.scheduling(scaling)
        pg = pgs[scheduling.pg_name]
        # Resolve only trainer slots: rollout-only GPUs can lie outside the trainer's mask.
        node_env = pg.pg_reordered_node_env
        trainer_env = (worker_env or {}) | spec.args.train_env_vars
        gpus_per_cell = scheduling.gpus_per_cell()
        for cell_index in range(scheduling.num_cells):
            cell_start = scheduling.pg_slot_offset + cell_index * gpus_per_cell
            cell_segments = 0
            for slot in range(cell_start, cell_start + gpus_per_cell):
                gpu_id = int(pg.pg_reordered_gpu_ids[slot])
                env = (node_env[slot] if node_env is not None else {}) | trainer_env
                if to_local_gpu_id(gpu_id, environ=env) == 0 and mooncake_has_segment_capacity(
                    spec.args.mooncake_store_init_kwargs, environ=env
                ):
                    cell_segments += 1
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


class TrainerInfo(NamedTuple):
    handle: BaseWorkerHandle
    restored_rollout_id: int
    start_rollout_id: int


# TODO: move (when reorganizing files)
def create_trainer_handles(
    args, *, trainer_configs: list[MegatronTrainerConfig], capability: BackendCapability
) -> dict[str, BaseWorkerHandle]:
    return {
        config.trainer_id: create_trainer_controller_handle(args, capability=capability, trainer_id=config.trainer_id)
        for config in trainer_configs
    }


# TODO: move (when reorganizing files)
async def take_over_trainers(args, *, handles: dict[str, BaseWorkerHandle]) -> bool:
    await wait_external_trainers(args, handles=handles)
    resumed = await wait_trainers_idle(handles)

    if resumed and not _trainer_has_checkpoint(args):
        event_logger_checkpoint.discard(args)

    return resumed


def _trainer_has_checkpoint(args) -> bool:
    assert not args.raw_megatron.model_ids, "a multi policy run's base --load holds no tracker to read"
    return read_checkpoint_tracker_iteration(args.requested_load) is not None


# TODO: move (when reorganizing files)
async def create_training_model(
    *,
    handle: BaseWorkerHandle,
    trainer_id: str,
    request: TrainerControllerInitRequest,
    requested_start_rollout_id: int | None,
    resumed: bool,
) -> TrainerInfo:
    restored_rollout_ids = await trainer_init_or_load_state(handle, request, trainer_id=trainer_id, resumed=resumed)
    assert len(set(restored_rollout_ids)) == 1, f"trainer {trainer_id!r} restored {restored_rollout_ids}"
    [restored_rollout_id] = set(restored_rollout_ids)

    if (x := requested_start_rollout_id) is None:
        start_rollout_id = restored_rollout_id
    else:
        if x != restored_rollout_id:
            logger.info(
                f"trainer {trainer_id!r} restored rollout {restored_rollout_id}, and --start-rollout-id {x} was "
                f"asked for, so it starts at {x}"
            )
        start_rollout_id = x

    return TrainerInfo(handle=handle, restored_rollout_id=restored_rollout_id, start_rollout_id=start_rollout_id)


async def create_components(
    args: OrchestratorConfig,
    *,
    capability: BackendCapability,
    trainer_handles: dict[str, BaseWorkerHandle],
    disposer: Disposer,
) -> tuple["RolloutComponents", BaseWorkerHandle, BaseWorkerHandle | None]:
    """The rollout components and the training models.

    Without --compile-warmup the rollout components come first, as they always did. With it, and external engines,
    the trainers initialize, and compile their first step, while the engines start: they share no device with the
    trainers. The rollout components still come first for engines miles launches (a colocated trainer initializes
    under them), for a run sized by --num-epoch (its LR schedules need the dataset size the executor reads) and for
    a hot restart (the takeover of the surviving inference controller waits for idle trainers) and for independently
    deployed trainers (their take-over gate must accept them before the disposer may hold them).
    """
    overlap = (
        args.compile_warmup
        and args.rollout_external
        and args.num_rollout is not None
        and args.trainer_controller_addrs is None
    )
    if overlap:
        # a fresh start takes the workers once the executor's gate passes (create_rollout_components passes it
        # again), so the disposer may hold them while the trainers initialize alongside
        rollout_executor = create_rollout_executor_handle(capability=capability)
        await wait_until_worker_not_initialized(rollout_executor)
        inference_controller = create_inference_controller_handle(capability=capability)
        overlap = not await inference_controller.is_initialized()
    if not overlap:
        components = await create_rollout_components(args, capability=capability, trainer_handles=trainer_handles)
        disposer.add(components.inference_controller, components.rollout_executor)
        actor_model, critic_model = await init_training_models(args, handles=trainer_handles)
        disposer.add(critic_model, actor_model)
    else:
        # the trainers too: cancelling their task leaves their remote init running, so dispose must reach them
        disposer.add(inference_controller, rollout_executor, *trainer_handles.values())
        rollout = await eager_create_task(
            create_rollout_components(args, capability=capability, trainer_handles=trainer_handles)
        )
        trainers = await eager_create_task(init_training_models(args, handles=trainer_handles))
        # the first failure surfaces at once; the other side is cancelled
        try:
            done, pending = await asyncio.wait({rollout, trainers}, return_when=asyncio.FIRST_EXCEPTION)
        except BaseException:
            # asyncio.wait leaves its tasks running when the driver itself is cancelled; stop them before the
            # disposer reaches their handles
            for task in (rollout, trainers):
                task.cancel()
            await asyncio.gather(rollout, trainers, return_exceptions=True)
            raise
        if failed := [task for task in done if not task.cancelled() and task.exception() is not None]:
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            raise failed[0].exception()
        components, (actor_model, critic_model) = rollout.result(), trainers.result()
    # only now: a teacher in a TPU shared slice loads once the trainers and engines started above have joined it
    await components.rollout_executor.wait_teachers_ready()
    await attach_trainers_to_rollout(args, components.rollout_executor, actor_model)
    return components, actor_model, critic_model


async def attach_trainers_to_rollout(
    args: OrchestratorConfig, rollout_executor: BaseWorkerHandle, actor_model: BaseWorkerHandle
) -> None:
    await rollout_executor.set_train_parallel_config(await actor_model.get_train_parallel_config())
    if args.start_rollout_id > 0 and args.num_rollout != 0:
        rollout_id = args.start_rollout_id - 1
        await rollout_executor.load(rollout_id, load=_resumed_checkpoint_root(args, rollout_id))


def _resumed_checkpoint_root(args: OrchestratorConfig, rollout_id: int) -> str | None:
    # a LoRA run's --load is its frozen base; a step resumed from {save}/iter_N/adapter
    # (or {save}/trainers/{trainer_id}/iter_N/adapter for a named trainer) has its rollout side in {save}
    if args.lora_adapter_path is None or args.debug_disable_optimizer:
        return args.load
    adapter = Path(args.lora_adapter_path)
    if adapter.name != "adapter" or adapter.parent.name != f"iter_{rollout_id:07d}":
        return args.load

    adapter_root = adapter.parent.parent
    save_root = adapter_root.parent.parent if adapter_root.parent.name == TRAINER_CHECKPOINT_DIRNAME else adapter_root
    candidates = [
        adapter_root,
        *([save_root] if save_root != adapter_root else []),
        *([Path(args.load)] if args.load is not None else []),
    ]
    for root in candidates:
        if compute_rollout_checkpoint_dir(root, rollout_id=rollout_id).is_dir():
            return str(root)
    return str(save_root)


# TODO: move (when reorganizing files)
async def init_training_models(
    args: OrchestratorConfig, *, handles: dict[str, BaseWorkerHandle]
) -> tuple[BaseWorkerHandle, BaseWorkerHandle | None]:
    trainer_configs = compute_trainer_configs(args)
    resumed = await take_over_trainers(args, handles=handles)

    [actor_config] = [config for config in trainer_configs if config.role == ACTOR_ROLE]
    actor_info = await create_training_model(
        handle=handles[actor_config.trainer_id],
        trainer_id=actor_config.trainer_id,
        request=TrainerControllerInitRequest.from_args(args, trainer=actor_config),
        requested_start_rollout_id=args.start_rollout_id,
        resumed=resumed,
    )

    critic_configs = [config for config in trainer_configs if config.role == CRITIC_ROLE]
    critic_info = None
    if args.use_critic:
        [critic_config] = critic_configs
        critic_info = await create_training_model(
            handle=handles[critic_config.trainer_id],
            trainer_id=critic_config.trainer_id,
            request=TrainerControllerInitRequest.from_args(args, trainer=critic_config),
            requested_start_rollout_id=args.start_rollout_id,
            resumed=resumed,
        )
        assert critic_info.restored_rollout_id == actor_info.restored_rollout_id, (
            f"the actor restored to rollout {actor_info.restored_rollout_id} but its critic to "
            f"{critic_info.restored_rollout_id}"
        )
    else:
        assert (
            not critic_configs
        ), f"a run without --use-critic needs no critic, but the trainer configs are {trainer_configs}"

    args.start_rollout_id = actor_info.start_rollout_id
    return actor_info.handle, critic_info.handle if critic_info is not None else None


# TODO: move (when reorganizing files)
async def wait_external_trainers(args, *, handles: dict[str, BaseWorkerHandle]) -> None:
    """Wait for every independently deployed trainer controller, and refuse one that another run deployed."""
    if args.trainer_controller_addrs is None:
        return

    addrs = external_trainer_controller_addrs(args, trainer_ids=list(handles))
    logger.info(f"Waiting for the independently deployed trainer controllers at {addrs}")
    await wait_static_addrs_ready(addrs.values())

    identities = await asyncio.gather(*[handle.get_deployment_identity() for handle in handles.values()])
    trainer_identities = list(zip(handles, identities, strict=True))
    for trainer_id, identity in trainer_identities:
        _assert_external_trainer_in_run(identity, args=args, trainer_id=trainer_id)
    _assert_external_trainers_store_survives_a_lost_trainer(trainer_identities, args=args)


def _assert_external_trainer_in_run(identity: DeploymentIdentity, *, args, trainer_id: str | None = None) -> None:
    assert identity.run_uuid == args.run_uuid, (
        f"{TRAINER_CONTROLLER_ADDRS_FLAG} names the {identity.deploy_component} deployment of run "
        f"{identity.run_uuid}, but this launch drives run {args.run_uuid}: every deployment a split run reaches has "
        f"to be a deployment of that same run, or its weight updates and its rollout samples belong to different runs"
    )
    assert identity.deploy_component == DeployComponent.TRAINER.value, (
        f"{TRAINER_CONTROLLER_ADDRS_FLAG} names the {identity.deploy_component} deployment of run "
        f"{identity.run_uuid}, and only a deployment that carries nothing but the trainer is reached by address: "
        f"an {DeployComponent.ALL.value} release of this run runs an orchestration script of its own, so both "
        f"scripts would drive the same trainer"
    )
    assert identity.deploy_instance_id is None or identity.deploy_instance_id == trainer_id, (
        f"trainer {trainer_id!r} answers as deployment {identity.deploy_instance_id!r}; "
        f"{TRAINER_CONTROLLER_ADDRS_FLAG} entries are keyed by trainer id"
    )
    assert (
        identity.trainer_id == trainer_id
    ), f"{TRAINER_CONTROLLER_ADDRS_FLAG} keys trainer {identity.trainer_id!r} under {trainer_id!r}"
    if ObjectStoreBackend(args.object_store_backend) is ObjectStoreBackend.MOONCAKE:
        trainer_label = f"trainer {trainer_id!r}" if trainer_id is not None else "the external trainer"
        assert identity.mooncake_replica_num is not None, (
            f"{trainer_label} did not report --mooncake-replica-num in its deployment identity: "
            f"run every deployment of a split Mooncake run on a Miles revision that reports replica counts"
        )
        assert args.mooncake_replica_num >= identity.mooncake_replica_num, (
            f"{trainer_label} uses --mooncake-replica-num {identity.mooncake_replica_num}, but this launch "
            f"puts rollout data with --mooncake-replica-num {args.mooncake_replica_num}: pass "
            f"--mooncake-replica-num {identity.mooncake_replica_num} or more here so stored rollout data keeps "
            f"at least as many replicas as the trainer requires"
        )


def _assert_external_trainers_store_survives_a_lost_trainer(
    trainer_identities: list[tuple[str, DeploymentIdentity]], *, args
) -> None:
    if ObjectStoreBackend(args.object_store_backend) is not ObjectStoreBackend.MOONCAKE:
        return
    train_ft = "train" in args.ft_components or any(
        identity.mooncake_total_segments is not None or identity.mooncake_max_segments_per_cell is not None
        for _, identity in trainer_identities
    )
    if not train_ft:
        return

    for trainer_id, identity in trainer_identities:
        assert identity.mooncake_total_segments is not None and identity.mooncake_max_segments_per_cell is not None, (
            f"trainer {trainer_id!r} did not report its Mooncake segment bounds in its deployment identity: "
            f"run every trainer deployment of a split Mooncake FT run with --ft-components train on a Miles "
            f"revision that reports segment bounds"
        )

    assert_mooncake_segments_survive_cell_loss(
        mooncake_replica_num=args.mooncake_replica_num,
        total_segments=sum(identity.mooncake_total_segments for _, identity in trainer_identities),
        max_segments_per_cell=max(identity.mooncake_max_segments_per_cell for _, identity in trainer_identities),
        context=f"split run with --ft-components train on --object-store-backend {ObjectStoreBackend.MOONCAKE.value}",
        hint="add trainer cells or nodes across the run's trainer deployments so at least one segment sits outside any lost cell",
    )


class PendingWeightUpdate:
    """Deferred end_update_weights + rollout version commit for a background weight transfer."""

    def __init__(
        self,
        *,
        args,
        actor_model,
        rollout_executor,
        inference_controller: BaseWorkerHandle,
        info: UpdatableEngines,
        output: WeightUpdateOutput,
        rollout_id: int | None,
        trainer_model_id: str | None,
    ) -> None:
        self._args = args
        self._actor_model = actor_model
        self._rollout_executor = rollout_executor
        self._inference_controller = inference_controller
        self._info = info
        self._output = output
        self._rollout_id = rollout_id
        self._trainer_model_id = trainer_model_id
        self._settle_task: asyncio.Task[None] | None = None

    @property
    def done(self) -> bool:
        return self._settle_task is not None and self._settle_task.done()

    async def abort(self) -> None:
        await self._inference_controller.abort_update_weights()

    async def _run_settle(self) -> None:
        try:
            await self._actor_model.wait_pending_weight_update()
        except BaseException:
            await self.abort()
            raise
        await _finalize_update_weights(
            self._args,
            self._rollout_executor,
            self._inference_controller,
            info=self._info,
            output=self._output,
            rollout_id=self._rollout_id,
            trainer_model_id=self._trainer_model_id,
            replay_checkpoint_dir=None,
        )

    async def settle(self) -> None:
        if self._settle_task is None:
            self._settle_task = asyncio.create_task(self._run_settle())
        if self._settle_task.done():
            self._settle_task.result()
            return
        await asyncio.shield(self._settle_task)


async def _finalize_update_weights(
    args,
    rollout_executor,
    inference_controller: BaseWorkerHandle,
    *,
    info: UpdatableEngines,
    output: WeightUpdateOutput,
    rollout_id: int | None,
    trainer_model_id: str | None,
    replay_checkpoint_dir: str | None,
) -> None:
    try:
        checksum_results = await inference_controller.end_update_weights(
            snapshot_cell_id_to_hashes=info.snapshot_cell_id_to_hashes,
            failed_cell_ids=output.failed_cell_ids,
            weight_version=str(output.weight_version) if output.weight_version is not None else None,
            checksum_model_id=trainer_model_id,
            collect_checksums=(
                args.log_inference_engine_weight_checksums
                and is_event_logger_initialized()
                and not args.debug_train_only
                and not args.debug_rollout_only
                and output.weight_version is not None
            ),
            replay_checkpoint_dir=replay_checkpoint_dir,
            replay_weight_version=None if replay_checkpoint_dir is None else str(output.weight_version),
            published_protocol_receipt=output.published_receipt,
        )
    finally:
        if replay_checkpoint_dir is not None:
            shutil.rmtree(replay_checkpoint_dir)
    _log_inference_engine_weight_checksums(
        args,
        checksum_results=checksum_results,
        rollout_id=rollout_id,
        trainer_model_id=trainer_model_id,
        output=output,
        snapshot_cell_id_to_hashes=info.snapshot_cell_id_to_hashes,
    )

    if output.weight_version is not None:
        await rollout_executor.set_weight_version(output.weight_version, trainer_model_id=trainer_model_id)


# TODO: move (when reorganizing files)
async def start_update_weights(
    args,
    actor_model,
    rollout_executor,
    inference_controller: BaseWorkerHandle,
    *,
    rollout_id: int | None = None,
    trainer_model_id: str | None = None,
    export_dir: str | None = None,
) -> PendingWeightUpdate | None:
    if rollout_id is not None:
        await reach_fault_hook_async(
            FaultHookName.ORCHESTRATOR_STEP_END, rollout_id=rollout_id, trainer_model_id=trainer_model_id
        )

    info: UpdatableEngines = await inference_controller.start_update_weights(model_id=trainer_model_id)
    replay_checkpoint_dir = None
    try:
        output: WeightUpdateOutput = await actor_model.update_weights(
            info=info, rollout_id=rollout_id, export_dir=export_dir
        )
        if args.check_weight_update_replay_dir is not None and output.weight_version is not None:
            if output.pending_weight_update:
                await actor_model.wait_pending_weight_update()
                output = replace(output, pending_weight_update=False)
            replay_checkpoint_dir = os.path.join(
                args.check_weight_update_replay_dir, f"weight_v{output.weight_version}"
            )
            # the id only names a default export path, which `path` overrides
            await actor_model.export_hf(0 if rollout_id is None else rollout_id, replay_checkpoint_dir)
    except BaseException:
        if replay_checkpoint_dir is not None:
            # a failed export may have written part of the checkpoint, or nothing
            shutil.rmtree(replay_checkpoint_dir, ignore_errors=True)
        await inference_controller.abort_update_weights()
        raise
    if output.pending_weight_update:
        return PendingWeightUpdate(
            args=args,
            actor_model=actor_model,
            rollout_executor=rollout_executor,
            inference_controller=inference_controller,
            info=info,
            output=output,
            rollout_id=rollout_id,
            trainer_model_id=trainer_model_id,
        )
    await _finalize_update_weights(
        args,
        rollout_executor,
        inference_controller,
        info=info,
        output=output,
        rollout_id=rollout_id,
        trainer_model_id=trainer_model_id,
        replay_checkpoint_dir=replay_checkpoint_dir,
    )
    return None


async def update_weights(
    args,
    actor_model,
    rollout_executor,
    inference_controller: BaseWorkerHandle,
    *,
    rollout_id: int | None = None,
    trainer_model_id: str | None = None,
    export_dir: str | None = None,
) -> None:
    pending = await start_update_weights(
        args,
        actor_model,
        rollout_executor,
        inference_controller,
        rollout_id=rollout_id,
        trainer_model_id=trainer_model_id,
        export_dir=export_dir,
    )
    if pending is not None:
        try:
            await actor_model.wait_pending_weight_update()
        except Exception:
            logger.exception("Failed to drain pending background weight update before aborting")
        finally:
            await pending.abort()
        raise RuntimeError(
            "Background weight updates are only supported by train_async.py; "
            "disable background sync or use train_async.py"
        )


def _log_inference_engine_weight_checksums(
    args,
    *,
    checksum_results: list | ChecksumCollectionFailure,
    rollout_id: int | None,
    trainer_model_id: str | None,
    output: WeightUpdateOutput,
    snapshot_cell_id_to_hashes: dict[str, str],
) -> None:
    if not checksum_results:
        return

    published = {
        cell_id: workers_hash
        for cell_id, workers_hash in snapshot_cell_id_to_hashes.items()
        if cell_id not in output.failed_cell_ids
    }
    try:
        common = dict(
            rollout_id=args.start_rollout_id - 1 if rollout_id is None else rollout_id,
            trainer_model_id=trainer_model_id,
            weight_version=output.weight_version,
            debug_trainer_load_state_timestamp=output.debug_trainer_load_state_timestamp,
            debug_weight_update_id=output.debug_weight_update_id,
        )

        if isinstance(checksum_results, ChecksumCollectionFailure):
            get_event_logger().log(
                InferenceEngineChecksumCollectionFailedEvent,
                dict(
                    **common,
                    published_cell_id_to_hashes=published,
                    reason=checksum_results.reason,
                ),
            )
        else:
            get_event_logger().log(
                InferenceEngineWeightChecksumEvent,
                dict(
                    **common,
                    engine_snapshots=[
                        InferenceEngineChecksumSnapshot(
                            cell_id=meta.cell_id,
                            workers_hash=meta.workers_hash,
                            tensor_checksums=merge_inference_engine_ranks(body),
                        )
                        for meta, body in checksum_results
                        if published.get(meta.cell_id) == meta.workers_hash
                    ],
                ),
            )
    except Exception:
        logger.exception("Could not record inference engine checksum observation")


# TODO: move (when reorganizing files)
def maybe_start_api_server(
    args: Namespace,
    *,
    trainer_models: dict[str, BaseWorkerHandle],
    inference_controller: BaseWorkerHandle,
    capability: BackendCapability,
) -> ApiServerHandle | None:
    if not args.api_server_port:
        return

    return start_api_server(
        args=args,
        trainer_models=trainer_models,
        inference_controller=inference_controller,
        host=args.api_server_host,
        port=args.api_server_port,
        ft_components=args.ft_components,
        cell_operations=capability.cell_operations(),
    )


class RolloutComponents(NamedTuple):
    inference_controller: BaseWorkerHandle
    rollout_executor: BaseWorkerHandle
    num_rollout_per_epoch: int | None


# TODO: move (when reorganizing files)
async def create_rollout_components(
    args: OrchestratorConfig, *, capability: BackendCapability, trainer_handles: dict[str, BaseWorkerHandle]
) -> RolloutComponents:
    if args.starts_inference_engines:
        await resolve_router_addrs(args, router_providers=compute_router_providers(args, capability=capability))

        session_server_provider = (
            capability.static_worker_provider(pool_id=SESSION_SERVER_POOL_ID) if args.use_session_server else None
        )
        await wait_session_server_ready(args, provider=session_server_provider)

    rollout_executor = create_rollout_executor_handle(capability=capability)
    await wait_until_worker_not_initialized(rollout_executor)
    # before the minutes-long engine wait, so a broken agent setup fails fast
    await rollout_executor.check_agent_setup()

    inference_controller = create_inference_controller_handle(capability=capability)
    await init_or_reset_inference_controller(inference_controller, args=args, trainers=list(trainer_handles.values()))

    await rollout_executor.init()

    # calculate num_rollout from num_epoch
    num_rollout_per_epoch = None
    if args.num_rollout is None:
        num_rollout_per_epoch = await rollout_executor.get_num_rollout_per_epoch()
        args.num_rollout = num_rollout_per_epoch * args.num_epoch
        assert args.num_rollout > 0

    if (eval_fleet_info := await inference_controller.get_eval_fleet_info()) is not None:
        await rollout_executor.set_eval_fleet_info(eval_fleet_info)

    return RolloutComponents(
        inference_controller=inference_controller,
        rollout_executor=rollout_executor,
        num_rollout_per_epoch=num_rollout_per_epoch,
    )
