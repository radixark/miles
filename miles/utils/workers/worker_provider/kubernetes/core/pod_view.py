from __future__ import annotations

import hashlib

from miles.utils.pydantic_utils import FrozenStrictBaseModel
from miles.utils.workers.connection_config import WORKER_METADATA_ANNOTATION, WorkerPodMetadata
from miles.utils.workers.hosted_layout import HOSTED_LAYOUT_ANNOTATION, HostedLayout, hosted_slots
from miles.utils.workers.k8s_types import Pod, PodStatus
from miles.utils.workers.naming import compute_cell_id


class CellLabelKeys(FrozenStrictBaseModel):
    pool_id: str
    cell_index: str
    pod_in_cell_index: str
    cell_size_annotation: str
    meta_annotation_prefix: str
    gpu_ids_meta: str
    base_gpu_id_annotation: str


class ParsedPod(FrozenStrictBaseModel):
    name: str
    cell_id: str
    cell_index: int
    pool_id: str
    pod_in_cell_index: int
    ready: bool
    deleting: bool
    pod_ip: str | None
    uid: str
    restart_count: int
    meta: dict[str, str]
    cell_size: int
    subdomain: str | None
    gpu_ids: tuple[int, ...]
    worker_metadata: WorkerPodMetadata
    # the ports of a hosted engine worker, which shares its pod with others and so cannot use the pool's static ones
    ports: dict[str, int] | None = None


def parse_pods(pods: list[Pod], *, keys: CellLabelKeys, cell_id: str) -> list[ParsedPod]:
    views = [view for pod in pods for view in parse_pod_views(pod, keys) if view.cell_id == cell_id]
    return sorted_by_pod_in_cell_index(views)


def parse_pod_views(pod: Pod, keys: CellLabelKeys) -> list[ParsedPod]:
    """The pod as its own pool sees it, plus one view per engine worker it hosts.

    A colocated trainer pod runs engine workers as processes of its container. Each is presented as the pod its
    pool would otherwise have had: the engine's pool, cell, index, gpus and ports, on the trainer pod's lifecycle.
    """
    parsed = parse_pod(pod, keys)
    if parsed is None:
        return []
    layout_json = pod.metadata.annotations.get(HOSTED_LAYOUT_ANNOTATION)
    if layout_json is None:
        return [parsed]
    return [parsed, *_hosted_views(parsed, layout=HostedLayout.model_validate_json(layout_json), keys=keys)]


def _hosted_views(trainer_pod: ParsedPod, *, layout: HostedLayout, keys: CellLabelKeys) -> list[ParsedPod]:
    pool_of_id = {pool.pool_id: pool for pool in layout.pools}
    views = []
    for slot in hosted_slots(layout, trainer_pod_index=trainer_pod.pod_in_cell_index):
        pool = pool_of_id[slot.pool_id]
        views.append(
            trainer_pod.model_copy(
                update=dict(
                    cell_id=compute_cell_id(pool_id=pool.pool_id, cell_index=slot.cell_index),
                    cell_index=slot.cell_index,
                    pool_id=pool.pool_id,
                    pod_in_cell_index=slot.worker_in_cell_index,
                    meta={keys.gpu_ids_meta: ",".join(str(gpu) for gpu in range(pool.gpus_per_worker))},
                    cell_size=pool.num_workers_per_cell,
                    gpu_ids=tuple(slot.local_gpu_ids),
                    worker_metadata=pool.worker_metadata,
                    ports=slot.ports,
                )
            )
        )
    return views


def parse_pod(pod: Pod, keys: CellLabelKeys) -> ParsedPod | None:
    metadata = pod.metadata
    labels = metadata.labels
    pool_id = labels.get(keys.pool_id)
    if pool_id is None or keys.cell_index not in labels:
        return None
    worker_metadata_json = metadata.annotations.get(WORKER_METADATA_ANNOTATION)
    if worker_metadata_json is None:
        return None

    status = pod.status
    meta = _read_meta(pod, keys)
    cell_index = int(labels[keys.cell_index])
    return ParsedPod(
        name=metadata.name,
        cell_id=compute_cell_id(pool_id=pool_id, cell_index=cell_index),
        cell_index=cell_index,
        pool_id=pool_id,
        pod_in_cell_index=int(labels.get(keys.pod_in_cell_index, 0)),
        ready=_is_ready(status),
        deleting=metadata.deletion_timestamp is not None,
        pod_ip=status.pod_ip,
        uid=metadata.uid,
        restart_count=sum(container.restart_count for container in status.container_statuses),
        meta=meta,
        cell_size=int(metadata.annotations.get(keys.cell_size_annotation, 0)),
        subdomain=pod.spec.subdomain,
        gpu_ids=_parse_gpu_ids(meta.get(keys.gpu_ids_meta, ""), base=_base_gpu_id(pod, keys)),
        worker_metadata=WorkerPodMetadata.model_validate_json(worker_metadata_json),
    )


def cell_members_hash(pods: list[ParsedPod]) -> str:
    parts = [f"{pod.name}:{pod.uid}:{pod.restart_count}:{pod.deleting}" for pod in sorted_by_pod_in_cell_index(pods)]
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]


def sorted_by_pod_in_cell_index(pods: list[ParsedPod]) -> list[ParsedPod]:
    return sorted(pods, key=lambda pod: pod.pod_in_cell_index)


def _read_meta(pod: Pod, keys: CellLabelKeys) -> dict[str, str]:
    annotations = pod.metadata.annotations
    prefix = keys.meta_annotation_prefix
    return {key[len(prefix) :]: value for key, value in annotations.items() if key.startswith(prefix)}


def _parse_gpu_ids(value: str, *, base: int) -> tuple[int, ...]:
    return tuple(base + int(part) for part in value.split(",") if part)


def _base_gpu_id(pod: Pod, keys: CellLabelKeys) -> int:
    return int(pod.metadata.annotations.get(keys.base_gpu_id_annotation) or 0)


def _is_ready(status: PodStatus) -> bool:
    return any(condition.type == "Ready" and condition.status == "True" for condition in status.conditions)
