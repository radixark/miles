from __future__ import annotations

import hashlib

from miles.utils.workers.worker_spec import BaseSpec, HostAndPort, NamedHostAndPorts, PortInfo

CHART_NAME = "miles-run"
UNINSTALLER_SERVICE_ACCOUNT = "miles-uninstaller"

MAX_OBJECT_NAME_LENGTH = 63
LONGEST_CELL_INDEX_SUFFIX = "-99999"
LONGEST_REVISION_HASH_SUFFIX = "-0123456789"
COMPONENT_NAME_BUDGET = MAX_OBJECT_NAME_LENGTH - len(LONGEST_CELL_INDEX_SUFFIX) - len(LONGEST_REVISION_HASH_SUFFIX)

# Kueue derives a Workload name for each LeaderWorkerSet replica as
# "leaderworkerset-<name>-<replicaIndex>-<5-char-hash>" and places it in a
# 63-byte Kubernetes label. Reserving room for up to 3-digit replica indices
# (0..999) keeps LeaderWorkerSet workloads admit-safe under Kueue while leaving
# StatefulSet, Service, and Job names at the full pod-descendant budget.
KUEUE_LEADERWORKERSET_WORKLOAD_PREFIX = "leaderworkerset-"
LONGEST_KUEUE_REPLICA_INDEX_SUFFIX = "-999"
KUEUE_WORKLOAD_HASH_SUFFIX = "-01234"
KUEUE_LEADERWORKERSET_NAME_BUDGET = min(
    COMPONENT_NAME_BUDGET,
    MAX_OBJECT_NAME_LENGTH
    - len(KUEUE_LEADERWORKERSET_WORKLOAD_PREFIX)
    - len(LONGEST_KUEUE_REPLICA_INDEX_SUFFIX)
    - len(KUEUE_WORKLOAD_HASH_SUFFIX),
)

RELEASE_DIGEST_LENGTH = 6
MIN_RELEASE_PREFIX_LENGTH = len("x-") + 2 * RELEASE_DIGEST_LENGTH
KUEUE_LEADERWORKERSET_DIGEST_LENGTH = 4


def static_cell_addrs(
    *, spec: BaseSpec, release: str, cell_index: int, worker_in_pod_index: int = 0
) -> NamedHostAndPorts:
    return static_cell_addrs_raw(
        name=spec.name,
        port_infos=spec.port_infos,
        release=release,
        cell_index=cell_index,
        worker_in_pod_index=worker_in_pod_index,
    )


def static_cell_addrs_raw(
    *, name: str, port_infos: list[PortInfo], release: str, cell_index: int, worker_in_pod_index: int = 0
) -> NamedHostAndPorts:
    host = static_worker_host(release, name, cell_index)
    return {
        port.name: HostAndPort(host=host, port=port.effective_static_port(worker_in_pod_index=worker_in_pod_index))
        for port in port_infos
    }


def static_worker_host(release: str, component: str, cell_index: int) -> str:
    name = component_name(release, component)
    return f"{name}-{cell_index}.{name}"


def component_name(release: str, component: str) -> str:
    return _component_name(release, component, name_budget=COMPONENT_NAME_BUDGET, digest_length=RELEASE_DIGEST_LENGTH)


def leaderworkerset_component_name(release: str, component: str) -> str:
    return _component_name(
        release,
        component,
        name_budget=KUEUE_LEADERWORKERSET_NAME_BUDGET,
        digest_length=KUEUE_LEADERWORKERSET_DIGEST_LENGTH,
    )


def _component_name(release: str, component: str, *, name_budget: int, digest_length: int) -> str:
    if not release or not release.strip():
        raise ValueError("release must be non-empty")
    if not component or not component.strip():
        raise ValueError("component must be non-empty")
    min_release_prefix_length = len("x-") + 2 * digest_length
    component_budget = name_budget - min_release_prefix_length - 1
    component = _fit_to_budget(component, budget=component_budget, digest_of=component, digest_length=digest_length)
    budget = name_budget - (len(component) + 1)
    return f"{release_prefix(release, chart_name=CHART_NAME, budget=budget, digest_length=digest_length)}-{component}"


def release_prefix(release: str, *, chart_name: str, budget: int, digest_length: int = RELEASE_DIGEST_LENGTH) -> str:
    name = release if chart_name in release else f"{release}-{chart_name}"
    return _fit_to_budget(name, budget=budget, digest_of=release, digest_length=digest_length)


def _fit_to_budget(value: str, *, budget: int, digest_of: str, digest_length: int = RELEASE_DIGEST_LENGTH) -> str:
    if budget <= 0:
        raise ValueError(f"budget ({budget}) must be positive")
    if len(value) <= budget:
        return value
    digest = hashlib.blake2b(digest_of.encode(), digest_size=digest_length).hexdigest()
    if budget < len(digest):
        raise ValueError(f"budget ({budget}) must be at least digest length ({len(digest)})")
    prefix_budget = budget - (len(digest) + 1)
    if prefix_budget <= 0:
        return digest
    prefix = value[:prefix_budget].rstrip("-")
    return f"{prefix}-{digest}" if prefix else digest
