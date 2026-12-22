from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Awaitable
from contextlib import AsyncExitStack, asynccontextmanager

from miles.utils.pydantic_utils import FrozenStrictBaseModel
from miles.utils.workers.k8s_client import core_v1_api
from miles.utils.workers.k8s_types import Pod
from miles.utils.workers.reconcile.k8s_api import KubernetesAsyncioPodApi
from miles.utils.workers.reconcile.k8s_reflector import KubernetesReflector
from miles.utils.workers.reconcile.loop import ReconcileLoop
from miles.utils.workers.worker_info import WorkerInfo
from miles.utils.workers.worker_provider.base import BaseWorkerProvider, CellInfo, CellReconcileFn, StopWatchFn
from miles.utils.workers.worker_provider.kubernetes.core import cell_view, pod_view
from miles.utils.workers.worker_provider.kubernetes.core.pod_view import CellLabelKeys
from miles.utils.workers.worker_spec import NamedHostAndPorts

logger = logging.getLogger(__name__)


class KubernetesRunInfo(FrozenStrictBaseModel):
    namespace: str
    label_selector: str
    label_keys: CellLabelKeys


class KubernetesWorkerProvider(BaseWorkerProvider):
    def __init__(
        self,
        *,
        run: KubernetesRunInfo,
        pool_ids: list[str] | None,
        resync_period: float | None,
        category: str | None = None,
    ) -> None:
        self._run = run
        self._pool_ids = pool_ids
        self._category = category
        self._resync_period = resync_period
        self._loop: ReconcileLoop | None = None

    async def get_addrs(self, worker_name: str) -> NamedHostAndPorts:
        for cell_id in self.cell_ids():
            for worker in self._workers_of_cell(cell_id):
                if worker.name == worker_name:
                    return cell_view.addrs_of_worker(worker, run=self._run)
        raise AssertionError(f"no observed pod serves {worker_name}")

    def get_worker_infos(self, *, cell_ids: list[str]) -> list[list[WorkerInfo]]:
        return [
            cell_view.compute_worker_infos(cell_id, pods=self._pods_of_cell(cell_id), run=self._run)
            for cell_id in cell_ids
        ]

    async def watch_cells(self, reconcile: CellReconcileFn) -> StopWatchFn:
        def notify_cell(cell_id: str) -> Awaitable[None]:
            info = self.cell_info(cell_id)
            return reconcile(cell_id, info if info is not None and info.alive else None)

        async with AsyncExitStack() as watching:
            reflector = KubernetesReflector(
                kube_client=await watching.enter_async_context(_kubernetes_pod_api()),
                namespace=self._run.namespace,
                label_selector=_watched_pods_selector(
                    base_selector=self._run.label_selector,
                    pool_label_key=self._run.label_keys.pool_id,
                    pool_ids=self._pool_ids,
                ),
            )
            self._loop = await watching.enter_async_context(
                ReconcileLoop(
                    source=reflector.watch,
                    reconcile=notify_cell,
                    key_map=self._cell_ids_of_pod,
                    resync_period=self._resync_period,
                )
            )
            return watching.pop_all().aclose

    def cell_ids(self, *, pool_ids: list[str] | None = None, category: str | None = None) -> list[str]:
        return sorted(
            cell_id
            for cell_id in self._loop_or_fail().parent_keys()
            if (pods := self._pods_of_cell(cell_id)) and _pod_matches(pods[0], pool_ids=pool_ids, category=category)
        )

    def cell_info(self, cell_id: str) -> CellInfo | None:
        return cell_view.compute_cell_info(cell_id, pods=self._pods_of_cell(cell_id), run=self._run)

    def debug_cell_incarnation(self, cell_id: str) -> cell_view.CellIncarnation | None:
        return cell_view.compute_debug_cell_incarnation(cell_id, pods=self._pods_of_cell(cell_id))

    def pod_names_of_cell(self, cell_id: str) -> list[str]:
        return [pod.name for pod in self._pods_of_cell(cell_id)]

    def _cell_ids_of_pod(self, pod: Pod) -> frozenset[str]:
        parsed = pod_view.parse_pod(pod, self._run.label_keys)
        if parsed is None or not parsed.worker_metadata.dynamic_pool:
            return frozenset()
        if not _pod_matches(parsed, pool_ids=self._pool_ids, category=self._category):
            return frozenset()
        return frozenset({parsed.cell_id})

    def _workers_of_cell(self, cell_id: str) -> list[cell_view.KubernetesWorkerInfo]:
        return cell_view.workers_of_pods(self._pods_of_cell(cell_id), run=self._run)

    def _pods_of_cell(self, cell_id: str) -> list[pod_view.ParsedPod]:
        return pod_view.parse_pods(self._loop_or_fail().get_by_parent(cell_id), keys=self._run.label_keys)

    def _loop_or_fail(self) -> ReconcileLoop:
        assert self._loop is not None, "watch_cells must be running before the cells can be read"
        return self._loop


@asynccontextmanager
async def _kubernetes_pod_api() -> AsyncIterator[KubernetesAsyncioPodApi]:
    async with core_v1_api() as api:
        yield KubernetesAsyncioPodApi(core_v1_api=api)


def _watched_pods_selector(*, base_selector: str, pool_label_key: str, pool_ids: list[str] | None) -> str:
    if pool_ids is None:
        return base_selector
    if not pool_ids:
        return f"{base_selector},{_NO_POD_CARRIES_THIS_LABEL}"
    wanted = ",".join(sorted(pool_ids))
    return f"{base_selector},{pool_label_key} in ({wanted})"


_NO_POD_CARRIES_THIS_LABEL = "never-matches.invalid/watches-nothing"


def _pod_matches(parsed: pod_view.ParsedPod, *, pool_ids: list[str] | None, category: str | None) -> bool:
    if pool_ids is not None and parsed.pool_id not in pool_ids:
        return False
    if category is not None and parsed.worker_metadata.category != category:
        return False
    return True
