import asyncio
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from miles.utils.test_utils.fault_injector.actions.process import KillProcessAction, SegfaultProcessAction
from miles.utils.test_utils.fault_injector.actions.union import FaultAction
from miles.utils.test_utils.fault_injector.controller import FaultHookCommand, FaultHookOperation
from miles.utils.test_utils.fault_injector.models import (
    FaultHookRecord,
    FaultHookRequest,
    FaultHookStatus,
    ObservedFaultHookTarget,
)
from miles.utils.workers.cell_operations import kubernetes as cell_operations_kubernetes
from miles.utils.workers.cell_operations.base import StaleFaultTargetError
from miles.utils.workers.cell_operations.kubernetes import KubernetesCellOperations
from miles.utils.workers.rpc.client.misc import ServerRestartedError
from miles.utils.workers.rpc.common.protocol import ServerHealth
from miles.utils.workers.worker_handle import WorkerUnreachableError
from miles.utils.workers.worker_info import WorkerInfo
from miles.utils.workers.worker_provider.base import CellInfo
from miles.utils.workers.worker_provider.kubernetes.core.cell_view import CellIncarnation, PodIdentity


class FakeHandle:
    def __init__(
        self,
        name: str,
        *,
        calls: list[tuple[str, FaultHookCommand]],
        effect: str | Exception = "return",
    ) -> None:
        self._name = name
        self._calls = calls
        self._effect = effect

    async def read_health(self) -> Any:
        return SimpleNamespace(boot_uuid=f"boot-{self._name}", pod_uid=f"uid-{self._name}")

    async def control_fault_hook(self, *, command: FaultHookCommand) -> FaultHookRecord:
        self._calls.append((self._name, command))
        if self._effect == "unreachable":
            raise WorkerUnreachableError(f"{self._name} is gone")
        if self._effect == "never_answers":
            await asyncio.sleep(3600)
        if isinstance(self._effect, Exception):
            raise self._effect
        return FaultHookRecord(request=command.request, status=FaultHookStatus.FIRED, set_at=1.0, changed_at=2.0)


class FakeProvider:
    def __init__(
        self,
        infos: dict[str, CellInfo],
        *,
        start_delay: float = 0.0,
        handle_effect: str | Exception = "return",
        unserved_workers: tuple[str, ...] = (),
        hosted_cell_ids: tuple[str, ...] = (),
    ) -> None:
        self._infos = infos
        self._hosted_cell_ids = hosted_cell_ids
        self._start_delay = start_delay
        self._handle_effect = handle_effect
        self._unserved_workers = unserved_workers
        self.watches = 0
        self.commands: list[tuple[str, FaultHookCommand]] = []
        self.boot_pins: list[str | None] = []
        self.cell_id_queries: list[tuple[list[str] | None, str | None]] = []

    def get_worker_infos(self, *, cell_ids: list[str]) -> list[list[WorkerInfo]]:
        return [self._worker_infos_of_cell(cell_id) for cell_id in cell_ids]

    def get_handles_of_worker_infos(self, infos: list[WorkerInfo]) -> dict[str, FakeHandle]:
        return {
            info.name: FakeHandle(
                info.name,
                calls=self.commands,
                effect=self._handle_effect,
            )
            for info in infos
            if info.name not in self._unserved_workers
        }

    async def watch_cells(self, reconcile):
        self.watches += 1
        await asyncio.sleep(self._start_delay)
        return _stop_watching

    def cell_ids(self, *, pool_ids: list[str] | None = None, category: str | None = None) -> list[str]:
        self.cell_id_queries.append((pool_ids, category))
        return sorted(cell_id for cell_id, info in self._infos.items() if pool_ids is None or info.pool_id in pool_ids)

    def cell_info(self, cell_id: str) -> CellInfo | None:
        return self._infos.get(cell_id)

    def is_hosted_cell(self, cell_id: str) -> bool:
        return cell_id in self._hosted_cell_ids

    def pod_names_of_cell(self, cell_id: str) -> list[str]:
        info = self._infos.get(cell_id)
        return list(info.worker_names) if info is not None else []

    def debug_cell_incarnation(self, cell_id: str) -> Any:
        if (info := self._infos.get(cell_id)) is None:
            return None
        return SimpleNamespace(
            workers_hash=info.workers_hash, pods=[SimpleNamespace(uid=f"uid-{name}") for name in info.worker_names]
        )

    def _worker_infos_of_cell(self, cell_id: str) -> list[WorkerInfo]:
        info = self._infos.get(cell_id)
        return [
            WorkerInfo(
                name=name,
                generation=0,
                self_addrs={},
                gpu_ids=[],
                worker_class=None if name in self._unserved_workers else "fake.Worker",
            )
            for name in (info.worker_names if info is not None else [])
        ]


def _info(cell_id="trainer-engine-actor-0", pool_id="trainer-engine-actor", workers=("trainer-engine-actor-0-0",)):
    return CellInfo(
        cell_id=cell_id,
        pool_id=pool_id,
        alive=True,
        worker_names=list(workers),
        workers_hash="h",
        meta={},
    )


@pytest.fixture
def deleted(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, list[str]]]:
    recorded: list[tuple[str, list[str]]] = []

    async def fake_delete_pods(*, namespace: str, pod_names: list[str]) -> None:
        recorded.append((namespace, list(pod_names)))

    monkeypatch.setattr(cell_operations_kubernetes, "_delete_pods", fake_delete_pods)
    return recorded


def _operations(infos, *, start_delay: float = 0.0, handle_effect: str | Exception = "return", unserved_workers=()):
    provider = FakeProvider(
        infos, start_delay=start_delay, handle_effect=handle_effect, unserved_workers=unserved_workers
    )
    return KubernetesCellOperations(provider=provider, namespace="rl")


class TestCellInfos:
    def test_reports_the_cells_of_the_specs_it_was_asked_about(self):
        """A trainer handler must not list the inference cells that share the namespace."""
        infos = {"trainer-engine-actor-0": _info(), "engine-0": _info(cell_id="engine-0", pool_id="engine")}
        operations = _operations(infos)

        listed = asyncio.run(operations.cell_infos(pool_ids=["trainer-engine-actor"], category=None))

        assert list(listed) == ["trainer-engine-actor-0"]

    def test_forwards_the_category_to_the_watched_view(self):
        """The fault tolerance server selects rollout cells by category, which only the provider can match."""
        provider = FakeProvider({"engine-0": _info(cell_id="engine-0", pool_id="engine")})
        operations = KubernetesCellOperations(provider=provider, namespace="rl")

        asyncio.run(operations.cell_infos(pool_ids=None, category="inference-engine"))

        assert provider.cell_id_queries == [(None, "inference-engine")]

    def test_reports_nothing_when_no_cell_exists_yet(self):
        """A run whose pods are still being scheduled has no cells, which is not an error."""
        assert asyncio.run(_operations({}).cell_infos(pool_ids=["trainer-engine-actor"], category=None)) == {}


class TestWatching:
    def test_the_first_read_starts_the_watch_it_needs(self):
        """Nothing else starts it, and reading the store before the reflector filled it reports an empty run."""
        operations = _operations({"trainer-engine-actor-0": _info()})

        asyncio.run(operations.cell_infos(pool_ids=["trainer-engine-actor"], category=None))

        assert operations._provider.watches == 1

    def test_later_reads_reuse_the_watch_already_running(self, deleted):
        """A second reflector would double the apiserver load and leak the first one's session."""
        operations = _operations({"trainer-engine-actor-0": _info()})

        async def scenario():
            await operations.cell_infos(pool_ids=["trainer-engine-actor"], category=None)
            await operations.cell_infos(pool_ids=["trainer-engine-actor"], category=None)
            await operations.suspend(cell_id="trainer-engine-actor-0")

        asyncio.run(scenario())

        assert operations._provider.watches == 1

    def test_concurrent_first_reads_start_one_watch_between_them(self, deleted):
        """The api server gathers its handlers, which share one instance, so the very first request races itself."""
        operations = _operations({"trainer-engine-actor-0": _info()}, start_delay=0.05)

        async def scenario():
            await asyncio.gather(
                *[operations.cell_infos(pool_ids=["trainer-engine-actor"], category=None) for _ in range(3)]
            )

        asyncio.run(scenario())

        assert operations._provider.watches == 1

    async def test_a_failed_watch_is_retried_by_the_next_operation(self) -> None:
        """A failed watch propagates once and the next operation starts a fresh watch."""

        class FailingOnceProvider(FakeProvider):
            async def watch_cells(self, reconcile: Any) -> Any:
                self.watches += 1
                if self.watches == 1:
                    raise RuntimeError("watch failed")
                return _stop_watching

        provider = FailingOnceProvider({"trainer-engine-actor-0": _info()})
        operations = KubernetesCellOperations(provider=provider, namespace="rl")

        with pytest.raises(RuntimeError, match="watch failed"):
            await operations.cell_infos(pool_ids=["trainer-engine-actor"], category=None)

        listed = await operations.cell_infos(pool_ids=["trainer-engine-actor"], category=None)

        assert list(listed) == ["trainer-engine-actor-0"]
        assert provider.watches == 2

    async def test_cancelling_the_waiter_cancels_and_discards_its_watch(self) -> None:
        """A cancelled request must not leave its unfinished cell watch running in the background."""
        watch_started = asyncio.Event()
        watch_cancelled = asyncio.Event()

        class CancellationAwareProvider(FakeProvider):
            async def watch_cells(self, reconcile: Any) -> Any:
                self.watches += 1
                watch_started.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    watch_cancelled.set()

        provider = CancellationAwareProvider({"trainer-engine-actor-0": _info()})
        operations = KubernetesCellOperations(provider=provider, namespace="rl")
        waiter = asyncio.create_task(operations.cell_infos(pool_ids=["trainer-engine-actor"], category=None))
        await watch_started.wait()

        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter

        assert watch_cancelled.is_set()
        assert operations._watching is None


class TestSuspend:
    def test_deletes_the_pods_of_the_cell_in_the_runs_namespace(self, deleted):
        """Deleting them is the whole operation: the workload brings the group back by itself."""
        operations = _operations({"trainer-engine-actor-0": _info(workers=("p0", "p1"))})

        asyncio.run(operations.suspend(cell_id="trainer-engine-actor-0"))

        assert deleted == [("rl", ["p0", "p1"])]

    def test_touches_no_other_cell(self, deleted):
        """Healing one dp group must leave the others training."""
        infos = {
            "trainer-engine-actor-0": _info(workers=("a",)),
            "trainer-engine-actor-1": _info(cell_id="trainer-engine-actor-1", workers=("b",)),
        }

        asyncio.run(_operations(infos).suspend(cell_id="trainer-engine-actor-0"))

        assert deleted == [("rl", ["a"])]

    def test_refuses_a_cell_with_no_pods(self, deleted):
        """There is nothing to delete, and silently succeeding would report a heal that never happened."""
        with pytest.raises(AssertionError, match="no pods"):
            asyncio.run(_operations({}).suspend(cell_id="trainer-engine-actor-0"))

    def test_refuses_an_engine_cell_hosted_in_trainer_pods(self, deleted):
        """Its pods are the trainer's, so deleting them to heal one engine would take the trainer down too."""
        provider = FakeProvider(
            {"engine-0": _info(cell_id="engine-0", workers=("trainer-pod",))}, hosted_cell_ids=("engine-0",)
        )
        operations = KubernetesCellOperations(provider=provider, namespace="rl")

        with pytest.raises(AssertionError, match="colocated trainer cell"):
            asyncio.run(operations.suspend(cell_id="engine-0"))

        assert deleted == []


class TestDeletePods:
    async def test_delete_pods_uses_the_in_cluster_client_and_requested_namespace(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Pod deletion loads in-cluster config and targets every requested pod in its namespace."""
        config_loads: list[None] = []
        deletions: list[tuple[str, str]] = []

        class FakeApiClient:
            async def __aenter__(self) -> Any:
                return self

            async def __aexit__(self, *args: Any) -> None:
                return None

        class FakeCoreV1Api:
            def __init__(self, api_client: FakeApiClient) -> None:
                self.api_client = api_client

            async def delete_namespaced_pod(self, *, name: str, namespace: str) -> None:
                deletions.append((name, namespace))

        client_module = ModuleType("kubernetes_asyncio.client")
        client_module.ApiClient = FakeApiClient
        client_module.CoreV1Api = FakeCoreV1Api
        config_module = ModuleType("kubernetes_asyncio.config")
        config_module.load_incluster_config = lambda: config_loads.append(None)
        package = ModuleType("kubernetes_asyncio")
        package.client = client_module
        package.config = config_module
        monkeypatch.setitem(sys.modules, "kubernetes_asyncio", package)
        monkeypatch.setitem(sys.modules, "kubernetes_asyncio.client", client_module)
        monkeypatch.setitem(sys.modules, "kubernetes_asyncio.config", config_module)

        await cell_operations_kubernetes._delete_pods(namespace="training", pod_names=["pod-0", "pod-1"])

        assert config_loads == [None]
        assert deletions == [("pod-0", "training"), ("pod-1", "training")]


class TestResume:
    def test_says_it_cannot_promise_the_moment_a_cell_comes_back(self):
        """The workload recreates a deleted cell on its own schedule, so a caller that waited here would be lied to."""
        with pytest.raises(NotImplementedError, match="no moment to return at"):
            asyncio.run(_operations({"trainer-engine-actor-0": _info()}).resume(cell_id="trainer-engine-actor-0"))


class TestControlFaultHook:
    def test_returns_the_workers_fault_record(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A completed control call returns the worker's recorded outcome."""
        operations = _operations({"engine-0": _info(cell_id="engine-0", workers=("engine-0-0",))})
        command = _fault_command(monkeypatch=monkeypatch, operations=operations)

        result = asyncio.run(operations.control_fault_hook(command))

        assert result == FaultHookRecord(
            request=command.request, status=FaultHookStatus.FIRED, set_at=1.0, changed_at=2.0
        )
        assert operations._provider.commands == [("engine-0-0", command)]
        assert operations._provider.boot_pins == [None, "boot-engine-0-0"]

    def test_calls_the_worker_the_rank_picks(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A multi-pod cell is crashed by crashing one named rank, not whichever rank came first."""
        operations = _operations({"engine-0": _info(cell_id="engine-0", workers=("engine-0-0", "engine-0-1"))})
        command = _fault_command(monkeypatch=monkeypatch, operations=operations, rank=1)

        asyncio.run(operations.control_fault_hook(command))

        assert operations._provider.commands == [("engine-0-1", command)]
        assert operations._provider.boot_pins == [None, "boot-engine-0-1"]

    def test_passes_the_requested_action_to_the_worker(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The caller chose the failure mode, so the worker must not be crashed some other way."""
        operations = _operations({"engine-0": _info(cell_id="engine-0", workers=("engine-0-0",))})
        command = _fault_command(monkeypatch=monkeypatch, operations=operations, action=SegfaultProcessAction())

        asyncio.run(operations.control_fault_hook(command))

        assert operations._provider.commands == [("engine-0-0", command)]

    def test_a_worker_that_dies_before_answering_leaves_the_outcome_unknown(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A missing response cannot confirm the fault request was applied."""
        operations = _operations(
            {"engine-0": _info(cell_id="engine-0", workers=("engine-0-0",))}, handle_effect="unreachable"
        )
        command = _fault_command(monkeypatch=monkeypatch, operations=operations)

        with pytest.raises(WorkerUnreachableError, match="engine-0-0 is gone"):
            asyncio.run(operations.control_fault_hook(command))

        assert operations._provider.commands == [("engine-0-0", command)]

    def test_a_worker_that_never_answers_does_not_hang_the_caller(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A killed process leaves the rpc poll retrying for an hour, which would block the api server request."""
        monkeypatch.setattr(cell_operations_kubernetes, "CONTROL_FAULT_HOOK_TIMEOUT_SECONDS", 0.05)
        operations = _operations(
            {"engine-0": _info(cell_id="engine-0", workers=("engine-0-0",))}, handle_effect="never_answers"
        )
        command = _fault_command(monkeypatch=monkeypatch, operations=operations)

        with pytest.raises(TimeoutError):
            asyncio.run(operations.control_fault_hook(command))

        assert operations._provider.commands == [("engine-0-0", command)]

    def test_an_unexpected_rpc_failure_is_propagated(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """An unrelated RPC failure must not be mistaken for confirmation that the worker crashed."""
        operations = _operations(
            {"engine-0": _info(cell_id="engine-0", workers=("engine-0-0",))},
            handle_effect=RuntimeError("rpc protocol failed"),
        )
        command = _fault_command(monkeypatch=monkeypatch, operations=operations)

        with pytest.raises(RuntimeError, match="rpc protocol failed"):
            asyncio.run(operations.control_fault_hook(command))

    def test_a_rank_beyond_the_cell_is_rejected(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Injecting into a neighbouring cell by accident would corrupt the test's premise."""
        operations = _operations({"engine-0": _info(cell_id="engine-0", workers=("engine-0-0",))})
        command = _fault_command(monkeypatch=monkeypatch, operations=operations, rank=1)

        with pytest.raises(StaleFaultTargetError, match="no worker at index 1"):
            asyncio.run(operations.control_fault_hook(command))
        assert operations._provider.commands == []

    def test_a_negative_rank_is_rejected(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Negative indexing would silently select the last worker instead of failing."""
        operations = _operations({"engine-0": _info(cell_id="engine-0", workers=("engine-0-0", "engine-0-1"))})

        with pytest.raises(ValidationError, match="greater than or equal to 0"):
            _fault_command(monkeypatch=monkeypatch, operations=operations, rank=-1)
        assert operations._provider.commands == []

    def test_a_worker_that_is_not_served_over_rpc_is_rejected(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """There is no call to make, and succeeding here would report a crash that never happened."""
        operations = _operations(
            {"engine-0": _info(cell_id="engine-0", workers=("engine-0-0",))}, unserved_workers=("engine-0-0",)
        )
        command = _fault_command(monkeypatch=monkeypatch, operations=operations)

        with pytest.raises(NotImplementedError, match="not served over RPC"):
            asyncio.run(operations.control_fault_hook(command))
        assert operations._provider.commands == []


def _fault_command(
    *,
    monkeypatch: pytest.MonkeyPatch,
    operations: KubernetesCellOperations,
    rank: int = 0,
    action: FaultAction | None = None,
) -> FaultHookCommand:
    provider = operations._provider

    def build_handle(info: WorkerInfo, *, expected_boot_uuid: str | None = None) -> FakeHandle:
        provider.boot_pins.append(expected_boot_uuid)
        return provider.get_handles_of_worker_infos([info])[info.name]

    monkeypatch.setattr(cell_operations_kubernetes, "build_rpc_handle_of_worker_info", build_handle)
    return FaultHookCommand(
        operation=FaultHookOperation.SET,
        request=FaultHookRequest(
            request_id="test",
            action=KillProcessAction() if action is None else action,
            target=ObservedFaultHookTarget(
                cell_id="engine-0",
                rank=rank,
                workers_hash="h",
                boot_uuid=f"boot-engine-0-{rank}",
                pod_uid=f"uid-engine-0-{rank}",
            ),
        ),
    )


async def _stop_watching() -> None:
    return None


# ======================== fault target identity ========================


class _IdentityProvider:
    def __init__(self, infos: dict[str, CellInfo], *, handle_effect: Exception | None = None) -> None:
        self._infos = infos
        self.handle_effect = handle_effect
        self.healths: dict[str, ServerHealth] = {}
        self.listed_pod_uids: dict[str, list[str]] = {}
        self.vanished_cells: set[str] = set()
        self.dispatched: list[tuple[str, object]] = []
        self.boot_pins: list[str | None] = []

    async def watch_cells(self, reconcile: object) -> object:
        return _stop_watching_identity

    def get_worker_infos(self, *, cell_ids: list[str]) -> list[list[WorkerInfo]]:
        return [
            [
                WorkerInfo(name=name, generation=0, self_addrs={}, gpu_ids=[], worker_class="fake.Worker")
                for name in (self._infos[cell_id].worker_names if cell_id in self._infos else [])
            ]
            for cell_id in cell_ids
        ]

    def debug_cell_incarnation(self, cell_id: str) -> CellIncarnation | None:
        if cell_id in self.vanished_cells or (info := self._infos.get(cell_id)) is None:
            return None
        uids = self.listed_pod_uids.get(cell_id, [f"uid-{name}" for name in info.worker_names])
        return CellIncarnation(
            cell_id=cell_id,
            workers_hash=info.workers_hash,
            pods=[PodIdentity(name=name, uid=uid) for name, uid in zip(info.worker_names, uids, strict=True)],
        )

    def handle_of(self, info: WorkerInfo, *, expected_boot_uuid: str | None = None) -> "_IdentityHandle":
        self.boot_pins.append(expected_boot_uuid)
        return _IdentityHandle(info.name, provider=self)


class _IdentityHandle:
    def __init__(self, name: str, *, provider: _IdentityProvider) -> None:
        self._name = name
        self._provider = provider

    async def read_health(self) -> ServerHealth:
        default = ServerHealth(boot_uuid=f"boot-{self._name}", pod_uid=f"uid-{self._name}")
        return self._provider.healths.get(self._name, default)

    async def control_fault_hook(self, *, command: FaultHookCommand) -> None:
        self._provider.dispatched.append((self._name, command))
        if self._provider.handle_effect is not None:
            raise self._provider.handle_effect


def _identity_info(cell_id: str, workers: tuple[str, ...], workers_hash: str = "h") -> CellInfo:
    return CellInfo(
        cell_id=cell_id, pool_id="engine", alive=True, worker_names=list(workers), workers_hash=workers_hash, meta={}
    )


def _identity_operations(
    monkeypatch: pytest.MonkeyPatch, infos: dict[str, CellInfo], *, handle_effect: Exception | None = None
) -> KubernetesCellOperations:
    provider = _IdentityProvider(infos, handle_effect=handle_effect)
    monkeypatch.setattr(cell_operations_kubernetes, "build_rpc_handle_of_worker_info", provider.handle_of)
    return KubernetesCellOperations(provider=provider, namespace="rl")


async def _stop_watching_identity() -> None:
    return None


class TestObserveFaultTarget:
    async def test_names_the_rank_the_caller_picked_with_its_live_identity(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The observation binds the chosen rank to the cell hash, boot uuid and pod uid it answered with."""
        operations = _identity_operations(
            monkeypatch, {"engine-0": _identity_info("engine-0", ("engine-0-0", "engine-0-1"))}
        )

        target = await operations.observe_fault_target(cell_id="engine-0", rank=1)

        assert target == ObservedFaultHookTarget(
            cell_id="engine-0", rank=1, workers_hash="h", boot_uuid="boot-engine-0-1", pod_uid="uid-engine-0-1"
        )
        assert operations._provider.boot_pins == [None]

    @pytest.mark.parametrize(
        "health",
        [ServerHealth(boot_uuid=None, pod_uid="uid-engine-0-0"), ServerHealth(boot_uuid="boot", pod_uid=None)],
    )
    async def test_a_worker_that_cannot_prove_its_identity_is_not_a_target(
        self, monkeypatch: pytest.MonkeyPatch, health: ServerHealth
    ) -> None:
        """A missing boot uuid or pod uid would leave the later write unable to tell a replacement apart."""
        operations = _identity_operations(monkeypatch, {"engine-0": _identity_info("engine-0", ("engine-0-0",))})
        operations._provider.healths["engine-0-0"] = health

        with pytest.raises(StaleFaultTargetError, match="no boot or pod identity"):
            await operations.observe_fault_target(cell_id="engine-0", rank=0)

    async def test_a_worker_answering_from_a_pod_the_cell_no_longer_lists_is_not_a_target(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An old pod still answering at the address must not be taken for the cell's current member."""
        operations = _identity_operations(monkeypatch, {"engine-0": _identity_info("engine-0", ("engine-0-0",))})
        operations._provider.listed_pod_uids["engine-0"] = ["uid-replacement"]

        with pytest.raises(StaleFaultTargetError, match="no longer lists"):
            await operations.observe_fault_target(cell_id="engine-0", rank=0)

    async def test_a_cell_that_disappears_while_being_observed_is_not_a_target(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A cell gone between the worker listing and the incarnation read reports stale, not a half target."""
        operations = _identity_operations(monkeypatch, {"engine-0": _identity_info("engine-0", ("engine-0-0",))})
        operations._provider.vanished_cells.add("engine-0")

        with pytest.raises(StaleFaultTargetError, match="has disappeared"):
            await operations.observe_fault_target(cell_id="engine-0", rank=0)

    async def test_a_cell_that_no_longer_exists_has_no_target(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Observing an unknown cell is stale rather than an index error."""
        operations = _identity_operations(monkeypatch, {})

        with pytest.raises(StaleFaultTargetError, match="no worker at index 0"):
            await operations.observe_fault_target(cell_id="engine-0", rank=0)


class TestControlFaultHookRejectsAChangedTarget:
    async def test_a_new_cell_hash_is_refused_without_dispatch(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A cell whose membership moved on since the observation must not receive the fault."""
        operations = _identity_operations(monkeypatch, {"engine-0": _identity_info("engine-0", ("engine-0-0",))})
        operations._provider._infos["engine-0"] = _identity_info("engine-0", ("engine-0-0",), workers_hash="h2")

        with pytest.raises(StaleFaultTargetError, match="no longer matches"):
            await operations.control_fault_hook(
                FaultHookCommand(
                    operation=FaultHookOperation.SET,
                    request=FaultHookRequest(
                        request_id="test",
                        action=KillProcessAction(),
                        target=ObservedFaultHookTarget(
                            cell_id="engine-0",
                            rank=0,
                            workers_hash="h",
                            boot_uuid="boot-engine-0-0",
                            pod_uid="uid-engine-0-0",
                        ),
                    ),
                )
            )

        assert operations._provider.dispatched == []

    async def test_a_restarted_process_is_refused_without_dispatch(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A new boot uuid in the same pod means the observed process is gone."""
        operations = _identity_operations(monkeypatch, {"engine-0": _identity_info("engine-0", ("engine-0-0",))})
        operations._provider.healths["engine-0-0"] = ServerHealth(boot_uuid="boot-new", pod_uid="uid-engine-0-0")

        with pytest.raises(StaleFaultTargetError, match="no longer matches"):
            await operations.control_fault_hook(
                FaultHookCommand(
                    operation=FaultHookOperation.SET,
                    request=FaultHookRequest(
                        request_id="test",
                        action=KillProcessAction(),
                        target=ObservedFaultHookTarget(
                            cell_id="engine-0",
                            rank=0,
                            workers_hash="h",
                            boot_uuid="boot-engine-0-0",
                            pod_uid="uid-engine-0-0",
                        ),
                    ),
                )
            )

        assert operations._provider.dispatched == []

    async def test_a_same_named_replacement_pod_is_refused_without_dispatch(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A pod recreated under the old name answers with a new uid and must not take the old target."""
        operations = _identity_operations(monkeypatch, {"engine-0": _identity_info("engine-0", ("engine-0-0",))})
        operations._provider.healths["engine-0-0"] = ServerHealth(boot_uuid="boot-engine-0-0", pod_uid="uid-new")
        operations._provider.listed_pod_uids["engine-0"] = ["uid-new"]

        with pytest.raises(StaleFaultTargetError, match="no longer matches"):
            await operations.control_fault_hook(
                FaultHookCommand(
                    operation=FaultHookOperation.SET,
                    request=FaultHookRequest(
                        request_id="test",
                        action=KillProcessAction(),
                        target=ObservedFaultHookTarget(
                            cell_id="engine-0",
                            rank=0,
                            workers_hash="h",
                            boot_uuid="boot-engine-0-0",
                            pod_uid="uid-engine-0-0",
                        ),
                    ),
                )
            )

        assert operations._provider.dispatched == []

    async def test_a_worker_moved_to_another_rank_is_refused_without_dispatch(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The observed process now sitting at another rank is not what the target names."""
        operations = _identity_operations(
            monkeypatch, {"engine-0": _identity_info("engine-0", ("engine-0-0", "engine-0-1"))}
        )
        operations._provider._infos["engine-0"] = _identity_info("engine-0", ("engine-0-1", "engine-0-0"))

        with pytest.raises(StaleFaultTargetError, match="no longer matches"):
            await operations.control_fault_hook(
                FaultHookCommand(
                    operation=FaultHookOperation.SET,
                    request=FaultHookRequest(
                        request_id="test",
                        action=KillProcessAction(),
                        target=ObservedFaultHookTarget(
                            cell_id="engine-0",
                            rank=1,
                            workers_hash="h",
                            boot_uuid="boot-engine-0-1",
                            pod_uid="uid-engine-0-1",
                        ),
                    ),
                )
            )

        assert operations._provider.dispatched == []

    async def test_a_vanished_cell_is_refused_without_dispatch(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A cell deleted after the observation has no worker to send the fault to."""
        operations = _identity_operations(monkeypatch, {"engine-0": _identity_info("engine-0", ("engine-0-0",))})
        del operations._provider._infos["engine-0"]

        with pytest.raises(StaleFaultTargetError):
            await operations.control_fault_hook(
                FaultHookCommand(
                    operation=FaultHookOperation.SET,
                    request=FaultHookRequest(
                        request_id="test",
                        action=KillProcessAction(),
                        target=ObservedFaultHookTarget(
                            cell_id="engine-0",
                            rank=0,
                            workers_hash="h",
                            boot_uuid="boot-engine-0-0",
                            pod_uid="uid-engine-0-0",
                        ),
                    ),
                )
            )

        assert operations._provider.dispatched == []

    async def test_a_restart_caught_by_the_pinned_call_is_reported_stale(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A replacement racing the final check is refused by the boot pin and surfaces as a stale target."""
        operations = _identity_operations(
            monkeypatch,
            {"engine-0": _identity_info("engine-0", ("engine-0-0",))},
            handle_effect=ServerRestartedError("boot uuid mismatch"),
        )

        with pytest.raises(StaleFaultTargetError, match="changed its boot identity"):
            await operations.control_fault_hook(
                FaultHookCommand(
                    operation=FaultHookOperation.SET,
                    request=FaultHookRequest(
                        request_id="test",
                        action=KillProcessAction(),
                        target=ObservedFaultHookTarget(
                            cell_id="engine-0",
                            rank=0,
                            workers_hash="h",
                            boot_uuid="boot-engine-0-0",
                            pod_uid="uid-engine-0-0",
                        ),
                    ),
                )
            )

        assert operations._provider.boot_pins == [None, "boot-engine-0-0"]
