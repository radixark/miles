import asyncio
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from sglang.srt.constants import GPU_MEMORY_TYPE_CUDA_GRAPH, GPU_MEMORY_TYPE_KV_CACHE, GPU_MEMORY_TYPE_WEIGHTS
from tests.fast.ray.rollout.conftest import make_args, make_serving_registry

from miles.backends.sglang_utils.sglang_api_client import WorkerType
from miles.ray.rollout import inference_controller as inference_controller_module
from miles.ray.rollout.engine_topology_reporter import EngineTopologyReporter
from miles.ray.rollout.eval_fleet import EvalFleetInfo, EvalFleetPin
from miles.ray.rollout.inference_controller import (
    InferenceController,
    UpdatableEngines,
    _compute_server_cell_meta_from_info,
)
from miles.ray.rollout.rollout_server import RolloutServer
from miles.ray.rollout.server_cell import ServerCell, ServerCellMetadata
from miles.ray.specs.inference import InferenceEngineSpec, compute_router_pool_id
from miles.utils.args.configs.scaling import ScalingConfig
from miles.utils.audit_utils.checksum_utils import ChecksumCollectionFailure
from miles.utils.context_lock import ContextLock
from miles.utils.ft_utils.health_checker import ActivenessTracker
from miles.utils.workers.registration.hub import RegistrationHub
from miles.utils.workers.registration.models import RegisteredCellInfo, RegistrationSnapshot
from miles.utils.workers.rpc.client.handle import RpcWorkerHandle
from miles.utils.workers.rpc.common.metadata import collect_rpc_method_specs
from miles.utils.workers.worker_info import WorkerInfo
from miles.utils.workers.worker_provider.base import BaseWorkerProvider, CellInfo, CellReconcileFn, StopWatchFn
from miles.utils.workers.worker_spec import HostAndPort, NamedHostAndPorts

_RUN_UUID = "run-uuid-1"


def _make_cell_info(
    *,
    cell_id: str = "inference-engine-0-0-0",
    workers_hash: str = "pseudo-hash-0",
    alive: bool = True,
    model_id: str = "model-a",
    pool_id: str = "inference-engine-0-0",
) -> CellInfo:
    return CellInfo(
        cell_id=cell_id,
        pool_id=pool_id,
        alive=alive,
        worker_names=[f"{cell_id}-0"],
        workers_hash=workers_hash,
        meta=dict(
            model_id=model_id,
            worker_type="regular",
            num_gpus_per_engine=1,
            gpu_offset=0,
            sglang_api_key=None,
            needs_offload=False,
            update_weights=True,
            health_check_timeout_seconds=20,
        ),
    )


def _make_cell_meta(info: CellInfo) -> ServerCellMetadata:
    return ServerCellMetadata(
        model_id=info.meta["model_id"],
        worker_type=info.meta["worker_type"],
        cell_id=info.cell_id,
        num_gpus_per_engine=info.meta["num_gpus_per_engine"],
        gpu_offset=info.meta["gpu_offset"],
        sglang_api_key=info.meta["sglang_api_key"],
        worker_name=info.worker_names[0],
        needs_offload=info.meta["needs_offload"],
        update_weights=info.meta["update_weights"],
        health_check_timeout_seconds=20,
        workers_hash=info.workers_hash,
    )


class _RecordingServer:
    def __init__(
        self,
        all_server_cells: dict | None = None,
        *,
        model_name: str = "model",
        update_weights: bool = False,
        cells_gate: asyncio.Event | None = None,
        checksum_gate: asyncio.Event | None = None,
    ):
        self.all_server_cells = all_server_cells or {}
        self.health_checker_activeness = ActivenessTracker(active=True)
        self.update_weights = update_weights
        self.model_name = model_name
        self.calls: list[tuple] = []
        self.router_ip: str = "10.0.0.9"
        self.router_port: int = 31000
        self.engine_cells_calls = 0
        self.offload_tags: list = []
        self.onload_tags: list = []
        self.check_weights_kwargs: list[dict] = []
        self.waited_init_expected_num_cells = 0
        self.cells_timeouts: list[float] = []
        self.dispose_count = 0
        self._cells_gate = cells_gate
        self._checksum_gate = checksum_gate

    @property
    def normal_server_cells(self) -> dict:
        return {cell_id: cell for cell_id, cell in self.all_server_cells.items() if not cell.is_errored}

    @property
    def engine_cells(self) -> list:
        self.engine_cells_calls += 1
        return sorted(self.normal_server_cells.values(), key=lambda cell: cell.meta.gpu_offset)

    @property
    def api_clients(self) -> list:
        return [cell.api_client for cell in self.engine_cells]

    @property
    def engine_gpu_counts(self) -> list[int]:
        return [cell.meta.num_gpus_per_engine for cell in self.engine_cells]

    @property
    def engine_gpu_offsets(self) -> list[int]:
        return [cell.meta.gpu_offset for cell in self.engine_cells]

    @property
    def engine_cell_ids(self) -> list[str]:
        return [cell.meta.cell_id for cell in self.engine_cells]

    @property
    def engine_worker_types(self) -> list[WorkerType]:
        return [cell.meta.worker_type for cell in self.engine_cells]

    async def offload(self, tags=None):
        self.calls.append(("offload",))
        self.offload_tags.append(tags)

    async def onload(self, tags=None):
        self.onload_tags.append(tags)

    async def prepare_weight_update(self):
        pass

    async def dispose(self):
        self.dispose_count += 1

    async def check_weights(self, action, allow_quant_error=False, selector="all", skip_list=None, cell_ids=None):
        if self._checksum_gate is not None:
            await self._checksum_gate.wait()
        self.calls.append(("check_weights", action))
        self.check_weights_kwargs.append(
            dict(
                action=action,
                allow_quant_error=allow_quant_error,
                selector=selector,
                skip_list=skip_list,
                cell_ids=cell_ids,
            )
        )
        return [self.model_name]

    async def add_cell(self, cell_meta: ServerCellMetadata):
        self.calls.append(("add", cell_meta.cell_id))
        self.all_server_cells[cell_meta.cell_id] = SimpleNamespace(meta=cell_meta, is_errored=False)

    async def remove_cell(self, cell_id: str):
        self.calls.append(("remove", cell_id))
        del self.all_server_cells[cell_id]

    async def wait_init_expected_num_cells(self, timeout: float = 3600.0) -> None:
        if self._cells_gate is not None:
            await self._cells_gate.wait()
        self.waited_init_expected_num_cells += 1
        self.cells_timeouts.append(timeout)


class _AbortRecordingServer:
    def __init__(
        self,
        name: str,
        *,
        started: list[str],
        completed: list[str],
        error: Exception | None = None,
        scheduling_turns: int = 1,
    ) -> None:
        self.name = name
        self.started = started
        self.completed = completed
        self.error = error
        self.scheduling_turns = scheduling_turns

    async def abort_all(self) -> None:
        self.started.append(self.name)
        for _ in range(self.scheduling_turns):
            await asyncio.sleep(0)
        if self.error is not None:
            raise self.error
        self.completed.append(self.name)


class _RecordingRemoteMethod:
    def __init__(self) -> None:
        self.calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    async def remote(self, *args: Any, **kwargs: Any) -> None:
        self.calls.append((args, kwargs))


class _FakeUpdatableCell:
    def __init__(
        self,
        workers_hash: str,
        *,
        cell_id: str = "engine-0",
        api_client: object | None = None,
        num_gpus_per_engine: int = 1,
        gpu_offset: int = 0,
        worker_type: WorkerType = WorkerType.REGULAR,
    ):
        self.meta = SimpleNamespace(
            workers_hash=workers_hash,
            cell_id=cell_id,
            num_gpus_per_engine=num_gpus_per_engine,
            gpu_offset=gpu_offset,
            worker_type=worker_type,
        )
        self.api_client = api_client
        self.kv_released = False
        self.is_uninitialized = False
        self.marked_ready = 0
        self.marked_errored = 0
        self.finished_versions: list[str | None] = []
        self.mark_errored_error: Exception | None = None
        self.is_errored = False
        self.is_pending_weights = True
        self.is_serving = False
        self.is_pending_weights_or_serving = True

    async def mark_weights_ready(self, *, weight_version=None) -> None:
        self.marked_ready += 1
        self.finished_versions.append(weight_version)

    async def mark_errored(self) -> None:
        self.marked_errored += 1
        if self.mark_errored_error is not None:
            raise self.mark_errored_error
        self.is_errored = True
        self.is_pending_weights = False
        self.is_pending_weights_or_serving = False


class _TickingCell:
    def __init__(self, cell_id: str = "engine-0"):
        self.meta = SimpleNamespace(cell_id=cell_id)
        self.tick_count = 0

    async def tick(self) -> None:
        self.tick_count += 1


class _GatedInitCell:
    """A colocated cell whose engine is up as soon as its init, held back by the gate, returns."""

    def __init__(self, init_gate: asyncio.Event):
        self.is_errored = False
        self.is_uninitialized = True
        self.is_pending_weights_or_serving = False
        self.init_started = asyncio.Event()
        self._init_gate = init_gate

    async def init(self) -> None:
        self.init_started.set()
        await self._init_gate.wait()
        self.is_uninitialized = False
        self.is_pending_weights_or_serving = True


class _RecordingEvalFleet:
    def __init__(self, args: Namespace, *, srv):
        self.args = args
        self.srv = srv

    async def dispose(self) -> None:
        return None


def _engine_pool_ids(args: Namespace) -> list[str]:
    return [spec.name for spec in InferenceEngineSpec.create(args)]


class _FakeWorkerProvider(BaseWorkerProvider):
    def __init__(self, cell_infos: list[CellInfo], *, pool_ids: list[str] | None = None) -> None:
        self._cell_infos = cell_infos
        self._pools = pool_ids or []
        self._worker_manager_handle = SimpleNamespace(inject_fault=_RecordingRemoteMethod())
        self.watched_pool_ids: list[str] | None = None
        self.initialized = False
        self.stop_watch_calls = 0

    async def init(self) -> None:
        self.initialized = True

    async def get_addrs(self, worker_name: str) -> NamedHostAndPorts:
        raise AssertionError(f"the controller must not ask this fake for {worker_name}")

    def get_worker_infos(self, *, cell_ids: list[str]) -> list[list[WorkerInfo]]:
        return [[] for _ in cell_ids]

    async def watch_cells(self, reconcile: CellReconcileFn) -> StopWatchFn:
        assert self.initialized, "the controller must init the provider before observing its cells"
        self.watched_pool_ids = list(self._pools)
        for info in self._cell_infos:
            if info.pool_id in self._pools:
                await reconcile(info.cell_id, info)

        async def _stop_watch() -> None:
            self.stop_watch_calls += 1

        return _stop_watch


class _RecordingInferenceControllerEvalFleet:
    def __init__(self, info: EvalFleetInfo):
        self._info = info
        self.pins: list[dict] = []
        self.checked_versions: list[str] = []

    async def info(self) -> EvalFleetInfo:
        return self._info

    async def pin(self, checkpoint_dir: str, weight_version: str) -> EvalFleetPin:
        self.pins.append(dict(checkpoint_dir=checkpoint_dir, weight_version=weight_version))
        return EvalFleetPin(skip_reason=None)

    async def check_version(self, weight_version: str) -> EvalFleetPin:
        self.checked_versions.append(weight_version)
        return EvalFleetPin(skip_reason=None)


def _make_controller(
    servers: dict,
    *,
    engine_provider: BaseWorkerProvider | None = None,
    registration_hub: RegistrationHub | None = None,
) -> InferenceController:
    engines = registration_hub if registration_hub is not None else engine_provider
    engines = engines if engines is not None else _FakeWorkerProvider([])

    controller = InferenceController.__new__(InferenceController)
    controller.args = SimpleNamespace(
        debug_train_only=False,
        use_fault_tolerance=False,
        ci_test=False,
        colocate=False,
        offload_rollout_level=["kv_cache", "weight"],
        run_uuid=_RUN_UUID,
    )
    controller.servers = servers
    controller.context_lock = ContextLock("InferenceController")
    controller._engine_provider = engines
    controller._router_providers = [_FakeWorkerProvider([])]
    controller._engine_topology_reporter = EngineTopologyReporter()
    controller._published_protocol_receipts = {}
    controller._active_weight_update_key = None
    return controller


class TestAbortModel:
    @pytest.mark.asyncio
    async def test_aborting_one_policy_preserves_other_policies_and_evaluation(self, monkeypatch):
        started, completed = [], []
        controller = _make_controller(
            {
                name: _AbortRecordingServer(name, started=started, completed=completed)
                for name in ("policy-a", "policy-b", "eval")
            }
        )
        from miles.rollout.inference_rollout import inference_rollout_train

        async def agent_cleanup(args):
            pass

        monkeypatch.setattr(inference_rollout_train, "call_agent_abort_hook", agent_cleanup)
        args = Namespace(
            dynamo_config=object(),
            partial_rollout=True,
            sglang_router_ip="train-a",
            sglang_router_port=8000,
            sglang_model_routers={
                "policy-a": ("train-a", 8000),
                "policy-b": ("train-b", 8000),
                "eval": ("eval", 8000),
            },
        )
        state = SimpleNamespace(
            args=args, aborted=False, inference_controller_provider=SimpleNamespace(get_handle=lambda name: controller)
        )
        await inference_rollout_train.abort(state, set(), rollout_id=0)
        assert started == completed == ["policy-a"]

    @pytest.mark.parametrize("model_id", [None, "", "missing"])
    @pytest.mark.asyncio
    async def test_missing_or_unknown_model_never_falls_back_to_global_abort(self, model_id):
        started, completed = [], []
        controller = _make_controller(
            {"policy-a": _AbortRecordingServer("policy-a", started=started, completed=completed)}
        )
        with pytest.raises(ValueError, match="Unknown inference model"):
            await controller.abort_model(model_id=model_id)
        assert started == completed == []


class TestAbortAll:
    async def test_abort_all_reaches_every_server_before_propagating_the_first_failure(self) -> None:
        """Every server is aborted to completion before the first fleet failure is propagated."""
        started: list[str] = []
        completed: list[str] = []
        first_failure = RuntimeError("first server refused abort")
        controller = _make_controller(
            {
                "first": _AbortRecordingServer(
                    "first",
                    started=started,
                    completed=completed,
                    error=first_failure,
                ),
                "second": _AbortRecordingServer(
                    "second",
                    started=started,
                    completed=completed,
                    scheduling_turns=2,
                ),
            }
        )

        with pytest.raises(RuntimeError) as exc_info:
            await controller.abort_all()

        assert exc_info.value is first_failure
        assert set(started) == {"first", "second"}
        assert completed == ["second"]


class TestHealthCheckerActiveness:
    @pytest.mark.asyncio
    async def test_offload_pauses_probing_before_putting_engines_to_sleep(self):
        """A slept engine cannot answer /health_generate, so probing must stop first."""
        srv = _RecordingServer()
        controller = _make_controller({"default": srv})

        await controller.offload()

        assert not srv.health_checker_activeness.get().active
        assert srv.calls == [("offload",)]

    @pytest.mark.asyncio
    async def test_starting_a_weight_update_pauses_probing(self):
        """Engines are unusable while their weights are being replaced."""
        srv = _RecordingServer()
        controller = _make_controller({"default": srv})

        info = await controller.start_update_weights()
        await controller.end_update_weights(
            snapshot_cell_id_to_hashes=info.snapshot_cell_id_to_hashes, failed_cell_ids=[]
        )

        assert not srv.health_checker_activeness.get().active

    @pytest.mark.asyncio
    async def test_preparing_a_rollout_resumes_probing(self):
        """Probing comes back exactly when the engines start serving traffic again."""
        srv = _RecordingServer()
        controller = _make_controller({"default": srv})
        srv.health_checker_activeness.bump_active(False)

        await controller.prepare_rollout(rollout_id=0)

        assert srv.health_checker_activeness.get().active

    @pytest.mark.asyncio
    async def test_preparing_a_rollout_awaits_the_engine_topology_report(self, monkeypatch):
        """The topology report is a coroutine, so prepare_rollout must await it instead of leaving it unscheduled."""
        awaited: list[tuple[dict, _FakeWorkerProvider]] = []

        async def _record(servers: dict, *, provider: _FakeWorkerProvider) -> None:
            awaited.append((servers, provider))

        servers = {"default": _RecordingServer()}
        engine_provider = _FakeWorkerProvider([])
        controller = _make_controller(servers, engine_provider=engine_provider)
        monkeypatch.setattr(controller._engine_topology_reporter, "report_if_changed", _record)

        await controller.prepare_rollout(rollout_id=0)

        assert awaited == [(servers, engine_provider)]

    @pytest.mark.asyncio
    async def test_preparing_an_eval_resumes_probing(self):
        """Eval drives the same engines as a rollout does."""
        srv = _RecordingServer()
        controller = _make_controller({"default": srv})
        srv.health_checker_activeness.bump_active(False)

        await controller.prepare_eval()

        assert srv.health_checker_activeness.get().active


class TestReconcile:
    @pytest.fixture
    def servers(self) -> dict[str, _RecordingServer]:
        return {"model-a": _RecordingServer(), "model-b": _RecordingServer()}

    @pytest.mark.asyncio
    async def test_an_observed_untracked_cell_is_added_to_its_model_server(self, servers):
        """A newly observed engine cell lands in the server named by its model_id meta."""
        controller = _make_controller(servers)
        info = _make_cell_info()

        await controller._reconcile(info.cell_id, info)

        assert servers["model-a"].calls == [("add", info.cell_id)]

    @pytest.mark.asyncio
    async def test_a_second_models_cell_is_routed_to_that_models_server(self, servers):
        """Routing is by model_id, so model-b's cell must not be absorbed by the first server."""
        controller = _make_controller(servers)
        info = _make_cell_info(cell_id="inference-engine-1-0-0", model_id="model-b", pool_id="inference-engine-1-0")

        await controller._reconcile(info.cell_id, info)

        assert servers["model-a"].calls == []
        assert servers["model-b"].calls == [("add", info.cell_id)]

    @pytest.mark.asyncio
    async def test_a_disappeared_tracked_cell_is_removed(self, servers):
        """A tracked cell reported as gone is removed even though no meta is observable."""
        info = _make_cell_info()
        servers["model-a"].all_server_cells[info.cell_id] = SimpleNamespace(meta=_make_cell_meta(info))
        controller = _make_controller(servers)

        await controller._reconcile(info.cell_id, None)

        assert servers["model-a"].calls == [("remove", info.cell_id)]
        assert servers["model-a"].all_server_cells == {}

    @pytest.mark.asyncio
    async def test_a_disappeared_cell_is_removed_from_its_owning_server(self, servers):
        """The owner scan must find the server that actually tracks the cell, not the first one."""
        info = _make_cell_info(cell_id="inference-engine-1-0-0", model_id="model-b", pool_id="inference-engine-1-0")
        servers["model-b"].all_server_cells[info.cell_id] = SimpleNamespace(meta=_make_cell_meta(info))
        controller = _make_controller(servers)

        await controller._reconcile(info.cell_id, None)

        assert servers["model-a"].calls == []
        assert servers["model-b"].calls == [("remove", info.cell_id)]
        assert servers["model-b"].all_server_cells == {}

    @pytest.mark.asyncio
    async def test_a_workers_hash_change_replaces_the_cell(self, servers):
        """A relaunched cell (new workers_hash) is removed then re-added, in that order."""
        old_info = _make_cell_info(workers_hash="pseudo-hash-0")
        servers["model-a"].all_server_cells[old_info.cell_id] = SimpleNamespace(meta=_make_cell_meta(old_info))
        controller = _make_controller(servers)
        new_info = _make_cell_info(workers_hash="pseudo-hash-1")

        await controller._reconcile(new_info.cell_id, new_info)

        assert servers["model-a"].calls == [("remove", new_info.cell_id), ("add", new_info.cell_id)]
        assert servers["model-b"].calls == []

    @pytest.mark.asyncio
    async def test_an_unchanged_tracked_cell_is_a_noop(self, servers):
        """A tracked cell observed with the same workers_hash triggers no bookkeeping change."""
        info = _make_cell_info()
        servers["model-a"].all_server_cells[info.cell_id] = SimpleNamespace(meta=_make_cell_meta(info))
        controller = _make_controller(servers)

        await controller._reconcile(info.cell_id, info)

        assert servers["model-a"].calls == []

    @pytest.mark.asyncio
    async def test_a_disappeared_untracked_cell_is_a_noop(self, servers):
        """A vanished cell that was never tracked (e.g. a router) triggers nothing."""
        controller = _make_controller(servers)

        await controller._reconcile("miles-router-0-0", None)

        assert servers["model-a"].calls == []
        assert servers["model-b"].calls == []


def _patch_init(monkeypatch: pytest.MonkeyPatch, *, servers: dict[str, _RecordingServer]) -> None:
    async def _fake_create_rollout_servers(args: Namespace, **kwargs: Any) -> dict[str, _RecordingServer]:
        return servers

    async def _fake_resolve_router_addrs(args: Namespace, **kwargs: Any) -> dict[str, HostAndPort]:
        return {name: HostAndPort(host="10.0.0.1", port=30000) for name in servers}

    monkeypatch.setattr(inference_controller_module, "create_rollout_servers", _fake_create_rollout_servers)
    monkeypatch.setattr(inference_controller_module, "resolve_router_addrs", _fake_resolve_router_addrs)


class _RefusingWorkerProvider(_FakeWorkerProvider):
    """A provider a run must never touch, so touching it is the failure."""

    def __init__(self) -> None:
        super().__init__([])

    async def init(self) -> None:
        raise AssertionError("debug_train_only must not init any worker provider")

    async def watch_cells(self, reconcile: CellReconcileFn) -> StopWatchFn:
        raise AssertionError("debug_train_only must not watch cells")


async def _init_controller(args: Namespace, *, engine_provider: _FakeWorkerProvider) -> None:
    controller = InferenceController(args, engine_provider=engine_provider, router_providers=[_FakeWorkerProvider([])])
    await controller.init()
    await controller.dispose()


class TestReconcileAfterAFailedInit:
    @pytest.mark.asyncio
    async def test_an_unchanged_observation_rebuilds_a_cell_whose_init_failed(self, monkeypatch):
        """A cell kept after a failed init keeps matching its own observation, so the identical next sweep never retries it."""
        init_calls: list[str] = []

        async def _record_then_raise(cell: ServerCell) -> None:
            init_calls.append(cell.meta.cell_id)
            raise RuntimeError("injected init failure")

        async def _record(cell: ServerCell) -> None:
            init_calls.append(cell.meta.cell_id)

        controller = _make_controller({})
        srv = RolloutServer(
            serving_registry=make_serving_registry(),
            all_server_cells={},
            args=make_args(colocate=False, ft_components=[]),
            context_lock=controller.context_lock,
            engine_provider=_FakeWorkerProvider([]),
        )
        controller.servers = {"model-a": srv}
        info = _make_cell_info()
        monkeypatch.setattr(ServerCell, "init", _record_then_raise)

        with pytest.raises(RuntimeError, match="injected init failure"):
            await controller._reconcile(info.cell_id, info)

        monkeypatch.setattr(ServerCell, "init", _record)
        await controller._reconcile(info.cell_id, info)

        assert init_calls == [info.cell_id, info.cell_id]
        assert list(srv.all_server_cells) == [info.cell_id]
        async with controller.context_lock:
            await srv.dispose()

    @pytest.mark.asyncio
    async def test_a_cell_whose_init_failed_is_not_reported_as_a_live_cell(self, monkeypatch):
        """A dropped cell must vanish from the status surface, otherwise the dashboard shows an engine nobody owns."""
        controller = _make_controller({})
        srv = RolloutServer(
            serving_registry=make_serving_registry(),
            all_server_cells={},
            args=make_args(colocate=False, ft_components=[]),
            context_lock=controller.context_lock,
            engine_provider=_FakeWorkerProvider([]),
        )
        controller.servers = {"model-a": srv}
        info = _make_cell_info()
        monkeypatch.setattr(ServerCell, "init", _raise_async)

        with pytest.raises(RuntimeError, match="injected init failure"):
            await controller._reconcile(info.cell_id, info)

        assert await controller.get_cell_statuses() == {}


class TestPerModelHealthCheckerActiveness:
    @staticmethod
    def _controller(*model_ids: str) -> tuple[InferenceController, dict[str, _RecordingServer]]:
        servers = {model_id: _RecordingServer(model_name=model_id) for model_id in model_ids}
        return _make_controller(servers), servers

    @pytest.mark.asyncio
    async def test_a_weight_update_pauses_only_the_probing_of_its_own_policy(self):
        """The other policy keeps serving through this window, and an unprobed engine is not healed."""
        controller, servers = self._controller("solver", "verifier")
        servers["solver"].update_weights = True
        before = servers["verifier"].health_checker_activeness.get()

        await controller.start_update_weights(model_id="solver")

        assert not servers["solver"].health_checker_activeness.get().active
        assert servers["verifier"].health_checker_activeness.get() == before

    @pytest.mark.asyncio
    async def test_a_rollout_of_one_policy_does_not_resume_the_probing_of_another(self):
        """This is the race: verifier's next round used to un-pause probing of solver's engines
        mid-broadcast, so the checker reported a live cell unhealthy and recycled it."""
        controller, servers = self._controller("solver", "verifier")
        async with controller.context_lock:
            await controller._health_monitoring_pause("solver")

        await controller.prepare_rollout(rollout_id=0, model_id="verifier")

        assert not servers["solver"].health_checker_activeness.get().active
        assert servers["verifier"].health_checker_activeness.get().active

    @pytest.mark.asyncio
    async def test_a_policy_that_finished_training_leaves_its_engines_probed_again(self):
        """Its last round ends with a weight update, and no later rollout of its own would ever un-pause it."""
        controller, servers = self._controller("solver", "verifier")
        servers["solver"].update_weights = True
        await controller.start_update_weights(model_id="solver")
        await controller.end_update_weights({}, failed_cell_ids=[])

        await controller.prepare_eval(model_id="solver")

        assert servers["solver"].health_checker_activeness.get().active
        assert servers["verifier"].health_checker_activeness.get().active

    @pytest.mark.asyncio
    async def test_a_rollout_without_a_model_id_resumes_every_policy(self):
        """A single policy run names no model, and must keep resuming the whole fleet."""
        controller, servers = self._controller("solver", "verifier")
        for srv in servers.values():
            srv.health_checker_activeness.bump_active(False)

        await controller.prepare_rollout(rollout_id=0)

        assert all(srv.health_checker_activeness.get().active for srv in servers.values())

    @pytest.mark.asyncio
    async def test_offloading_pauses_every_policy(self):
        """Colocate offloads the whole fleet at once, so every model stops answering probes."""
        controller, servers = self._controller("solver", "verifier")

        await controller.offload()

        assert not any(srv.health_checker_activeness.get().active for srv in servers.values())

    @pytest.mark.asyncio
    async def test_an_eval_resumes_every_policy(self):
        """Eval names no model either; it drives whatever fleet the run deployed."""
        controller, servers = self._controller("solver", "verifier")
        for srv in servers.values():
            srv.health_checker_activeness.bump_active(False)

        await controller.prepare_eval()

        assert all(srv.health_checker_activeness.get().active for srv in servers.values())


class TestInitSubscription:
    @pytest.mark.asyncio
    async def test_init_initializes_the_provider_before_reading_anything_from_it(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        """A provider that discovers its engines in init() answers an empty fleet until then, so the
        router addresses and the startup barrier would both be sized against nothing."""
        order: list[str] = []

        class _OrderRecordingProvider(_FakeWorkerProvider):
            async def init(self) -> None:
                order.append("init")
                await super().init()

            async def watch_cells(self, reconcile: CellReconcileFn) -> StopWatchFn:
                order.append("watch_cells")
                return await super().watch_cells(reconcile)

        async def _fake_create_rollout_servers(args: Namespace, **kwargs: Any) -> dict[str, _RecordingServer]:
            order.append("create_rollout_servers")
            return {"default": _RecordingServer()}

        async def _fake_resolve_router_addrs(args: Namespace, **kwargs: Any) -> dict[str, HostAndPort]:
            order.append("resolve_router_addrs")
            return {"default": HostAndPort(host="10.0.0.1", port=30000)}

        monkeypatch.setattr(inference_controller_module, "create_rollout_servers", _fake_create_rollout_servers)
        monkeypatch.setattr(inference_controller_module, "resolve_router_addrs", _fake_resolve_router_addrs)
        args = make_args()
        provider = _OrderRecordingProvider([], pool_ids=_engine_pool_ids(args))

        await _init_controller(args, engine_provider=provider)

        assert order == ["init", "resolve_router_addrs", "create_rollout_servers", "watch_cells"]

    @pytest.mark.asyncio
    async def test_init_watches_the_engine_provider_it_was_handed(self, monkeypatch: pytest.MonkeyPatch):
        """The pools are the provider's own, so the controller may only open a watch on what it was given."""
        args = make_args()
        provider = _FakeWorkerProvider([], pool_ids=_engine_pool_ids(args))
        _patch_init(monkeypatch, servers={"default": _RecordingServer()})

        await _init_controller(args, engine_provider=provider)

        assert provider.watched_pool_ids == _engine_pool_ids(args)
        assert compute_router_pool_id(0) not in provider.watched_pool_ids
        assert "session-server" not in provider.watched_pool_ids

    @pytest.mark.asyncio
    async def test_init_subscribes_narrowly_enough_to_never_see_a_router_cell(self, monkeypatch: pytest.MonkeyPatch):
        """A router cell carries no engine meta, so reading one as engine meta would kill startup; the
        controller is safe because it subscribes to the engine pools alone."""
        args = make_args()
        assert compute_router_pool_id(0) not in _engine_pool_ids(args)

        router_info = CellInfo(
            cell_id="inference-router-0-0",
            pool_id=compute_router_pool_id(0),
            alive=True,
            worker_names=["inference-router-0-0-0"],
            workers_hash="pseudo-hash-router",
            meta={},
        )
        engine_info = _make_cell_info(model_id="default", pool_id=_engine_pool_ids(args)[0])
        provider = _FakeWorkerProvider([router_info, engine_info], pool_ids=_engine_pool_ids(args))
        srv = _RecordingServer()
        _patch_init(monkeypatch, servers={"default": srv})

        await _init_controller(args, engine_provider=provider)

        assert srv.calls == [("add", engine_info.cell_id)]


class TestEngineMetaContract:
    def test_the_real_spec_meta_roundtrips_into_server_cell_metadata(self, tmp_path: Path):
        """The engine spec's meta dict and the driver-side reader share one key set, pinned end to end."""
        config_path: Path = tmp_path / "sglang.yaml"
        config_path.write_text(
            "sglang:\n"
            "  - name: default\n"
            "    server_groups:\n"
            "      - worker_type: decode\n"
            "        num_gpus: 4\n"
            "        num_gpus_per_engine: 2\n"
        )
        args = make_args(sglang_config=str(config_path), rollout_num_gpus=4, sglang_api_key="from-args")
        (spec,) = InferenceEngineSpec.create(args)

        info = CellInfo(
            cell_id="inference-engine-0-0-1",
            pool_id=spec.name,
            alive=True,
            worker_names=["inference-engine-0-0-1-0"],
            workers_hash="pseudo-hash-0",
            meta=spec.compute_static_meta(ScalingConfig(sglang_scaling=args.sglang_scaling)).resolve(cell_index=1),
        )

        assert _compute_server_cell_meta_from_info(info) == ServerCellMetadata(
            model_id="default",
            worker_type="decode",
            cell_id="inference-engine-0-0-1",
            num_gpus_per_engine=2,
            gpu_offset=2,
            sglang_api_key="from-args",
            worker_name="inference-engine-0-0-1-0",
            needs_offload=False,
            update_weights=True,
            health_check_timeout_seconds=20,
            workers_hash="pseudo-hash-0",
        )


class TestUpdateWeightsLockWindow:
    @pytest.mark.asyncio
    async def test_the_lock_is_held_from_start_until_end_update_weights(self):
        """start_update_weights opens a lock window that only end_update_weights closes."""
        controller = _make_controller({})

        info = await controller.start_update_weights()
        assert controller.context_lock.locked

        await controller.end_update_weights(
            snapshot_cell_id_to_hashes=info.snapshot_cell_id_to_hashes, failed_cell_ids=[]
        )
        assert not controller.context_lock.locked

    @pytest.mark.asyncio
    async def test_abort_update_weights_closes_the_window_without_marking_weights_ready(self):
        """A sync that failed on the trainer must release the lock while leaving every cell pending."""
        controller = _make_controller({})

        await controller.start_update_weights()
        assert controller.context_lock.locked

        await controller.abort_update_weights()
        assert not controller.context_lock.locked

    async def test_aborting_without_a_pending_update_leaves_the_controller_usable(self) -> None:
        """A takeover without an interrupted weight update must still reset the fleet."""
        controller = _make_controller({})

        await controller.abort_update_weights()
        await controller.prepare_eval()

        assert not controller.context_lock.locked

    async def test_aborting_an_update_does_not_release_an_ordinary_active_call(self) -> None:
        """Recovery may release an abandoned update window but never another call's lock."""
        controller = _make_controller({})

        async with controller.context_lock:
            await asyncio.create_task(controller.abort_update_weights())
            assert controller.context_lock.locked
            assert controller.context_lock.held_in_current_context

    @staticmethod
    def _disposable_controller(srv: _RecordingServer, **arg_overrides: Any) -> InferenceController:
        controller = InferenceController(
            make_args(**arg_overrides), engine_provider=_FakeWorkerProvider([]), router_providers=[]
        )
        controller.servers = {"default": srv}
        return controller

    async def test_dispose_closes_a_window_its_script_left_open(self) -> None:
        """The script disposes the controller as it leaves, so nobody is left to end the update dispose waits for."""
        srv = _RecordingServer()
        controller = self._disposable_controller(srv)
        await controller.start_update_weights()

        await asyncio.wait_for(controller.dispose(), timeout=1)

        assert srv.dispose_count == 1
        assert not controller.context_lock.locked

    async def test_dispose_is_not_wedged_by_a_window_that_opens_while_it_waits(self) -> None:
        """A script cancelled while its update starts disposes at once, and the start still finishes afterwards."""
        init_gate = asyncio.Event()
        cell = _GatedInitCell(init_gate)
        srv = _RecordingServer({"engine-0": cell})
        controller = self._disposable_controller(srv, colocate=True)

        starting = asyncio.create_task(controller.start_update_weights())
        await asyncio.wait_for(cell.init_started.wait(), timeout=1)
        disposing = asyncio.create_task(controller.dispose())
        await asyncio.sleep(0)
        assert not disposing.done()
        init_gate.set()

        await asyncio.wait_for(starting, timeout=1)
        await asyncio.wait_for(disposing, timeout=1)

        assert srv.dispose_count == 1
        assert not controller.context_lock.locked

    @pytest.mark.asyncio
    async def test_reconcile_waits_while_the_update_weights_window_is_open(self):
        """A concurrent reconcile must not mutate the engine set mid weight update."""
        controller = _make_controller({})
        info = await controller.start_update_weights()

        reconcile_task = asyncio.create_task(controller._reconcile("miles-router-0-0", None))
        for _ in range(5):
            await asyncio.sleep(0)
        assert not reconcile_task.done()

        await controller.end_update_weights(
            snapshot_cell_id_to_hashes=info.snapshot_cell_id_to_hashes, failed_cell_ids=[]
        )
        await reconcile_task

    @pytest.mark.asyncio
    async def test_a_plain_locked_call_does_not_leave_the_lock_held(self):
        """Ordinary controller methods release the lock when they return."""
        controller = _make_controller({})
        await controller.prepare_eval()
        assert not controller.context_lock.locked


class TestServersShareTheControllerLock:
    @pytest.mark.asyncio
    async def test_reconcile_can_drive_the_server_it_owns(self):
        """The controller lock is the very lock its servers require, so reconcile works end to end."""
        controller = _make_controller({})
        srv = RolloutServer(
            serving_registry=make_serving_registry(),
            all_server_cells={},
            args=SimpleNamespace(),
            context_lock=controller.context_lock,
            engine_provider=_FakeWorkerProvider([]),
        )
        controller.servers = {"default": srv}
        info = _make_cell_info()

        await controller._reconcile(info.cell_id, None)
        assert srv.all_server_cells == {}

    @pytest.mark.asyncio
    async def test_a_server_holding_a_foreign_lock_is_rejected(self):
        """A server wired up with its own lock instead of the controller's is a wiring bug."""
        controller = _make_controller({})
        srv = RolloutServer(
            serving_registry=make_serving_registry(),
            all_server_cells={},
            args=SimpleNamespace(),
            context_lock=ContextLock("InferenceController"),
            engine_provider=_FakeWorkerProvider([]),
        )
        controller.servers = {"default": srv}

        with pytest.raises(AssertionError, match="must be called with"):
            await controller.offload()


class TestUpdatableModelSelection:
    @staticmethod
    def _controller(*servers: _RecordingServer) -> InferenceController:
        return _make_controller({srv.model_name: srv for srv in servers})

    @pytest.mark.asyncio
    async def test_explicit_eval_selection_preserves_lock_metadata_and_rollout_default(self, monkeypatch):
        monkeypatch.setattr(inference_controller_module, "CELLS_READY_TIMEOUT_SECONDS", 0)
        rollout_cell = _FakeUpdatableCell("rollout-incarnation", cell_id="rollout-cell", api_client="rollout")
        rollout_cell.is_pending_weights_or_serving = False
        eval_cell = _FakeUpdatableCell(
            "eval-incarnation", cell_id="eval-cell", api_client="eval", num_gpus_per_engine=2, gpu_offset=8
        )
        rollout = _RecordingServer({"rollout-cell": rollout_cell}, model_name="default", update_weights=True)
        eval_server = _RecordingServer({"eval-cell": eval_cell}, model_name="eval", update_weights=False)
        controller = self._controller(rollout, eval_server)
        controller._eval_fleet = object()

        info = await controller.start_update_weights(receiver_pool="eval")

        assert info == UpdatableEngines(
            rollout_engines=["eval"],
            engine_gpu_counts=[2],
            engine_gpu_offsets=[8],
            engine_cell_ids=["eval-cell"],
            snapshot_cell_id_to_hashes={"eval-cell": "eval-incarnation"},
            receiver_pool="eval",
            engine_worker_types=[WorkerType.REGULAR],
        )
        assert controller.context_lock.locked
        await controller.end_update_weights(info.snapshot_cell_id_to_hashes, failed_cell_ids=[])
        assert eval_cell.marked_ready == 1
        assert rollout_cell.marked_ready == 0
        assert not controller.context_lock.locked

        with pytest.raises(AssertionError, match="Server for model_id 'eval' is frozen"):
            await controller.start_update_weights(model_id="eval")
        assert not controller.context_lock.locked

        rollout_cell.is_pending_weights_or_serving = True
        info = await controller.start_update_weights()
        assert info.receiver_pool == "rollout"
        assert info.rollout_engines == ["rollout"]
        await controller.abort_update_weights()
        assert not controller.context_lock.locked
        assert eval_server.update_weights is False

    @pytest.mark.parametrize(
        "receiver_pool,model_id,has_eval_pool,message",
        [
            ("unknown", None, True, "Unknown receiver pool"),
            ("eval", None, False, "no dedicated eval pool"),
            ("eval", "actor", True, "does not select a training model"),
        ],
    )
    @pytest.mark.asyncio
    async def test_invalid_receiver_pool_selection_releases_lock(
        self, receiver_pool, model_id, has_eval_pool, message
    ):
        controller = self._controller()
        controller._eval_fleet = object() if has_eval_pool else None

        with pytest.raises(ValueError, match=message):
            await controller.start_update_weights(model_id=model_id, receiver_pool=receiver_pool)
        assert not controller.context_lock.locked

    @pytest.mark.asyncio
    async def test_only_the_updatable_models_engines_receive_weights(self):
        """A frozen reference model handed the trainer's weights stops being the baseline the
        KL term is measured against."""
        actor = _RecordingServer(
            {"actor-0": _FakeUpdatableCell("hash-actor", cell_id="actor-0", api_client="actor-client")},
            model_name="actor",
            update_weights=True,
        )
        ref = _RecordingServer(
            {"ref-0": _FakeUpdatableCell("hash-ref", cell_id="ref-0", api_client="ref-client")},
            model_name="ref",
            update_weights=False,
        )

        updatable = await self._controller(actor, ref).start_update_weights()

        assert updatable.rollout_engines == ["actor-client"]

    @pytest.mark.asyncio
    async def test_an_inference_only_deployment_updates_nothing(self):
        """No model is being trained, so there is no engine to push weights into; returning a
        frozen model's engines here would overwrite it."""
        updatable = await self._controller(_RecordingServer(model_name="ref")).start_update_weights()

        assert updatable.rollout_engines == []
        assert updatable.snapshot_cell_id_to_hashes == {}

    @pytest.mark.asyncio
    async def test_two_updatable_models_are_refused_by_name(self):
        """Picking one arbitrarily would silently train one model and leave the other stale."""
        controller = self._controller(
            _RecordingServer(model_name="a", update_weights=True),
            _RecordingServer(model_name="b", update_weights=True),
        )

        with pytest.raises(ValueError, match="Multiple servers have update_weights=True"):
            await controller.start_update_weights()

    @pytest.mark.asyncio
    async def test_the_ambiguity_points_at_the_way_out_of_it(self):
        """Naming a model id is the supported way to update one of several trainable models."""
        controller = self._controller(
            _RecordingServer(model_name="a", update_weights=True),
            _RecordingServer(model_name="b", update_weights=True),
        )

        with pytest.raises(ValueError, match="Pass model_id to update exactly one of them"):
            await controller.start_update_weights()

    @pytest.mark.asyncio
    async def test_the_weight_checker_skips_the_frozen_models(self):
        """reset_tensors on a model nobody will rewrite scrambles it for the rest of the run."""
        actor = _RecordingServer(model_name="actor", update_weights=True)
        ref = _RecordingServer(model_name="ref", update_weights=False)

        assert await self._controller(actor, ref).check_weights(action="snapshot") == ["actor"]
        assert ref.calls == []

    @pytest.mark.asyncio
    async def test_the_weight_checker_is_a_noop_without_an_updatable_model(self):
        """Nothing was updated, so there is nothing to compare against."""
        ref = _RecordingServer(model_name="ref")

        assert await self._controller(ref).check_weights(action="compare") == []
        assert ref.calls == []

    @pytest.mark.asyncio
    async def test_check_weights_forwards_all_selection_arguments(self):
        """Losing the selector or the skip list here would compare tensors the caller asked to leave alone."""
        actor = _RecordingServer(model_name="actor", update_weights=True)

        await self._controller(actor).check_weights(
            action="compare", allow_quant_error=True, selector="first", skip_list=["lm_head"], cell_ids=["c0"]
        )

        assert actor.check_weights_kwargs == [
            dict(action="compare", allow_quant_error=True, selector="first", skip_list=["lm_head"], cell_ids=["c0"])
        ]


class TestGetServersOfModelId:
    @staticmethod
    def _controller(*servers: _RecordingServer) -> InferenceController:
        return _make_controller({srv.model_name: srv for srv in servers})

    @pytest.mark.asyncio
    async def test_a_named_policy_scopes_the_update_to_its_own_server(self):
        """Several policies train at once, so the ambiguity a single-policy run never hits is the normal case."""
        alpha = _RecordingServer(
            {"alpha-0": _FakeUpdatableCell("hash-alpha", cell_id="alpha-0", api_client="alpha-client")},
            model_name="alpha",
            update_weights=True,
        )
        beta = _RecordingServer(
            {"beta-0": _FakeUpdatableCell("hash-beta", cell_id="beta-0", api_client="beta-client")},
            model_name="beta",
            update_weights=True,
        )

        updatable = await self._controller(alpha, beta).start_update_weights(model_id="beta")

        assert updatable.rollout_engines == ["beta-client"]

    @pytest.mark.asyncio
    async def test_an_unknown_model_id_is_refused(self):
        """Guessing a server here would push one policy's weights into another policy's engines."""
        controller = self._controller(
            _RecordingServer(model_name="alpha", update_weights=True),
            _RecordingServer(model_name="beta", update_weights=True),
        )

        with pytest.raises(AssertionError, match=r"No server for model_id 'nope'.*\['alpha', 'beta'\]"):
            await controller.start_update_weights(model_id="nope")

    @pytest.mark.asyncio
    async def test_a_frozen_server_named_explicitly_is_refused(self):
        """A reference model is frozen on purpose; overwriting it destroys the baseline the KL term uses."""
        controller = self._controller(
            _RecordingServer(model_name="alpha", update_weights=True),
            _RecordingServer(model_name="ref", update_weights=False),
        )

        with pytest.raises(AssertionError, match="Server for model_id 'ref' is frozen"):
            await controller.start_update_weights(model_id="ref")

    @pytest.mark.asyncio
    async def test_the_weight_checker_compares_only_the_named_policys_engines(self):
        """A checksum taken against the other policy's engines would report a mismatch on every step."""
        alpha = _RecordingServer(model_name="alpha", update_weights=True)
        beta = _RecordingServer(model_name="beta", update_weights=True)

        assert await self._controller(alpha, beta).check_weights(action="checksum", model_id="alpha") == ["alpha"]
        assert beta.calls == []


class TestEnsureCellsReady:
    @staticmethod
    def _controller() -> InferenceController:
        """One policy is serving, the other still has a cell coming up."""
        ready = _FakeUpdatableCell("hash-a", cell_id="alpha-0")
        pending = _FakeUpdatableCell("hash-b", cell_id="beta-0")
        pending.is_pending_weights_or_serving = False
        return _make_controller(
            {
                "alpha": _RecordingServer({"alpha-0": ready}, model_name="alpha", update_weights=True),
                "beta": _RecordingServer({"beta-0": pending}, model_name="beta", update_weights=False),
            }
        )

    @pytest.mark.asyncio
    async def test_only_the_cells_of_the_named_policy_are_waited_for(self, monkeypatch):
        """One policy must not be blocked from updating by another policy's cells still coming up."""
        monkeypatch.setattr(inference_controller_module, "CELLS_READY_TIMEOUT_SECONDS", 0)

        updatable = await self._controller().start_update_weights(model_id="alpha")

        assert updatable.snapshot_cell_id_to_hashes == {"alpha-0": "hash-a"}

    @pytest.mark.asyncio
    async def test_an_unscoped_update_still_waits_for_every_cell_of_the_run(self, monkeypatch):
        """The scope is what makes the wait short, so the unscoped path must keep covering all engines."""
        monkeypatch.setattr(inference_controller_module, "CELLS_READY_TIMEOUT_SECONDS", 0)

        with pytest.raises(TimeoutError, match="waiting for 1/2 cells"):
            await self._controller().start_update_weights()


class TestMemoryLifecycleFanOut:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("split_offload", [False, True])
    async def test_withdraws_before_offload_and_keeps_kv_released_during_transfer(self, split_offload):
        cell = _FakeUpdatableCell("hash")
        cell.kv_released = True
        srv = _RecordingServer({"engine-0": cell}, update_weights=True)
        controller = _make_controller({"default": srv})
        controller.args = make_args(colocate=True, offload_rollout=True, ft_components=[])
        srv.prepare_weight_update = AsyncMock(side_effect=lambda: srv.calls.append(("prepare_weight_update",)))
        srv.onload = AsyncMock(side_effect=lambda tags: srv.calls.append(("restore", tags)))

        if split_offload:
            await controller.offload_kv()
            await controller.offload_weights()
        else:
            await controller.offload()
        assert srv.calls == [("prepare_weight_update",), ("offload",)] * (2 if split_offload else 1)

        srv.calls.clear()
        info = await controller.start_update_weights()
        assert srv.calls == [("prepare_weight_update",)]
        assert info.kv_offloaded_cell_ids == {"engine-0"}
        assert not info[:0].kv_offloaded_cell_ids
        await controller.end_update_weights(
            snapshot_cell_id_to_hashes=info.snapshot_cell_id_to_hashes, failed_cell_ids=[]
        )

    @pytest.mark.asyncio
    async def test_failed_dynamo_withdrawal_prevents_memory_release_and_restore(self):
        srv = _RecordingServer(update_weights=True)
        controller = _make_controller({"default": srv})
        controller.args = make_args(colocate=True, offload_rollout=True, ft_components=[])
        srv.prepare_weight_update = AsyncMock(side_effect=RuntimeError("withdraw failed"))

        with pytest.raises(RuntimeError, match="withdraw failed"):
            await controller.offload()
        with pytest.raises(RuntimeError, match="withdraw failed"):
            await controller.start_update_weights()
        assert not srv.offload_tags and not srv.onload_tags
        assert not controller.context_lock.locked

    @pytest.mark.asyncio
    async def test_memory_lifecycle_entrypoints_fan_out_with_exact_tags(self):
        """Every server must be told exactly which memory pools to release and to reclaim."""
        first, second = _RecordingServer(model_name="a"), _RecordingServer(model_name="b")
        controller = _make_controller({"a": first, "b": second})

        await controller.offload(tags=[GPU_MEMORY_TYPE_KV_CACHE])
        await controller.onload(tags=[GPU_MEMORY_TYPE_CUDA_GRAPH])
        await controller.onload_weights()
        await controller.onload_kv()

        for srv in (first, second):
            assert srv.offload_tags == [[GPU_MEMORY_TYPE_KV_CACHE]]
            assert srv.onload_tags == [
                [GPU_MEMORY_TYPE_CUDA_GRAPH],
                [GPU_MEMORY_TYPE_WEIGHTS],
                [GPU_MEMORY_TYPE_KV_CACHE, GPU_MEMORY_TYPE_CUDA_GRAPH],
            ]


class TestUpdatableEnginesPayload:
    @pytest.mark.parametrize("receiver_pool", ["rollout", "eval"])
    def test_slice_preserves_receiver_pool_and_selected_engine_snapshot(self, receiver_pool):
        updatable = UpdatableEngines(
            rollout_engines=["client-0", "client-1"],
            engine_gpu_counts=[2, 4],
            engine_gpu_offsets=[0, 2],
            engine_cell_ids=["engine-0", "engine-1"],
            snapshot_cell_id_to_hashes={"engine-0": "hash-a", "engine-1": "hash-b"},
            receiver_pool=receiver_pool,
            engine_worker_types=[WorkerType.PREFILL, WorkerType.DECODE],
        )

        assert updatable[1:] == UpdatableEngines(
            rollout_engines=["client-1"],
            engine_gpu_counts=[4],
            engine_gpu_offsets=[2],
            engine_cell_ids=["engine-1"],
            snapshot_cell_id_to_hashes={"engine-1": "hash-b"},
            receiver_pool=receiver_pool,
            engine_worker_types=[WorkerType.DECODE],
        )

    @pytest.mark.asyncio
    async def test_start_update_weights_returns_clients_gpu_layout_and_generation_snapshot(self):
        """The trainer indexes these lists in parallel, so swapping or dropping one misplaces every shard."""
        srv = _RecordingServer(
            {
                "engine-0": _FakeUpdatableCell(
                    "hash-a",
                    cell_id="engine-0",
                    api_client="client-0",
                    num_gpus_per_engine=2,
                    gpu_offset=0,
                    worker_type=WorkerType.PREFILL,
                ),
                "engine-1": _FakeUpdatableCell(
                    "hash-b",
                    cell_id="engine-1",
                    api_client="client-1",
                    num_gpus_per_engine=4,
                    gpu_offset=2,
                    worker_type=WorkerType.DECODE,
                ),
            },
            model_name="actor",
            update_weights=True,
        )
        controller = _make_controller({"actor": srv, "ref": _RecordingServer(model_name="ref")})

        updatable = await controller.start_update_weights()
        await controller.end_update_weights(
            snapshot_cell_id_to_hashes=updatable.snapshot_cell_id_to_hashes, failed_cell_ids=[]
        )

        assert updatable == UpdatableEngines(
            rollout_engines=["client-0", "client-1"],
            engine_gpu_counts=[2, 4],
            engine_gpu_offsets=[0, 2],
            engine_cell_ids=["engine-0", "engine-1"],
            snapshot_cell_id_to_hashes={"engine-0": "hash-a", "engine-1": "hash-b"},
            engine_worker_types=[WorkerType.PREFILL, WorkerType.DECODE],
        )

    @pytest.mark.asyncio
    async def test_every_per_engine_list_follows_the_same_cell_order(self):
        """The cell dict is keyed by id, so deriving the ids from it would label the engines in a foreign order."""
        srv = _RecordingServer(
            {
                "engine-late": _FakeUpdatableCell(
                    "hash-late", cell_id="engine-late", api_client="client-late", gpu_offset=4
                ),
                "engine-early": _FakeUpdatableCell(
                    "hash-early", cell_id="engine-early", api_client="client-early", gpu_offset=0
                ),
            },
            model_name="actor",
            update_weights=True,
        )
        controller = _make_controller({"actor": srv})

        updatable = await controller.start_update_weights()

        assert updatable.engine_cell_ids == ["engine-early", "engine-late"]
        assert updatable.rollout_engines == ["client-early", "client-late"]
        assert updatable.engine_gpu_offsets == [0, 4]
        assert updatable.snapshot_cell_id_to_hashes == {"engine-early": "hash-early", "engine-late": "hash-late"}

    @pytest.mark.parametrize(
        "field", ["engine_gpu_counts", "engine_gpu_offsets", "engine_cell_ids", "engine_worker_types"]
    )
    def test_a_metadata_list_that_covers_fewer_engines_is_rejected(self, field: str) -> None:
        """Every metadata list must cover the same engines without silently truncating their pairing."""
        payload = dict(
            rollout_engines=["client-0"],
            engine_gpu_counts=[1],
            engine_gpu_offsets=[0],
            engine_cell_ids=["engine-0"],
            snapshot_cell_id_to_hashes={"engine-0": "hash-a"},
        )
        payload[field] = []

        with pytest.raises(AssertionError, match="aligned"):
            UpdatableEngines(**payload)

    def test_two_engines_claiming_one_cell_id_are_rejected(self):
        """A duplicated id makes the trainer report one cell's outcome for two engines."""
        with pytest.raises(AssertionError, match="name its own cell"):
            UpdatableEngines(
                rollout_engines=["client-0", "client-1"],
                engine_gpu_counts=[1, 1],
                engine_gpu_offsets=[0, 1],
                engine_cell_ids=["engine-0", "engine-0"],
                snapshot_cell_id_to_hashes={"engine-0": "hash-a"},
            )

    def test_a_snapshot_that_misses_an_engine_is_rejected(self):
        """The snapshot decides which cells may be marked ready, so an engine it omits is never published."""
        with pytest.raises(AssertionError, match="cover exactly these engines"):
            UpdatableEngines(
                rollout_engines=["client-0", "client-1"],
                engine_gpu_counts=[1, 1],
                engine_gpu_offsets=[0, 1],
                engine_cell_ids=["engine-0", "engine-1"],
                snapshot_cell_id_to_hashes={"engine-0": "hash-a"},
            )

    def test_a_snapshot_naming_a_foreign_cell_is_rejected(self):
        """A snapshot key nobody serves means the update window was built from a different cell list."""
        with pytest.raises(AssertionError, match="cover exactly these engines"):
            UpdatableEngines(
                rollout_engines=["client-0"],
                engine_gpu_counts=[1],
                engine_gpu_offsets=[0],
                engine_cell_ids=["engine-0"],
                snapshot_cell_id_to_hashes={"engine-0": "hash-a", "engine-9": "hash-b"},
            )

    @pytest.mark.parametrize("gpu_count", [0, -1, True])
    def test_an_engine_without_a_positive_gpu_count_is_rejected(self, gpu_count):
        """A non-positive or boolean count silently plans no target rank for that engine, which then keeps old weights."""
        with pytest.raises(AssertionError, match="which cannot be updated"):
            UpdatableEngines(
                rollout_engines=["client-0"],
                engine_gpu_counts=[gpu_count],
                engine_gpu_offsets=[0],
                engine_cell_ids=["engine-0"],
                snapshot_cell_id_to_hashes={"engine-0": "hash-a"},
            )

    @pytest.mark.asyncio
    async def test_end_update_weights_skips_a_cell_from_a_different_worker_generation(self):
        """A cell relaunched during the update runs new processes that never received these weights."""
        relaunched = _FakeUpdatableCell("hash-new", cell_id="engine-0", gpu_offset=0)
        untouched = _FakeUpdatableCell("hash-b", cell_id="engine-1", gpu_offset=1)
        srv = _RecordingServer(
            {"engine-0": relaunched, "engine-1": untouched}, model_name="actor", update_weights=True
        )
        controller = _make_controller({"actor": srv})

        await controller.start_update_weights()
        await controller.end_update_weights(
            snapshot_cell_id_to_hashes={"engine-0": "hash-old", "engine-1": "hash-b"}, failed_cell_ids=[]
        )

        assert (relaunched.marked_ready, untouched.marked_ready) == (0, 1)


class TestInitLifecycle:
    @staticmethod
    def _controller(args: Namespace, *, engine_provider: _FakeWorkerProvider | None = None) -> InferenceController:
        return InferenceController(
            args,
            engine_provider=engine_provider if engine_provider is not None else _FakeWorkerProvider([]),
            router_providers=[_FakeWorkerProvider([])],
        )

    @pytest.mark.asyncio
    async def test_debug_train_only_init_has_no_rollout_side_effects(self, monkeypatch: pytest.MonkeyPatch):
        """A train-only debug run owns no engines, so init must not reach any rollout machinery."""

        async def _no_servers(args: Namespace, **kwargs: Any) -> dict:
            raise AssertionError("debug_train_only must not create rollout servers")

        async def _no_router_addrs(args: Namespace, **kwargs: Any) -> dict:
            raise AssertionError("debug_train_only must not resolve any router")

        monkeypatch.setattr(inference_controller_module, "create_rollout_servers", _no_servers)
        monkeypatch.setattr(inference_controller_module, "resolve_router_addrs", _no_router_addrs)
        provider = _RefusingWorkerProvider()
        controller = InferenceController(
            make_args(debug_train_only=True),
            engine_provider=provider,
            router_providers=[_RefusingWorkerProvider()],
        )

        await controller.init()

        assert controller.servers == {}
        assert controller._eval_fleet is None
        assert controller._watcher_disposers == []
        assert controller._ticker is None
        assert provider.initialized is False

    @pytest.mark.asyncio
    async def test_init_passes_its_exact_context_lock_to_the_server_factory(self, monkeypatch: pytest.MonkeyPatch):
        """A server built on a second lock would let engine work run inside the controller's own window."""
        received: dict[str, Any] = {}

        async def _fake_create_rollout_servers(args: Namespace, **kwargs: Any) -> dict[str, _RecordingServer]:
            received.update(kwargs)
            return {"default": _RecordingServer()}

        _patch_init(monkeypatch, servers={"default": _RecordingServer()})
        monkeypatch.setattr(inference_controller_module, "create_rollout_servers", _fake_create_rollout_servers)
        controller = self._controller(make_args())

        await controller.init()
        await controller.dispose()

        assert received["context_lock"] is controller.context_lock

    @pytest.mark.asyncio
    @pytest.mark.parametrize("eval_num_gpus", [0, 2])
    async def test_init_creates_the_eval_fleet_from_the_eval_server(
        self, monkeypatch: pytest.MonkeyPatch, eval_num_gpus: int
    ) -> None:
        """The eval fleet drives the dedicated eval engines, so it must be handed that server and no other."""
        monkeypatch.setattr(inference_controller_module, "InferenceControllerEvalFleet", _RecordingEvalFleet)
        default, eval_srv = _RecordingServer(model_name="default"), _RecordingServer(model_name="eval")
        _patch_init(monkeypatch, servers={"default": default, "eval": eval_srv})
        controller = self._controller(make_args(eval_num_gpus=eval_num_gpus))

        await controller.init()
        await controller.dispose()

        assert isinstance(controller._eval_fleet, _RecordingEvalFleet)
        assert controller._eval_fleet.srv is eval_srv
        assert controller._eval_fleet.args is controller.args

    @pytest.mark.asyncio
    @pytest.mark.parametrize("eval_num_gpus", [0, 2])
    async def test_init_without_an_eval_server_creates_no_eval_fleet(
        self, monkeypatch: pytest.MonkeyPatch, eval_num_gpus: int
    ) -> None:
        """A run without dedicated eval engines has no eval server to build a fleet from."""
        monkeypatch.setattr(
            inference_controller_module,
            "InferenceControllerEvalFleet",
            lambda *args, **kwargs: pytest.fail("no eval fleet without an eval server"),
        )
        _patch_init(monkeypatch, servers={"default": _RecordingServer()})
        controller = self._controller(make_args(eval_num_gpus=eval_num_gpus))

        await controller.init()
        await controller.dispose()

        assert controller._eval_fleet is None

    @pytest.mark.asyncio
    async def test_init_waits_for_every_startup_gate(self, monkeypatch: pytest.MonkeyPatch):
        """Returning before every server has its cells would start a rollout against engines that are not up."""
        gate = asyncio.Event()
        ready, blocked = _RecordingServer(), _RecordingServer(cells_gate=gate)
        _patch_init(monkeypatch, servers={"default": ready, "frozen": blocked})
        controller = self._controller(make_args())

        task = asyncio.create_task(controller.init())
        for _ in range(20):
            await asyncio.sleep(0)
        assert not task.done()
        assert ready.waited_init_expected_num_cells == 1
        gate.set()
        await asyncio.wait_for(task, timeout=5)
        await controller.dispose()

        assert blocked.waited_init_expected_num_cells == 1

    @pytest.mark.asyncio
    async def test_init_does_not_report_itself_initialized_before_its_fleet_is_in(self, monkeypatch):
        """A take-over reads this answer, and a controller still short of its cells is not one to take over."""
        gate = asyncio.Event()
        _patch_init(monkeypatch, servers={"frozen": _RecordingServer(cells_gate=gate)})
        controller = self._controller(make_args())

        task = asyncio.create_task(controller.init())
        for _ in range(20):
            await asyncio.sleep(0)
        assert await controller.is_initialized() is False

        gate.set()
        await asyncio.wait_for(task, timeout=5)
        assert await controller.is_initialized() is True

        await controller.dispose()

    @pytest.mark.asyncio
    async def test_init_and_dispose_own_the_cell_watch_and_ticker_lifetimes(self, monkeypatch: pytest.MonkeyPatch):
        """A watch or tick loop outliving the controller keeps dialing engines that nobody owns any more."""
        monkeypatch.setattr(inference_controller_module, "TICK_INTERVAL_SECONDS", 0.01)
        cell = _TickingCell()
        provider = _FakeWorkerProvider([])
        _patch_init(monkeypatch, servers={"default": _RecordingServer({"engine-0": cell})})
        controller = self._controller(make_args(), engine_provider=provider)

        await controller.init()
        await asyncio.sleep(0.05)
        assert cell.tick_count > 0
        assert controller._ticker._interval_seconds == inference_controller_module.TICK_INTERVAL_SECONDS
        assert len(controller._watcher_disposers) == 1

        await controller.dispose()
        ticks_at_dispose = cell.tick_count
        await asyncio.sleep(0.01)

        assert provider.stop_watch_calls == 1
        assert controller._watcher_disposers == []
        assert controller._ticker is None
        assert cell.tick_count == ticks_at_dispose


async def _raise_async(cell: ServerCell) -> None:
    raise RuntimeError("injected init failure")


def _raise_configure_logger(*args, **kwargs):
    raise ValueError("configure_logger blew up")


class TestInitRunsExactlyOnce:
    @staticmethod
    def _controller() -> InferenceController:
        return InferenceController(
            make_args(debug_train_only=True),
            engine_provider=_FakeWorkerProvider([]),
            router_providers=[_FakeWorkerProvider([])],
        )

    @pytest.mark.asyncio
    async def test_a_controller_that_never_ran_init_reports_itself_uninitialized(self):
        """A restarted script asks the controller it found running whether to initialize it or to take it over."""
        assert await self._controller().is_initialized() is False

    @pytest.mark.asyncio
    async def test_a_controller_that_ran_init_reports_itself_initialized(self):
        """The take-over path has to see the controller the previous script built as built."""
        controller = self._controller()

        await controller.init()

        assert await controller.is_initialized() is True

    @pytest.mark.asyncio
    async def test_a_second_init_is_refused(self):
        """Re-initializing a live controller would rebuild a fleet the previous script is still driving."""
        controller = self._controller()
        await controller.init()

        with pytest.raises(AssertionError, match="stale worker"):
            await controller.init()

    @pytest.mark.asyncio
    async def test_a_controller_whose_init_raised_reports_itself_uninitialized(self, monkeypatch):
        """A controller with no watcher and no ticker must not be taken over as a built one."""
        controller = self._controller()
        monkeypatch.setattr(inference_controller_module, "configure_logger", _raise_configure_logger)

        with pytest.raises(ValueError, match="configure_logger blew up"):
            await controller.init()

        assert await controller.is_initialized() is False

    @pytest.mark.asyncio
    async def test_a_controller_whose_init_raised_still_refuses_a_second_init(self, monkeypatch):
        """A half-built controller cannot be rebuilt over its own state, so it has to fail loudly instead."""
        controller = self._controller()
        monkeypatch.setattr(inference_controller_module, "configure_logger", _raise_configure_logger)
        with pytest.raises(ValueError):
            await controller.init()
        monkeypatch.undo()

        with pytest.raises(AssertionError, match="stale worker"):
            await controller.init()

    @pytest.mark.asyncio
    async def test_a_second_init_is_refused_after_a_full_init(self, monkeypatch: pytest.MonkeyPatch):
        """The train-only shortcut returns early, so the refusal has to hold for a controller that built a fleet."""
        _patch_init(monkeypatch, servers={"default": _RecordingServer()})
        controller = InferenceController(
            make_args(), engine_provider=_FakeWorkerProvider([]), router_providers=[_FakeWorkerProvider([])]
        )
        await controller.init()

        with pytest.raises(AssertionError):
            await controller.init()

        await controller.dispose()


class TestWaitingForTheWholeFleet:
    @pytest.mark.asyncio
    async def test_the_budget_the_caller_gives_reaches_every_server(self):
        """A take-over waits inside its own bounded gate, and a server ignoring that budget hangs the whole gate."""
        controller = _make_controller({"a": _RecordingServer(model_name="a"), "b": _RecordingServer(model_name="b")})

        await controller.wait_expected_num_cells(timeout=12.0)

        assert [srv.cells_timeouts for srv in controller.servers.values()] == [[12.0], [12.0]]

    @pytest.mark.asyncio
    async def test_a_caller_that_names_no_budget_gets_the_fleet_wide_one(self):
        """Init waits without naming a budget, and an unbounded wait there hangs the run with no diagnosis."""
        controller = _make_controller({"a": _RecordingServer(model_name="a")})

        await controller.wait_expected_num_cells()

        assert [srv.cells_timeouts for srv in controller.servers.values()] == [
            [inference_controller_module.CELLS_READY_TIMEOUT_SECONDS]
        ]


class TestEvalFleetSurface:
    def test_the_eval_fleet_is_an_rpc_method_rather_than_an_attribute(self):
        """A handle resolves rpc methods only, so reading the fleet off it reaches nothing."""
        handle = RpcWorkerHandle(InferenceController, server_url="http://10.0.0.1:1234")

        assert callable(handle.get_eval_fleet_info)
        assert callable(handle.pin_eval_fleet)
        assert callable(handle.check_eval_fleet_version)
        with pytest.raises(AttributeError, match="no rpc method 'eval_fleet'"):
            handle.eval_fleet()

    def test_the_fleet_description_survives_the_wire(self):
        """The executor retargets its eval args to what it decodes, so every field must round-trip."""
        serializer = collect_rpc_method_specs(InferenceController)["get_eval_fleet_info"].serializer
        info = EvalFleetInfo(router=HostAndPort(host="10.0.0.2", port=31000), engine_gpu_counts=[1, 1])

        assert serializer.decode_result(serializer.encode_result(info)) == info
        assert serializer.decode_result(serializer.encode_result(None)) is None

    @pytest.mark.parametrize(
        "method,query",
        [
            ("pin_eval_fleet", dict(checkpoint_dir="/snap/step_5", weight_version="5")),
            ("check_eval_fleet_version", dict(weight_version="5")),
        ],
    )
    def test_a_pin_and_its_skip_reason_survive_the_wire(self, method, query):
        """A skipped point must arrive as a skip with its reason, not as a remote crash."""
        spec = collect_rpc_method_specs(InferenceController)[method]

        assert spec.serializer.decode_query(spec.serializer.encode_query(query)) == query
        for pin in (EvalFleetPin(skip_reason=None), EvalFleetPin(skip_reason="unhealthy")):
            assert spec.serializer.decode_result(spec.serializer.encode_result(pin)) == pin

    @pytest.mark.asyncio
    async def test_a_run_without_a_fleet_answers_nothing_to_wire_up(self):
        """--eval-num-gpus 0 deploys no fleet, and the executor must be told so rather than guess."""
        controller = _make_controller({})
        controller._eval_fleet = None

        assert await controller.get_eval_fleet_info() is None

    @pytest.mark.asyncio
    async def test_pinning_a_fleet_that_is_not_deployed_is_refused(self):
        """Nobody can reach this call without a fleet, so answering a skip would hide a wiring bug."""
        controller = _make_controller({})
        controller._eval_fleet = None

        with pytest.raises(AssertionError, match="no eval fleet"):
            await controller.pin_eval_fleet(checkpoint_dir="/snap/step_5", weight_version="5")
        with pytest.raises(ValueError, match="no dedicated eval fleet"):
            await controller.check_eval_fleet_version(weight_version="5")

    @pytest.mark.asyncio
    async def test_the_fleet_answers_and_pins_through_the_controller(self):
        """The fleet lives beside its engines: the executor only ever addresses it through the controller."""
        controller = _make_controller({})
        info = EvalFleetInfo(router=HostAndPort(host="10.0.0.2", port=31000), engine_gpu_counts=[1, 1])
        controller._eval_fleet = _RecordingInferenceControllerEvalFleet(info)

        assert await controller.get_eval_fleet_info() == info
        assert await controller.pin_eval_fleet(checkpoint_dir="/snap/step_5", weight_version="5") == EvalFleetPin(
            skip_reason=None
        )
        assert controller._eval_fleet.pins == [dict(checkpoint_dir="/snap/step_5", weight_version="5")]
        assert await controller.check_eval_fleet_version(weight_version="5") == EvalFleetPin(skip_reason=None)
        assert controller._eval_fleet.checked_versions == ["5"]


class TestCellsReadyIsScopedToTheTargetedModel:
    @pytest.mark.asyncio
    async def test_a_named_model_does_not_wait_for_another_models_cells(self):
        """Different model ids are independent, so a sick engine of B must not stall A's weight update."""
        a = _RecordingServer(
            {"a-0": _FakeUpdatableCell("hash-a", cell_id="a-0", api_client="a-client")},
            model_name="a",
            update_weights=True,
        )
        pending = _FakeUpdatableCell("hash-b", cell_id="b-0", api_client="b-client")
        pending.is_pending_weights_or_serving = False
        b = _RecordingServer({"b-0": pending}, model_name="b", update_weights=True)
        controller = _make_controller({"a": a, "b": b})

        updatable = await controller.start_update_weights(model_id="a")

        assert updatable.rollout_engines == ["a-client"]

    @pytest.mark.asyncio
    async def test_an_unnamed_update_still_waits_for_every_model(self):
        """A single policy run has one server, so scoping must not change what it waits for."""
        srv = _RecordingServer(model_name="a", update_weights=True)
        controller = _make_controller({"a": srv})

        async with controller.context_lock:
            assert controller._get_servers_of_model_id(None) == [srv]
            assert controller._get_servers_of_model_id("a") == [srv]


def _registration_snapshot(*, model_id: str = "model-a", run_uuid: str = _RUN_UUID) -> RegistrationSnapshot:
    meta = dict(
        model_id=model_id,
        worker_type="regular",
        num_gpus_per_engine=1,
        gpu_offset=0,
        sglang_api_key=None,
        needs_offload=False,
        update_weights=True,
        health_check_timeout_seconds=20,
    )

    cell = RegisteredCellInfo(
        reporter_id="west",
        info=CellInfo(
            cell_id="west-inference-engine-0-0-00000",
            pool_id="west-inference-engine-0-0",
            alive=True,
            worker_names=["west-inference-engine-0-0-00000-00000"],
            workers_hash="hash-1",
            meta=meta,
        ),
        workers=[
            WorkerInfo(
                name="west-inference-engine-0-0-00000-00000",
                generation=0,
                self_addrs={"primary": HostAndPort(host="10.0.0.5", port=8000)},
                gpu_ids=[0],
            )
        ],
    )
    return RegistrationSnapshot(
        run_uuid=run_uuid,
        reporter_id="west",
        sequence_number=1,
        cells=[cell],
    )


class TestRegistrationSnapshotEndpoint:
    def test_a_snapshot_survives_the_wire(self):
        """The reporter is in another cluster, so the whole membership has to be wire typed both ways."""
        spec = collect_rpc_method_specs(InferenceController)["registration_ingest"]
        query = dict(snapshot=_registration_snapshot())

        assert spec.serializer.decode_query(spec.serializer.encode_query(query)) == query

    @pytest.mark.asyncio
    async def test_a_run_holding_a_registry_takes_the_snapshot_in(self):
        """This endpoint is the only way an engine of another deployment ever joins the run."""
        registry = RegistrationHub(run_uuid=_RUN_UUID)
        controller = _make_controller({"model-a": _RecordingServer(model_name="model-a")}, registration_hub=registry)

        await controller.registration_ingest(snapshot=_registration_snapshot())

        assert sorted(registry._cell_of_id) == ["west-inference-engine-0-0-00000"]

    @pytest.mark.asyncio
    async def test_a_controller_the_script_has_not_initialized_yet_says_it_is_not_ready(self):
        """Until init this controller knows no model of the run, and blaming the reporter for that misleads."""
        registry = RegistrationHub(run_uuid=_RUN_UUID)
        controller = _make_controller({}, registration_hub=registry)

        with pytest.raises(AssertionError, match="not ready"):
            await controller.registration_ingest(snapshot=_registration_snapshot())

        assert registry._cell_of_id == {}

    @pytest.mark.asyncio
    async def test_a_run_serving_engines_of_its_own_refuses_a_snapshot(self):
        """It would take the cells in and never wait for them, so the reporter has to hear that it is unwanted."""
        controller = _make_controller({"model-a": _RecordingServer(model_name="model-a")})

        with pytest.raises(AssertionError, match="takes no registration"):
            await controller.registration_ingest(snapshot=_registration_snapshot())

    @pytest.mark.asyncio
    async def test_a_cell_serving_a_model_this_run_does_not_serve_is_refused(self):
        """No router of this run would ever send it a request, so counting it would stall the wait for cells."""
        registry = RegistrationHub(run_uuid=_RUN_UUID)
        controller = _make_controller({"model-a": _RecordingServer(model_name="model-a")}, registration_hub=registry)

        with pytest.raises(AssertionError, match="serves model 'other'"):
            await controller.registration_ingest(snapshot=_registration_snapshot(model_id="other"))


class TestErroredCellsLeaveTheUpdateWindow:
    @staticmethod
    def _server(*, errored_cell_ids: tuple[str, ...] = ()) -> _RecordingServer:
        cells = {}
        for index, cell_id in enumerate(("engine-0", "engine-1")):
            cell = _FakeUpdatableCell(f"hash-{index}", cell_id=cell_id, api_client=f"client-{index}", gpu_offset=index)
            cell.is_errored = cell_id in errored_cell_ids
            cells[cell_id] = cell
        return _RecordingServer(cells, model_name="actor", update_weights=True)

    @pytest.mark.asyncio
    async def test_the_snapshot_covers_only_the_cells_that_are_still_in_service(self):
        """The snapshot is what end_update_weights republishes, so an errored cell in it would come back serving."""
        controller = _make_controller({"actor": self._server(errored_cell_ids=("engine-1",))})

        updatable = await controller.start_update_weights()

        assert updatable.snapshot_cell_id_to_hashes == {"engine-0": "hash-0"}

    @pytest.mark.asyncio
    async def test_an_errored_cell_does_not_hold_up_the_readiness_wait(self, monkeypatch):
        """It will never reach pending-weights again, so waiting for it would time out every later update."""
        monkeypatch.setattr(inference_controller_module, "CELLS_READY_TIMEOUT_SECONDS", 0)
        srv = self._server(errored_cell_ids=("engine-1",))
        srv.all_server_cells["engine-1"].is_pending_weights_or_serving = False
        controller = _make_controller({"actor": srv})

        updatable = await controller.start_update_weights()

        assert updatable.snapshot_cell_id_to_hashes == {"engine-0": "hash-0"}


class TestEndUpdateWeightsTakesFailedCellsOutOfService:
    async def test_checksum_timeout_returns_failure_and_releases_the_update_window(self) -> None:
        """A published receiver that stops answering leaves explicit evidence without holding the update lock."""
        cell = _FakeUpdatableCell("hash-0", cell_id="engine-0", gpu_offset=0)
        server = _RecordingServer({"engine-0": cell}, update_weights=True, checksum_gate=asyncio.Event())
        controller = _make_controller({"actor": server})
        controller.args.update_weight_engine_request_timeout = 0
        updatable = await controller.start_update_weights()

        result = await controller.end_update_weights(
            snapshot_cell_id_to_hashes=updatable.snapshot_cell_id_to_hashes,
            failed_cell_ids=[],
            collect_checksums=True,
        )

        assert isinstance(result, ChecksumCollectionFailure)
        assert "TimeoutError" in result.reason
        assert cell.marked_ready == 1
        async with asyncio.timeout(1):
            await controller.start_update_weights()
            await controller.abort_update_weights()

    @staticmethod
    def _controller() -> tuple[InferenceController, dict[str, _FakeUpdatableCell]]:
        cells = {
            "engine-0": _FakeUpdatableCell("hash-0", cell_id="engine-0", gpu_offset=0),
            "engine-1": _FakeUpdatableCell("hash-1", cell_id="engine-1", gpu_offset=1),
        }
        srv = _RecordingServer(dict(cells), model_name="actor", update_weights=True)
        return _make_controller({"actor": srv}), cells

    @pytest.mark.asyncio
    async def test_a_cell_the_trainer_blames_is_marked_errored_instead_of_ready(self):
        """Publishing an engine whose weights were half written would serve a corrupt model."""
        controller, cells = self._controller()

        updatable = await controller.start_update_weights()
        await controller.end_update_weights(
            snapshot_cell_id_to_hashes=updatable.snapshot_cell_id_to_hashes, failed_cell_ids=["engine-1"]
        )

        assert (cells["engine-1"].marked_errored, cells["engine-1"].marked_ready) == (1, 0)

    @pytest.mark.asyncio
    async def test_the_cells_the_update_reached_are_still_published(self):
        """One broken engine must not cost the run every other engine of the fleet."""
        controller, cells = self._controller()

        updatable = await controller.start_update_weights()
        await controller.end_update_weights(
            snapshot_cell_id_to_hashes=updatable.snapshot_cell_id_to_hashes,
            failed_cell_ids=["engine-1"],
            weight_version="7",
        )

        assert (cells["engine-0"].marked_ready, cells["engine-0"].marked_errored) == (1, 0)
        assert cells["engine-0"].finished_versions == ["7"]
        assert cells["engine-1"].finished_versions == []

    @pytest.mark.asyncio
    async def test_an_update_that_reached_everything_errors_nothing(self):
        """The failed list is the only thing that may take a cell out, so an empty one must be inert."""
        controller, cells = self._controller()

        updatable = await controller.start_update_weights()
        await controller.end_update_weights(
            snapshot_cell_id_to_hashes=updatable.snapshot_cell_id_to_hashes, failed_cell_ids=[]
        )

        assert [cell.marked_errored for cell in cells.values()] == [0, 0]

    @pytest.mark.asyncio
    async def test_a_cell_that_cannot_leave_the_router_fails_the_whole_window(self):
        """A silent failure would close the window with the router still sending traffic to a broken engine."""
        controller, cells = self._controller()
        cells["engine-1"].mark_errored_error = RuntimeError("router never accepted the removal")

        updatable = await controller.start_update_weights()
        with pytest.raises(RuntimeError, match="router never accepted the removal"):
            await controller.end_update_weights(
                snapshot_cell_id_to_hashes=updatable.snapshot_cell_id_to_hashes, failed_cell_ids=["engine-1"]
            )

    @pytest.mark.asyncio
    async def test_a_blamed_cell_from_another_generation_is_left_alone(self):
        """The cell was relaunched during the window, so its replacement never received these weights."""
        controller, cells = self._controller()

        updatable = await controller.start_update_weights()
        cells["engine-1"].meta.workers_hash = "hash-new"
        await controller.end_update_weights(
            snapshot_cell_id_to_hashes=updatable.snapshot_cell_id_to_hashes, failed_cell_ids=["engine-1"]
        )

        assert (cells["engine-1"].marked_errored, cells["engine-1"].marked_ready) == (0, 0)


class TestRemovedWeightUpdateInterruptionGuards:
    def test_the_controller_exposes_no_lock_taking_suspend_or_injection_entry_point(self) -> None:
        """Either entry point back on the controller would let a suspend block on the weight-update lock."""
        for name in ("stop_cell_between_weight_updates", "inject_fault_between_weight_updates"):
            assert not hasattr(InferenceController, name), name

    def test_the_removed_entry_points_are_not_part_of_the_rpc_surface(self) -> None:
        """A caller reaching them over RPC is how the cell-operations layer took the lock."""
        specs = collect_rpc_method_specs(InferenceController)

        assert "stop_cell_between_weight_updates" not in specs
        assert "inject_fault_between_weight_updates" not in specs

    def test_the_controller_module_no_longer_knows_about_failure_modes(self) -> None:
        """Only the removed injection entry point needed a FailureMode here; the worker manager owns it now."""
        assert not hasattr(inference_controller_module, "FailureMode")


class TestAdmissionUpdateCompletion:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("failure", ["admission", "failed-cell-cleanup"])
    async def test_one_failure_waits_for_healthy_admissions_before_unlocking(self, failure):
        bad, healthy = _FakeUpdatableCell("bad"), _FakeUpdatableCell("healthy")
        controller = _make_controller({"actor": _RecordingServer({"bad": bad, "healthy": healthy})})
        started, release = asyncio.Event(), asyncio.Event()

        async def admit_healthy(*, weight_version):
            started.set()
            await release.wait()
            assert controller.context_lock.locked

        healthy.mark_weights_ready = AsyncMock(side_effect=admit_healthy)
        if failure == "admission":
            bad.mark_weights_ready = AsyncMock(side_effect=RuntimeError("admission failed"))
        else:
            bad.mark_errored_error = RuntimeError("failed-cell cleanup failed")
        await controller.context_lock.acquire()
        controller.context_lock.detach()
        task = asyncio.create_task(
            controller.end_update_weights(
                snapshot_cell_id_to_hashes={"bad": "bad", "healthy": "healthy"},
                failed_cell_ids=["bad"] if failure == "failed-cell-cleanup" else [],
                weight_version="7",
            )
        )
        try:
            await asyncio.wait_for(started.wait(), timeout=1)
            assert not task.done()
            assert controller.context_lock.locked
        finally:
            release.set()
        with pytest.raises(RuntimeError, match="failed"):
            await task
        healthy.mark_weights_ready.assert_awaited_once_with(weight_version="7")
        assert bad.marked_errored == 1
        assert not controller.context_lock.locked

    @pytest.mark.asyncio
    async def test_cancelled_admission_finishes_cleanup_before_unlocking(self):
        cell = _FakeUpdatableCell("hash")
        controller = _make_controller({"actor": _RecordingServer({"cell": cell})})
        started, cancelling, release = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def admit(*, weight_version):
            started.set()
            try:
                await asyncio.Future()
            finally:
                cancelling.set()
                await release.wait()
                assert controller.context_lock.locked

        cell.mark_weights_ready = AsyncMock(side_effect=admit)
        await controller.context_lock.acquire()
        controller.context_lock.detach()
        task = asyncio.create_task(
            controller.end_update_weights(
                snapshot_cell_id_to_hashes={"cell": "hash"},
                failed_cell_ids=[],
                weight_version="7",
            )
        )
        await asyncio.wait_for(started.wait(), timeout=1)
        task.cancel()
        try:
            await asyncio.wait_for(cancelling.wait(), timeout=1)
            assert controller.context_lock.locked
            assert not task.done()
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert cell.marked_errored == 1
        assert not controller.context_lock.locked

    @pytest.mark.asyncio
    async def test_failed_withdrawal_does_not_return_engines_for_transfer(self):
        server = _RecordingServer({"cell": _FakeUpdatableCell("hash")}, update_weights=True)
        server.prepare_weight_update = AsyncMock(side_effect=RuntimeError("withdrawal not confirmed"))
        controller = _make_controller({"actor": server})
        with pytest.raises(RuntimeError, match="withdrawal not confirmed"):
            await controller.start_update_weights()
        assert server.engine_cells_calls == 0
        assert not controller.context_lock.locked

    @pytest.mark.asyncio
    async def test_published_protocol_receipt_is_scoped_and_cleared_on_abort_or_failure(self):
        actor_cell = _FakeUpdatableCell("hash-a", cell_id="a")
        other_cell = _FakeUpdatableCell("hash-b", cell_id="b")
        controller = _make_controller(
            {
                "actor": _RecordingServer({"a": actor_cell}, model_name="actor", update_weights=True),
                "other": _RecordingServer({"b": other_cell}, model_name="other", update_weights=True),
            }
        )
        receipt_a = {"attempt": "a1", "version": 1}

        info = await controller.start_update_weights(model_id="actor")
        assert info.published_protocol_receipt is None
        await controller.end_update_weights(
            info.snapshot_cell_id_to_hashes,
            failed_cell_ids=[],
            weight_version="1",
            published_protocol_receipt=receipt_a,
        )

        # Persisted for the same (model_id, receiver_pool), isolated from other models.
        info_a2 = await controller.start_update_weights(model_id="actor")
        assert info_a2.published_protocol_receipt == receipt_a
        await controller.end_update_weights(
            info_a2.snapshot_cell_id_to_hashes,
            failed_cell_ids=["a"],
            weight_version="2",
            published_protocol_receipt={"attempt": "a2"},
        )
        # Restore the cell so later rounds still exercise admission against a live cell.
        actor_cell.is_errored = False
        actor_cell.is_pending_weights = True
        actor_cell.is_pending_weights_or_serving = True

        # Failed cell clears the receipt.
        info_a3 = await controller.start_update_weights(model_id="actor")
        assert info_a3.published_protocol_receipt is None
        await controller.end_update_weights(
            info_a3.snapshot_cell_id_to_hashes,
            failed_cell_ids=[],
            weight_version="3",
            published_protocol_receipt=receipt_a,
        )

        # weight_version=None clears the receipt.
        info_a4 = await controller.start_update_weights(model_id="actor")
        assert info_a4.published_protocol_receipt == receipt_a
        await controller.end_update_weights(
            info_a4.snapshot_cell_id_to_hashes,
            failed_cell_ids=[],
            weight_version=None,
            published_protocol_receipt=receipt_a,
        )
        info_a5 = await controller.start_update_weights(model_id="actor")
        assert info_a5.published_protocol_receipt is None
        await controller.end_update_weights(
            info_a5.snapshot_cell_id_to_hashes,
            failed_cell_ids=[],
            weight_version="4",
            published_protocol_receipt=receipt_a,
        )

        # abort_update_weights clears the receipt for the active key.
        info_a6 = await controller.start_update_weights(model_id="actor")
        assert info_a6.published_protocol_receipt == receipt_a
        await controller.abort_update_weights()
        info_a7 = await controller.start_update_weights(model_id="actor")
        assert info_a7.published_protocol_receipt is None
        await controller.end_update_weights(
            info_a7.snapshot_cell_id_to_hashes,
            failed_cell_ids=[],
            weight_version="5",
            published_protocol_receipt=receipt_a,
        )

        # Admission failure in end_update_weights clears the receipt.
        info_a8 = await controller.start_update_weights(model_id="actor")
        assert info_a8.published_protocol_receipt == receipt_a
        actor_cell.mark_weights_ready = AsyncMock(side_effect=RuntimeError("admission boom"))
        with pytest.raises(RuntimeError, match="admission boom"):
            await controller.end_update_weights(
                info_a8.snapshot_cell_id_to_hashes,
                failed_cell_ids=[],
                weight_version="6",
                published_protocol_receipt={"attempt": "a8"},
            )
        info_a9 = await controller.start_update_weights(model_id="actor")
        assert info_a9.published_protocol_receipt is None
        await controller.abort_update_weights()

        # Other model never saw actor's receipt.
        info_other = await controller.start_update_weights(model_id="other")
        assert info_other.published_protocol_receipt is None
        await controller.abort_update_weights()
