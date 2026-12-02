from __future__ import annotations

import socket
import threading
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import uvicorn
from fastapi import FastAPI
from tests.fast.ray.rollout.conftest import make_args as make_rollout_args

from miles.ray.rollout.server_cell import compute_pending_rollout_cell_status
from miles.ray.specs.inference import POOL_CATEGORY_INFERENCE_ENGINE
from miles.utils.ft_utils.api_server import server
from miles.utils.ft_utils.api_server.handles import _CellHandler
from miles.utils.ft_utils.api_server.loop_settings import LoopSettingsHolder
from miles.utils.ft_utils.api_server.models import LoopSettings
from miles.utils.ft_utils.api_server.operations import RunOperationStore
from miles.utils.ft_utils.api_server.registry import _CellRegistry
from miles.utils.http_utils import find_available_port
from miles.utils.test_utils.fault_injector.actions.process import KillProcessAction
from miles.utils.test_utils.fault_injector.controller import (
    FaultHookCommand,
    FaultHookConflictError,
    FaultHookOperation,
)
from miles.utils.test_utils.fault_injector.models import (
    FaultHookRecord,
    FaultHookRequest,
    FaultHookStatus,
    ObservedFaultHookTarget,
)
from miles.utils.workers.cell_operations.base import StaleFaultTargetError
from miles.utils.workers.cell_operations.ray import RayCellOperations

from .conftest import (
    MockHandler,
    MockInferenceController,
    MockTrainerCell,
    MockWorkerManager,
    make_cell_summaries,
    make_fault_command,
    make_fault_record,
    make_mock_controller,
)


class TestGetHealth:
    @pytest.mark.asyncio
    async def test_health_returns_ok(self, async_client: httpx.AsyncClient) -> None:
        resp = await async_client.get("/api/v1/health")
        assert resp.status_code == 200
        assert resp.json() == {"status": "ok"}


class TestGetCells:
    @pytest.mark.asyncio
    async def test_empty_registry_returns_empty_cell_list(self, async_client: httpx.AsyncClient) -> None:
        resp = await async_client.get("/api/v1/cells")
        assert resp.status_code == 200
        assert resp.json() == {
            "apiVersion": "miles.io/v1",
            "kind": "CellList",
            "items": [],
        }

    @pytest.mark.asyncio
    async def test_returns_all_cells_golden(
        self, actor_handler: MockHandler, rollout_handler: MockHandler, async_client: httpx.AsyncClient
    ) -> None:
        """Golden test: full JSON response for GET /api/v1/cells with two cells."""
        actor_handler.add("actor-0", phase="Running")
        rollout_handler.add(
            "rollout-0",
            phase="Suspended",
            is_suspended=True,
            conditions=[
                {"type": "Allocated", "status": "False"},
                {"type": "Healthy", "status": "False"},
            ],
        )

        resp = await async_client.get("/api/v1/cells")
        assert resp.status_code == 200
        assert resp.json() == {
            "apiVersion": "miles.io/v1",
            "kind": "CellList",
            "items": [
                {
                    "apiVersion": "miles.io/v1",
                    "kind": "Cell",
                    "metadata": {
                        "name": "actor-0",
                        "labels": {
                            "miles.io/cell-type": "actor",
                            "miles.io/cell-id": "actor-0",
                        },
                    },
                    "spec": {"suspend": False},
                    "status": {
                        "phase": "Running",
                        "conditions": [
                            {
                                "type": "Allocated",
                                "status": "True",
                                "reason": None,
                                "message": None,
                                "lastTransitionTime": None,
                            },
                            {
                                "type": "Healthy",
                                "status": "True",
                                "reason": None,
                                "message": None,
                                "lastTransitionTime": None,
                            },
                        ],
                        "workers_hash": "pseudo-hash-0",
                    },
                },
                {
                    "apiVersion": "miles.io/v1",
                    "kind": "Cell",
                    "metadata": {
                        "name": "rollout-0",
                        "labels": {
                            "miles.io/cell-type": "rollout",
                            "miles.io/cell-id": "rollout-0",
                        },
                    },
                    "spec": {"suspend": True},
                    "status": {
                        "phase": "Suspended",
                        "conditions": [
                            {
                                "type": "Allocated",
                                "status": "False",
                                "reason": None,
                                "message": None,
                                "lastTransitionTime": None,
                            },
                            {
                                "type": "Healthy",
                                "status": "False",
                                "reason": None,
                                "message": None,
                                "lastTransitionTime": None,
                            },
                        ],
                        "workers_hash": "pseudo-hash-0",
                    },
                },
            ],
        }


class TestGetCell:
    @pytest.mark.asyncio
    async def test_returns_single_cell_golden(
        self, actor_handler: MockHandler, async_client: httpx.AsyncClient
    ) -> None:
        """Golden test: full JSON response for GET /api/v1/cells/{name}."""
        actor_handler.add("actor-0", phase="Running")

        resp = await async_client.get("/api/v1/cells/actor-0")
        assert resp.status_code == 200
        assert resp.json() == {
            "apiVersion": "miles.io/v1",
            "kind": "Cell",
            "metadata": {
                "name": "actor-0",
                "labels": {
                    "miles.io/cell-type": "actor",
                    "miles.io/cell-id": "actor-0",
                },
            },
            "spec": {"suspend": False},
            "status": {
                "phase": "Running",
                "conditions": [
                    {
                        "type": "Allocated",
                        "status": "True",
                        "reason": None,
                        "message": None,
                        "lastTransitionTime": None,
                    },
                    {"type": "Healthy", "status": "True", "reason": None, "message": None, "lastTransitionTime": None},
                ],
                "workers_hash": "pseudo-hash-0",
            },
        }

    @pytest.mark.asyncio
    async def test_not_found_returns_k8s_status_golden(self, async_client: httpx.AsyncClient) -> None:
        """Golden test: K8s Status error response for 404."""
        resp = await async_client.get("/api/v1/cells/nonexistent")
        assert resp.status_code == 404
        assert resp.json() == {
            "apiVersion": "v1",
            "kind": "Status",
            "status": "Failure",
            "message": "Cell 'nonexistent' not found",
            "reason": "NotFound",
            "code": 404,
        }


class TestPatchCell:
    @pytest.mark.asyncio
    async def test_suspend_cell_via_patch(self, actor_handler: MockHandler, async_client: httpx.AsyncClient) -> None:
        cell = actor_handler.add("actor-0", phase="Running")

        resp = await async_client.patch("/api/v1/cells/actor-0", json={"spec": {"suspend": True}})
        assert resp.status_code == 200
        assert cell.suspend_calls == 1
        assert resp.json()["status"]["phase"] == "Suspended"
        assert resp.json()["spec"]["suspend"] is True

    @pytest.mark.asyncio
    async def test_resume_cell_via_patch(self, actor_handler: MockHandler, async_client: httpx.AsyncClient) -> None:
        cell = actor_handler.add("actor-0", phase="Suspended", is_suspended=True)

        resp = await async_client.patch("/api/v1/cells/actor-0", json={"spec": {"suspend": False}})
        assert resp.status_code == 200
        assert cell.resume_calls == 1
        assert resp.json()["status"]["phase"] == "Running"

    @pytest.mark.asyncio
    async def test_patch_with_no_spec_is_noop(
        self, actor_handler: MockHandler, async_client: httpx.AsyncClient
    ) -> None:
        cell = actor_handler.add("actor-0", phase="Running")

        resp = await async_client.patch("/api/v1/cells/actor-0", json={})
        assert resp.status_code == 200
        assert cell.suspend_calls == 0
        assert cell.resume_calls == 0

    @pytest.mark.asyncio
    async def test_patch_with_empty_spec_does_not_suspend_or_resume(
        self, actor_handler: MockHandler, async_client: httpx.AsyncClient
    ) -> None:
        """A spec that omits suspend carries no instruction, so the cell must be left exactly as it was."""
        cell = actor_handler.add("actor-0", phase="Running")

        resp = await async_client.patch("/api/v1/cells/actor-0", json={"spec": {}})

        assert resp.status_code == 200
        assert (cell.suspend_calls, cell.resume_calls) == (0, 0)
        assert resp.json()["spec"]["suspend"] is False
        assert resp.json()["status"]["phase"] == "Running"

    @pytest.mark.asyncio
    async def test_patch_not_found_returns_k8s_status(self, async_client: httpx.AsyncClient) -> None:
        resp = await async_client.patch("/api/v1/cells/nonexistent", json={"spec": {"suspend": True}})
        assert resp.status_code == 404
        assert resp.json()["kind"] == "Status"
        assert resp.json()["reason"] == "NotFound"

    @pytest.mark.asyncio
    async def test_patch_suspend_idempotent(self, actor_handler: MockHandler, async_client: httpx.AsyncClient) -> None:
        cell = actor_handler.add("actor-0", phase="Suspended", is_suspended=True)

        resp = await async_client.patch("/api/v1/cells/actor-0", json={"spec": {"suspend": True}})
        assert resp.status_code == 200
        assert cell.suspend_calls == 1

    @pytest.mark.asyncio
    async def test_patch_error_returns_500_k8s_status(
        self, actor_handler: MockHandler, async_client: httpx.AsyncClient
    ) -> None:
        actor_handler.add("actor-0", suspend_error=RuntimeError("engine crashed"))

        resp = await async_client.patch("/api/v1/cells/actor-0", json={"spec": {"suspend": True}})
        assert resp.status_code == 500
        assert resp.json()["kind"] == "Status"
        assert resp.json()["reason"] == "InternalError"

    @pytest.mark.asyncio
    async def test_resume_error_returns_500_k8s_status(
        self, actor_handler: MockHandler, async_client: httpx.AsyncClient
    ) -> None:
        """A resume that fails must be reported as loudly as a suspend that fails, or the cell looks resumed."""
        actor_handler.add("actor-0", is_suspended=True, resume_error=RuntimeError("relaunch rejected"))

        resp = await async_client.patch("/api/v1/cells/actor-0", json={"spec": {"suspend": False}})

        assert resp.status_code == 500
        assert resp.json() == {
            "apiVersion": "v1",
            "kind": "Status",
            "status": "Failure",
            "message": "Failed to patch cell 'actor-0'",
            "reason": "InternalError",
            "code": 500,
        }


class TestRunOperations:
    async def test_a_requested_checkpoint_is_accepted_and_can_be_followed(
        self, async_client: httpx.AsyncClient, run_operations: RunOperationStore
    ) -> None:
        """The request returns before the save happens, so its id is what the caller polls."""
        resp = await async_client.post("/api/v1/checkpoints")

        assert resp.status_code == 202
        operation = resp.json()
        assert (operation["kind"], operation["op"], operation["phase"]) == ("RunOperation", "checkpoint", "Pending")

        run_operations.mark_succeeded(run_operations.claim_pending("checkpoint"), result={"rollout_id": 3})
        followed = (await async_client.get(f"/api/v1/operations/{operation['id']}")).json()
        assert (followed["phase"], followed["result"]) == ("Succeeded", {"rollout_id": 3})
        assert [item["id"] for item in (await async_client.get("/api/v1/operations")).json()["items"]] == [
            operation["id"]
        ]

    async def test_a_run_that_cannot_checkpoint_refuses_the_request(
        self, registry: _CellRegistry, loop_settings: LoopSettingsHolder
    ) -> None:
        """Without a checkpoint directory the request could never finish, so it conflicts with the run's config."""
        app = server._create_api_app(
            registry,
            run_operations=RunOperationStore(
                unavailable_reasons={"checkpoint": "started without --save"}, num_trainer_ranks=8
            ),
            loop_settings=loop_settings,
        )
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post("/api/v1/checkpoints")

        assert resp.status_code == 409
        assert resp.json()["message"] == "started without --save"

    async def test_a_requested_profile_carries_its_parameters_to_the_run(
        self, async_client: httpx.AsyncClient, run_operations: RunOperationStore
    ) -> None:
        resp = await async_client.post(
            "/api/v1/profiles", json={"target": "train_actor", "num_microbatches": 2, "output_dir": "/shared/p"}
        )

        assert resp.status_code == 202
        (claimed,) = run_operations.claim_pending("profile")
        assert claimed.spec == {
            "target": "train_actor",
            "num_microbatches": 2,
            "ranks": [],
            "output_dir": "/shared/p",
            "record_shapes": False,
            "with_stack": False,
        }

    @pytest.mark.parametrize("output_dir", [{}, {"output_dir": "profiles"}])
    async def test_a_profile_without_an_absolute_output_directory_is_rejected(
        self, async_client: httpx.AsyncClient, output_dir: dict
    ) -> None:
        """Trainer nodes write the traces, and a relative path would land in each trainer's own working directory."""
        resp = await async_client.post(
            "/api/v1/profiles", json={"target": "train_actor", "num_microbatches": 2, **output_dir}
        )

        assert resp.status_code == 422

    async def test_an_unknown_operation_is_not_found(self, async_client: httpx.AsyncClient) -> None:
        resp = await async_client.get("/api/v1/operations/missing")

        assert resp.status_code == 404
        assert resp.json()["reason"] == "NotFound"


class TestLoopSettings:
    async def test_a_patched_interval_is_what_the_loop_reads_next(
        self, async_client: httpx.AsyncClient, loop_settings: LoopSettingsHolder
    ) -> None:
        """A field left out of the patch keeps its value."""
        resp = await async_client.patch("/api/v1/config", json={"save_interval": 5})

        assert resp.status_code == 200
        assert resp.json() == {"save_interval": 5, "eval_interval": 20}
        assert loop_settings.current() == LoopSettings(save_interval=5, eval_interval=20)
        assert (await async_client.get("/api/v1/config")).json() == {"save_interval": 5, "eval_interval": 20}

    async def test_a_patch_the_run_cannot_honour_changes_nothing(
        self, async_client: httpx.AsyncClient, loop_settings: LoopSettingsHolder
    ) -> None:
        """The run's startup rules apply to a change too, and a refused change must leave no half of itself."""
        resp = await async_client.patch("/api/v1/config", json={"save_interval": 7, "eval_interval": 30})

        assert resp.status_code == 409
        assert resp.json()["message"] == "eval must follow a save"
        assert loop_settings.current() == LoopSettings(save_interval=10, eval_interval=20)

    async def test_a_server_without_a_training_loop_has_no_settings_to_report(
        self, registry: _CellRegistry, run_operations: RunOperationStore
    ) -> None:
        """Null intervals would read as "this run never saves" rather than "ask the primary deployment"."""
        app = server._create_api_app(registry, run_operations=run_operations, loop_settings=None)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            assert (await client.get("/api/v1/config")).status_code == 409
            assert (await client.patch("/api/v1/config", json={"save_interval": 5})).status_code == 409

    @pytest.mark.parametrize("body", [{"save_interval": 0}, {"lr": 1e-5}])
    async def test_only_positive_intervals_can_be_patched(self, async_client: httpx.AsyncClient, body: dict) -> None:
        """Anything outside the listed loop settings, such as a training hyperparameter, is not a field at all."""
        assert (await async_client.patch("/api/v1/config", json=body)).status_code == 422


class TestStartApiServerRegistration:
    def _start(
        self,
        monkeypatch: pytest.MonkeyPatch,
        *,
        ft_components: list[str],
        cell_ids: list[str],
        actor_cells: list[MockTrainerCell] | None = None,
    ) -> _CellRegistry:
        manager = MockWorkerManager(
            make_cell_summaries(*cell_ids),
            categories={"inference-engine-0-0": POOL_CATEGORY_INFERENCE_ENGINE},
        )
        registries: list[_CellRegistry] = []

        monkeypatch.setattr(
            server,
            "_start_api_server_raw",
            lambda *, registry, run_operations, loop_settings, port, host: registries.append(registry),
        )

        server.start_api_server(
            args=make_rollout_args(),
            trainer_models={"actor": make_mock_controller(actor_cells if actor_cells is not None else [])},
            inference_controller=MockInferenceController(
                {cell_id: compute_pending_rollout_cell_status(workers_hash="pseudo-hash-0") for cell_id in cell_ids}
            ),
            port=18080,
            ft_components=ft_components,
            cell_operations=RayCellOperations(
                worker_manager_handle=manager,
            ),
            run_operations=RunOperationStore(unavailable_reasons={}, num_trainer_ranks=8),
            loop_settings=LoopSettingsHolder.refusing_changes(
                initial=LoopSettings(save_interval=None, eval_interval=None), reason="fixed in this test"
            ),
        )

        (registry,) = registries
        return registry

    @pytest.mark.asyncio
    async def test_the_rollout_handler_enumerates_every_engine_cell(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A cell the handler never enumerates is invisible to the heal loop forever."""
        registry = self._start(
            monkeypatch,
            ft_components=["rollout"],
            cell_ids=["inference-engine-0-0-1", "inference-engine-0-0-0"],
        )

        assert [cell.metadata.name for cell in await registry.list_cells()] == [
            "inference-engine-0-0-0",
            "inference-engine-0-0-1",
        ]

    @pytest.mark.asyncio
    async def test_no_rollout_handler_exists_when_rollout_ft_is_off(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Exposing suspend on engines nobody heals would let a request strand the pool."""
        registry = self._start(monkeypatch, ft_components=["train"], cell_ids=["inference-engine-0-0-0"])

        assert await registry.list_cells() == []

    @pytest.mark.asyncio
    async def test_the_actor_handler_enumerates_the_real_trainer_spec_cells(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The unpatched trainer spec name must match the real trainer cells, or the heal loop sees no trainer."""
        registry = self._start(
            monkeypatch,
            ft_components=["train"],
            cell_ids=["trainer-engine-actor-0"],
            actor_cells=[MockTrainerCell(phase="Running")],
        )

        cells = await registry.list_cells()
        assert [cell.metadata.name for cell in cells] == ["trainer-engine-actor-0"]
        assert cells[0].status.phase == "Running"

    @pytest.mark.asyncio
    async def test_both_handlers_coexist_under_mixed_ft(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Mixed ft heals trainer and rollout cells through the one endpoint."""
        registry = self._start(monkeypatch, ft_components=["train", "rollout"], cell_ids=["inference-engine-0-0-0"])

        assert [handler.cell_type for handler in registry._handlers] == ["actor", "rollout"]

    @pytest.mark.asyncio
    async def test_mixed_ft_serves_the_trainer_and_the_engine_cells(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Mixed ft is the only mode where one endpoint must answer for two pools, so both must be enumerable."""
        registry = self._start(
            monkeypatch,
            ft_components=["train", "rollout"],
            cell_ids=["trainer-engine-actor-0", "inference-engine-0-0-0"],
            actor_cells=[MockTrainerCell(phase="Running")],
        )

        cells = await registry.list_cells()
        assert [(cell.metadata.name, cell.metadata.labels["miles.io/cell-type"]) for cell in cells] == [
            ("trainer-engine-actor-0", "actor"),
            ("inference-engine-0-0-0", "rollout"),
        ]

    @pytest.mark.asyncio
    async def test_no_actor_handler_exists_when_train_ft_is_off(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Exposing suspend on trainer cells nobody heals would let one request strand the whole run."""
        registry = self._start(
            monkeypatch,
            ft_components=["rollout"],
            cell_ids=["trainer-actor-0"],
            actor_cells=[MockTrainerCell(phase="Running")],
        )

        assert await registry.list_cells() == []

    @pytest.mark.asyncio
    async def test_the_requested_port_reaches_the_server_that_binds_it(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The FT controller is told this port out of band, so binding any other one makes the api unreachable."""
        ports: list[int] = []
        manager = MockWorkerManager(make_cell_summaries("trainer-engine-actor-0"))
        monkeypatch.setattr(
            server,
            "_start_api_server_raw",
            lambda *, registry, run_operations, loop_settings, port, host: ports.append(port),
        )

        server.start_api_server(
            args=make_rollout_args(),
            trainer_models={"actor": make_mock_controller([MockTrainerCell()])},
            inference_controller=MockInferenceController(),
            port=19137,
            ft_components=["train"],
            cell_operations=RayCellOperations(
                worker_manager_handle=manager,
            ),
            run_operations=RunOperationStore(unavailable_reasons={}, num_trainer_ranks=8),
            loop_settings=LoopSettingsHolder.refusing_changes(
                initial=LoopSettings(save_interval=None, eval_interval=None), reason="fixed in this test"
            ),
        )

        assert ports == [19137]


class TestStartApiServerRaw:
    async def test_uvicorn_serves_the_registry_app_on_a_daemon_thread(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A foreground server blocks the training driver, and a non-loopback bind exposes unauthenticated cell control."""
        serving_threads: list[threading.Thread] = []
        start_and_wait_thread = server._start_and_wait_thread

        def _record_thread(**kwargs) -> threading.Thread:
            thread = start_and_wait_thread(**kwargs)
            serving_threads.append(thread)
            return thread

        monkeypatch.setattr(server, "_start_and_wait_thread", _record_thread)
        port = find_available_port(21200)

        running = server._start_api_server_raw(
            registry=_CellRegistry([]),
            run_operations=RunOperationStore(unavailable_reasons={}, num_trainer_ranks=8),
            loop_settings=LoopSettingsHolder.refusing_changes(
                initial=LoopSettings(save_interval=None, eval_interval=None), reason="fixed in this test"
            ),
            port=port,
            host="127.0.0.1",
        )

        try:
            [thread] = serving_threads
            assert thread.daemon is True
            assert isinstance(running.server.config.app, FastAPI)
            assert (running.server.config.host, running.server.config.port) == ("127.0.0.1", port)
        finally:
            await running.dispose()
        assert not running.thread.is_alive()

    async def test_a_caller_supplied_host_overrides_the_loopback_default(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Remote FT controllers are opted into by passing a wider bind host explicitly."""
        serving_threads: list[threading.Thread] = []
        start_and_wait_thread = server._start_and_wait_thread

        def _record_thread(**kwargs) -> threading.Thread:
            thread = start_and_wait_thread(**kwargs)
            serving_threads.append(thread)
            return thread

        monkeypatch.setattr(server, "_start_and_wait_thread", _record_thread)
        port = find_available_port(21300)

        running = server._start_api_server_raw(
            registry=_CellRegistry([]),
            run_operations=RunOperationStore(unavailable_reasons={}, num_trainer_ranks=8),
            loop_settings=LoopSettingsHolder.refusing_changes(
                initial=LoopSettings(save_interval=None, eval_interval=None), reason="fixed in this test"
            ),
            port=port,
            host="0.0.0.0",
        )

        try:
            assert (running.server.config.host, running.server.config.port) == ("0.0.0.0", port)
        finally:
            await running.dispose()
        assert not running.thread.is_alive()

    async def test_a_bound_port_serves_and_can_be_reached(self) -> None:
        """The happy path must still return once uvicorn is actually accepting connections."""
        port = find_available_port(21000)

        running = server._start_api_server_raw(
            registry=_CellRegistry([]),
            run_operations=RunOperationStore(unavailable_reasons={}, num_trainer_ranks=8),
            loop_settings=LoopSettingsHolder.refusing_changes(
                initial=LoopSettings(save_interval=None, eval_interval=None), reason="fixed in this test"
            ),
            port=port,
            host="127.0.0.1",
        )
        try:
            resp = httpx.get(f"http://127.0.0.1:{port}/api/v1/health", timeout=10.0)
            assert resp.status_code == 200
        finally:
            await running.dispose()
        assert not running.thread.is_alive()

    def test_a_port_already_taken_fails_the_caller(self) -> None:
        """A second job silently losing the port would then poll the first job's cell registry."""
        port = find_available_port(21100)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as occupied:
            occupied.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            occupied.bind(("0.0.0.0", port))
            occupied.listen()

            with pytest.raises(RuntimeError, match=f"port {port} failed during startup"):
                server._start_api_server_raw(
                    registry=_CellRegistry([]),
                    run_operations=RunOperationStore(unavailable_reasons={}, num_trainer_ranks=8),
                    loop_settings=LoopSettingsHolder.refusing_changes(
                        initial=LoopSettings(save_interval=None, eval_interval=None), reason="fixed in this test"
                    ),
                    port=port,
                    host="127.0.0.1",
                )


class TestApiServerHandle:
    async def test_a_server_thread_that_does_not_stop_fails_disposal(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Disposal requests shutdown but refuses to report success while its bounded join leaves a live thread."""
        release = threading.Event()
        thread = threading.Thread(target=release.wait, kwargs={"timeout": 5.0}, daemon=True)
        running = server.ApiServerHandle(server=uvicorn.Server(uvicorn.Config(FastAPI())), thread=thread)
        monkeypatch.setattr(server, "_API_SERVER_SHUTDOWN_TIMEOUT_SECONDS", 0.01)
        thread.start()

        try:
            with pytest.raises(TimeoutError, match="API server did not stop"):
                await running.dispose()
            assert running.server.should_exit is True
            assert thread.is_alive()
        finally:
            release.set()
            thread.join(timeout=5)
        assert not thread.is_alive()


class TestDynamicCells:
    @pytest.mark.asyncio
    async def test_a_cell_that_appears_after_startup_is_served(
        self, rollout_handler: MockHandler, async_client: httpx.AsyncClient
    ) -> None:
        """Engine cells are reconciled in, so the server cannot snapshot them once at startup."""
        assert (await async_client.get("/api/v1/cells/rollout-engine-0")).status_code == 404

        rollout_handler.add("rollout-engine-0")

        assert (await async_client.get("/api/v1/cells/rollout-engine-0")).status_code == 200

    @pytest.mark.asyncio
    async def test_a_cell_that_disappears_stops_being_served(
        self, rollout_handler: MockHandler, async_client: httpx.AsyncClient
    ) -> None:
        """A removed cell must 404 instead of reporting stale status."""
        rollout_handler.add("rollout-engine-0")
        assert (await async_client.get("/api/v1/cells/rollout-engine-0")).status_code == 200

        del rollout_handler.cells["rollout-engine-0"]

        assert (await async_client.get("/api/v1/cells/rollout-engine-0")).status_code == 404


class TestControlFaultHook:
    @pytest.mark.asyncio
    async def test_injection_reaches_the_handler_of_that_cell(
        self, rollout_handler: MockHandler, async_client: httpx.AsyncClient
    ) -> None:
        """CI fault injection targets one cell by name."""
        rollout_handler.supports_fault_hook = True
        rollout_handler.add("rollout-engine-0")
        command = make_fault_command(cell_id="rollout-engine-0", rank=1)

        resp = await async_client.post(
            "/api/v1/cells/rollout-engine-0/fault-hook", json=command.model_dump(mode="json")
        )

        assert resp.status_code == 200
        assert rollout_handler.commands == [command]
        assert resp.json() == make_fault_record(command).model_dump(mode="json")

    @pytest.mark.asyncio
    async def test_a_handler_without_injection_support_answers_bad_request(
        self, actor_handler: MockHandler, async_client: httpx.AsyncClient
    ) -> None:
        """Not every kind of cell can be crashed on demand."""
        actor_handler.add("actor-0")

        resp = await async_client.post(
            "/api/v1/cells/actor-0/fault-hook", json=make_fault_command(cell_id="actor-0").model_dump(mode="json")
        )

        assert resp.status_code == 400

    @pytest.mark.asyncio
    async def test_fault_target_observation_uses_zero_rank_by_default(
        self, rollout_handler: MockHandler, async_client: httpx.AsyncClient
    ) -> None:
        """Observing a target without a rank selects worker zero."""
        rollout_handler.add("rollout-engine-0")

        resp = await async_client.get("/api/v1/cells/rollout-engine-0/fault-target")

        assert resp.status_code == 200
        assert resp.json() == make_fault_command(cell_id="rollout-engine-0").request.target.model_dump(mode="json")
        assert rollout_handler.commands == []

    @pytest.mark.asyncio
    async def test_fault_hook_rejects_missing_or_unknown_action(
        self, rollout_handler: MockHandler, async_client: httpx.AsyncClient
    ) -> None:
        """Missing or unrecognised actions are refused before reaching the cell."""
        rollout_handler.supports_fault_hook = True
        rollout_handler.add("rollout-engine-0")
        missing_body = make_fault_command(cell_id="rollout-engine-0").model_dump(mode="json")
        del missing_body["request"]["action"]
        unknown_body = make_fault_command(cell_id="rollout-engine-0").model_dump(mode="json")
        unknown_body["request"]["action"] = {"kind": "nuke"}

        missing = await async_client.post("/api/v1/cells/rollout-engine-0/fault-hook", json=missing_body)
        unknown = await async_client.post("/api/v1/cells/rollout-engine-0/fault-hook", json=unknown_body)

        assert (missing.status_code, unknown.status_code) == (422, 422)
        assert rollout_handler.commands == []

    @pytest.mark.asyncio
    async def test_an_injection_that_blows_up_returns_500_k8s_status(
        self, rollout_handler: MockHandler, async_client: httpx.AsyncClient
    ) -> None:
        """A crashed injection is not a bad request, and the CI harness needs the difference to fail the run."""
        rollout_handler.supports_fault_hook = True
        rollout_handler.fault_hook_error = RuntimeError("worker manager unreachable")
        rollout_handler.add("rollout-engine-0")

        resp = await async_client.post(
            "/api/v1/cells/rollout-engine-0/fault-hook",
            json=make_fault_command(cell_id="rollout-engine-0", rank=1).model_dump(mode="json"),
        )

        assert resp.status_code == 500
        assert resp.json() == {
            "apiVersion": "v1",
            "kind": "Status",
            "status": "Failure",
            "message": "Fault hook outcome is unknown",
            "reason": "InternalError",
            "code": 500,
        }


class TestStartAndWaitThread:
    def test_it_returns_once_the_thread_reports_ready(self):
        """The caller may only proceed after the thing it started is actually usable."""
        ready = threading.Event()

        thread = server._start_and_wait_thread(
            target=ready.set, is_ready=ready.is_set, description="probe", timeout_seconds=5.0
        )

        assert ready.is_set()
        assert isinstance(thread, threading.Thread)

    def test_a_failure_on_the_thread_reaches_the_caller(self):
        """A daemon thread that dies alone is invisible, which is how a lost port went unnoticed."""

        def _boom() -> None:
            raise ValueError("could not start")

        with pytest.raises(RuntimeError, match="probe failed during startup") as excinfo:
            server._start_and_wait_thread(
                target=_boom, is_ready=lambda: False, description="probe", timeout_seconds=5.0
            )

        assert isinstance(excinfo.value.__cause__, ValueError)

    def test_a_thread_that_exits_without_becoming_ready_fails_the_caller(self):
        """Returning quietly is its own failure: nothing is serving afterwards."""
        with pytest.raises(RuntimeError, match="probe exited during startup"):
            server._start_and_wait_thread(
                target=lambda: None, is_ready=lambda: False, description="probe", timeout_seconds=5.0
            )

    def test_a_thread_that_never_becomes_ready_times_out(self):
        """A wedged startup must not block the caller forever."""
        stop = threading.Event()

        try:
            with pytest.raises(TimeoutError, match="probe did not finish startup"):
                server._start_and_wait_thread(
                    target=stop.wait, is_ready=lambda: False, description="probe", timeout_seconds=0.2
                )
        finally:
            stop.set()

    def test_a_ready_thread_is_not_judged_by_a_later_failure(self):
        """Readiness wins the race: a server that starts and later dies is the caller's problem, not startup's."""
        ready = threading.Event()

        def _ready_then_raise() -> None:
            ready.set()
            raise ValueError("died after serving")

        server._start_and_wait_thread(
            target=_ready_then_raise, is_ready=ready.is_set, description="probe", timeout_seconds=5.0
        )


class TestRequestValidation:
    @pytest.mark.asyncio
    async def test_invalid_write_bodies_return_422_without_side_effects(
        self, actor_handler: MockHandler, rollout_handler: MockHandler, async_client: httpx.AsyncClient
    ) -> None:
        """Unknown fields must be refused outright, so a typo cannot silently half-apply a write."""
        cell = actor_handler.add("actor-0", phase="Running")
        rollout_handler.supports_fault_hook = True
        rollout_handler.add("rollout-engine-0")
        body = make_fault_command(cell_id="rollout-engine-0").model_dump(mode="json")
        body["request"]["target"]["subIndex"] = 1

        patch_resp = await async_client.patch(
            "/api/v1/cells/actor-0", json={"spec": {"suspend": True, "gracePeriod": 5}}
        )
        inject_resp = await async_client.post("/api/v1/cells/rollout-engine-0/fault-hook", json=body)

        assert (patch_resp.status_code, inject_resp.status_code) == (422, 422)
        assert (cell.suspend_calls, cell.resume_calls) == (0, 0)
        assert rollout_handler.commands == []


class TestSeveralTrainers:
    def test_every_trainer_pool_is_listed_under_the_actor_cell_type(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A run of several trainer models heals none of them if the api server only knows the legacy actor pool."""
        registries: list[_CellRegistry] = []
        monkeypatch.setattr(server, "compute_trainer_pool_id", lambda trainer_id: f"trainer-engine-{trainer_id}")
        monkeypatch.setattr(
            server,
            "_start_api_server_raw",
            lambda *, registry, run_operations, loop_settings, port, host: registries.append(registry),
        )

        server.start_api_server(
            args=SimpleNamespace(),
            trainer_models={
                "a-actor": make_mock_controller([], pool_id="trainer-engine-a-actor"),
                "b-actor": make_mock_controller([], pool_id="trainer-engine-b-actor"),
            },
            inference_controller=MockInferenceController(),
            port=1234,
            ft_components=["train"],
            cell_operations=object(),
            run_operations=RunOperationStore(unavailable_reasons={}, num_trainer_ranks=8),
            loop_settings=LoopSettingsHolder.refusing_changes(
                initial=LoopSettings(save_interval=None, eval_interval=None), reason="fixed in this test"
            ),
        )

        [handler] = registries[0]._handlers
        assert handler._pool_ids == ["trainer-engine-a-actor", "trainer-engine-b-actor"]

    @pytest.mark.asyncio
    async def test_the_cell_statuses_of_every_trainer_are_merged(self) -> None:
        """Each trainer answers only about its own cells, and a cell missing from the merge reads as pending."""
        first = make_mock_controller([MockTrainerCell()], pool_id="trainer-engine-a-actor")
        second = make_mock_controller([MockTrainerCell()], pool_id="trainer-engine-b-actor")

        statuses = await _CellHandler(
            cell_type="actor", operations=object(), controllers=[first, second], pool_ids=[], category=None
        )._get_cell_statuses()

        assert sorted(statuses) == ["trainer-engine-a-actor-0", "trainer-engine-b-actor-0"]


class TestOperationsSelection:
    def test_every_handler_gets_the_operations_of_the_process_backend(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Under Kubernetes the api server must act on pods, not on a Ray worker manager."""
        operations = object()
        registries: list[_CellRegistry] = []
        monkeypatch.setattr(server, "compute_trainer_pool_id", lambda role: f"trainer-{role}")
        monkeypatch.setattr(
            server,
            "_start_api_server_raw",
            lambda *, registry, run_operations, loop_settings, port, host: registries.append(registry),
        )

        server.start_api_server(
            args=SimpleNamespace(),
            trainer_models={"actor": make_mock_controller([])},
            inference_controller=MockInferenceController(),
            port=1234,
            ft_components=["train", "rollout"],
            cell_operations=operations,
            run_operations=RunOperationStore(unavailable_reasons={}, num_trainer_ranks=8),
            loop_settings=LoopSettingsHolder.refusing_changes(
                initial=LoopSettings(save_interval=None, eval_interval=None), reason="fixed in this test"
            ),
        )

        handlers = registries[0]._handlers
        assert len(handlers) == 2
        assert [handler._operations for handler in handlers] == [operations, operations]

    def test_the_api_server_names_no_ray_worker_manager(self) -> None:
        """Naming it would make the Kubernetes assembly pointless for the half that heals cells."""
        source = Path(server.__file__).read_text()

        assert "RayWorkerManager" not in source
        assert "cell_operations: BaseCellOperations" in source


# ======================== fault target identity ========================


class _IdentityHandler(MockHandler):
    def __init__(self, cell_type: str) -> None:
        super().__init__(cell_type)
        self.observe_error: Exception | None = None
        self.fault_hook_commands: list[FaultHookCommand] = []
        self.fault_hook_failure: Exception | None = None

    async def observe_fault_target(self, cell_id: str, *, rank: int) -> ObservedFaultHookTarget:
        if self.observe_error is not None:
            raise self.observe_error
        return ObservedFaultHookTarget(cell_id=cell_id, rank=rank, workers_hash=self.cells[cell_id].workers_hash)

    async def control_fault_hook(self, command: FaultHookCommand) -> FaultHookRecord:
        if self.fault_hook_failure is not None:
            raise self.fault_hook_failure
        self.fault_hook_commands.append(command)
        return FaultHookRecord(request=command.request, status=FaultHookStatus.FIRED, set_at=1.0, changed_at=2.0)


def _identity_command(*, cell_id: str, rank: int = 0) -> FaultHookCommand:
    return FaultHookCommand(
        operation=FaultHookOperation.SET,
        request=FaultHookRequest(
            request_id="test-request",
            action=KillProcessAction(),
            target=ObservedFaultHookTarget(cell_id=cell_id, rank=rank, workers_hash="pseudo-hash-1"),
        ),
    )


class TestFaultTargetIdentity:
    @pytest.fixture
    def rollout_handler(self) -> _IdentityHandler:
        return _IdentityHandler("rollout")

    @pytest.mark.asyncio
    async def test_an_explicit_rank_is_the_rank_observed(
        self, rollout_handler: _IdentityHandler, async_client: httpx.AsyncClient
    ) -> None:
        """The rank in the query picks the worker, rather than always observing worker zero."""
        rollout_handler.add("rollout-engine-0")

        resp = await async_client.get("/api/v1/cells/rollout-engine-0/fault-target", params={"rank": 2})

        assert resp.status_code == 200
        assert resp.json()["rank"] == 2

    @pytest.mark.asyncio
    async def test_an_unknown_cell_has_neither_a_target_nor_a_hook(
        self, rollout_handler: _IdentityHandler, async_client: httpx.AsyncClient
    ) -> None:
        """A cell that is not registered answers 404 on both fault routes."""
        observed = await async_client.get("/api/v1/cells/rollout-engine-9/fault-target")
        written = await async_client.post(
            "/api/v1/cells/rollout-engine-9/fault-hook",
            json=_identity_command(cell_id="rollout-engine-9").model_dump(mode="json"),
        )

        assert (observed.status_code, written.status_code) == (404, 404)
        assert rollout_handler.fault_hook_commands == []

    @pytest.mark.asyncio
    async def test_a_stale_observation_answers_precondition_failed(
        self, rollout_handler: _IdentityHandler, async_client: httpx.AsyncClient
    ) -> None:
        """A worker that cannot prove its identity is a 412 the caller retries, not a server error."""
        rollout_handler.add("rollout-engine-0")
        rollout_handler.observe_error = StaleFaultTargetError("reports no boot or pod identity")

        resp = await async_client.get("/api/v1/cells/rollout-engine-0/fault-target")

        assert resp.status_code == 412
        assert resp.json()["reason"] == "PreconditionFailed"
        assert resp.json()["message"] == "reports no boot or pod identity"

    @pytest.mark.asyncio
    async def test_a_stale_target_answers_precondition_failed_without_a_fault(
        self, rollout_handler: _IdentityHandler, async_client: httpx.AsyncClient
    ) -> None:
        """A target whose incarnation moved on is refused as 412 and records no fault."""
        rollout_handler.fault_hook_failure = StaleFaultTargetError("no longer matches the observed fault target")
        rollout_handler.add("rollout-engine-0")

        resp = await async_client.post(
            "/api/v1/cells/rollout-engine-0/fault-hook",
            json=_identity_command(cell_id="rollout-engine-0").model_dump(mode="json"),
        )

        assert resp.status_code == 412
        assert resp.json()["reason"] == "PreconditionFailed"
        assert rollout_handler.fault_hook_commands == []

    @pytest.mark.asyncio
    async def test_a_target_of_another_cell_is_refused_before_reaching_any_cell(
        self, rollout_handler: _IdentityHandler, async_client: httpx.AsyncClient
    ) -> None:
        """A body naming one cell cannot be sent through the route of another."""
        rollout_handler.add("rollout-engine-0")
        rollout_handler.add("rollout-engine-1")

        resp = await async_client.post(
            "/api/v1/cells/rollout-engine-0/fault-hook",
            json=_identity_command(cell_id="rollout-engine-1").model_dump(mode="json"),
        )

        assert resp.status_code == 400
        assert rollout_handler.fault_hook_commands == []

    @pytest.mark.asyncio
    async def test_a_fault_call_that_times_out_answers_that_its_outcome_is_unknown(
        self, rollout_handler: _IdentityHandler, async_client: httpx.AsyncClient
    ) -> None:
        """A worker that never answered may or may not have been faulted, which is a 504, not a 500."""
        rollout_handler.fault_hook_failure = TimeoutError()
        rollout_handler.add("rollout-engine-0")

        resp = await async_client.post(
            "/api/v1/cells/rollout-engine-0/fault-hook",
            json=_identity_command(cell_id="rollout-engine-0").model_dump(mode="json"),
        )

        assert resp.status_code == 504
        assert resp.json()["message"] == "Fault hook outcome is unknown"

    @pytest.mark.asyncio
    async def test_a_conflicting_request_answers_conflict_without_a_fault(
        self, rollout_handler: _IdentityHandler, async_client: httpx.AsyncClient
    ) -> None:
        """A request the worker refuses as a duplicate trigger is a 409 the caller must not retry blindly."""
        rollout_handler.fault_hook_failure = FaultHookConflictError("already set for the same trigger")
        rollout_handler.add("rollout-engine-0")

        resp = await async_client.post(
            "/api/v1/cells/rollout-engine-0/fault-hook",
            json=_identity_command(cell_id="rollout-engine-0").model_dump(mode="json"),
        )

        assert resp.status_code == 409
        assert resp.json()["reason"] == "Conflict"
        assert rollout_handler.fault_hook_commands == []

    @pytest.mark.asyncio
    async def test_a_declared_target_is_refused_before_reaching_any_cell(
        self, rollout_handler: _IdentityHandler, async_client: httpx.AsyncClient
    ) -> None:
        """A remote fault that names no observed incarnation could strike a replacement, so it is a 400."""
        rollout_handler.add("rollout-engine-0")
        body = _identity_command(cell_id="rollout-engine-0").model_dump(mode="json")
        body["request"]["target"] = {"kind": "declared", "cell_id": "rollout-engine-0", "rank": 0}

        resp = await async_client.post("/api/v1/cells/rollout-engine-0/fault-hook", json=body)

        assert resp.status_code == 400
        assert resp.json()["message"] == "Fault hook must name an observed target"
        assert rollout_handler.fault_hook_commands == []

    @pytest.mark.asyncio
    async def test_an_unobservable_worker_answers_bad_request(
        self, rollout_handler: _IdentityHandler, async_client: httpx.AsyncClient
    ) -> None:
        """A worker kind that cannot be observed is a caller error, not an unknown outcome."""
        rollout_handler.add("rollout-engine-0")
        rollout_handler.observe_error = NotImplementedError("Worker is not served over RPC")

        resp = await async_client.get("/api/v1/cells/rollout-engine-0/fault-target")

        assert resp.status_code == 400
        assert resp.json()["message"] == "Worker is not served over RPC"
