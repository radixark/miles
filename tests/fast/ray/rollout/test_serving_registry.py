import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, call

import pytest
from tests.fast.ray.rollout.conftest import make_args, make_serving_registry, track_server_cell

from miles.backends.sglang_utils.sglang_api_client import WorkerType
from miles.ray.rollout.cell_state import CellAddrInfo, StateDisposed, StatePendingWeights, StateServing
from miles.ray.rollout.inference_controller import InferenceController
from miles.ray.rollout.rollout_server import RolloutServer, create_rollout_servers
from miles.ray.rollout.server_cell import ServerCell, ServerCellMetadata
from miles.ray.rollout.serving_registry import SGLangServingRegistry
from miles.router.dynamo.config import DynamoConfig
from miles.router.dynamo.serving_registry import DynamoServingRegistry, DynamoServingRegistryFactory
from miles.utils.context_lock import ContextLock
from miles.utils.workers.worker_spec import HostAndPort

pytestmark = [pytest.mark.asyncio, pytest.mark.usefixtures("dispose_tracked_server_cells")]


class _RecordingRegistry:
    withdraw_before_update = False
    needs_cleanup = False

    def __init__(self):
        self.calls: list[tuple[str, dict]] = []

    async def register(
        self,
        *,
        worker_url: str,
        worker_type: WorkerType,
        bootstrap_port: int | None,
        weight_version: str | None = None
    ) -> None:
        self.calls.append(
            ("register", dict(worker_url=worker_url, worker_type=worker_type, bootstrap_port=bootstrap_port))
        )

    async def unregister(self, *, worker_url: str) -> None:
        self.calls.append(("unregister", dict(worker_url=worker_url)))


async def test_injected_registry_owns_registration_and_cleanup():
    registry = _RecordingRegistry()
    cell = track_server_cell(
        ServerCell(
            args=make_args(),
            meta=ServerCellMetadata(
                model_id="default",
                worker_type=WorkerType.PREFILL,
                cell_id="cell-0",
                num_gpus_per_engine=1,
                gpu_offset=0,
                sglang_api_key=None,
                worker_name="cell-0-0",
                needs_offload=False,
                update_weights=True,
                health_check_timeout_seconds=20,
                workers_hash="test-hash",
            ),
            provider=AsyncMock(),
            serving_registry=registry,
        )
    )
    cell._state = StatePendingWeights(
        addr_info=CellAddrInfo(server_url="http://engine:30000", bootstrap_port=1234, gate_url=None)
    )

    await cell.mark_weights_ready()

    assert isinstance(cell._state, StateServing)
    assert registry.calls == [
        ("register", dict(worker_url="http://engine:30000", worker_type=WorkerType.PREFILL, bootstrap_port=1234))
    ]

    await cell.dispose()

    assert isinstance(cell._state, StateDisposed)
    assert registry.calls == [
        ("register", dict(worker_url="http://engine:30000", worker_type=WorkerType.PREFILL, bootstrap_port=1234)),
        ("unregister", dict(worker_url="http://engine:30000")),
    ]


@pytest.mark.parametrize("router", ["sglang", "miles", "dynamo"])
@pytest.mark.parametrize("debug_rollout_only", [False, True])
@pytest.mark.parametrize("update_weights", [False, True])
async def test_registry_is_injected_at_creation_and_isolates_engine_incarnations(
    router, debug_rollout_only, update_weights
):
    config = (
        DynamoConfig(
            namespace="test-run",
            discovery={"backend": "etcd", "endpoints": [{"host": "localhost", "port": 2379}]},
            pins={"dynamo": "a" * 40, "sglang": "b" * 40},
        )
        if router == "dynamo"
        else None
    )
    args = make_args(
        router=router, dynamo_config=config, debug_rollout_only=debug_rollout_only, colocate=True, ft_components=[]
    )
    args.sglang = args.sglang.model_copy(
        update={"models": [args.sglang.models[0].model_copy(update={"update_weights": update_weights})]}
    )
    model_name = args.sglang.models[0].name
    provider = MagicMock()
    provider.expected_num_cells.return_value = 2
    lock = ContextLock(name="test-registry")
    servers = await create_rollout_servers(
        args,
        lock,
        engine_provider=provider,
        router_addrs={model_name: HostAndPort(host="localhost", port=30000)},
    )
    server = servers[model_name]
    assert isinstance(server.serving_registry, DynamoServingRegistryFactory if config else SGLangServingRegistry)
    meta = ServerCellMetadata(
        model_id=model_name,
        worker_type=WorkerType.REGULAR,
        cell_id="cell-0",
        num_gpus_per_engine=1,
        gpu_offset=0,
        sglang_api_key="engine-key",
        worker_name="cell-0-0",
        needs_offload=True,
        update_weights=True,
        workers_hash="first-incarnation",
        health_check_timeout_seconds=20,
    )
    async with lock:
        try:
            await server.add_cell(meta)
            await server.add_cell(meta.model_copy(update=dict(cell_id="cell-1", worker_name="cell-1-0", gpu_offset=1)))
            first = server.all_server_cells["cell-0"].serving_registry
            second = server.all_server_cells["cell-1"].serving_registry
            if config:
                assert isinstance(first, DynamoServingRegistry)
                assert first.provider is provider
                assert first.worker_name == "cell-0-0"
                assert first.api_key == "engine-key"
                assert first.require_trainer_version is (update_weights and not debug_rollout_only)
                assert second.require_trainer_version is (update_weights and not debug_rollout_only)
                first._session = "old-session"
                assert second is not first
                assert second._session is None
            else:
                assert isinstance(first, SGLangServingRegistry)
                assert first.client is second.client is server.serving_registry.client
                assert first.api_key == second.api_key == "engine-key"
            await server.remove_cell("cell-0")
            await server.add_cell(
                meta.model_copy(update=dict(workers_hash="replacement-incarnation", sglang_api_key="replacement-key"))
            )
            replacement = server.all_server_cells["cell-0"].serving_registry
            if config:
                assert replacement is not first
                assert replacement._session is None
                assert replacement.require_trainer_version is (update_weights and not debug_rollout_only)
            else:
                assert replacement.client is server.serving_registry.client
                assert replacement.client.supports_worker_auth is (router == "sglang")
                assert replacement.api_key == "replacement-key"
                assert first.api_key == "engine-key"
        finally:
            await server.dispose()


@pytest.mark.parametrize("already_serving", [False, True], ids=["first-sync", "subsequent-sync"])
@pytest.mark.parametrize("outcome", ["success", "failed", "replaced", "missing-version", "withdraw-failed"])
async def test_only_successful_matching_sync_admits_once_with_the_trainers_version(already_serving, outcome):
    args = make_args(ft_components=[])
    registry = DynamoServingRegistry(provider=AsyncMock(), worker_name="engine-0-0", api_key=None, timeout_seconds=1)
    registry._change_admission = AsyncMock()
    cell = track_server_cell(
        ServerCell(
            args=args,
            provider=AsyncMock(),
            serving_registry=registry,
            meta=ServerCellMetadata(
                model_id="default",
                worker_type=WorkerType.REGULAR,
                cell_id="engine-0",
                num_gpus_per_engine=1,
                gpu_offset=0,
                sglang_api_key=None,
                worker_name="engine-0-0",
                needs_offload=False,
                update_weights=True,
                health_check_timeout_seconds=20,
                workers_hash="incarnation-1",
            ),
        )
    )
    state_type = StateServing if already_serving else StatePendingWeights
    cell._state = state_type(
        addr_info=CellAddrInfo(server_url="http://engine:8000", bootstrap_port=None, gate_url=None)
    )
    if outcome == "withdraw-failed":
        registry._change_admission.side_effect = RuntimeError("withdrawal not confirmed")
        try:
            with pytest.raises(RuntimeError, match="withdrawal not confirmed"):
                await cell.prepare_weight_update()
            assert isinstance(cell._state, state_type)
        finally:
            registry._change_admission.side_effect = None
        return
    await cell.prepare_weight_update()
    registry._change_admission.assert_awaited_once_with(admit=False)
    assert isinstance(cell._state, StatePendingWeights)
    if outcome == "failed":
        registry._change_admission.side_effect = RuntimeError("sidecar disappeared during transfer")
    controller = InferenceController.__new__(InferenceController)
    controller.context_lock = ContextLock("test-admission-update")
    controller.servers = {"default": SimpleNamespace(all_server_cells={"engine-0": cell})}
    await controller.context_lock.acquire()
    controller.context_lock.detach()
    kwargs = dict(
        snapshot_cell_id_to_hashes={"engine-0": "replaced-incarnation" if outcome == "replaced" else "incarnation-1"},
        failed_cell_ids=["engine-0"] if outcome == "failed" else [],
        weight_version=None if outcome == "missing-version" else "8",
    )
    if outcome == "missing-version":
        with pytest.raises(ValueError, match="completed weight version"):
            await controller.end_update_weights(**kwargs)
    else:
        await controller.end_update_weights(**kwargs)
    admissions = [c for c in registry._change_admission.await_args_list if c.kwargs["admit"]]
    if outcome == "success":
        assert isinstance(cell._state, StateServing)
        assert admissions == [call(admit=True, expected_version="8")]
    else:
        assert admissions == []
    assert len([c for c in registry._change_admission.await_args_list if not c.kwargs["admit"]]) == 1
    assert not controller.context_lock.locked


async def test_failed_withdrawal_waits_for_the_other_receivers():
    started, release = asyncio.Event(), asyncio.Event()

    async def slow_withdrawal():
        started.set()
        await release.wait()

    cells = {
        "failed": SimpleNamespace(
            meta=SimpleNamespace(cell_id="failed"),
            is_pending_weights_or_serving=True,
            prepare_weight_update=AsyncMock(side_effect=RuntimeError("withdraw failed")),
        ),
        "slow": SimpleNamespace(
            meta=SimpleNamespace(cell_id="slow"),
            is_pending_weights_or_serving=True,
            prepare_weight_update=AsyncMock(side_effect=slow_withdrawal),
        ),
    }
    lock = ContextLock("withdraw-before-transfer")
    server = RolloutServer(
        all_server_cells=cells,
        args=make_args(),
        context_lock=lock,
        engine_provider=MagicMock(),
        serving_registry=make_serving_registry(),
    )
    async with lock:
        task = asyncio.create_task(server.prepare_weight_update())
        try:
            await asyncio.wait_for(started.wait(), timeout=1)
            assert not task.done()
        finally:
            release.set()
        with pytest.raises(RuntimeError, match="withdraw failed"):
            await task
    cells["slow"].prepare_weight_update.assert_awaited_once()


async def test_sglang_serving_registry_passes_the_current_worker_key_to_the_client():
    client = AsyncMock()
    base = SGLangServingRegistry(client=client)

    default_reg = base.for_worker(worker_name="cell-0", api_key=None)
    assert default_reg is base
    await default_reg.register(worker_url="http://10.0.0.1:30000", worker_type=WorkerType.REGULAR, bootstrap_port=None)
    client.add_worker.assert_awaited_once_with(
        worker_url="http://10.0.0.1:30000",
        worker_type=WorkerType.REGULAR,
        bootstrap_port=None,
        api_key=None,
    )

    client.add_worker.reset_mock()
    authed_reg = base.for_worker(worker_name="cell-1", api_key="engine-key")
    assert authed_reg is not base
    assert authed_reg.client is client
    assert authed_reg.api_key == "engine-key"
    await authed_reg.register(
        worker_url="http://10.0.0.2:30000",
        worker_type=WorkerType.PREFILL,
        bootstrap_port=8998,
    )
    client.add_worker.assert_awaited_once_with(
        worker_url="http://10.0.0.2:30000",
        worker_type=WorkerType.PREFILL,
        bootstrap_port=8998,
        api_key="engine-key",
    )

    client.add_worker.reset_mock()
    replacement = base.for_worker(worker_name="cell-1-new", api_key="replacement-key")
    await replacement.register(worker_url="http://10.0.0.2:30000", worker_type=WorkerType.PREFILL, bootstrap_port=8998)
    client.add_worker.assert_awaited_once_with(
        worker_url="http://10.0.0.2:30000",
        worker_type=WorkerType.PREFILL,
        bootstrap_port=8998,
        api_key="replacement-key",
    )
    assert authed_reg.api_key == "engine-key"
