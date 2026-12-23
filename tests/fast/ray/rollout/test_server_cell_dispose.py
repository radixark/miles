from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from tests.fast.ray.rollout.conftest import make_args, make_serving_registry, track_server_cell

from miles.ray.rollout import server_cell as server_cell_module
from miles.ray.rollout.cell_state import (
    CellAddrInfo,
    StateDisposed,
    StateInitializing,
    StatePendingWeights,
    StateServing,
    StateUninitialized,
)
from miles.ray.rollout.server_cell import ServerCell, ServerCellMetadata
from miles.router.dynamo.serving_registry import DynamoServingRegistry
from miles.utils import retry_utils


@pytest.fixture(autouse=True)
def instant_retry_sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Make the unregister retry backoff free so a failing router costs no wall-clock time."""
    slept: list[float] = []
    now = 0.0

    async def _sleep(seconds: float) -> None:
        nonlocal now
        slept.append(seconds)
        now += seconds

    monkeypatch.setattr(retry_utils, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(retry_utils.asyncio, "sleep", _sleep)
    return slept


def _make_meta(*, needs_offload: bool = False) -> ServerCellMetadata:
    return ServerCellMetadata(
        model_id="default",
        worker_type="regular",
        cell_id="inference-engine-0-0-0",
        num_gpus_per_engine=1,
        gpu_offset=0,
        sglang_api_key=None,
        worker_name="inference-engine-0-0-0-0",
        needs_offload=needs_offload,
        update_weights=True,
        health_check_timeout_seconds=20,
        workers_hash="pseudo-hash-0",
    )


class _StubProvider:
    async def get_addrs(self, worker_name: str):
        raise AssertionError(f"disposing a cell must not address it ({worker_name=})")


def _make_cell(*, router_api_client: MagicMock, needs_offload: bool = False, **args_overrides: object) -> ServerCell:
    return ServerCell(
        args=make_args(num_gpus_per_node=8, **args_overrides),
        meta=_make_meta(needs_offload=needs_offload),
        serving_registry=make_serving_registry(router_api_client),
        provider=_StubProvider(),
    )


def _make_router_api_client(*, remove_worker_side_effect: BaseException | None = None) -> MagicMock:
    client = MagicMock()
    client.add_worker = AsyncMock()
    client.remove_worker = AsyncMock(side_effect=remove_worker_side_effect)
    return client


async def _register(cell: ServerCell, *, state: type, server_url: str, bootstrap_port: int | None) -> None:
    addr_info = CellAddrInfo(server_url=server_url, bootstrap_port=bootstrap_port, gate_url=f"{server_url}/gate")
    await cell._register_with_router(addr_info=addr_info)
    cell._state = state(addr_info=addr_info)


class TestServerCellDispose:
    @pytest.mark.asyncio
    async def test_disposing_a_registered_cell_unregisters_it_from_the_router(self) -> None:
        """Leaving the url behind makes the router keep dialing a worker that no longer exists."""
        client = _make_router_api_client()
        cell = _make_cell(router_api_client=client)
        await _register(cell, state=StateServing, server_url="http://10.0.0.2:30000", bootstrap_port=None)

        await cell.dispose()

        client.remove_worker.assert_awaited_once_with(worker_url="http://10.0.0.2:30000")
        assert isinstance(cell._state, StateDisposed)

    @pytest.mark.asyncio
    async def test_disposing_a_cell_that_never_registered_never_touches_the_router(self) -> None:
        """A cell that never reached a url has nothing to unregister."""
        client = _make_router_api_client()
        cell = _make_cell(router_api_client=client)

        await cell.dispose()

        client.remove_worker.assert_not_awaited()
        assert isinstance(cell._state, StateDisposed)

    @pytest.mark.asyncio
    async def test_a_failing_unregister_still_tears_the_cell_down(self) -> None:
        """Unregistering is retried and then given up on, so its failure must not block disposal."""
        client = _make_router_api_client(remove_worker_side_effect=RuntimeError("injected remove failure"))
        cell = _make_cell(router_api_client=client)
        await _register(cell, state=StateServing, server_url="http://10.0.0.3:30000", bootstrap_port=None)

        await cell.dispose()

        assert client.remove_worker.await_count > 1
        assert isinstance(cell._state, StateDisposed)

    @pytest.mark.asyncio
    async def test_an_unregister_that_only_fails_at_first_is_retried_until_it_lands(self) -> None:
        """A router restarting under the teardown would otherwise leave a dead url in its worker table."""
        client = _make_router_api_client(remove_worker_side_effect=[RuntimeError("injected remove failure"), None])
        cell = _make_cell(router_api_client=client)
        await _register(cell, state=StateServing, server_url="http://10.0.0.5:30000", bootstrap_port=None)

        await cell.dispose()

        assert client.remove_worker.await_count == 2
        assert isinstance(cell._state, StateDisposed)

    @pytest.mark.asyncio
    async def test_the_unregister_retries_stop_once_the_teardown_budget_is_spent(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An unbounded retry here would hold up the reconcile loop that owns the whole fleet."""
        monkeypatch.setattr(server_cell_module, "UNREGISTER_FROM_ROUTER_TIMEOUT", 0.3)
        client = _make_router_api_client(remove_worker_side_effect=RuntimeError("injected remove failure"))
        cell = _make_cell(router_api_client=client)
        await _register(cell, state=StateServing, server_url="http://10.0.0.7:30000", bootstrap_port=None)

        await asyncio.wait_for(cell.dispose(), timeout=5.0)

        assert client.remove_worker.await_count == 1
        assert isinstance(cell._state, StateDisposed)

    @pytest.mark.asyncio
    async def test_disposing_a_registered_cell_twice_unregisters_it_once(self) -> None:
        """Teardown paths overlap, so a second dispose must not aim a removal at an entry the
        first one already took out."""
        client = _make_router_api_client()
        cell = _make_cell(router_api_client=client)
        await _register(cell, state=StateServing, server_url="http://10.0.0.6:30000", bootstrap_port=None)

        await cell.dispose()
        await cell.dispose()

        client.remove_worker.assert_awaited_once()


class TestServerCellRegisterRobustness:
    @pytest.mark.asyncio
    async def test_a_router_that_never_answers_the_unregister_does_not_wedge_teardown(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The shared http client has no read timeout, so without the bound here an unresponsive
        router stalls dispose forever, and with it the whole reconcile and heal path."""
        never_answers = asyncio.Event()

        async def _hang(**_kwargs) -> None:
            await never_answers.wait()

        client = _make_router_api_client()
        client.remove_worker = _hang
        monkeypatch.setattr(server_cell_module, "SHUTDOWN_TIMEOUT", 0.05)
        monkeypatch.setattr(server_cell_module, "UNREGISTER_FROM_ROUTER_TIMEOUT", 0.5)
        cell = _make_cell(router_api_client=client)
        await _register(cell, state=StateServing, server_url="http://10.0.0.2:30000", bootstrap_port=None)

        await asyncio.wait_for(cell.dispose(), timeout=5.0)

        assert isinstance(cell._state, StateDisposed)


def _make_dynamo_cell(*, debug_rollout_only=False, update_weights=True):
    cell = track_server_cell(
        _make_cell(
            router_api_client=_make_router_api_client(),
            debug_rollout_only=debug_rollout_only,
            check_weight_update_equal=False,
            ft_components=[],
        )
    )
    cell.meta = cell.meta.model_copy(update={"update_weights": update_weights})
    registry = DynamoServingRegistry(
        provider=AsyncMock(),
        worker_name=cell.meta.worker_name,
        api_key=None,
        timeout_seconds=1,
        require_trainer_version=False,
    )
    cell.serving_registry = registry
    cell._state = StateInitializing(
        addr_info=CellAddrInfo(server_url="http://engine:8000", bootstrap_port=None, gate_url=None),
        start_time=0,
    )
    return cell, registry


@pytest.mark.usefixtures("dispose_tracked_server_cells")
class TestDynamoInitializingDisposal:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", ["frozen", "debug-rollout-only"])
    @pytest.mark.parametrize("disposal_failures", [0, 1])
    async def test_dispose_retries_uncertain_initial_admission(self, monkeypatch, mode, disposal_failures):
        cell, registry = _make_dynamo_cell(
            debug_rollout_only=mode == "debug-rollout-only",
            update_weights=mode != "frozen",
        )
        cell._probe_startup_health = AsyncMock(return_value=True)
        monkeypatch.setattr(
            "miles.router.dynamo.serving_registry.SGLangApiClient.get_weight_version",
            AsyncMock(return_value="5"),
        )
        published = False
        withdrawals = 0

        async def change_admission(*, admit, expected_version=None):
            nonlocal published, withdrawals
            if admit:
                published = True
                raise httpx.ReadError("admit response lost after publication")
            withdrawals += 1
            if withdrawals <= 1 + disposal_failures:
                raise httpx.ConnectError("withdrawal temporarily unavailable")
            published = False

        registry._change_admission = AsyncMock(side_effect=change_admission)
        with pytest.raises(httpx.ReadError, match="admit response lost"):
            await cell._tick_when_initializing()
        assert isinstance(cell._state, StateInitializing)
        assert published

        await cell.dispose()

        assert not published
        assert isinstance(cell._state, StateDisposed)
        assert [call.kwargs["admit"] for call in registry._change_admission.await_args_list] == (
            [True] + [False] * (2 + disposal_failures)
        )
        assert not registry.needs_cleanup

    @pytest.mark.asyncio
    @pytest.mark.parametrize("state", [StateUninitialized, StateInitializing, StatePendingWeights])
    async def test_never_attempted_admission_needs_no_disposal_rpc(self, state):
        cell, registry = _make_dynamo_cell()
        if state is StateUninitialized:
            cell._state = StateUninitialized()
        elif state is StatePendingWeights:
            cell._state = StatePendingWeights(addr_info=cell._state.addr_info)
        registry._change_admission = AsyncMock(side_effect=AssertionError("no admission was attempted"))

        await cell.dispose()

        registry._change_admission.assert_not_awaited()
        assert isinstance(cell._state, StateDisposed)
