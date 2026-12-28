from __future__ import annotations

import argparse
import asyncio
from collections.abc import Callable, Coroutine
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from tests.fast.ray.rollout.conftest import make_args, make_serving_registry, track_server_cell

from miles.ray.rollout import server_cell as server_cell_module
from miles.ray.rollout.cell_state import (
    CellAddrInfo,
    StateErrored,
    StatePendingWeights,
    StateServing,
    StateUninitialized,
)
from miles.ray.rollout.inference_controller import InferenceController
from miles.ray.rollout.rollout_server import RolloutServer
from miles.ray.rollout.server_cell import ServerCell, ServerCellMetadata
from miles.utils.arguments import get_miles_extra_args_provider
from miles.utils.context_lock import ContextLock
from miles.utils.ft_utils.api_server.models import CellCondition, TriState
from miles.utils.ft_utils.health_checker import (
    ActiveAndEpoch,
    NoopHealthChecker,
    SimpleHealthChecker,
    SimpleHealthCheckerConfig,
)
from miles.utils.test_utils.clock import FakeClock
from miles.utils.workers.worker_spec import HostAndPort

pytestmark = pytest.mark.usefixtures("dispose_tracked_server_cells")

_ENDPOINT_CALLS: list[tuple[str, str]] = []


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
    async def get_addrs(self, worker_name: str) -> dict[str, HostAndPort]:
        return dict(
            primary=HostAndPort(host="10.0.0.1", port=30000),
            gate=HostAndPort(host="10.0.0.1", port=31000),
        )


def _make_cell(*, ft_components: list[str], global_activeness: bool = True, **arg_overrides: Any) -> ServerCell:
    return track_server_cell(
        ServerCell(
            args=make_args(ft_components=ft_components, **arg_overrides),
            meta=_make_meta(),
            serving_registry=make_serving_registry(MagicMock(remove_worker=AsyncMock())),
            provider=_StubProvider(),
            health_checker_activeness=lambda: ActiveAndEpoch(active=global_activeness, epoch=0),
        )
    )


def _addr_info() -> CellAddrInfo:
    return CellAddrInfo(server_url="http://10.0.0.1:30000", bootstrap_port=None, gate_url="http://10.0.0.1:31000")


class _RecordingApiClient:
    def __init__(self, server_url: str, api_key: str | None = None, admin_api_key: str | None = None) -> None:
        self.server_url = server_url
        self.api_key = api_key

    async def health_generate(self, timeout: float = 5.0) -> bool:
        _ENDPOINT_CALLS.append(("health_generate", self.server_url))
        return True


class _NoopEngineApiClient:
    def __init__(self, server_url: str, api_key: str | None = None, admin_api_key: str | None = None) -> None:
        self.server_url = server_url
        self.api_key = api_key

    async def health_generate(self, timeout: float = 5.0) -> bool:
        return True

    async def release_memory_occupation(self, tags: list[str] | None = None) -> None:
        pass

    async def resume_memory_occupation(self, tags: list[str] | None = None) -> None:
        pass


class _NoopRouterApiClient:
    async def add_worker(self, **kwargs: Any) -> None:
        pass

    async def remove_worker(self, **kwargs: Any) -> None:
        pass


class TestRolloutCellHealthCheckerGating:
    async def test_a_cell_gets_no_checker_when_rollout_ft_is_off(self):
        """Probing engines nobody will heal only produces noise and load."""
        cell = _make_cell(ft_components=["train"])
        assert isinstance(cell._health_checker, NoopHealthChecker)

    async def test_a_cell_gets_a_real_checker_when_rollout_ft_is_on(self):
        """Rollout healing needs liveness, so the checker must actually be wired up."""
        cell = _make_cell(ft_components=["rollout"])
        assert isinstance(cell._health_checker, SimpleHealthChecker)

    async def test_the_checker_never_waits_a_grace_period(self):
        """Activeness flips every weight update window, so a grace period would restart forever."""
        cell = _make_cell(ft_components=["rollout"])
        assert cell._health_checker._config.first_wait == 0.0

    async def test_the_checker_honours_a_configured_failure_threshold(self):
        """The rollout default is one failed probe, but the flag must still be able to add debouncing."""
        cell = _make_cell(ft_components=["rollout"], rollout_health_check_failure_threshold=3)
        assert cell._health_checker._config.failure_threshold == 3

    async def test_the_checker_debounces_exactly_as_much_as_the_shipped_flag_default(self):
        """A fake args default drifting from the parser would let these tests bless a threshold nobody runs."""
        parser = argparse.ArgumentParser()
        get_miles_extra_args_provider()(parser)
        shipped = parser.parse_args(["--rollout-batch-size", "64"]).rollout_health_check_failure_threshold

        cell = _make_cell(ft_components=["rollout"])

        assert cell._health_checker._config.failure_threshold == shipped


class TestRolloutCellHealthCheckerActiveness:
    @pytest.mark.parametrize(
        "state, expected",
        [
            (StateUninitialized(), False),
            (StatePendingWeights(addr_info=_addr_info()), True),
            (StateServing(addr_info=_addr_info()), True),
            (StateErrored(addr_info=_addr_info()), False),
        ],
    )
    async def test_only_a_started_engine_is_probed(self, state, expected):
        """An engine whose process is not up yet would fail every probe and look unhealthy."""
        cell = _make_cell(ft_components=["rollout"])
        cell._state = state
        assert cell._health_checker._get_activeness().active is expected

    async def test_the_global_flag_can_silence_a_serving_cell(self):
        """During a weight update the engine is offloaded, so probing it would kill a healthy cell."""
        cell = _make_cell(ft_components=["rollout"], global_activeness=False)
        cell._state = StateServing(addr_info=_addr_info())
        assert cell._health_checker._get_activeness().active is False


class TestRolloutCellHealthCheckerProbeEndpoint:
    async def test_the_probe_hits_health_generate_on_the_cells_own_engine(self, monkeypatch):
        """A probe aimed at another endpoint or another engine would never notice this engine dying."""
        _ENDPOINT_CALLS.clear()
        monkeypatch.setattr(server_cell_module, "SGLangApiClient", _RecordingApiClient)
        cell = _make_cell(ft_components=["rollout"])
        cell._state = StateServing(addr_info=_addr_info())

        await cell._health_checker._check_fn()

        assert _ENDPOINT_CALLS == [("health_generate", "http://10.0.0.1:30000")]


async def test_lost_admission_fails_the_existing_cell_health_probe(monkeypatch):
    monkeypatch.setattr(server_cell_module, "SGLangApiClient", _RecordingApiClient)
    cell = _make_cell(ft_components=["rollout"])
    cell._state = StateServing(addr_info=_addr_info())
    cell.serving_registry = SimpleNamespace(
        needs_cleanup=False,
        check_health=AsyncMock(side_effect=RuntimeError("serving grant revoked")),
        unregister=AsyncMock(),
    )
    with pytest.raises(RuntimeError, match="serving grant revoked"):
        await cell._health_checker._check_fn()
    cell.serving_registry.check_health.assert_awaited_once_with(worker_url="http://10.0.0.1:30000", serving=True)


class TestRolloutCellHealthCheckerPause:
    async def test_pausing_the_controller_makes_the_predicate_false_for_every_cell(self, monkeypatch):
        """The whole point of the pause is that no cell is probed inside the protected window."""
        controller, cell = await _make_controller_with_serving_cell(monkeypatch)
        assert cell._health_checker._get_activeness().active is True

        await controller.offload()

        assert cell._health_checker._get_activeness().active is False

    async def test_a_probe_that_lands_after_the_pause_is_discarded(self, monkeypatch):
        """A probe launched before the pause must not publish a failure about the protected window."""
        results: list[bool] = []
        probe_started = asyncio.Event()
        release_probe = asyncio.Event()

        controller, cell = await _make_controller_with_serving_cell(monkeypatch)
        checker, clock = _make_fake_clock_checker(
            cell, check_fn=_gated_check_fn(probe_started, release_probe), on_result=results.append
        )
        checker.start()
        await _settle(clock)
        await clock.elapse(100.0)
        await asyncio.wait_for(probe_started.wait(), timeout=1)

        await controller.offload()
        release_probe.set()
        await _settle(clock)

        assert results == []
        assert checker._consecutive_failures == 0
        checker.stop()

    async def test_a_probe_that_spans_a_whole_pause_resume_window_is_discarded(self, monkeypatch):
        """The window is closed again when the probe lands, so only the epoch tells the result is stale."""
        results: list[bool] = []
        probe_started = asyncio.Event()
        release_probe = asyncio.Event()

        controller, cell = await _make_controller_with_serving_cell(monkeypatch)
        checker, clock = _make_fake_clock_checker(
            cell, check_fn=_gated_check_fn(probe_started, release_probe), on_result=results.append
        )
        checker.start()
        await _settle(clock)
        await clock.elapse(100.0)
        await asyncio.wait_for(probe_started.wait(), timeout=1)

        await controller.offload()
        await controller.prepare_eval()
        release_probe.set()
        await _settle(clock)

        assert results == []
        assert checker._consecutive_failures == 0
        checker.stop()


class TestRolloutCellActiveAndEpoch:
    async def test_reading_the_active_and_epoch_twice_returns_the_very_same_value(self, monkeypatch):
        """A pull that samples into a tracker of its own degrades the epoch back into a boolean read."""
        _, cell = await _make_controller_with_serving_cell(monkeypatch)

        first = cell._get_health_checker_active_and_epoch()
        second = cell._get_health_checker_active_and_epoch()

        assert first == second == ActiveAndEpoch(active=True, epoch=0)

    async def test_a_pause_resume_window_completed_between_two_polls_resets_the_failure_counter(self, monkeypatch):
        """The controller opens and closes the whole window while the loop sleeps, so only the epoch reveals it."""
        controller, cell = await _make_controller_with_serving_cell(monkeypatch)
        checker, clock = _make_fake_clock_checker(cell)

        checker.start()
        await _settle(clock)
        await clock.elapse(100.0)
        await clock.elapse(10.0)
        assert checker._consecutive_failures == 2

        await controller.offload()
        await controller.prepare_eval()
        await clock.elapse(10.0)

        assert checker._consecutive_failures == 0
        checker.stop()


class TestRolloutCellHealthConditionDuringPause:
    async def test_pausing_the_controller_clears_a_failed_health_condition_at_once(self, monkeypatch):
        """A cell still advertised as HealthCheckFailed while it is being offloaded gets recycled a second time."""
        controller, cell = await _make_controller_with_serving_cell(monkeypatch)
        checker, clock = _make_fake_clock_checker(cell)
        cell._health_checker = checker
        checker.start()
        await _settle(clock)
        await clock.elapse(100.0)
        await clock.elapse(10.0)
        await clock.elapse(10.0)
        assert _healthy_condition(cell) == CellCondition.healthy(TriState.FALSE, reason="HealthCheckFailed")

        async with controller.context_lock:
            await controller._health_monitoring_pause(None)

        assert _healthy_condition(cell) == CellCondition.healthy(TriState.UNKNOWN, reason="HealthCheckUnknown")
        checker.stop()


class TestRolloutCellHealthCheckerAfterAnError:
    async def test_marking_a_cell_errored_stops_its_checker(self, monkeypatch):
        """A cell taken out of service is never healed back, so its probe loop would poll a dead engine forever."""
        monkeypatch.setattr(server_cell_module, "SGLangApiClient", _NoopEngineApiClient)
        cell = _make_cell(ft_components=["rollout"])
        cell.serving_registry = make_serving_registry(_NoopRouterApiClient())
        cell._state = StateServing(addr_info=_addr_info())
        assert cell._health_checker._task is not None

        await cell.mark_errored()

        assert cell._health_checker._task is None

    async def test_an_errored_cell_is_never_probed_again_even_while_the_controller_is_active(self, monkeypatch):
        """The global activeness flips back on after every weight update, and must not revive this cell."""
        monkeypatch.setattr(server_cell_module, "SGLangApiClient", _NoopEngineApiClient)
        cell = _make_cell(ft_components=["rollout"], global_activeness=True)
        cell.serving_registry = make_serving_registry(_NoopRouterApiClient())
        cell._state = StateServing(addr_info=_addr_info())

        await cell.mark_errored()

        assert cell._health_checker._get_activeness().active is False


class TestRolloutCellHealthCheckerDisposal:
    async def test_disposing_a_cell_stops_its_checker(self):
        """A removed cell whose loop keeps polling leaks the task and the whole cell it closes over."""
        cell = _make_cell(ft_components=["rollout"])
        assert cell._health_checker._task is not None

        await cell.dispose()

        assert cell._health_checker._task is None

    async def test_a_cell_dropped_without_dispose_complains_on_collection(self):
        """Silently dropping a cell leaks its checker task forever, so the mistake must be loud."""
        cell = _make_cell(ft_components=["rollout"])

        with pytest.raises(AssertionError, match="without dispose"):
            cell.__del__()

    async def test_a_disposed_cell_is_collected_quietly(self):
        """The collection guard must not fire on the normal teardown path."""
        cell = _make_cell(ft_components=["rollout"])
        await cell.dispose()

        cell.__del__()


async def _make_controller_with_serving_cell(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[InferenceController, ServerCell]:
    monkeypatch.setattr(server_cell_module, "SGLangApiClient", _NoopEngineApiClient)
    args: Any = make_args(ft_components=["rollout"], colocate=True)
    controller = InferenceController.__new__(InferenceController)
    controller.args = args
    controller.context_lock = ContextLock("InferenceController")

    srv = RolloutServer(
        serving_registry=make_serving_registry(),
        all_server_cells={},
        args=args,
        context_lock=controller.context_lock,
        engine_provider=_StubProvider(),
    )
    controller.servers = {"default": srv}

    async with controller.context_lock:
        await srv.add_cell(_make_meta(needs_offload=True))

    cell: ServerCell = track_server_cell(srv.all_server_cells["inference-engine-0-0-0"])
    cell.serving_registry = make_serving_registry(_NoopRouterApiClient())
    cell._state = StateServing(addr_info=_addr_info())
    return controller, cell


def _healthy_condition(cell: ServerCell) -> CellCondition:
    (condition,) = [condition for condition in cell.cell_status().conditions if condition.type == "Healthy"]
    return condition


def _make_fake_clock_checker(
    cell: ServerCell, *, check_fn: Any = None, on_result: Any = None
) -> tuple[SimpleHealthChecker, FakeClock]:
    cell._health_checker.stop()

    async def _failing_check() -> None:
        raise RuntimeError("engine down")

    clock = FakeClock()
    checker = SimpleHealthChecker(
        name=f"rollout-cell-{cell.meta.cell_id}",
        check_fn=check_fn or _failing_check,
        get_activeness=cell._get_health_checker_active_and_epoch,
        on_result=on_result,
        config=SimpleHealthCheckerConfig(interval=10.0, timeout=5.0, first_wait=100.0, failure_threshold=3),
        clock=clock,
    )
    return checker, clock


def _gated_check_fn(started: asyncio.Event, release: asyncio.Event) -> Callable[[], Coroutine[Any, Any, None]]:
    async def check_fn() -> None:
        started.set()
        await release.wait()
        raise RuntimeError("engine down")

    return check_fn


async def _settle(clock: FakeClock) -> None:
    for _ in range(1000):
        if clock.pending_count >= 1:
            return
        await asyncio.sleep(0)
