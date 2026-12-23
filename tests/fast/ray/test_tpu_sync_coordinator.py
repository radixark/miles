"""CPU unit tests for TpuSyncCoordinator control-plane ownership, FT, and fail-stop timeouts."""

from __future__ import annotations

import asyncio
import contextlib
import threading
from argparse import Namespace
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from miles.ray import tpu_sync_coordinator as coord_mod
from miles.ray.rollout.inference_controller import UpdatableEngines
from miles.ray.tpu_sync_coordinator import TpuSyncCoordinator, create_tpu_sync_coordinator, verify_engine_version
from miles.ray.train_actor import StagedWeights
from miles.utils import async_utils


class _FakeTransfer:
    def __init__(self, *, delay_s: float = 0.0, on_wait=None) -> None:
        self._delay_s = delay_s
        self._on_wait = on_wait

    async def wait(self) -> None:
        if self._on_wait is not None:
            await self._on_wait()
        if self._delay_s > 0:
            await asyncio.sleep(self._delay_s)


class _FakeController:
    def __init__(self, *, port: int = 0, transfer_factory=None) -> None:
        self.port = port
        self.registered: set[str] = {"trainer/0"}
        self.transfers: list[dict] = []
        self.transfer_threads: list[threading.Thread] = []
        self._transfer_factory = transfer_factory

    def get_registered_units(self) -> set[str]:
        return set(self.registered)

    def start_transfer(self, **kwargs) -> _FakeTransfer:
        self.transfer_threads.append(threading.current_thread())
        self.transfers.append(kwargs)
        if self._transfer_factory is not None:
            return self._transfer_factory(kwargs)
        return _FakeTransfer()


class _FakeControllerServer:
    def __init__(self, controller: _FakeController) -> None:
        self.controller = controller
        self.started = 0
        self.stopped = 0

    def start(self) -> int:
        self.started += 1
        return 51234

    def stop(self) -> None:
        self.stopped += 1


class _FakeEngine:
    def __init__(
        self, controller: _FakeController, *, cell_id: str, tp_size: int = 4, events: list[str] | None = None
    ):
        self.controller = controller
        self.cell_id = cell_id
        self.tp_size = tp_size
        self.events = events if events is not None else []
        self.calls: list[tuple[str, dict]] = []
        self.weight_version: str | None = None
        self.fail_handlers: set[str] = set()
        self.reject_handlers: set[str] = set()
        self.handler_delays: dict[str, float] = {}

    async def pause_generation(self, mode: str) -> dict:
        self.events.append(f"pause:{self.cell_id}:{mode}")
        return {"success": True}

    async def flush_cache(self) -> dict:
        self.events.append(f"flush:{self.cell_id}")
        return {"success": True}

    async def begin_weight_update(self, selector: str, sync_base: bool) -> dict:
        self.events.append(f"begin:{self.cell_id}:{selector}:{sync_base}")
        return {"success": True}

    async def plugin_weight_update(self, handler: str, payload: dict, flush_cache: bool = False) -> dict:
        self.events.append(f"{handler}:{self.cell_id}")
        self.calls.append((handler, payload))
        delay_s = self.handler_delays.get(handler, 0.0)
        if delay_s > 0:
            await asyncio.sleep(delay_s)
        if handler in self.fail_handlers:
            raise ConnectionError(f"{self.cell_id} failed during {handler}")
        if handler in self.reject_handlers:
            return {"success": False, "error": "rejected"}
        if handler == "tpu_sync.init_receiver":
            job = payload["job_name"]
            for rank in range(self.tp_size):
                self.controller.registered.add(f"{job}/{rank}")
        return {"success": True}

    async def end_weight_update(self, expected_lora_checksums=None) -> dict:
        self.events.append(f"end:{self.cell_id}")
        return {"success": True}

    async def update_weight_version(self, weight_version: str) -> dict:
        self.events.append(f"set_version:{self.cell_id}:{weight_version}")
        self.weight_version = weight_version
        return {"success": True}

    async def continue_generation(self) -> dict:
        self.events.append(f"resume:{self.cell_id}")
        return {"success": True}

    async def get_weight_version(self) -> str | None:
        return self.weight_version


def _args(**overrides) -> Namespace:
    defaults = dict(
        update_weight_transfer_mode="tpu-sync",
        debug_train_only=False,
        debug_rollout_only=False,
        fully_async=True,
        colocate=False,
        enable_mtp_training=False,
        pause_generation_mode="in_place",
        update_weight_engine_request_timeout=30.0,
        update_weights_timeout=120.0,
        ft_components=(),
        tpu_sync_parallelism=8,
        tpu_sync_group_size=16,
        tpu_sync_registration_timeout=1.0,
        tpu_sync_release_staging_hbm=True,
    )
    defaults.update(overrides)
    return Namespace(**defaults)


def _staged(version_tag: str = "a", *, num_ranks: int = 1, skip_d2h: bool = False) -> StagedWeights:
    return StagedWeights(
        manifest=((f"model.layers.0.weight_{version_tag}", (4, 8), "bfloat16"),),
        num_trainer_ranks=num_ranks,
        skip_d2h=skip_d2h,
    )


def _info(engines: list[_FakeEngine], *, hashes: dict[str, str] | None = None) -> UpdatableEngines:
    cell_ids = [engine.cell_id for engine in engines]
    return UpdatableEngines(
        rollout_engines=engines,
        engine_gpu_counts=[engine.tp_size for engine in engines],
        engine_gpu_offsets=[4 * i for i in range(len(engines))],
        engine_cell_ids=cell_ids,
        snapshot_cell_id_to_hashes=hashes if hashes is not None else {cid: f"h-{cid}" for cid in cell_ids},
    )


@contextlib.contextmanager
def _patch_coordinator_runtime(ctrl: _FakeController):
    servers: list[_FakeControllerServer] = []

    def _make_server(controller):
        server = _FakeControllerServer(controller)
        servers.append(server)
        return server

    fake_module = SimpleNamespace(
        RaidenController=lambda port=0: ctrl,
        RaidenControllerServer=_make_server,
        RaidenMemoryType=SimpleNamespace(DRAM="DRAM"),
    )
    with (
        patch.object(coord_mod, "_controller_module", return_value=fake_module),
        patch.object(coord_mod, "_unit_id", side_effect=lambda job, rank: f"{job}/{rank}"),
        patch.object(coord_mod.NodeProbeMixin, "_get_node_ip", return_value="10.0.0.9"),
    ):
        yield servers


def test_public_api_is_minimal() -> None:
    public_attrs = {name for name in vars(TpuSyncCoordinator) if not name.startswith("_")}
    assert public_attrs == {"controller_address", "can_overlap", "in_flight", "publish", "close"}


@pytest.mark.parametrize(
    "overrides,expected",
    [
        (dict(update_weight_transfer_mode="broadcast"), False),
        (dict(update_weight_transfer_mode="tpu-sync", debug_train_only=True), False),
        (dict(update_weight_transfer_mode="tpu-sync", debug_rollout_only=True), False),
        (dict(update_weight_transfer_mode="tpu-sync"), True),
    ],
)
def test_create_tpu_sync_coordinator_gating(overrides: dict, expected: bool) -> None:
    coord = create_tpu_sync_coordinator(_args(**overrides))
    try:
        assert (coord is not None) is expected
    finally:
        if coord is not None:
            coord.close()


async def test_lazy_start_dedicated_thread_and_blocking_session_order() -> None:
    events: list[str] = []

    def _make_transfer(_kwargs):
        events.append("transfer_start")
        return _FakeTransfer()

    ctrl = _FakeController(transfer_factory=_make_transfer)
    eng = _FakeEngine(ctrl, cell_id="cell-0", events=events)
    coord = TpuSyncCoordinator(_args(tpu_sync_release_staging_hbm=True, update_weight_engine_request_timeout=45.0))
    caller_thread = threading.current_thread()

    with _patch_coordinator_runtime(ctrl) as servers:
        assert servers == []
        assert coord.controller_address == "10.0.0.9:51234"
        assert coord.controller_address == "10.0.0.9:51234"
        assert len(servers) == 1 and servers[0].started == 1

        out1 = await coord.publish(_info([eng]), _staged(), weight_version=1)
        assert (out1.weight_version, out1.failed_cell_ids) == (1, ())
        assert set(dict(out1.metrics)) == {
            "tpu_sync/pause_s",
            "tpu_sync/init_receiver_s",
            "tpu_sync/prepare_receive_s",
            "tpu_sync/registration_s",
            "tpu_sync/d2h_net_s",
            "tpu_sync/engine_install_s",
            "tpu_sync/finalize_s",
        }
        assert events == [
            "pause:cell-0:in_place",
            "begin:cell-0:target:True",
            "tpu_sync.init_receiver:cell-0",
            "transfer_start",
            "tpu_sync.install:cell-0",
            "end:cell-0",
            "set_version:cell-0:1",
            "resume:cell-0",
        ]
        assert eng.calls[0][1]["controller_address"] == "10.0.0.9:51234"
        assert eng.calls[0][1]["transfer_timeout_s"] == 45.0
        assert eng.calls[1][1]["timeout_s"] == 45.0
        assert ctrl.transfer_threads[0] is not caller_thread
        assert ctrl.transfer_threads[0] is not async_utils.get_async_loop()._thread

        events.clear()
        out2 = await coord.publish(_info([eng]), _staged(), weight_version=2)
        assert (out2.weight_version, out2.failed_cell_ids) == (2, ())
        assert events == [
            "pause:cell-0:in_place",
            "begin:cell-0:target:True",
            "tpu_sync.prepare_receive:cell-0",
            "transfer_start",
            "tpu_sync.install:cell-0",
            "end:cell-0",
            "set_version:cell-0:2",
            "resume:cell-0",
        ]

        coord.close()
        coord.close()
        assert servers[0].stopped == 1
        with pytest.raises(RuntimeError, match="closed"):
            _ = coord.controller_address


async def test_no_release_staging_hbm_skips_prepare_receive() -> None:
    ctrl = _FakeController()
    eng = _FakeEngine(ctrl, cell_id="cell-0")
    coord = TpuSyncCoordinator(_args(tpu_sync_release_staging_hbm=False))
    try:
        with _patch_coordinator_runtime(ctrl):
            await coord.publish(_info([eng]), _staged(), weight_version=1)
            eng.calls.clear()
            await coord.publish(_info([eng]), _staged(), weight_version=2)
        assert [h for h, _ in eng.calls] == ["tpu_sync.install"]
    finally:
        coord.close()


async def test_topology_and_manifest_changes_reinitialize_only_needed_cells() -> None:
    ctrl = _FakeController()
    eng0 = _FakeEngine(ctrl, cell_id="cell-0")
    eng1 = _FakeEngine(ctrl, cell_id="cell-1")
    coord = TpuSyncCoordinator(_args())
    try:
        with _patch_coordinator_runtime(ctrl):
            await coord.publish(
                _info([eng0, eng1], hashes={"cell-0": "h0", "cell-1": "h1"}), _staged("a"), weight_version=1
            )
            eng0.calls.clear()
            eng1.calls.clear()

            # Replace cell-1 incarnation: only cell-1 re-runs init_receiver; cell-0 uses prepare_receive.
            await coord.publish(
                _info([eng0, eng1], hashes={"cell-0": "h0", "cell-1": "h1-new"}), _staged("a"), weight_version=2
            )
            assert [h for h, _ in eng0.calls] == ["tpu_sync.prepare_receive", "tpu_sync.install"]
            assert [h for h, _ in eng1.calls] == ["tpu_sync.init_receiver", "tpu_sync.install"]

            # Manifest change re-initializes all cells.
            eng0.calls.clear()
            eng1.calls.clear()
            await coord.publish(
                _info([eng0, eng1], hashes={"cell-0": "h0", "cell-1": "h1-new"}), _staged("b"), weight_version=3
            )
            assert [h for h, _ in eng0.calls] == ["tpu_sync.init_receiver", "tpu_sync.install"]
            assert [h for h, _ in eng1.calls] == ["tpu_sync.init_receiver", "tpu_sync.install"]
    finally:
        coord.close()


async def test_fault_tolerance_excludes_errored_engine_and_reports_failed_cell() -> None:
    ctrl = _FakeController()
    eng0 = _FakeEngine(ctrl, cell_id="cell-0")
    eng1 = _FakeEngine(ctrl, cell_id="cell-1")
    coord = TpuSyncCoordinator(_args(ft_components=("weight_update",)))
    try:
        with _patch_coordinator_runtime(ctrl):
            await coord.publish(_info([eng0, eng1]), _staged(), weight_version=1)
            assert len(ctrl.transfers[-1]["dst_units"]) == 8

            eng0.calls.clear()
            eng1.calls.clear()
            eng1.fail_handlers.add("tpu_sync.prepare_receive")
            out2 = await coord.publish(_info([eng0, eng1]), _staged(), weight_version=2)
            assert (out2.weight_version, out2.failed_cell_ids) == (2, ("cell-1",))
            assert ctrl.transfers[-1]["dst_units"] == [f"engine-cell-0/{r}" for r in range(4)]
            assert [h for h, _ in eng0.calls] == ["tpu_sync.prepare_receive", "tpu_sync.install"]
            assert [h for h, _ in eng1.calls] == ["tpu_sync.prepare_receive"]

            eng0.events.clear()
            eng0.fail_handlers.add("tpu_sync.prepare_receive")
            with pytest.raises(RuntimeError, match="failed on all rollout engines"):
                await coord.publish(_info([eng0]), _staged(), weight_version=3)
            assert "resume:cell-0" not in eng0.events
    finally:
        coord.close()


async def test_fault_tolerance_keeps_existing_cells_when_new_cell_init_fails() -> None:
    ctrl = _FakeController()
    eng0 = _FakeEngine(ctrl, cell_id="cell-0")
    eng1 = _FakeEngine(ctrl, cell_id="cell-1")
    coord = TpuSyncCoordinator(_args(ft_components=("weight_update",)))
    try:
        with _patch_coordinator_runtime(ctrl):
            await coord.publish(_info([eng0], hashes={"cell-0": "h0"}), _staged(), weight_version=1)
            eng0.calls.clear()
            eng1.fail_handlers.add("tpu_sync.init_receiver")
            out2 = await coord.publish(
                _info([eng0, eng1], hashes={"cell-0": "h0", "cell-1": "h1"}), _staged(), weight_version=2
            )
            assert (out2.weight_version, out2.failed_cell_ids) == (2, ("cell-1",))
            assert [h for h, _ in eng0.calls] == ["tpu_sync.prepare_receive", "tpu_sync.install"]
    finally:
        coord.close()


async def test_fail_fast_raises_and_leaves_healthy_engines_paused() -> None:
    ctrl = _FakeController()
    eng0 = _FakeEngine(ctrl, cell_id="cell-0")
    eng1 = _FakeEngine(ctrl, cell_id="cell-1")
    coord = TpuSyncCoordinator(_args())
    try:
        with _patch_coordinator_runtime(ctrl):
            await coord.publish(_info([eng0, eng1]), _staged(), weight_version=1)
            eng0.events.clear()
            eng1.events.clear()
            eng1.reject_handlers.add("tpu_sync.prepare_receive")
            with pytest.raises(RuntimeError, match="rejected by cell cell-1"):
                await coord.publish(_info([eng0, eng1]), _staged(), weight_version=2)
        assert "end:cell-0" not in eng0.events
        assert "resume:cell-0" not in eng0.events
        assert "resume:cell-1" not in eng1.events
    finally:
        coord.close()


@pytest.mark.parametrize("enable_ft", [False, True])
async def test_overall_deadline_stops_before_install_and_resume(enable_ft: bool) -> None:
    ctrl = _FakeController()
    eng0 = _FakeEngine(ctrl, cell_id="cell-0")
    eng1 = _FakeEngine(ctrl, cell_id="cell-1")
    ft = ("weight_update",) if enable_ft else ()
    coord = TpuSyncCoordinator(
        _args(update_weight_engine_request_timeout=30.0, update_weights_timeout=0.08, ft_components=ft)
    )
    try:
        with _patch_coordinator_runtime(ctrl):
            eng1.handler_delays["tpu_sync.init_receiver"] = 2.0
            with pytest.raises(TimeoutError):
                await coord.publish(_info([eng0, eng1]), _staged(), weight_version=1)
            assert not coord._in_flight
            assert ctrl.transfers == []
            assert "tpu_sync.install:cell-0" not in eng0.events
            assert "resume:cell-0" not in eng0.events
            with pytest.raises(RuntimeError, match="poisoned"):
                await coord.publish(_info([eng0, eng1]), _staged(), weight_version=2)
    finally:
        coord.close()


async def test_overall_deadline_clamps_transfer_after_slow_init() -> None:
    ctrl = _FakeController(transfer_factory=lambda _kw: _FakeTransfer(delay_s=2.0))
    eng = _FakeEngine(ctrl, cell_id="cell-0")
    coord = TpuSyncCoordinator(_args(update_weight_engine_request_timeout=30.0, update_weights_timeout=0.08))
    try:
        with _patch_coordinator_runtime(ctrl):
            with pytest.raises(TimeoutError):
                await coord.publish(_info([eng]), _staged(), weight_version=1)
            assert len(ctrl.transfers) == 1
            assert "tpu_sync.install:cell-0" not in eng.events
            assert "resume:cell-0" not in eng.events
            with pytest.raises(RuntimeError, match="poisoned"):
                _ = coord.controller_address
    finally:
        coord.close()


async def test_exhausted_timeout_budget_stops_before_pausing() -> None:
    ctrl = _FakeController()
    eng = _FakeEngine(ctrl, cell_id="cell-0")
    coord = TpuSyncCoordinator(_args())
    try:
        with _patch_coordinator_runtime(ctrl):
            with pytest.raises(TimeoutError, match="before pause_generation"):
                await coord.publish(_info([eng]), _staged(), weight_version=1, timeout_s=0.0)
        assert eng.events == []
    finally:
        coord.close()


@pytest.mark.parametrize("enable_ft", [False, True])
async def test_transfer_timeout_is_fail_stop_and_poisons_coordinator(enable_ft: bool) -> None:
    ctrl = _FakeController(transfer_factory=lambda _kw: _FakeTransfer(delay_s=5.0))
    eng0 = _FakeEngine(ctrl, cell_id="cell-0")
    eng1 = _FakeEngine(ctrl, cell_id="cell-1")
    ft = ("weight_update",) if enable_ft else ()
    coord = TpuSyncCoordinator(_args(update_weight_engine_request_timeout=0.05, ft_components=ft))
    try:
        with _patch_coordinator_runtime(ctrl):
            with pytest.raises(TimeoutError, match="timed out after 0.05s"):
                await coord.publish(_info([eng0, eng1]), _staged(), weight_version=1)
            assert [h for h, _ in eng0.calls] == ["tpu_sync.init_receiver"]
            assert [h for h, _ in eng1.calls] == ["tpu_sync.init_receiver"]
            assert "resume:cell-0" not in eng0.events
            assert "resume:cell-1" not in eng1.events

            with pytest.raises(RuntimeError, match="poisoned"):
                _ = coord.controller_address
            with pytest.raises(RuntimeError, match="poisoned"):
                await coord.publish(_info([eng0, eng1]), _staged(), weight_version=2)
    finally:
        coord.close()


async def test_concurrent_publish_is_rejected() -> None:
    entered = threading.Event()
    release = threading.Event()

    async def _wait() -> None:
        entered.set()
        while not release.is_set():
            await asyncio.sleep(0.01)

    ctrl = _FakeController(transfer_factory=lambda _kw: _FakeTransfer(on_wait=_wait))
    eng = _FakeEngine(ctrl, cell_id="cell-0")
    coord = TpuSyncCoordinator(_args())
    try:
        with _patch_coordinator_runtime(ctrl):
            task = asyncio.create_task(coord.publish(_info([eng]), _staged(), weight_version=1))
            await asyncio.to_thread(entered.wait, 5.0)
            with pytest.raises(RuntimeError, match="already in flight"):
                await coord.publish(_info([eng]), _staged(), weight_version=2)
            release.set()
            await task
    finally:
        coord.close()


async def test_verify_engine_version_skips_failed_cells() -> None:
    ctrl = _FakeController()
    failed = _FakeEngine(ctrl, cell_id="cell-0")
    failed.weight_version = "0"
    healthy = _FakeEngine(ctrl, cell_id="cell-1")
    healthy.weight_version = "5"
    info = _info([failed, healthy])

    await verify_engine_version(info, failed_cell_ids=("cell-0",), weight_version=5)
    with pytest.raises(RuntimeError, match="Weight version mismatch"):
        await verify_engine_version(info, failed_cell_ids=("cell-0",), weight_version=6)


async def test_publish_cancellation_while_running_poisons_and_stops_before_install() -> None:
    entered = threading.Event()
    release = threading.Event()

    async def _wait() -> None:
        entered.set()
        while not release.is_set():
            await asyncio.sleep(0.01)

    ctrl = _FakeController(transfer_factory=lambda _kw: _FakeTransfer(on_wait=_wait))
    eng = _FakeEngine(ctrl, cell_id="cell-0")
    coord = TpuSyncCoordinator(_args())
    try:
        with _patch_coordinator_runtime(ctrl):
            task = asyncio.create_task(coord.publish(_info([eng]), _staged(), weight_version=1))
            assert await asyncio.to_thread(entered.wait, 5.0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

            assert coord.in_flight is True
            with pytest.raises(RuntimeError, match="poisoned"):
                _ = coord.controller_address
            with pytest.raises(RuntimeError, match="poisoned"):
                await coord.publish(_info([eng]), _staged(), weight_version=2)

            release.set()
            deadline = asyncio.get_running_loop().time() + 5.0
            while coord.in_flight and asyncio.get_running_loop().time() < deadline:
                await asyncio.sleep(0.01)
            assert coord.in_flight is False
            assert [h for h, _ in eng.calls] == ["tpu_sync.init_receiver"]
            assert "resume:cell-0" not in eng.events
    finally:
        release.set()
        coord.close()


async def test_verify_engine_version_times_out_on_hung_engine() -> None:
    ctrl = _FakeController()
    hung = _FakeEngine(ctrl, cell_id="cell-0")
    called = False

    async def _hang() -> str:
        nonlocal called
        called = True
        await asyncio.Event().wait()
        return "0"

    hung.get_weight_version = _hang  # type: ignore[method-assign]
    info = _info([hung])

    with pytest.raises(TimeoutError, match="timed out verifying weight version 5"):
        await verify_engine_version(info, failed_cell_ids=(), weight_version=5, timeout_s=0.0)
    assert called is False

    with pytest.raises(TimeoutError, match="timed out after 0.05s verifying weight version 5"):
        await verify_engine_version(info, failed_cell_ids=(), weight_version=5, timeout_s=0.05)
    assert called is True


async def test_can_overlap_lifecycle_and_skip_d2h_contract() -> None:
    ctrl = _FakeController()
    eng = _FakeEngine(ctrl, cell_id="cell-0")
    info = _info([eng], hashes={"cell-0": "h1"})
    coord = TpuSyncCoordinator(_args())
    try:
        with _patch_coordinator_runtime(ctrl):
            assert not coord.can_overlap(info)
            with pytest.raises(RuntimeError, match="skip_d2h requires a prior completed transfer"):
                await coord.publish(info, _staged(skip_d2h=True), weight_version=1)

            await coord.publish(info, _staged("a"), weight_version=1)
            assert ctrl.transfers[-1]["skip_d2h"] is False
            assert coord.can_overlap(info)
            assert not coord.can_overlap(_info([eng], hashes={"cell-0": "h2"}))

            with pytest.raises(RuntimeError, match="skip_d2h requires a prior completed transfer"):
                await coord.publish(info, _staged("b", skip_d2h=True), weight_version=2)

            out = await coord.publish(info, _staged("a", skip_d2h=True), weight_version=2)
            assert ctrl.transfers[-1]["skip_d2h"] is True
            assert "tpu_sync/rollout_paused_wall_s" in dict(out.metrics)

            # A failed publish clears overlap eligibility even without timeout.
            eng.fail_handlers.add("tpu_sync.install")
            with pytest.raises(ConnectionError):
                await coord.publish(info, _staged("a", skip_d2h=True), weight_version=3)
            assert not coord.can_overlap(info)
    finally:
        coord.close()
    assert not coord.can_overlap(info)


async def test_skip_d2h_transfer_first_ordering_when_keeping_staging_hbm() -> None:
    events: list[str] = []

    def _make_transfer(_kw):
        events.append("transfer_start")
        return _FakeTransfer()

    ctrl = _FakeController(transfer_factory=_make_transfer)
    eng = _FakeEngine(ctrl, cell_id="cell-0", events=events)
    info = _info([eng])
    coord = TpuSyncCoordinator(_args(tpu_sync_release_staging_hbm=False))
    try:
        with _patch_coordinator_runtime(ctrl):
            await coord.publish(info, _staged(), weight_version=1)

            # Blocking sync #2 stays pause-first even when release_staging_hbm=False.
            events.clear()
            await coord.publish(info, _staged(skip_d2h=False), weight_version=2)
            assert events.index("pause:cell-0:in_place") < events.index("transfer_start")

            # Overlapped sync #3 transfers before pausing engines.
            events.clear()
            await coord.publish(info, _staged(skip_d2h=True), weight_version=3)
            assert events == [
                "transfer_start",
                "pause:cell-0:in_place",
                "begin:cell-0:target:True",
                "tpu_sync.install:cell-0",
                "end:cell-0",
                "set_version:cell-0:3",
                "resume:cell-0",
            ]
            assert ctrl.transfers[-1]["skip_d2h"] is True
    finally:
        coord.close()


async def test_transfer_first_failure_before_pause_leaves_engines_unpaused_and_poisons_on_timeout() -> None:
    call_count = 0

    def _make_transfer(_kw):
        nonlocal call_count
        call_count += 1
        return _FakeTransfer(delay_s=0.0 if call_count == 1 else 5.0)

    events: list[str] = []
    ctrl = _FakeController(transfer_factory=_make_transfer)
    eng = _FakeEngine(ctrl, cell_id="cell-0", events=events)
    info = _info([eng])
    coord = TpuSyncCoordinator(_args(tpu_sync_release_staging_hbm=False, update_weight_engine_request_timeout=0.05))
    try:
        with _patch_coordinator_runtime(ctrl):
            await coord.publish(info, _staged(), weight_version=1)
            events.clear()
            with pytest.raises(TimeoutError, match="timed out after 0.05s"):
                await coord.publish(info, _staged(skip_d2h=True), weight_version=2)
            assert events == []
            assert not coord.can_overlap(info)
            with pytest.raises(RuntimeError, match="poisoned"):
                _ = coord.controller_address
    finally:
        coord.close()


async def test_engine_removal_falls_back_once_then_resumes_overlap_and_reinits_on_return() -> None:
    events: list[str] = []
    ctrl = _FakeController()
    eng0 = _FakeEngine(ctrl, cell_id="cell-0", events=events)
    eng1 = _FakeEngine(ctrl, cell_id="cell-1", events=events)
    both = _info([eng0, eng1], hashes={"cell-0": "h0", "cell-1": "h1"})
    only0 = _info([eng0], hashes={"cell-0": "h0"})
    coord = TpuSyncCoordinator(_args())
    try:
        with _patch_coordinator_runtime(ctrl):
            await coord.publish(both, _staged(), weight_version=1)
            assert coord.can_overlap(both)
            assert not coord.can_overlap(only0)

            # cell-1 disappears cleanly: one blocking sync re-establishes the plan for cell-0 only.
            await coord.publish(only0, _staged(skip_d2h=False), weight_version=2)
            assert coord.can_overlap(only0)

            # Next sync resumes overlap without tripping over cell-1 in _initialized_cell_hashes.
            await coord.publish(only0, _staged(skip_d2h=True), weight_version=3)
            assert ctrl.transfers[-1]["skip_d2h"] is True

            # If cell-1 later returns with the same hash, it was pruned and is re-initialized.
            assert not coord.can_overlap(both)
            events.clear()
            await coord.publish(both, _staged(skip_d2h=False), weight_version=4)
            assert "tpu_sync.init_receiver:cell-1" in events
            assert "tpu_sync.init_receiver:cell-0" not in events
    finally:
        coord.close()
