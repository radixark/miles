import asyncio
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import train as train_driver
import train_async as train_async_driver
from tests.fast.fixtures.args_fixtures import parser_defaults, resolve_parse_boundary_configs
from tests.fast.fixtures.driver_fakes import FakeInferenceController, FakeRolloutExecutor, FakeTrainingModel
from tests.fast.fixtures.megatron_config_fixtures import encode_megatron_config

from miles.backends.megatron_utils.megatron_config import resolve_megatron_config
from miles.backends.training_utils.torch_native import actor as torch_native_actor_mod
from miles.backends.training_utils.torch_native.actor import TorchNativeTrainRayActor
from miles.backends.training_utils.weight_update.protocol import (
    WeightTransferProtocol,
    WeightUpdateCoordinator,
    WeightUpdatePublishResult,
    WeightUpdatePublishStatus,
    create_weight_update_coordinator,
)
from miles.backends.training_utils.weight_update.rollout_cell_updater import create_rollout_cell_updaters
from miles.backends.training_utils.weight_update.updater import WeightUpdater
from miles.ray import placement_group as placement_group_mod
from miles.ray.placement_group import PendingWeightUpdate, start_update_weights, update_weights
from miles.ray.rollout.inference_controller import UpdatableEngines
from miles.ray.train import group as group_mod
from miles.ray.train.group import TrainerController
from miles.ray.train_actor import TrainRayActor, WeightUpdateOutput
from miles.utils.args.custom_function import CustomFunctionConfig
from miles.utils.args.custom_view import ImmutableNamespace
from miles.utils.args.schema import A, Arg, BaseConfig
from miles.utils.async_utils import with_disposer
from miles.utils.audit_utils.event_logger.models import WeightUpdateResultEvent
from miles.utils.multi_policy.utils import validate_multi_policy_args
from miles.utils.orchestration_utils import ArgvOrchestratorStartupInfo
from miles.utils.retry_utils import NonRetryableError
from miles.utils.timer import Timer
from miles.utils.workers.rpc.common.metadata import collect_rpc_method_specs


class _DummyCoordConfig(BaseConfig):
    dummy_coord_tag: A[str, Arg(help="Tag for dummy coordinator.")] = "default"


class _DummyCoordinator(WeightUpdateCoordinator):
    def __init__(self, args: Namespace | object | None = None, *, can_bg: bool = False) -> None:
        self.args = args
        self.can_bg = can_bg
        self.prepared: list[tuple[UpdatableEngines, bool]] = []
        self.published: list[tuple[UpdatableEngines, object, int, float | None]] = []
        self.closed = False
        self._in_flight = False
        self._poisoned = False
        self.publish_fn = None

    @property
    def in_flight(self) -> bool:
        return self._in_flight

    @property
    def poisoned(self) -> bool:
        return self._poisoned

    def prepare_attempt_context(self, info: UpdatableEngines, *, allow_overlap: bool) -> object:
        self.prepared.append((info, allow_overlap))
        return {"controller_address": "127.0.0.1:9000", "d2h_and_unbind": allow_overlap}

    def can_publish_in_background(self, staged_payload: object) -> bool:
        return self.can_bg

    async def publish(
        self,
        info: UpdatableEngines,
        staged_payload: object,
        *,
        weight_version: int,
        timeout_s: float | None = None,
    ) -> WeightUpdatePublishResult:
        self.published.append((info, staged_payload, weight_version, timeout_s))
        if self.publish_fn is not None:
            return await self.publish_fn(info, staged_payload, weight_version, timeout_s)
        return WeightUpdatePublishResult(status=WeightUpdatePublishStatus.SUCCEEDED)

    def close(self) -> None:
        self.closed = True


class _DummyCoordinatedProtocol(WeightTransferProtocol):
    config_class = _DummyCoordConfig
    supports_background_sync = True

    @classmethod
    def create_coordinator(cls, args: Namespace) -> WeightUpdateCoordinator:
        return _DummyCoordinator(args)

    def connect(self, *args, **kwargs) -> None:
        self.is_sender = True

    def send_bucket(self, bucket) -> None:
        pass


def _make_info(cell_ids: list[str] | None = None) -> UpdatableEngines:
    cell_ids = ["c0", "c1"] if cell_ids is None else cell_ids
    return UpdatableEngines(
        rollout_engines=[MagicMock(name=f"engine-{cid}") for cid in cell_ids],
        engine_gpu_counts=[2] * len(cell_ids),
        engine_gpu_offsets=[0] * len(cell_ids),
        engine_cell_ids=cell_ids,
        snapshot_cell_id_to_hashes={cid: f"h-{cid}" for cid in cell_ids},
    )


def _base_orchestrator_args(**overrides) -> Namespace:
    defaults = {
        **parser_defaults(),
        "debug_train_only": False,
        "debug_rollout_only": False,
        "colocate": False,
        "fully_async": False,
        "ft_components": [],
        "hf_checkpoint": "/base/ckpt",
        "num_rollout": 0,
        "start_rollout_id": 0,
        "eval_interval": None,
        "eval_uses_snapshots": False,
        "skip_eval_before_train": True,
        "save": None,
        "save_hf": None,
        "save_interval": None,
        "keep_recent_checkpoints": None,
        "save_trigger_sentinel": None,
        "custom_checkpointer_path": None,
        "check_weight_update_replay_dir": None,
        "check_weight_update_equal": False,
        "log_inference_engine_weight_checksums": False,
        "offload_train": False,
        "offload_rollout": False,
        "update_weights_interval": 1,
        "update_weights_timeout": 30.0,
        "update_weight_engine_request_timeout": 10.0,
        "use_critic": False,
    }
    defaults.update(overrides)
    return resolve_parse_boundary_configs(Namespace(**defaults))


def test_create_weight_update_coordinator_merges_config_and_respects_debug_flags():
    path = f"{_DummyCoordinatedProtocol.__module__}.{_DummyCoordinatedProtocol.__qualname__}"
    raw = _base_orchestrator_args(
        update_weight_transfer_mode="custom",
        custom_weight_transfer_protocol_path=CustomFunctionConfig(path=path, config={"dummy_coord_tag": "custom-val"}),
    )
    orch_args = ImmutableNamespace.model_validate(vars(raw))
    coord = create_weight_update_coordinator(orch_args)
    assert isinstance(coord, _DummyCoordinator)
    assert coord.args.dummy_coord_tag == "custom-val"
    assert coord.args.update_weights_timeout == 30.0

    for flag in ("debug_train_only", "debug_rollout_only"):
        assert create_weight_update_coordinator(orch_args.model_copy(update={flag: True})) is None

    default_args = _base_orchestrator_args(update_weight_transfer_mode="broadcast")
    assert create_weight_update_coordinator(default_args) is None


def test_multi_policy_rejects_coordinator_protocol(monkeypatch: pytest.MonkeyPatch):
    mp_args = Namespace(
        **{
            **parser_defaults(),
            "megatron_config": encode_megatron_config("p0", "p1"),
            "use_critic": False,
            "colocate": False,
            "fully_async": True,
            "eval_interval": None,
            "save": None,
            "save_interval": None,
            "keep_recent_checkpoints": None,
            "custom_checkpointer_path": None,
            "debug_rollout_only": False,
            "async_unused_samples_handler": "drop",
            "dump_details": None,
            "load_debug_rollout_data": None,
            "ci_inject_rollout_data_path": None,
            "ckpt_step": None,
            "sglang_config": "sglang.yaml",
            "sglang": SimpleNamespace(
                models=[
                    SimpleNamespace(name="p0", update_weights=True),
                    SimpleNamespace(name="p1", update_weights=True),
                ]
            ),
        }
    )
    monkeypatch.setattr(
        "miles.utils.multi_policy.utils.get_weight_transfer_protocol_class",
        lambda _a: _DummyCoordinatedProtocol,
    )
    with pytest.raises(AssertionError, match="orchestrator-coordinated"):
        validate_multi_policy_args(mp_args, megatron_config=resolve_megatron_config(mp_args, base_args={}))


def test_rollout_cell_updater_deadline_and_verify_engine_version_timeout():
    async def _slow_rpc():
        await asyncio.sleep(0.2)
        return "ok"

    client = SimpleNamespace(ping=_slow_rpc, get_weight_version=_slow_rpc)
    args = Namespace(ft_components=["weight_update"], update_weight_engine_request_timeout=0.5)
    expired = create_rollout_cell_updaters(args, [client], ["c0"], deadline=0.0)["c0"]
    with pytest.raises(TimeoutError, match="deadline exceeded"):
        expired.submit_client_call("ping").result(timeout=2.0)

    import time

    short_deadline = create_rollout_cell_updaters(args, [client], ["c0"], deadline=time.monotonic() + 0.03)["c0"]
    with pytest.raises(TimeoutError):
        short_deadline.submit_client_call("ping").result(timeout=2.0)

    short_req_args = Namespace(ft_components=["weight_update"], update_weight_engine_request_timeout=0.03)
    per_req = create_rollout_cell_updaters(short_req_args, [client], ["c0"], deadline=time.monotonic() + 5.0)["c0"]
    assert per_req.submit_client_call("ping").result(timeout=2.0) is None
    assert per_req.is_errored

    updater = object.__new__(WeightUpdater)
    updater.args = Namespace(update_weight_engine_request_timeout=0.03)
    with pytest.raises(TimeoutError):
        updater.verify_engine_version([client], weight_version=1)


def test_updatable_engines_slice_and_weight_update_output_merge_and_base_actor():
    info = _make_info(["c0", "c1"])
    ctx = {"controller_address": "10.0.0.1:1234", "d2h_and_unbind": True}
    with_ctx = UpdatableEngines(
        rollout_engines=info.rollout_engines,
        engine_gpu_counts=info.engine_gpu_counts,
        engine_gpu_offsets=info.engine_gpu_offsets,
        engine_cell_ids=info.engine_cell_ids,
        snapshot_cell_id_to_hashes=info.snapshot_cell_id_to_hashes,
        attempt_context=ctx,
    )
    assert with_ctx[:1].attempt_context == ctx

    with pytest.raises(AssertionError, match="cannot merge pending"):
        WeightUpdateOutput.merge(
            [WeightUpdateOutput(weight_version=1, failed_cell_ids=(), pending_publish_payload={})]
        )

    base_actor = object.__new__(TrainRayActor)
    base_actor.weight_updater = MagicMock()
    with pytest.raises(NotImplementedError, match="does not support coordinated"):
        base_actor.wait_pending_weight_update(publish_result=WeightUpdatePublishResult())


def test_torch_native_actor_coordinated_lifecycle(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(torch_native_actor_mod, "print_memory", lambda *_a, **_kw: None)
    events: list[tuple] = []

    class _Proto:
        supports_background_sync = True
        has_pending_sync = True

        def set_attempt_context(self, context):
            events.append(("set_ctx", context))

        def prepare_attempt(self, *, published_receipt, snapshot_cell_id_to_hashes):
            events.append(("prepare", published_receipt, snapshot_cell_id_to_hashes))

        def pop_pending_publish_payload(self):
            return {"manifest": [["w", [2], "bfloat16"]], "num_trainer_ranks": 1, "skip_d2h": False}

        def make_receipt(self, *, attempt_id, weight_version, snapshot_cell_id_to_hashes):
            return {"v": weight_version}

        def record_candidate_receipt(self, receipt):
            events.append(("receipt", receipt))

        def complete_coordinated_sync(self, publish_result):
            events.append(("complete", publish_result))
            self.has_pending_sync = False
            return {"stage_s": 0.25}

        def wait_pending_sync(self):
            events.append(("wait_pending",))

    proto = _Proto()
    updater = SimpleNamespace(
        protocol=proto,
        reconnect_if_needed=lambda _info: False,
        update_weights=lambda **_kw: True,
        verify_engine_version=lambda engines, *, weight_version: events.append(
            ("verify", [e._mock_name for e in engines], weight_version)
        ),
        wait_pending_sync=proto.wait_pending_sync,
        complete_coordinated_sync=proto.complete_coordinated_sync,
        has_pending_sync=True,
    )
    actor = object.__new__(TorchNativeTrainRayActor)
    actor.args = Namespace(debug_train_only=False, debug_rollout_only=False, ci_test=True, colocate=False)
    actor.weight_updater = updater
    actor._published_weight_version = 2
    actor._pending_verify_version = None
    actor._pending_update = None
    actor._pending_update_error = None

    info = _make_info(["c0", "c1"])
    ctx = {"controller_address": "127.0.0.1:9000", "d2h_and_unbind": False}
    info_with_ctx = UpdatableEngines(
        rollout_engines=info.rollout_engines,
        engine_gpu_counts=info.engine_gpu_counts,
        engine_gpu_offsets=info.engine_gpu_offsets,
        engine_cell_ids=info.engine_cell_ids,
        snapshot_cell_id_to_hashes=info.snapshot_cell_id_to_hashes,
        attempt_context=ctx,
    )
    out = actor.update_weights(info_with_ctx, "id-1", 0)
    assert out.weight_version == 3
    assert out.pending_weight_update is True
    assert out.pending_publish_payload is not None
    assert actor._published_weight_version == 2
    assert events[0] == ("wait_pending",)
    assert events[1] == ("set_ctx", ctx)
    assert events[2][0] == "prepare"

    res = WeightUpdatePublishResult(
        status=WeightUpdatePublishStatus.SUCCEEDED, failed_cell_ids=("c0",), trainer_wait_s=1.5
    )
    staged_s = Timer().timers["update_weights"]
    assert actor.wait_pending_weight_update(publish_result=res) == {"stage_s": 0.25}
    # perf/update_weights_time keeps covering the whole wait of a foreground update, not only staging.
    assert Timer().timers["update_weights"] == pytest.approx(staged_s + 1.5)
    assert actor._published_weight_version == 3
    assert ("complete", res) in events
    assert ("verify", ["engine-c1"], 3) in events
    assert ("receipt", {"v": 3}) in events

    # FAILED and UNKNOWN must skip verify and commit.
    for status in (WeightUpdatePublishStatus.FAILED, WeightUpdatePublishStatus.UNKNOWN):
        events.clear()
        proto.has_pending_sync = True
        updater.has_pending_sync = True
        actor.update_weights(info_with_ctx, "id-2", 1)
        assert actor.wait_pending_weight_update(publish_result=WeightUpdatePublishResult(status=status)) is None
        assert actor._published_weight_version == 3
        assert not any(ev[0] in ("verify", "receipt") for ev in events)

    # Payload without has_pending_sync=True must assert loudly.
    updater.has_pending_sync = False
    with pytest.raises(AssertionError, match="has_pending_sync"):
        actor.update_weights(info_with_ctx, "id-3", 2)


async def test_trainer_controller_wait_pending_updates_or_suppresses_event(monkeypatch: pytest.MonkeyPatch):
    logged: list[tuple[object, dict]] = []
    monkeypatch.setattr(group_mod, "is_event_logger_initialized", lambda: True)
    monkeypatch.setattr(
        group_mod, "get_event_logger", lambda: SimpleNamespace(log=lambda cls, payload: logged.append((cls, payload)))
    )

    cell = SimpleNamespace(cell_id="t0", is_alive=True)
    controller = object.__new__(TrainerController)
    controller._trainer_id = "actor"
    controller._cells_by_id = {"t0": cell}
    controller._active_collective_op = None
    controller.args = Namespace(update_weights_timeout=15.0)
    controller._execute_on = AsyncMock(return_value=[{"stage_s": 0.25}, None])
    payload = {
        "candidate_version": 5,
        "published_version": 5,
        "updated_cell_ids": ["c0", "c1"],
        "failed_cell_ids": [],
    }

    # Zero-arg call omits publish_result kwarg.
    controller._pending_weight_update_cell = cell
    controller._pending_weight_update_event_payload = dict(payload)
    await controller.wait_pending_weight_update()
    assert controller._execute_on.await_args.kwargs == {"timeout": 15.0}
    assert len(logged) == 1 and logged[0][0] is WeightUpdateResultEvent

    # SUCCEEDED with partial failure updates event payload.
    logged.clear()
    controller._pending_weight_update_cell = cell
    controller._pending_weight_update_event_payload = dict(payload)
    res = WeightUpdatePublishResult(status=WeightUpdatePublishStatus.SUCCEEDED, failed_cell_ids=("c1",))
    assert await controller.wait_pending_weight_update(publish_result=res) == {"stage_s": 0.25}
    assert controller._execute_on.await_args.kwargs == {"timeout": 15.0, "publish_result": res}
    assert logged[0][1]["updated_cell_ids"] == ["c0"]
    assert logged[0][1]["failed_cell_ids"] == ["c1"]
    assert logged[0][1]["published_version"] == 5

    # FAILED / UNKNOWN suppress WeightUpdateResultEvent.
    for status in (WeightUpdatePublishStatus.FAILED, WeightUpdatePublishStatus.UNKNOWN):
        logged.clear()
        controller._pending_weight_update_cell = cell
        controller._pending_weight_update_event_payload = dict(payload)
        await controller.wait_pending_weight_update(publish_result=WeightUpdatePublishResult(status=status))
        assert logged == []


@pytest.mark.parametrize("cancel_at", ["publish", "trainer_commit", "finalize"])
async def test_cancelling_blocking_update_cannot_leave_a_late_commit(cancel_at):
    started = asyncio.Event()
    release = asyncio.Event()
    coord = _DummyCoordinator()

    async def pause_at(stage):
        if cancel_at == stage:
            started.set()
            await release.wait()

    async def publish(*_args):
        await pause_at("publish")
        return WeightUpdatePublishResult()

    async def commit(**_kwargs):
        await pause_at("trainer_commit")

    async def finalize(**_kwargs):
        await pause_at("finalize")
        return []

    coord.publish_fn = publish
    actor = SimpleNamespace(
        update_weights=AsyncMock(
            return_value=WeightUpdateOutput(
                weight_version=1, failed_cell_ids=(), pending_weight_update=True, pending_publish_payload={}
            )
        ),
        wait_pending_weight_update=AsyncMock(side_effect=commit),
    )
    executor = SimpleNamespace(set_weight_version=AsyncMock())
    controller = SimpleNamespace(
        start_update_weights=AsyncMock(return_value=_make_info()),
        end_update_weights=AsyncMock(side_effect=finalize),
        abort_update_weights=AsyncMock(),
    )
    caller = asyncio.create_task(
        start_update_weights(_base_orchestrator_args(), actor, executor, controller, coordinator=coord)
    )
    await asyncio.wait_for(started.wait(), timeout=5)
    caller.cancel()
    try:
        if cancel_at != "publish":
            # The remote commit can no longer be rolled back. Cancellation must wait for it.
            await asyncio.sleep(0)
            assert not caller.done()
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(caller, timeout=5)
    finally:
        release.set()
    if cancel_at != "publish":
        actor.wait_pending_weight_update.assert_awaited_once_with(publish_result=WeightUpdatePublishResult())
        controller.end_update_weights.assert_awaited_once()
        controller.abort_update_weights.assert_not_awaited()
        executor.set_weight_version.assert_awaited_once_with(1, trainer_model_id=None)
        return
    actor.wait_pending_weight_update.assert_awaited_once_with(
        publish_result=WeightUpdatePublishResult(status=WeightUpdatePublishStatus.UNKNOWN)
    )
    controller.abort_update_weights.assert_awaited_once()
    controller.end_update_weights.assert_not_awaited()
    executor.set_weight_version.assert_not_awaited()


@pytest.mark.parametrize("background", [False, True])
async def test_only_a_foreground_publish_counts_as_trainer_wait(background: bool):
    coord = _DummyCoordinator(can_bg=True)

    async def publish(*_args):
        await asyncio.sleep(0.05)
        return WeightUpdatePublishResult()

    coord.publish_fn = publish
    actor = SimpleNamespace(
        update_weights=AsyncMock(
            return_value=WeightUpdateOutput(
                weight_version=1, failed_cell_ids=(), pending_weight_update=True, pending_publish_payload={}
            )
        ),
        wait_pending_weight_update=AsyncMock(return_value=None),
    )
    controller = SimpleNamespace(
        start_update_weights=AsyncMock(return_value=_make_info()), end_update_weights=AsyncMock(return_value=[])
    )
    executor = SimpleNamespace(set_weight_version=AsyncMock())
    pending = await start_update_weights(
        _base_orchestrator_args(), actor, executor, controller, coordinator=coord, allow_overlap=background
    )
    if background:
        await pending.settle()
    wait_s = actor.wait_pending_weight_update.await_args.kwargs["publish_result"].trainer_wait_s
    assert wait_s == 0.0 if background else wait_s >= 0.05


async def test_start_update_weights_coordinated_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    args = _base_orchestrator_args()
    logged = []
    monkeypatch.setattr(placement_group_mod.tracking, "log", lambda _args, row, **_kw: logged.append(row))
    info = _make_info(["c0", "c1"])
    staged = {"manifest": [["w", [2], "bfloat16"]], "num_trainer_ranks": 1, "skip_d2h": False}

    def _mocks(output: WeightUpdateOutput):
        actor = SimpleNamespace(
            update_weights=AsyncMock(return_value=output),
            wait_pending_weight_update=AsyncMock(return_value=None),
            export_hf=AsyncMock(),
        )
        rollout_exec = SimpleNamespace(set_weight_version=AsyncMock())
        inf = SimpleNamespace(
            start_update_weights=AsyncMock(return_value=info),
            end_update_weights=AsyncMock(return_value=[]),
            abort_update_weights=AsyncMock(),
        )
        return actor, rollout_exec, inf

    # Blocking (can_bg=False) settles inline and returns None.
    coord = _DummyCoordinator(can_bg=False)
    coord.publish_fn = AsyncMock(return_value=WeightUpdatePublishResult(metrics=(("publish_s", 0.5),)))
    actor, rx, inf = _mocks(
        WeightUpdateOutput(
            weight_version=1, failed_cell_ids=(), pending_weight_update=True, pending_publish_payload=staged
        )
    )
    actor.wait_pending_weight_update.return_value = {"stage_s": 0.25}
    assert (
        await start_update_weights(args, actor, rx, inf, rollout_id=0, coordinator=coord, allow_overlap=True) is None
    )
    assert logged == [{"rollout/step": 0, "stage_s": 0.25, "publish_s": 0.5}]
    assert coord.prepared == [(info, True)]
    assert actor.update_weights.await_args.kwargs["info"].attempt_context["d2h_and_unbind"] is True
    inf.end_update_weights.assert_awaited_once()
    rx.set_weight_version.assert_awaited_once_with(1, trainer_model_id=None)

    # Background overlap returns PendingWeightUpdate and forwards partial failed_cell_ids on settle.
    coord = _DummyCoordinator(can_bg=True)
    gate = asyncio.Event()

    async def _gated_publish(_info, _staged, _v, _t):
        await gate.wait()
        return WeightUpdatePublishResult(failed_cell_ids=("c1",), metrics=(("publish_s", 0.5),))

    coord.publish_fn = _gated_publish
    actor, rx, inf = _mocks(
        WeightUpdateOutput(
            weight_version=2, failed_cell_ids=(), pending_weight_update=True, pending_publish_payload=staged
        )
    )
    pending = await start_update_weights(args, actor, rx, inf, rollout_id=1, coordinator=coord, allow_overlap=True)
    assert isinstance(pending, PendingWeightUpdate)
    inf.end_update_weights.assert_not_awaited()
    actor.wait_pending_weight_update.return_value = {"stage_s": 0.25}
    gate.set()
    assert await pending.settle() == {"stage_s": 0.25, "publish_s": 0.5}
    assert await pending.settle() == {"stage_s": 0.25, "publish_s": 0.5}
    actor.wait_pending_weight_update.assert_awaited_once()
    assert inf.end_update_weights.await_args.kwargs["failed_cell_ids"] == ("c1",)

    # Missing coordinator with pending_publish_payload notifies trainer FAILED and aborts.
    actor, rx, inf = _mocks(
        WeightUpdateOutput(
            weight_version=3, failed_cell_ids=(), pending_weight_update=True, pending_publish_payload=staged
        )
    )
    with pytest.raises(RuntimeError, match="without an orchestrator coordinator"):
        await start_update_weights(args, actor, rx, inf)
    assert (
        actor.wait_pending_weight_update.await_args.kwargs["publish_result"].status is WeightUpdatePublishStatus.FAILED
    )
    inf.abort_update_weights.assert_awaited_once()

    # publish RuntimeError -> FAILED + abort.
    coord = _DummyCoordinator()

    async def _fail_publish(*_a):
        raise RuntimeError("boom")

    coord.publish_fn = _fail_publish
    actor, rx, inf = _mocks(
        WeightUpdateOutput(
            weight_version=4, failed_cell_ids=(), pending_weight_update=True, pending_publish_payload=staged
        )
    )
    with pytest.raises(RuntimeError, match="boom"):
        await start_update_weights(args, actor, rx, inf, coordinator=coord)
    assert (
        actor.wait_pending_weight_update.await_args.kwargs["publish_result"].status is WeightUpdatePublishStatus.FAILED
    )
    inf.abort_update_weights.assert_awaited_once()

    # publish CancelledError while in_flight=True -> UNKNOWN and keeps lock (no abort).
    coord = _DummyCoordinator()

    async def _cancel_in_flight(*_a):
        coord._in_flight = True
        coord._poisoned = True
        raise asyncio.CancelledError()

    coord.publish_fn = _cancel_in_flight
    actor, rx, inf = _mocks(
        WeightUpdateOutput(
            weight_version=5, failed_cell_ids=(), pending_weight_update=True, pending_publish_payload=staged
        )
    )
    with pytest.raises(asyncio.CancelledError):
        await start_update_weights(args, actor, rx, inf, coordinator=coord)
    assert (
        actor.wait_pending_weight_update.await_args.kwargs["publish_result"].status
        is WeightUpdatePublishStatus.UNKNOWN
    )
    inf.abort_update_weights.assert_not_awaited()

    # All cells failed -> FAILED + abort + NonRetryableError.
    coord = _DummyCoordinator()

    async def _all_failed(*_a):
        return WeightUpdatePublishResult(status=WeightUpdatePublishStatus.SUCCEEDED, failed_cell_ids=("c0", "c1"))

    coord.publish_fn = _all_failed
    actor, rx, inf = _mocks(
        WeightUpdateOutput(
            weight_version=6, failed_cell_ids=(), pending_weight_update=True, pending_publish_payload=staged
        )
    )
    with pytest.raises(NonRetryableError, match="No inference cell"):
        await start_update_weights(args, actor, rx, inf, coordinator=coord)
    assert (
        actor.wait_pending_weight_update.await_args.kwargs["publish_result"].status is WeightUpdatePublishStatus.FAILED
    )
    inf.abort_update_weights.assert_awaited_once()

    # Replay dir: allow_overlap=False, unbinds before export_hf, passes replay dir to end_update_weights.
    replay_dir = tmp_path / "replay"
    replay_args = _base_orchestrator_args(check_weight_update_replay_dir=str(replay_dir))
    coord = _DummyCoordinator(can_bg=True)
    order: list[str] = []

    async def _wait_pending(**kw):
        order.append(f"wait:{kw['publish_result'].status.value}")

    async def _export_hf(_rid, path):
        order.append("export")
        Path(path).mkdir(parents=True, exist_ok=True)

    actor, rx, inf = _mocks(
        WeightUpdateOutput(
            weight_version=7, failed_cell_ids=(), pending_weight_update=True, pending_publish_payload=staged
        )
    )
    actor.wait_pending_weight_update = AsyncMock(side_effect=_wait_pending)
    actor.export_hf = AsyncMock(side_effect=_export_hf)
    assert (
        await start_update_weights(replay_args, actor, rx, inf, rollout_id=2, coordinator=coord, allow_overlap=True)
        is None
    )
    assert coord.prepared == [(info, False)]
    assert order == ["wait:succeeded", "export"]
    assert inf.end_update_weights.await_args.kwargs["replay_checkpoint_dir"] == str(replay_dir / "weight_v7")
    assert not (replay_dir / "weight_v7").exists()

    # Fully-async + in_place skips flush_cache() while try_get() can advance the KV cache
    # namespace before publish() pauses engines, so coordinated updates stay synchronous.
    in_place_async_args = _base_orchestrator_args(fully_async=True, pause_generation_mode="in_place")
    coord = _DummyCoordinator(can_bg=True)
    actor, rx, inf = _mocks(
        WeightUpdateOutput(
            weight_version=7, failed_cell_ids=(), pending_weight_update=True, pending_publish_payload=staged
        )
    )
    assert (
        await start_update_weights(
            in_place_async_args, actor, rx, inf, rollout_id=2, coordinator=coord, allow_overlap=True
        )
        is None
    )
    assert coord.prepared == [(info, False)]

    # Non-in_place fully-async, non-fully-async in_place, and uncoordinated protocols
    # (which pause before returning, e.g. delta) still return PendingWeightUpdate.
    for case_args in (
        _base_orchestrator_args(fully_async=True, pause_generation_mode="retract"),
        _base_orchestrator_args(fully_async=False, pause_generation_mode="in_place"),
    ):
        coord = _DummyCoordinator(can_bg=True)
        actor, rx, inf = _mocks(
            WeightUpdateOutput(
                weight_version=7, failed_cell_ids=(), pending_weight_update=True, pending_publish_payload=staged
            )
        )
        pending = await start_update_weights(
            case_args, actor, rx, inf, rollout_id=2, coordinator=coord, allow_overlap=True
        )
        assert isinstance(pending, PendingWeightUpdate)
        assert coord.prepared == [(info, True)]
        await pending.settle()

    actor, rx, inf = _mocks(WeightUpdateOutput(weight_version=7, failed_cell_ids=(), pending_weight_update=True))
    pending = await start_update_weights(in_place_async_args, actor, rx, inf, rollout_id=2, allow_overlap=True)
    assert isinstance(pending, PendingWeightUpdate)
    await pending.settle()

    # update_weights forwards coordinator with allow_overlap=False.
    coord = _DummyCoordinator(can_bg=True)
    actor, rx, inf = _mocks(
        WeightUpdateOutput(
            weight_version=8, failed_cell_ids=(), pending_weight_update=True, pending_publish_payload=staged
        )
    )
    coord.publish_fn = AsyncMock(return_value=WeightUpdatePublishResult(metrics=(("publish_s", 9.0),)))
    logged.clear()
    await update_weights(args, actor, rx, inf, coordinator=coord)
    assert not logged  # Startup does not share rollout 0's metric keys.
    assert coord.prepared == [(info, False)]
    inf.end_update_weights.assert_awaited_once()


@pytest.mark.parametrize("status", list(WeightUpdatePublishStatus))
def test_rpc_surface_roundtrips_coordinator_fields(status: WeightUpdatePublishStatus):
    result = WeightUpdatePublishResult(
        status=status,
        failed_cell_ids=("c1",),
        metrics=(("tpu_sync/d2h_net_s", 1.25),),
    )
    for cls in (TrainRayActor, TrainerController):
        spec = collect_rpc_method_specs(cls)["wait_pending_weight_update"]
        decoded = spec.serializer.decode_query(spec.serializer.encode_query({"publish_result": result}))
        assert decoded["publish_result"] == result
        for metrics in (None, {"stage_s": 0.25}):
            assert spec.serializer.decode_result(spec.serializer.encode_result(metrics)) == metrics


async def test_train_and_train_async_close_coordinator_after_settle(monkeypatch: pytest.MonkeyPatch):
    events: list[str] = []

    class _TrackingCoord(_DummyCoordinator):
        def close(self) -> None:
            events.append("coord_close")

    coord = _TrackingCoord()
    args = _base_orchestrator_args(num_rollout=1)
    components = SimpleNamespace(
        inference_controller=FakeInferenceController(events),
        rollout_executor=FakeRolloutExecutor(events),
        actor_model=FakeTrainingModel(events, "actor"),
    )
    capability = SimpleNamespace(cell_operations=lambda: object())

    async def _create_components(_a, *, capability, trainer_handles, disposer):
        return (components.inference_controller, components.rollout_executor, 4), components.actor_model, None

    calls: list[tuple[int | None, object, bool | None]] = []

    async def _fake_update(_a, _m, _e, _i, *, rollout_id=None, export_dir=None, coordinator=None, allow_overlap=None):
        calls.append((rollout_id, coordinator, allow_overlap))
        return None

    monkeypatch.setattr(train_driver, "init_orchestration_script", lambda _s, *, disposer: capability)
    monkeypatch.setattr(train_driver, "create_trainer_handles", lambda _a, **_kw: {"actor": components.actor_model})
    monkeypatch.setattr(train_driver, "create_components", _create_components)
    monkeypatch.setattr(train_driver, "maybe_start_api_server", lambda *_a, **_kw: None)
    monkeypatch.setattr(train_driver, "maybe_start_mini_ft_controller", lambda _a: None)
    monkeypatch.setattr(train_driver, "create_weight_update_coordinator", lambda _a: coord)
    monkeypatch.setattr(train_driver, "update_weights", _fake_update)
    monkeypatch.setattr(train_driver, "remove_rollout_data_refs", lambda *_a, **_kw: None)
    await with_disposer(train_driver.train, ArgvOrchestratorStartupInfo(args=args, all_args=args))
    assert calls == [(None, coord, None)]
    assert events.index("coord_close") < events.index("abort_update_weights")

    events.clear()
    calls.clear()
    coord2 = _TrackingCoord()
    async_args = _base_orchestrator_args(num_rollout=1, fully_async=True)

    class _FakePending:
        rollout_id = 0
        weight_version = 1
        done = False

        async def settle(self):
            events.append("pending_settle")
            self.done = True

    async def _fake_start(_a, _m, _e, _i, *, rollout_id=None, export_dir=None, coordinator=None, allow_overlap=None):
        calls.append((rollout_id, coordinator, allow_overlap))
        return _FakePending() if rollout_id == 0 else None

    monkeypatch.setattr(train_async_driver, "init_orchestration_script", lambda _s, *, disposer: capability)
    monkeypatch.setattr(
        train_async_driver, "create_trainer_handles", lambda _a, **_kw: {"actor": components.actor_model}
    )
    monkeypatch.setattr(train_async_driver, "create_components", _create_components)
    monkeypatch.setattr(train_async_driver, "maybe_start_api_server", lambda *_a, **_kw: None)
    monkeypatch.setattr(train_async_driver, "maybe_start_mini_ft_controller", lambda _a: None)
    monkeypatch.setattr(train_async_driver, "create_weight_update_coordinator", lambda _a: coord2)
    monkeypatch.setattr(train_async_driver, "start_update_weights", _fake_start)
    monkeypatch.setattr(train_async_driver, "remove_rollout_data_refs", lambda *_a, **_kw: None)
    monkeypatch.setattr(placement_group_mod, "start_api_server", lambda **_kw: None)
    await with_disposer(train_async_driver.train, ArgvOrchestratorStartupInfo(args=async_args, all_args=async_args))
    assert calls == [(None, coord2, None), (0, coord2, True)]
    assert events.index("pending_settle") < events.index("coord_close") < events.index("abort_update_weights")
