import asyncio
import concurrent.futures
import threading
from argparse import Namespace
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from miles.backends.training_utils.weight_update.hf_weight_iterator import WeightUpdatePlacement
from miles.backends.training_utils.weight_update.rollout_cell_updater import create_rollout_cell_updaters
from miles.backends.training_utils.weight_update.updater import WeightUpdater
from miles.utils import async_utils
from miles.utils.args.runtime import TrainerConfig

_UPDATER_MODULE = "miles.backends.training_utils.weight_update.updater"
_SESSION_MODULE = "miles.backends.training_utils.weight_update.session"

_ENGINE_COUNT = 2
_PREPARE_PHASES = ["pause_generation", "flush_cache", "begin_weight_update"]
_FINALIZE_PHASES = ["end_weight_update", "update_weight_version", "continue_generation"]


class _ObservedFuture:
    def __init__(self, future: concurrent.futures.Future, result_started: threading.Event):
        self._future = future
        self._result_started = result_started

    def result(self):
        self._result_started.set()
        return self._future.result()


class _RecordingApiClient:
    def __init__(
        self,
        calls: list[tuple[int, str, dict]],
        engine_index: int,
        failing_method: str | None = None,
        gates: dict[str, threading.Event] | None = None,
        rejected_method: str | None = None,
        rejected_message: str = "engine rejected",
    ):
        self._calls = calls
        self._engine_index = engine_index
        self._failing_method = failing_method
        self._gates = gates if gates is not None else {}
        self._rejected_method = rejected_method
        self._rejected_message = rejected_message

    def __getattr__(self, name: str):
        async def method(**kwargs):
            if (gate := self._gates.get(name)) is not None and not await asyncio.to_thread(gate.wait, 5):
                raise TimeoutError(f"{name} gate timed out")
            if name == self._failing_method:
                raise RuntimeError(f"{name} failed")
            if name == self._rejected_method:
                return {"success": False, "message": self._rejected_message}
            self._calls.append((self._engine_index, name, kwargs))
            return {"success": True}

        return method


def _make_engines(
    calls: list[tuple[int, str, dict]],
    *,
    failing_method: str | None = None,
    failing_engine_index: int = 0,
    later_engine_gates: dict[str, threading.Event] | None = None,
    rejected_method: str | None = None,
    rejected_message: str = "engine rejected",
) -> list[_RecordingApiClient]:
    return [
        _RecordingApiClient(
            calls,
            engine_index,
            failing_method if engine_index == failing_engine_index else None,
            later_engine_gates if engine_index == _ENGINE_COUNT - 1 else None,
            rejected_method if engine_index == failing_engine_index else None,
            rejected_message,
        )
        for engine_index in range(_ENGINE_COUNT)
    ]


def _make_updater(
    engines: list[_RecordingApiClient],
    *,
    pause_generation_mode: str = "retract",
    begin_sync_result: bool = True,
    weight_update_ft: bool = False,
    placement: WeightUpdatePlacement | None = None,
    yields_rank_local_experts: bool = False,
    **config_overrides,
) -> WeightUpdater:
    begin_sync_versions: list[int] = []

    def begin_sync(weight_version: int, iter_buckets) -> bool:
        begin_sync_versions.append(weight_version)
        return begin_sync_result

    protocol = SimpleNamespace(
        use_weight_update_session=True,
        needs_base_resync_for_lora=False,
        is_sender=True,
        group_name="test",
        rollout_engines=engines,
        cell_updaters_of_cell_id=create_rollout_cell_updaters(
            args=Namespace(
                ft_components=["weight_update"] if weight_update_ft else [], update_weight_engine_request_timeout=10.0
            ),
            rollout_engines=engines,
            engine_cell_ids=[f"cell-{index}" for index in range(len(engines))],
        ),
        required_placement=MagicMock(),
        supports_lora=False,
        yields_rank_local_experts=False,
        iteration_options=lambda *a, **k: {},
        begin_sync=begin_sync,
        begin_sync_versions=begin_sync_versions,
        after_session_open=MagicMock(),
        send_bucket=MagicMock(),
        after_base_weights=MagicMock(),
        finalize=MagicMock(),
        after_engines_resumed=MagicMock(),
    )
    iterator = MagicMock(
        placement=placement or WeightUpdatePlacement(gather_pp=True),
        yields_rank_local_experts=yields_rank_local_experts,
    )
    iterator.iter_hf_weights.return_value = iter([])
    args = TrainerConfig.model_construct(
        pause_generation_mode=pause_generation_mode,
        check_lora_weight_equal=False,
        enable_mtp_training=False,
        fully_async=False,
        colocate=True,
        update_weight_transfer_mode="broadcast",
        **config_overrides,
    )
    with patch(f"{_UPDATER_MODULE}.get_weight_transfer_protocol", return_value=protocol):
        return WeightUpdater(
            args,
            [MagicMock()],
            weights_getter=lambda: {},
            model_name="qwen",
            quantization_config=None,
            iterator_factory=lambda *a, **k: iterator,
            parallel_state=MagicMock(),
            is_lora=False,
        )


def _run(
    updater: WeightUpdater,
    *,
    rank: int = 0,
    weight_version: int = 1,
    kv_offloaded_cell_ids: frozenset[str] = frozenset(),
    on_barrier=None,
) -> None:
    with (
        patch(f"{_UPDATER_MODULE}.dist") as dist_mock,
        patch(f"{_UPDATER_MODULE}.get_gloo_group", return_value=MagicMock()),
    ):
        dist_mock.get_rank.return_value = rank
        dist_mock.get_world_size.return_value = 1
        dist_mock.all_gather_object.side_effect = lambda results, value, group: results.__setitem__(0, value)
        if on_barrier is not None:
            dist_mock.barrier.side_effect = lambda **kwargs: on_barrier()
        return updater.update_weights(weight_version=weight_version, kv_offloaded_cell_ids=kv_offloaded_cell_ids)


def _phases(calls: list[tuple[int, str, dict]]) -> list[str]:
    phases: list[str] = []
    for _engine_index, name, _kwargs in calls:
        if not phases or phases[-1] != name:
            phases.append(name)
    return phases


def _engines_called(calls: list[tuple[int, str, dict]], method: str) -> list[int]:
    return sorted(engine_index for engine_index, name, _kwargs in calls if name == method)


def _kwargs_of(calls: list[tuple[int, str, dict]], method: str) -> list[dict]:
    return [kwargs for _engine_index, name, kwargs in calls if name == method]


def _run_with_gated_later_engine(
    updater: WeightUpdater,
    calls: list[tuple[int, str, dict]],
    phases: list[str],
    gates: dict[str, threading.Event],
) -> None:
    result_started = {phase: threading.Event() for phase in phases}
    submission_count = 0
    original_submit = async_utils.submit

    def observed_submit(coro):
        nonlocal submission_count
        future = original_submit(coro)
        submission_count += 1
        if submission_count % _ENGINE_COUNT == 0:
            phase = phases[submission_count // _ENGINE_COUNT - 1]
            return _ObservedFuture(future, result_started[phase])
        return future

    with patch(f"{_SESSION_MODULE}.async_utils.submit", side_effect=observed_submit):
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            outcome = executor.submit(_run, updater)
            try:
                for phase_index, phase in enumerate(phases):
                    assert result_started[phase].wait(timeout=5)
                    assert not outcome.done()
                    assert not any(name in phases[phase_index + 1 :] for _engine_index, name, _kwargs in calls)
                    gates[phase].set()
                outcome.result(timeout=5)
            finally:
                for gate in gates.values():
                    gate.set()

    assert submission_count == len(phases) * _ENGINE_COUNT


class TestWeightUpdateSessionFrame:
    """The session frame must pause, flush, open, close, publish the version and only then resume, on every engine."""

    @pytest.mark.parametrize("pause_generation_mode", ["retract", "abort"])
    def test_every_engine_walks_the_frame_in_order(self, pause_generation_mode):
        """Loading weights into a still-generating engine, or resuming a half-closed one, corrupts the rollout."""
        calls: list[tuple[int, str, dict]] = []
        phases = _PREPARE_PHASES + _FINALIZE_PHASES
        gates = {phase: threading.Event() for phase in phases}
        updater = _make_updater(
            _make_engines(calls, later_engine_gates=gates), pause_generation_mode=pause_generation_mode
        )

        _run_with_gated_later_engine(updater, calls, phases, gates)

        assert _phases(calls) == phases
        for method in phases:
            assert _engines_called(calls, method) == list(range(_ENGINE_COUNT))
        assert _kwargs_of(calls, "pause_generation") == [{"mode": pause_generation_mode}] * _ENGINE_COUNT
        assert _kwargs_of(calls, "begin_weight_update") == [{"selector": "target", "sync_base": True}] * _ENGINE_COUNT
        assert _kwargs_of(calls, "update_weight_version") == [{"weight_version": "1"}] * _ENGINE_COUNT

    def test_only_resident_engines_pause_but_both_receive_the_version(self):
        calls = []
        updater = _make_updater(_make_engines(calls))
        _run(updater, kv_offloaded_cell_ids=frozenset({"cell-0"}))

        for method in ("pause_generation", "flush_cache", "continue_generation"):
            assert _engines_called(calls, method) == [1]
        for method in ("begin_weight_update", "end_weight_update", "update_weight_version"):
            assert _engines_called(calls, method) == [0, 1]

        # A later update may reuse the connection with KV resident on both.
        calls.clear()
        _run(updater, weight_version=2)
        assert _engines_called(calls, "pause_generation") == [0, 1]
        assert _engines_called(calls, "continue_generation") == [0, 1]

    def test_in_place_pause_mode_skips_the_flush(self):
        """in_place pause keeps the running requests, so their cache must survive."""
        calls: list[tuple[int, str, dict]] = []
        updater = _make_updater(_make_engines(calls), pause_generation_mode="in_place")

        _run(updater)

        assert _phases(calls) == ["pause_generation", "begin_weight_update"] + _FINALIZE_PHASES
        assert _kwargs_of(calls, "pause_generation") == [{"mode": "in_place"}] * _ENGINE_COUNT

    @pytest.mark.parametrize("rank", [0, 1])
    def test_every_rank_hears_the_session_open_before_the_stream(self, rank):
        """A protocol whose engine op is legal only inside the session must not start it while begin is in flight."""
        calls: list[tuple[int, str, dict]] = []
        updater = _make_updater(_make_engines(calls))
        updater._hf_weight_iterator.iter_hf_weights.return_value = iter([[("w", object())]])
        events: list[str] = []
        updater.protocol.after_session_open.side_effect = lambda: events.append(f"open:{_phases(calls)}")
        updater.protocol.send_bucket.side_effect = lambda bucket: events.append("send")

        _run(updater, rank=rank, on_barrier=lambda: events.append("barrier"))

        expected_open = f"open:{_PREPARE_PHASES if rank == 0 else []}"
        assert events[:3] == ["barrier", expected_open, "send"]

    @pytest.mark.parametrize("failed_method", _PREPARE_PHASES + _FINALIZE_PHASES[:-1])
    @pytest.mark.parametrize("failed_engine_index", [0, 1])
    def test_a_failed_cell_stops_while_healthy_cells_complete_the_frame(
        self, failed_method: str, failed_engine_index: int
    ) -> None:
        """A broken cell never advances past its failed phase while healthy cells publish and resume."""
        calls: list[tuple[int, str, dict]] = []
        updater = _make_updater(
            _make_engines(calls, failing_method=failed_method, failing_engine_index=failed_engine_index),
            weight_update_ft=True,
        )

        updater.args = updater.args.model_copy(update={"colocate": False, "update_weight_transfer_mode": "p2p"})
        _run(updater)

        phases = _PREPARE_PHASES + _FINALIZE_PHASES
        for engine_index in range(_ENGINE_COUNT):
            cell = updater.protocol.cell_updaters_of_cell_id[f"cell-{engine_index}"]
            observed = [name for index, name, _kwargs in calls if index == engine_index]
            if engine_index == failed_engine_index:
                assert cell.is_errored
                assert str(cell._error) == f"{failed_method} failed"
                assert observed == phases[: phases.index(failed_method)]
            else:
                assert not cell.is_errored
                assert observed == phases

    @pytest.mark.parametrize("rejected_method", ["begin_weight_update", "end_weight_update", "update_weight_version"])
    def test_a_rejected_session_rpc_isolates_the_cell_under_ft_and_surfaces_message(
        self, rejected_method: str
    ) -> None:
        calls: list[tuple[int, str, dict]] = []
        updater = _make_updater(
            _make_engines(calls, rejected_method=rejected_method, rejected_message="engine rejected"),
            weight_update_ft=True,
        )
        updater.args = updater.args.model_copy(update={"colocate": False, "update_weight_transfer_mode": "p2p"})

        _run(updater)

        phases = _PREPARE_PHASES + _FINALIZE_PHASES
        cell_0 = updater.protocol.cell_updaters_of_cell_id["cell-0"]
        cell_1 = updater.protocol.cell_updaters_of_cell_id["cell-1"]
        assert cell_0.is_errored
        assert "engine rejected" in str(cell_0._error)
        assert [name for index, name, _ in calls if index == 0] == phases[: phases.index(rejected_method)]
        assert not cell_1.is_errored
        assert [name for index, name, _ in calls if index == 1] == phases

    @pytest.mark.parametrize("rejected_method", ["begin_weight_update", "end_weight_update", "update_weight_version"])
    def test_a_rejected_session_rpc_raises_with_message_without_ft(self, rejected_method: str) -> None:
        calls: list[tuple[int, str, dict]] = []
        updater = _make_updater(
            _make_engines(calls, rejected_method=rejected_method, rejected_message="engine rejected"),
            weight_update_ft=False,
        )

        with pytest.raises(RuntimeError, match="engine rejected"):
            _run(updater)

    def test_a_trainer_protocol_failure_still_aborts_before_engine_publication(self) -> None:
        """A trainer-wide transfer failure must escape without publishing or resuming any engine."""
        calls: list[tuple[int, str, dict]] = []
        updater = _make_updater(_make_engines(calls))
        updater.protocol.finalize.side_effect = RuntimeError("trainer transfer failed")

        with pytest.raises(RuntimeError, match="trainer transfer failed"):
            _run(updater)

        for engine_index in range(_ENGINE_COUNT):
            assert [name for index, name, _kwargs in calls if index == engine_index] == _PREPARE_PHASES

    def test_non_source_rank_issues_no_requests(self):
        """Every rank runs the updater, but only rank 0 may drive the engines."""
        calls: list[tuple[int, str, dict]] = []
        updater = _make_updater(_make_engines(calls))

        _run(updater, rank=1)

        assert calls == []


class TestExplicitWeightVersion:
    """The updater publishes the ordinal it is handed instead of counting locally."""

    def test_the_assigned_ordinal_reaches_the_protocol_and_the_engines(self):
        """A cell healed mid-run starts from a zeroed cache, so counting locally would republish an old version."""
        calls: list[tuple[int, str, dict]] = []
        updater = _make_updater(_make_engines(calls))

        result = _run(updater, weight_version=7)

        assert result is True
        assert "weight_version" not in vars(updater)
        assert updater.protocol.begin_sync_versions == [7]
        updater.protocol.finalize.assert_called_once_with(7)
        assert _kwargs_of(calls, "update_weight_version") == [{"weight_version": "7"}] * _ENGINE_COUNT

    def test_consecutive_updates_follow_the_assigned_ordinals(self):
        """Two syncs in a row must carry exactly the two ordinals the controller reserved."""
        calls: list[tuple[int, str, dict]] = []
        updater = _make_updater(_make_engines(calls))

        _run(updater, weight_version=4)
        _run(updater, weight_version=5)

        assert updater.protocol.begin_sync_versions == [4, 5]
        assert (
            _kwargs_of(calls, "update_weight_version")
            == [{"weight_version": "4"}] * _ENGINE_COUNT + [{"weight_version": "5"}] * _ENGINE_COUNT
        )

    def test_skipped_sync_returns_false_without_contacting_engines(self):
        """A skipped transfer cannot claim that its requested version reached the engines."""
        calls: list[tuple[int, str, dict]] = []
        updater = _make_updater(_make_engines(calls), begin_sync_result=False)

        result = _run(updater, weight_version=1)

        assert result is False
        assert calls == []


class TestPreparationFailure:
    @pytest.mark.parametrize("failed_method", _PREPARE_PHASES)
    @pytest.mark.parametrize("colocate", [False, True])
    def test_non_partial_transfers_stop_before_sending(self, failed_method: str, colocate: bool) -> None:
        """A failed preparation must prevent writes to an engine that is not ready."""
        updater = _make_updater(_make_engines([], failing_method=failed_method))
        updater.args = updater.args.model_copy(update={"colocate": colocate})
        updater._hf_weight_iterator.iter_hf_weights.return_value = iter([{"weight": object()}])

        with pytest.raises(RuntimeError, match=f"{failed_method} failed"):
            _run(updater)

        updater.protocol.after_session_open.assert_not_called()
        updater.protocol.send_bucket.assert_not_called()
        updater.protocol.finalize.assert_not_called()


class TestFinalizationFailure:
    @pytest.mark.parametrize("failed_method", _FINALIZE_PHASES)
    def test_non_ft_finalization_errors_abort_the_update(self, failed_method: str) -> None:
        """A failed close, version publication, or resume must not return a successful update."""
        updater = _make_updater(_make_engines([], failing_method=failed_method))

        with pytest.raises(RuntimeError, match=f"{failed_method} failed"):
            _run(updater)

        updater.protocol.after_engines_resumed.assert_not_called()


@pytest.mark.parametrize(("enable_mtp_training", "selector"), [(False, "target"), (True, "all")])
def test_connect_and_the_weight_update_session_cover_the_same_runners(
    enable_mtp_training: bool, selector: str
) -> None:
    calls: list[tuple[int, str, dict]] = []
    updater = _make_updater(_make_engines(calls))
    updater.args = updater.args.model_copy(update={"enable_mtp_training": enable_mtp_training})
    updater.protocol.connect = MagicMock()
    updater.connect_rollout_engines([], None, None, [])
    assert updater.protocol.connect.call_args.kwargs["selector"] == selector

    _run(updater)
    assert [kwargs["selector"] for kwargs in _kwargs_of(calls, "begin_weight_update")] == [selector] * _ENGINE_COUNT


@pytest.mark.parametrize("gather_ep,buckets_sent", [(True, 0), (False, 1)])
def test_a_rank_that_does_not_send_gathered_tensors_still_sends_the_experts_only_it_holds(gather_ep, buckets_sent):
    """Without the EP gather a bucket on a non-sender rank is that rank's own experts; dropping it would lose them."""
    updater = _make_updater(_make_engines([]))
    updater.protocol.is_sender = False
    updater._hf_weight_iterator.placement = SimpleNamespace(gather_pp=False, gather_ep=gather_ep)
    updater._hf_weight_iterator.iter_hf_weights.return_value = iter([[("experts.0.weight", MagicMock())]])

    _run(updater, rank=1)

    assert updater.protocol.send_bucket.call_count == buckets_sent
