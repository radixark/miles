import asyncio
import threading
from argparse import Namespace
from concurrent.futures import Future
from typing import Any

import pytest

from miles.backends.training_utils.weight_update.rollout_cell_updater import (
    _RolloutCellUpdater,
    create_rollout_cell_updaters,
)


def _args() -> Namespace:
    return Namespace(ft_components=["weight_update"], update_weight_engine_request_timeout=10.0)


class _FakeApiClient:
    def __init__(self, name: str) -> None:
        self.name = name
        self.calls: list[tuple[str, dict]] = []

    async def get_server_info(self, **kwargs: Any) -> str:
        self.calls.append(("get_server_info", kwargs))
        return f"info-{self.name}"


class TestSubmitClientCall:
    """Every engine request of a weight update goes through the updater of its own cell."""

    def test_a_client_call_reaches_the_engine_and_hands_back_its_answer(self) -> None:
        """The caller needs the engine's answer, so the future must carry it rather than only its completion."""
        client = _FakeApiClient("a")
        updater = _RolloutCellUpdater(args=_args(), cell_id="cell-a", api_client=client)

        future: Future = updater.submit_client_call("get_server_info")

        assert future.result(timeout=10) == "info-a"
        assert client.calls == [("get_server_info", {})]

    def test_the_call_arguments_reach_the_engine_untouched(self) -> None:
        """A dropped argument would silently change what the engine is asked to do."""
        client = _FakeApiClient("a")
        updater = _RolloutCellUpdater(args=_args(), cell_id="cell-a", api_client=client)

        updater.submit_client_call("get_server_info", rank=3).result(timeout=10)

        assert client.calls == [("get_server_info", {"rank": 3})]

    def test_an_updater_talks_only_to_the_engine_of_its_own_cell(self) -> None:
        """One cell's request landing on another cell's engine pauses or resumes the wrong sampler."""
        first, second = _FakeApiClient("first"), _FakeApiClient("second")
        updater = _RolloutCellUpdater(args=_args(), cell_id="cell-first", api_client=first)

        updater.submit_client_call("get_server_info").result(timeout=10)

        assert second.calls == []


class TestCreateRolloutCellUpdaters:
    """The mapping from cell id to updater the whole weight update is driven through."""

    def test_every_rollout_engine_gets_an_updater_keyed_by_its_cell_id(self) -> None:
        """The trainer reports failures per cell id, so the lookup has to be keyed by it."""
        clients = [_FakeApiClient("a"), _FakeApiClient("b")]

        updaters = create_rollout_cell_updaters(_args(), clients, ["cell-a", "cell-b"])

        assert sorted(updaters) == ["cell-a", "cell-b"]
        assert updaters["cell-a"].cell_id == "cell-a"

    def test_each_updater_is_paired_with_the_engine_at_the_same_position(self) -> None:
        """A shifted pairing sends every cell's session calls to its neighbour's engine."""
        first, second = _FakeApiClient("a"), _FakeApiClient("b")

        updaters = create_rollout_cell_updaters(_args(), [first, second], ["cell-a", "cell-b"])
        updaters["cell-b"].submit_client_call("get_server_info").result(timeout=10)

        assert (first.calls, [name for name, _ in second.calls]) == ([], ["get_server_info"])

    def test_metadata_that_describes_a_different_set_of_engines_is_rejected(self) -> None:
        """Fewer cell ids than engines would leave an engine nobody can name, blame or pause."""
        with pytest.raises(ValueError):
            create_rollout_cell_updaters(_args(), [_FakeApiClient("a"), _FakeApiClient("b")], ["cell-a"])


class _FailingApiClient(_FakeApiClient):
    async def get_server_info(self, **kwargs: Any) -> str:
        self.calls.append(("get_server_info", kwargs))
        raise RuntimeError(f"{self.name} is gone")


class TestErroredCellIsLeftAlone:
    """A cell that failed its update must not be talked to again by this weight update."""

    def test_a_fresh_cell_is_not_errored(self) -> None:
        """Every cell starts updatable, or the first weight update would reach nobody."""
        updater = _RolloutCellUpdater(args=_args(), cell_id="cell-a", api_client=_FakeApiClient("a"))

        assert updater.is_errored is False

    def test_a_failing_request_marks_the_cell_instead_of_raising_for_the_fleet(self) -> None:
        """One unreachable sampler must not abort the weight update of every other sampler."""
        client = _FailingApiClient("a")
        updater = _RolloutCellUpdater(args=_args(), cell_id="cell-a", api_client=client)

        assert updater.submit_client_call("get_server_info").result(timeout=10) is None
        assert updater.is_errored is True

    def test_an_errored_cell_never_reaches_its_engine_again(self) -> None:
        """Later session calls to a cell that already failed would only waste the trainer's deadline."""
        client = _FailingApiClient("a")
        updater = _RolloutCellUpdater(args=_args(), cell_id="cell-a", api_client=client)
        updater.submit_client_call("get_server_info").result(timeout=10)

        assert updater.submit_client_call("get_server_info").result(timeout=10) is None
        assert len(client.calls) == 1

    def test_the_first_error_is_the_one_that_is_kept(self) -> None:
        """The first failure is the one that explains why the cell lost the update."""
        updater = _RolloutCellUpdater(args=_args(), cell_id="cell-a", api_client=_FakeApiClient("a"))
        first = RuntimeError("first")

        updater.mark_errored(first)
        updater.mark_errored(RuntimeError("second"))

        assert updater._error is first

    def test_marking_is_confined_to_the_cell_it_was_called_on(self) -> None:
        """Blaming a healthy cell would take a serving sampler out of the fleet for nothing."""
        first = _RolloutCellUpdater(args=_args(), cell_id="cell-a", api_client=_FakeApiClient("a"))
        second = _RolloutCellUpdater(args=_args(), cell_id="cell-b", api_client=_FakeApiClient("b"))

        first.mark_errored(RuntimeError("lost"))

        assert (first.is_errored, second.is_errored) == (True, False)


class _HangingApiClient:
    def __init__(self) -> None:
        self.entered = threading.Event()

    def __getattr__(self, name: str):
        async def method(**_kwargs: Any) -> Any:
            self.entered.set()
            await asyncio.sleep(3600)

        return method


class _RecordingApiClient:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []

    def __getattr__(self, name: str):
        async def method(**kwargs: Any) -> Any:
            self.calls.append((name, kwargs))
            return {"success": True}

        return method


def _make_updater(api_client: Any, *, cell_id: str = "cell-0", engine_request_timeout: float = 10.0):
    return _RolloutCellUpdater(
        args=Namespace(ft_components=["weight_update"], update_weight_engine_request_timeout=engine_request_timeout),
        cell_id=cell_id,
        api_client=api_client,
    )


class TestEngineRequestDeadline:
    """Every request to a rollout engine is bounded, so one hung engine cannot stall the trainer."""

    def test_a_request_that_never_returns_gives_the_cell_up(self) -> None:
        """A hung engine must not hold the whole trainer past its own weight-update deadline."""
        client = _HangingApiClient()
        updater = _make_updater(client, engine_request_timeout=0.05)

        result = updater.submit_client_call("get_server_info").result(timeout=10)

        assert client.entered.wait(timeout=10)
        assert result is None
        assert updater.is_errored

    def test_the_deadline_comes_from_the_configured_engine_request_timeout(self) -> None:
        """--update-weight-engine-request-timeout is what bounds a single engine request."""
        recorded: list[float | None] = []
        original_wait_for = asyncio.wait_for

        async def recording_wait_for(request, timeout):
            recorded.append(timeout)
            return await original_wait_for(request, timeout)

        updater = _make_updater(_RecordingApiClient(), engine_request_timeout=12.5)
        with pytest.MonkeyPatch.context() as monkeypatch:
            monkeypatch.setattr(asyncio, "wait_for", recording_wait_for)
            updater.submit_client_call("flush_cache").result(timeout=10)

        assert recorded == [12.5]


class TestFaultToleranceDisabled:
    @pytest.mark.parametrize("components", [[], ["train"], ["rollout"]])
    def test_mark_errored_propagates_the_original_error(self, components: list[str]) -> None:
        """Only weight_update FT may convert an error into a skippable target."""
        args = _args()
        args.ft_components = components
        updater = _RolloutCellUpdater(args=args, cell_id="cell-a", api_client=_FakeApiClient("a"))
        error = ConnectionError("engine disconnected")

        with pytest.raises(ConnectionError) as raised:
            updater.mark_errored(error)

        assert raised.value is error
        assert not updater.is_errored

    def test_rpc_failure_reaches_the_waiting_caller(self) -> None:
        """Non-FT engine RPC errors must escape through the returned future."""
        args = _args()
        args.ft_components = []
        updater = _RolloutCellUpdater(args=args, cell_id="cell-a", api_client=_FailingApiClient("a"))

        with pytest.raises(RuntimeError, match="a is gone"):
            updater.submit_client_call("get_server_info").result(timeout=10)

        assert not updater.is_errored

    def test_request_timeout_reaches_the_waiting_caller(self) -> None:
        """Without weight_update FT a bounded request must raise instead of appearing successful."""
        args = _args()
        args.ft_components = []
        args.update_weight_engine_request_timeout = 0.05
        updater = _RolloutCellUpdater(args=args, cell_id="cell-a", api_client=_HangingApiClient())

        future = updater.submit_client_call("get_server_info")
        with pytest.raises(TimeoutError):
            future.result(timeout=10)

        assert future.done()
        assert not updater.is_errored


class TestPdOrderedPauseResume:
    """In PD disaggregation, Prefill engines must pause/flush/resume strictly before Decode engines."""

    def test_separate_trainer_validates_pd_roles_before_connecting(self):
        from miles.backends.sglang_utils.sglang_api_client import WorkerType
        from miles.backends.training_utils.weight_update.updater import WeightUpdater
        from miles.ray.rollout.inference_controller import UpdatableEngines

        updater = object.__new__(WeightUpdater)
        updater.args = Namespace(update_weight_transfer_mode="disk-delta")
        info = UpdatableEngines(
            rollout_engines=[object(), object()],
            engine_gpu_counts=[1, 1],
            engine_gpu_offsets=[0, 1],
            engine_cell_ids=["prefill", "decode"],
            snapshot_cell_id_to_hashes={"prefill": "a", "decode": "b"},
            engine_worker_types=[WorkerType.PREFILL, WorkerType.DECODE],
        )
        with pytest.raises(AssertionError, match="Disk-delta"):
            updater.reconnect(info)

    @pytest.mark.parametrize("pause_mode", ["in_place", "retract"])
    def test_prefill_completes_before_decode_starts_through_weight_updater_reconnect(
        self, pause_mode: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from unittest.mock import MagicMock

        from tests.fast.fixtures.sglang_config_fixtures import make_sglang_config

        from miles.backends.sglang_utils.sglang_api_client import WorkerType
        from miles.backends.training_utils.weight_update import updater as updater_module
        from miles.backends.training_utils.weight_update.session import maybe_pause_engines, maybe_resume_engines
        from miles.backends.training_utils.weight_update.updater import WeightUpdater
        from miles.ray.rollout.inference_controller import UpdatableEngines

        events: list[tuple[str, str, str]] = []

        class _OrderClient:
            def __init__(self, role: str, *, delay: float = 0.0) -> None:
                self._role = role
                self._delay = delay

            def __getattr__(self, name: str):
                async def method(**_kwargs: Any) -> dict[str, bool]:
                    events.append((self._role, name, "start"))
                    if self._delay:
                        await asyncio.sleep(self._delay)
                    events.append((self._role, name, "end"))
                    return {"success": True}

                return method

        args = Namespace(
            ft_components=[],
            update_weight_engine_request_timeout=10.0,
            pause_generation_mode=pause_mode,
            colocate=False,
            fully_async=True,
            enable_mtp_training=False,
            save_engine_weights_interval=None,
            update_weight_transfer_mode="broadcast",
            sglang=make_sglang_config(speculative_algorithm=None),
        )

        class _StubProtocol:
            supports_lora = False
            required_placement = MagicMock()
            is_sender = True

            def __init__(self) -> None:
                self.cell_updaters_of_cell_id: dict[str, _RolloutCellUpdater] = {}

            def connect(self, *, rollout_engines, engine_cell_ids, **_kwargs: Any) -> None:
                self.cell_updaters_of_cell_id = create_rollout_cell_updaters(args, rollout_engines, engine_cell_ids)

        protocol = _StubProtocol()
        monkeypatch.setattr(updater_module, "get_weight_transfer_protocol", lambda _args: protocol)
        monkeypatch.setattr(updater_module, "get_gloo_group", lambda: None)
        monkeypatch.setattr(updater_module.dist, "barrier", lambda **_kwargs: None)

        weight_updater = WeightUpdater(
            args=args,
            model=[],
            weights_getter=lambda: {},
            model_name="m",
            quantization_config=None,
            iterator_factory=lambda *_a, **_kw: MagicMock(),
            parallel_state=MagicMock(),
            is_lora=False,
        )
        weight_updater.reconnect(
            UpdatableEngines(
                rollout_engines=[_OrderClient("decode"), _OrderClient("prefill", delay=0.02)],
                engine_gpu_counts=[1, 1],
                engine_gpu_offsets=[0, 1],
                engine_cell_ids=["cell-d", "cell-p"],
                snapshot_cell_id_to_hashes={"cell-d": "hd", "cell-p": "hp"},
                engine_worker_types=[WorkerType.DECODE, WorkerType.PREFILL],
            )
        )
        updaters = list(protocol.cell_updaters_of_cell_id.values())

        maybe_pause_engines(args, updaters)
        maybe_resume_engines(args, updaters)

        expected = [
            ("prefill", "pause_generation", "start"),
            ("prefill", "pause_generation", "end"),
            ("decode", "pause_generation", "start"),
            ("decode", "pause_generation", "end"),
        ]
        if pause_mode != "in_place":
            expected.extend(
                [
                    ("prefill", "flush_cache", "start"),
                    ("prefill", "flush_cache", "end"),
                    ("decode", "flush_cache", "start"),
                    ("decode", "flush_cache", "end"),
                ]
            )
        expected.extend(
            [
                ("prefill", "continue_generation", "start"),
                ("prefill", "continue_generation", "end"),
                ("decode", "continue_generation", "start"),
                ("decode", "continue_generation", "end"),
            ]
        )
        assert events == expected

    def test_prefill_resume_failure_still_resumes_decode_before_reraising(self) -> None:
        from miles.backends.sglang_utils.sglang_api_client import WorkerType
        from miles.backends.training_utils.weight_update.session import maybe_resume_engines

        decode_resumed = False
        slow_finished = threading.Event()

        class _SlowPrefillClient:
            async def continue_generation(self):
                await asyncio.sleep(0.02)
                slow_finished.set()

        class _FailingPrefillClient:
            async def continue_generation(self) -> dict[str, bool]:
                raise RuntimeError("prefill failed")

        class _HealthyDecodeClient:
            async def continue_generation(self) -> dict[str, bool]:
                nonlocal decode_resumed
                assert slow_finished.is_set()
                decode_resumed = True
                return {"success": True}

        args = Namespace(
            ft_components=[],
            update_weight_engine_request_timeout=10.0,
            pause_generation_mode="in_place",
            colocate=False,
            fully_async=True,
        )
        updaters = [
            _RolloutCellUpdater(
                args=args, cell_id="cell-d", api_client=_HealthyDecodeClient(), worker_type=WorkerType.DECODE
            ),
            _RolloutCellUpdater(
                args=args, cell_id="cell-p", api_client=_FailingPrefillClient(), worker_type=WorkerType.PREFILL
            ),
            _RolloutCellUpdater(
                args=args, cell_id="cell-slow", api_client=_SlowPrefillClient(), worker_type=WorkerType.PREFILL
            ),
        ]

        with pytest.raises(RuntimeError, match="prefill failed"):
            maybe_resume_engines(args, updaters)
        assert decode_resumed is True
