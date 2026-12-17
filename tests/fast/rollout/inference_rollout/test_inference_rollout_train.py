import asyncio
import logging
from argparse import Namespace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from tests.fast.fixtures.args_fixtures import parser_defaults, resolve_parse_boundary_configs
from tests.fast.rollout.inference_rollout.conftest import make_state
from tests.fast.utils.output_store.test_plan import ref

from miles.rollout import data_source as data_source_module
from miles.rollout.base_types import RolloutFnConstructorInput, RolloutFnTrainInput
from miles.rollout.data_source import LegacyRolloutDataSourceWithBuffer
from miles.rollout.inference_rollout import inference_rollout_common, inference_rollout_train
from miles.rollout.inference_rollout.inference_rollout_common import InferenceRolloutFn
from miles.utils.output_store import dropped
from miles.utils.output_store.dropped import take_dropped_refs
from miles.utils.output_store.plan import StorePlan, StorePlanError
from miles.utils.types import Sample


class TestAbort:
    @pytest.mark.parametrize("dynamo_config", [None, object()], ids=["sglang", "dynamo"])
    @pytest.mark.parametrize("controller_fails", [False, True])
    async def test_aborts_managed_engines_and_still_runs_cleanup(self, monkeypatch, dynamo_config, controller_fails):
        args = Namespace(
            partial_rollout=True,
            dynamo_config=dynamo_config,
            sglang_router_ip="train-a",
            sglang_router_port=8000,
            sglang_model_routers={
                "policy-a": ("train-a", 8000),
                "policy-b": ("train-b", 8000),
                "eval": ("eval", 8000),
            },
        )
        controller = SimpleNamespace(abort_model=AsyncMock())
        if controller_fails:
            controller.abort_model.side_effect = ConnectionError("controller unavailable")
        provider = SimpleNamespace(get_handle=Mock(return_value=controller))
        state = SimpleNamespace(args=args, aborted=False, inference_controller_provider=provider)
        discover = AsyncMock(side_effect=AssertionError("Managed abort must not discover workers through the router"))
        hook = AsyncMock()
        monkeypatch.setattr(inference_rollout_train, "get_worker_urls", discover)
        monkeypatch.setattr(inference_rollout_train, "call_agent_abort_hook", hook)
        sample = SimpleNamespace(response="partial", metadata={})

        async def partial_group():
            return [sample]

        pending = asyncio.create_task(partial_group())
        result = await inference_rollout_train.abort(state, {pending}, rollout_id=17)

        controller.abort_model.assert_awaited_once_with(model_id="policy-a")
        provider.get_handle.assert_called_once_with(inference_rollout_train.inference_controller_worker_name())
        discover.assert_not_awaited()
        hook.assert_awaited_once_with(args)
        assert result == [[sample]]
        assert sample.metadata["start_rollout_id"] == 17

    async def test_dynamo_requires_the_controller_provider_before_router_discovery(self, monkeypatch):
        state = SimpleNamespace(
            args=Namespace(dynamo_config=object()), aborted=False, inference_controller_provider=None
        )
        discover = AsyncMock()
        monkeypatch.setattr(inference_rollout_train, "get_worker_urls", discover)

        with pytest.raises(ValueError, match="inference-controller provider"):
            await inference_rollout_train.abort(state, set(), rollout_id=0)
        discover.assert_not_awaited()

    @pytest.mark.parametrize("dynamo_config", [None, object()], ids=["sglang", "dynamo"])
    @pytest.mark.parametrize("routers", [None, {}, {"a": ("router", 8000), "b": ("router", 8000)}])
    async def test_refuses_unknown_or_ambiguous_router_scope(self, dynamo_config, routers):
        controller = SimpleNamespace(abort_model=AsyncMock(), abort_all=AsyncMock())
        state = SimpleNamespace(
            args=Namespace(
                dynamo_config=dynamo_config,
                sglang_router_ip="router",
                sglang_router_port=8000,
                sglang_model_routers=routers,
            ),
            aborted=False,
            inference_controller_provider=SimpleNamespace(get_handle=Mock(return_value=controller)),
        )
        with pytest.raises(ValueError, match="abort requires"):
            await inference_rollout_train.abort(state, set(), rollout_id=0)
        controller.abort_model.assert_not_awaited()
        controller.abort_all.assert_not_awaited()

    async def test_one_unresponsive_worker_does_not_stop_abort_cleanup(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """One failed worker abort still runs the agent hook and returns pending partial groups."""
        args = Namespace(
            partial_rollout=True,
            dynamo_config=None,
            sglang_router_ip="router",
            sglang_router_port=30000,
        )
        state = SimpleNamespace(args=args, aborted=False, inference_controller_provider=None)
        sample = SimpleNamespace(response="partial", metadata={})
        hook_calls: list[Namespace] = []
        posted_urls: list[str] = []
        hook_finished = asyncio.Event()

        async def fake_get(url: str) -> dict[str, list[dict[str, str]]]:
            return {"workers": [{"url": "http://healthy"}, {"url": "http://unresponsive"}]}

        async def fake_post(url: str, payload: dict[str, bool]) -> None:
            posted_urls.append(url)
            if "unresponsive" in url:
                raise ConnectionError("worker cannot answer")

        async def fake_agent_abort_hook(hook_args: Namespace) -> None:
            hook_calls.append(hook_args)
            hook_finished.set()

        async def finish_group() -> list[SimpleNamespace]:
            await hook_finished.wait()
            return [sample]

        pending = asyncio.create_task(finish_group())
        await asyncio.sleep(0)
        monkeypatch.setattr(inference_rollout_train, "get", fake_get)
        monkeypatch.setattr(inference_rollout_train, "post", fake_post)
        monkeypatch.setattr(inference_rollout_train, "call_agent_abort_hook", fake_agent_abort_hook)

        with caplog.at_level(logging.WARNING, logger=inference_rollout_train.__name__):
            aborted_groups = await inference_rollout_train.abort(state, {pending}, rollout_id=17)

        assert posted_urls == ["http://healthy/abort_request", "http://unresponsive/abort_request"]
        assert hook_calls == [args]
        assert aborted_groups == [[sample]]
        assert sample.metadata["start_rollout_id"] == 17
        assert "Failed to abort worker at http://unresponsive: worker cannot answer" in caplog.text

    async def test_a_failed_pending_group_does_not_stop_the_drain(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A pending group that raises is logged; the partial group that finishes after it is still collected."""
        args = Namespace(partial_rollout=True, dynamo_config=None)
        state = SimpleNamespace(args=args, aborted=False, inference_controller_provider=None)
        sample = SimpleNamespace(response="partial", metadata={})

        async def failed_group() -> list[SimpleNamespace]:
            raise RuntimeError("engine dropped the connection")

        async def partial_group() -> list[SimpleNamespace]:
            await asyncio.sleep(0.01)
            return [sample]

        monkeypatch.setattr(inference_rollout_train, "get_worker_urls", AsyncMock(return_value=[]))
        monkeypatch.setattr(inference_rollout_train, "call_agent_abort_hook", AsyncMock())
        pendings = {asyncio.ensure_future(failed_group()), asyncio.ensure_future(partial_group())}

        with caplog.at_level(logging.ERROR, logger=inference_rollout_train.__name__):
            drain = asyncio.ensure_future(inference_rollout_train.abort(state, pendings, rollout_id=17))
            await asyncio.wait_for(asyncio.wait({drain}), timeout=5)

        assert drain.exception() is None
        assert drain.result() == [[sample]]
        assert sample.metadata["start_rollout_id"] == 17
        assert "engine dropped the connection" in caplog.text

    async def test_a_cancelled_pending_group_does_not_stop_the_drain(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A pending group that was cancelled is a failed leftover: the drain still waits for the group beside it."""
        args = Namespace(partial_rollout=True, dynamo_config=None)
        state = SimpleNamespace(args=args, aborted=False, inference_controller_provider=None)
        sample = SimpleNamespace(response="partial", metadata={})
        release = asyncio.Event()

        async def partial_group() -> list[SimpleNamespace]:
            await release.wait()
            return [sample]

        monkeypatch.setattr(inference_rollout_train, "get_worker_urls", AsyncMock(return_value=[]))
        monkeypatch.setattr(inference_rollout_train, "call_agent_abort_hook", AsyncMock())
        cancelled_group = asyncio.ensure_future(asyncio.Event().wait())
        pendings = {cancelled_group, asyncio.ensure_future(partial_group())}
        await asyncio.sleep(0)
        cancelled_group.cancel()

        with caplog.at_level(logging.ERROR, logger=inference_rollout_train.__name__):
            drain = asyncio.ensure_future(inference_rollout_train.abort(state, pendings, rollout_id=17))
            await asyncio.sleep(0.01)
            ended_with_a_group_pending = drain.done()
            release.set()
            await asyncio.wait_for(asyncio.wait({drain, *pendings}), timeout=5)

        assert not ended_with_a_group_pending
        assert not drain.cancelled()
        assert drain.result() == [[sample]]
        assert "was cancelled during abort" in caplog.text

    async def test_cancelling_the_rollout_during_the_drain_is_not_taken_for_a_cancelled_group(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Only a group's own cancellation is a failed leftover; the rollout's cancellation ends the drain."""
        args = Namespace(partial_rollout=True, dynamo_config=None)
        state = SimpleNamespace(args=args, aborted=False, inference_controller_provider=None)
        monkeypatch.setattr(inference_rollout_train, "get_worker_urls", AsyncMock(return_value=[]))
        monkeypatch.setattr(inference_rollout_train, "call_agent_abort_hook", AsyncMock())
        cancelled_group = asyncio.ensure_future(asyncio.Event().wait())
        blocked_group = asyncio.ensure_future(asyncio.Event().wait())
        await asyncio.sleep(0)
        cancelled_group.cancel()

        drain = asyncio.ensure_future(inference_rollout_train.abort(state, {cancelled_group, blocked_group}, 17))
        try:
            await asyncio.sleep(0.01)
            drain.cancel()
            await asyncio.wait_for(asyncio.wait({drain}), timeout=5)

            assert drain.cancelled()
            assert not blocked_group.done()
        finally:
            blocked_group.cancel()
            await asyncio.gather(blocked_group, return_exceptions=True)


class TestGroupErrors:
    async def test_a_non_retryable_group_error_stops_the_rollout(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A broken contract fails every group the same way: raise instead of resubmitting forever."""
        args = Namespace(
            rollout_global_dataset=True,
            dynamic_sampling_filter_path=None,
            rollout_batch_size=1,
            n_samples_per_prompt=1,
            over_sampling_batch_size=1,
        )
        submitted: list[asyncio.Task] = []

        async def failing_group() -> list:
            raise StorePlanError("the request asked for routed_experts, but the response's output store ref has none")

        def fake_submit(state, samples, callback) -> list[asyncio.Task]:
            submitted.append(asyncio.ensure_future(failing_group()))
            return submitted[-1:]

        class Scheduler:
            sample_done_callback = None

            def has_capacity(self, *, pending_groups: int, group_budget: int) -> bool:
                # Bounded, so a loop that swallows the error ends instead of resubmitting forever.
                return pending_groups == 0 and len(submitted) < 3

            def on_submit(self, samples) -> None:
                pass

            async def wait_for_progress(self, pendings):
                return await asyncio.wait(pendings)

        async def no_dumper(args) -> None:
            pass

        monkeypatch.setattr(inference_rollout_train.dumper_utils, "configure_sglang", no_dumper)
        monkeypatch.setattr(inference_rollout_train, "load_function", lambda path: None)
        monkeypatch.setattr(inference_rollout_train, "make_submission_scheduler", lambda args, default: Scheduler())
        monkeypatch.setattr(inference_rollout_train, "submit_generate_tasks", fake_submit)

        with pytest.raises(StorePlanError):
            await inference_rollout_train.generate_rollout_async(SimpleNamespace(args=args), 0, lambda n: [[None]])
        assert len(submitted) == 1


def make_rollout_args() -> Namespace:
    defaults = parser_defaults()
    defaults.update(
        rollout_batch_size=1,
        n_samples_per_prompt=1,
        over_sampling_batch_size=3,
        sglang_router_ip="router",
        sglang_router_port=30000,
    )
    return resolve_parse_boundary_configs(Namespace(**defaults))


def make_group(index: int) -> list[Sample]:
    return [
        Sample(
            group_index=index,
            index=index,
            prompt="prompt",
            response="ok",
            response_length=1,
            label="ok",
            reward=1,
            status=Sample.Status.COMPLETED,
        )
    ]


class LeftoverRollout:
    """Runs generate_rollout_async: group 0 fills the batch; group 1 fails and group 2 returns in the abort drain."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, leftover_error: BaseException) -> None:
        self.state = make_state(None, args=make_rollout_args())
        self.state.sampling_params = {}
        self.state.inference_controller_provider = None
        self.groups = [make_group(index) for index in range(3)]
        self.tasks: list[asyncio.Task] = []
        abort_requested = asyncio.Event()

        async def fills_the_batch() -> list[Sample]:
            return self.groups[0]

        async def fails_in_the_drain() -> list[Sample]:
            await abort_requested.wait()
            raise leftover_error

        async def returns_after_the_failure() -> list[Sample]:
            await abort_requested.wait()
            await asyncio.sleep(0.01)
            return self.groups[2]

        def fake_submit(state, samples, sample_done_callback=None) -> list[asyncio.Task]:
            assert samples == self.groups
            self.tasks = [
                asyncio.ensure_future(run())
                for run in (fills_the_batch, fails_in_the_drain, returns_after_the_failure)
            ]
            return self.tasks

        async def fake_get(url: str) -> dict[str, list[dict[str, str]]]:
            return {"workers": [{"url": "http://worker"}]}

        async def fake_post(url: str, payload: dict[str, bool]) -> None:
            abort_requested.set()

        monkeypatch.setattr(dropped, "_dropped", {})
        monkeypatch.setattr(inference_rollout_train.dumper_utils, "configure_sglang", AsyncMock())
        monkeypatch.setattr(inference_rollout_train, "load_function", lambda path: None)
        monkeypatch.setattr(inference_rollout_train, "submit_generate_tasks", fake_submit)
        monkeypatch.setattr(inference_rollout_train, "get", fake_get)
        monkeypatch.setattr(inference_rollout_train, "post", fake_post)
        monkeypatch.setattr(inference_rollout_train, "call_agent_abort_hook", AsyncMock())
        monkeypatch.setattr(inference_rollout_train, "recompute_samples_rollout_logprobs_via_prefill", AsyncMock())

    async def run(self) -> asyncio.Task:
        rollout = asyncio.ensure_future(
            inference_rollout_train.generate_rollout_async(self.state, 0, lambda num_groups: self.groups[:num_groups])
        )
        await asyncio.wait_for(asyncio.wait({rollout}), timeout=5)
        return rollout


class TestLeftoverGroupErrors:
    """A group still pending when the batch fills ends in the abort drain; its error costs no more than before."""

    async def test_a_failed_leftover_group_keeps_the_full_batch(self, monkeypatch: pytest.MonkeyPatch) -> None:
        harness = LeftoverRollout(monkeypatch, RuntimeError("engine dropped the connection"))
        rollout = await harness.run()

        assert rollout.exception() is None
        output, aborted_groups = rollout.result()
        assert output.samples == [harness.groups[0]]
        assert aborted_groups == []

    async def test_a_failed_leftover_group_leaves_the_state_ready_for_the_next_rollout(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        harness = LeftoverRollout(monkeypatch, RuntimeError("engine dropped the connection"))
        await harness.run()

        assert harness.state.aborted is False

    async def test_a_leftover_group_after_the_failed_one_still_hands_its_output_store_refs_over(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        harness = LeftoverRollout(monkeypatch, RuntimeError("engine dropped the connection"))
        harness.groups[2][0].rollout_store_plan = StorePlan(fields={}, owned_refs=(ref("leftover"),))
        await harness.run()

        assert all(task.done() for task in harness.tasks)
        assert list(take_dropped_refs()) == ["leftover"]

    async def test_a_non_retryable_leftover_error_is_raised_after_every_leftover_finished(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        error = StorePlanError("the request asked for routed_experts, but the response's output store ref has none")
        harness = LeftoverRollout(monkeypatch, error)
        rollout = await harness.run()

        assert rollout.exception() is error
        assert all(task.done() for task in harness.tasks)
        assert harness.state.aborted is False

    async def test_a_cancelled_leftover_group_keeps_the_full_batch_and_resets_the_state(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A leftover that ends cancelled costs what a failed one costs: nothing of the batch, no stale abort flag."""
        harness = LeftoverRollout(monkeypatch, asyncio.CancelledError())
        rollout = await harness.run()

        assert not rollout.cancelled()
        output, aborted_groups = rollout.result()
        assert output.samples == [harness.groups[0]]
        assert aborted_groups == []
        assert harness.tasks[1].cancelled()
        assert all(task.done() for task in harness.tasks)
        assert harness.state.aborted is False

    async def test_a_cancelled_leftover_group_is_not_taken_for_a_cancellation_of_the_rollout(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A cancellation request the rollout's task handled earlier stays counted on it (on Python 3.12 a TaskGroup
        whose child fails after its body leaves one); how a leftover ended is read from the leftover alone."""
        harness = LeftoverRollout(monkeypatch, asyncio.CancelledError())

        async def hook_that_leaves_a_handled_cancellation_request(args: Namespace) -> None:
            asyncio.current_task().cancel()
            try:
                await asyncio.sleep(0)
            except asyncio.CancelledError:
                pass

        monkeypatch.setattr(
            inference_rollout_train, "call_agent_abort_hook", hook_that_leaves_a_handled_cancellation_request
        )
        rollout = await harness.run()

        assert not rollout.cancelled()
        output, aborted_groups = rollout.result()
        assert output.samples == [harness.groups[0]]
        assert aborted_groups == []
        assert harness.tasks[1].cancelled()
        assert all(task.done() for task in harness.tasks)
        assert harness.state.aborted is False


# The order in which the sixteen leftover groups of the tests below finish: not the order they were created in.
FINISH_ORDER = [9, 2, 14, 5, 0, 11, 7, 12, 3, 15, 6, 1, 10, 4, 13, 8]


class LeftoverTask(asyncio.Task):
    """A leftover group that counts the done callbacks registered on it.

    Its hash is its position, so a set of leftovers iterates in the order they were created in, whatever their
    addresses: a drain that handles them in set order cannot pass a test here by chance."""

    def __init__(self, coro, *, position: int) -> None:
        self.position = position
        self.registrations = 0
        self.watchers = 0
        super().__init__(coro)

    def __hash__(self) -> int:
        return self.position

    def add_done_callback(self, fn, *, context=None) -> None:
        self.registrations += 1
        self.watchers += 1
        super().add_done_callback(fn, context=context)

    def remove_done_callback(self, fn) -> int:
        removed = super().remove_done_callback(fn)
        self.watchers -= removed
        return removed


class Leftovers:
    """The groups still pending when the batch is full. Each one ends when the test lets it."""

    def __init__(self) -> None:
        self.groups: list[list[Sample]] = []
        self.tasks: list[LeftoverTask] = []
        self._gates: list[asyncio.Future] = []

    def start(self, groups: list[list[Sample]]) -> list[LeftoverTask]:
        self.groups = groups
        self._gates = [asyncio.get_running_loop().create_future() for _ in groups]
        self.tasks = [LeftoverTask(self._run(position), position=position) for position in range(len(groups))]
        return self.tasks

    async def _run(self, position: int) -> list[Sample]:
        for _ in range(await self._gates[position]):
            await asyncio.sleep(0)
        for sample in self.groups[position]:
            sample.response = "partial"
        return self.groups[position]

    def finish(self, position: int, *, turns_later: int = 0) -> None:
        self._gates[position].set_result(turns_later)

    def finish_in_two_successive_turns(self, order: list[int]) -> None:
        """Every leftover ends before the drain runs again: the first half of `order` in the next turn of the event
        loop and the second half one turn later, each half in the order given."""
        for rank, position in enumerate(order):
            self.finish(position, turns_later=rank * 2 // len(order))

    async def watched_by_the_drain(self, state) -> None:
        async with asyncio.timeout(5):
            while not (state.aborted and all(task.watchers for task in self.tasks)):
                await asyncio.sleep(0)

    async def handled_by_the_drain(self, position: int) -> None:
        async with asyncio.timeout(5):
            while "start_rollout_id" not in self.groups[position][0].metadata:
                await asyncio.sleep(0)


class Prompts:
    def __init__(self, count: int) -> None:
        self.samples = [Sample(prompt=f"prompt {index}", label="ok") for index in range(count)]

    def __len__(self) -> int:
        return len(self.samples)


class PartialRollout:
    """A --partial-rollout run through InferenceRolloutFn over a real buffered data source: the first group fills
    the batch and the sixteen groups submitted with it are left over."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        args = make_rollout_args()
        args.partial_rollout = True
        args.rollout_shuffle = False
        args.over_sampling_batch_size = 1 + len(FINISH_ORDER)
        self.leftovers = Leftovers()

        async def fills_the_batch(group: list[Sample]) -> list[Sample]:
            for sample in group:
                sample.response, sample.reward, sample.status = "ok", 1, Sample.Status.COMPLETED
            return group

        def fake_submit(state, samples, sample_done_callback=None) -> list[asyncio.Task]:
            return [asyncio.ensure_future(fills_the_batch(samples[0])), *self.leftovers.start(samples[1:])]

        prompts = Prompts(args.over_sampling_batch_size)
        monkeypatch.setattr(data_source_module, "_load_prompt_tokenizer_and_processor", lambda args: (None, None))
        monkeypatch.setattr(data_source_module, "_load_prompt_dataset", lambda args, path, **kwargs: prompts)
        monkeypatch.setattr(inference_rollout_common, "GenerateState", lambda args: make_state(None, args=args))
        monkeypatch.setattr(inference_rollout_train.dumper_utils, "configure_sglang", AsyncMock())
        monkeypatch.setattr(inference_rollout_train, "load_function", lambda path: None)
        monkeypatch.setattr(inference_rollout_train, "submit_generate_tasks", fake_submit)
        monkeypatch.setattr(inference_rollout_train, "get_worker_urls", AsyncMock(return_value=[]))
        monkeypatch.setattr(inference_rollout_train, "call_agent_abort_hook", AsyncMock())
        monkeypatch.setattr(inference_rollout_train, "recompute_samples_rollout_logprobs_via_prefill", AsyncMock())
        self.data_source = LegacyRolloutDataSourceWithBuffer(args)
        self.rollout_fn = InferenceRolloutFn(RolloutFnConstructorInput(args=args, data_source=self.data_source))
        self.rollout_fn.state.sampling_params = {}

    async def run(self, finish_order: list[int]) -> None:
        rollout = asyncio.ensure_future(self.rollout_fn(RolloutFnTrainInput(rollout_id=7)))
        await self.leftovers.watched_by_the_drain(self.rollout_fn.state)
        self.leftovers.finish_in_two_successive_turns(finish_order)
        await asyncio.wait_for(rollout, timeout=5)


class TestLeftoverGroupOrder:
    """The abort drain handles the leftover groups in the order they finished, and watches each of them once."""

    @staticmethod
    def _state(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
        monkeypatch.setattr(inference_rollout_train, "get_worker_urls", AsyncMock(return_value=[]))
        monkeypatch.setattr(inference_rollout_train, "call_agent_abort_hook", AsyncMock())
        args = Namespace(partial_rollout=True, dynamo_config=None)
        return SimpleNamespace(args=args, aborted=False, inference_controller_provider=None)

    @classmethod
    def _drain(cls, monkeypatch: pytest.MonkeyPatch) -> tuple[SimpleNamespace, Leftovers, asyncio.Future]:
        state = cls._state(monkeypatch)
        leftovers = Leftovers()
        pendings = set(leftovers.start([make_group(index) for index in range(len(FINISH_ORDER))]))
        return state, leftovers, asyncio.ensure_future(inference_rollout_train.abort(state, pendings, rollout_id=17))

    async def test_partial_groups_are_returned_in_the_order_they_finished(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Leftovers that all finish before the drain runs again are still handled first finished, first."""
        state, leftovers, drain = self._drain(monkeypatch)
        await leftovers.watched_by_the_drain(state)
        leftovers.finish_in_two_successive_turns(FINISH_ORDER)
        aborted_groups = await asyncio.wait_for(drain, timeout=5)

        assert [group[0].index for group in aborted_groups] == FINISH_ORDER

    async def test_the_buffer_hands_the_partial_group_that_finished_first_to_the_next_rollout(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """--partial-rollout puts the leftover groups into the data source's buffer, which is first in, first out:
        the order of the drain is the order the next rollouts take the groups up in."""
        harness = PartialRollout(monkeypatch)
        await harness.run(FINISH_ORDER)

        finished = [harness.leftovers.groups[position][0].index for position in FINISH_ORDER]
        assert harness.data_source.get_buffer_length() == len(FINISH_ORDER)
        next_rollout_takes = harness.data_source.get_samples(1)
        assert [group[0].index for group in next_rollout_takes] == finished[:1]
        the_rollouts_after_it_take = harness.data_source.get_samples(len(FINISH_ORDER) - 1)
        assert [group[0].index for group in the_rollouts_after_it_take] == finished[1:]

    async def test_each_leftover_group_is_watched_once_when_they_finish_one_after_another(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The drain registers one done callback per leftover, not one per leftover each time another one ends."""
        state, leftovers, drain = self._drain(monkeypatch)
        await leftovers.watched_by_the_drain(state)
        for position in FINISH_ORDER:
            leftovers.finish(position)
            await leftovers.handled_by_the_drain(position)
        aborted_groups = await asyncio.wait_for(drain, timeout=5)

        assert [group[0].index for group in aborted_groups] == FINISH_ORDER
        assert sum(task.registrations for task in leftovers.tasks) == len(FINISH_ORDER)

    async def test_leftovers_that_ended_before_the_drain_started_are_taken_in_the_order_as_completed_gives_them(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Nothing tells which of these leftovers ended first. The drain went through asyncio.as_completed before,
        which takes them in the order of a set it builds from the pending set, and the drain keeps that order."""
        state = self._state(monkeypatch)

        async def ended(index: int) -> list[Sample]:
            return make_group(index)

        pendings = {asyncio.ensure_future(ended(index)) for index in range(64)}
        await asyncio.sleep(0)
        as_before = [await next_ended for next_ended in asyncio.as_completed(pendings)]

        aborted_groups = await inference_rollout_train.abort(state, pendings, rollout_id=17)

        assert [group[0].index for group in aborted_groups] == [group[0].index for group in as_before]
