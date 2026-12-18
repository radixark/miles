"""Tests for eager_create_task, AsyncioGatherUtils, and the get_async_loop singleton."""

import asyncio
import concurrent.futures
import logging
import threading
import time
from functools import partial

import pytest

from miles.utils import async_utils
from miles.utils.async_utils import (
    AsyncioGatherUtils,
    AsyncLoopThread,
    Disposer,
    eager_create_task,
    maybe_await,
    wait_cancelling_pending_on_first_completion,
    with_disposer,
)


@pytest.mark.asyncio
@pytest.mark.parametrize("create_mode", ["eager", "plain"])
class TestCreateTaskComparison:
    async def test_returns_asyncio_task(self, create_mode):
        async def coro():
            return 42

        if create_mode == "eager":
            task = await eager_create_task(coro())
        else:
            task = asyncio.create_task(coro())

        assert isinstance(task, asyncio.Task)
        assert await task == 42

    async def test_started_before_next_line(self, create_mode):
        """eager starts immediately; plain does not."""
        started = False

        async def coro():
            nonlocal started
            started = True
            await asyncio.sleep(10)

        if create_mode == "eager":
            task = await eager_create_task(coro())
            assert started, "eager_create_task should have started the task"
        else:
            task = asyncio.create_task(coro())
            assert not started, "plain create_task should NOT have started the task yet"

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    async def test_dispatch_order(self, create_mode):
        """eager preserves critic-before-actor dispatch order; plain reverses it."""
        order: list[str] = []

        async def critic():
            order.append("critic")
            await asyncio.sleep(0.1)

        async def actor():
            order.append("actor")
            await asyncio.sleep(0.1)

        if create_mode == "eager":
            critic_task = await eager_create_task(critic())
        else:
            critic_task = asyncio.create_task(critic())

        await actor()
        await critic_task

        if create_mode == "eager":
            assert order == ["critic", "actor"]
        else:
            assert order == ["actor", "critic"]

    async def test_exception_propagates(self, create_mode):
        async def failing():
            raise ValueError("boom")

        if create_mode == "eager":
            task = await eager_create_task(failing())
        else:
            task = asyncio.create_task(failing())

        with pytest.raises(ValueError, match="boom"):
            await task

    async def test_result_available(self, create_mode):
        async def compute():
            return {"key": "value"}

        if create_mode == "eager":
            task = await eager_create_task(compute())
        else:
            task = asyncio.create_task(compute())

        assert await task == {"key": "value"}


# ---- get_async_loop ----


class TestGetAsyncLoopSingleton:
    def test_concurrent_first_callers_share_one_loop(self, monkeypatch):
        """Two threads racing the first call must construct exactly one loop; a
        primitive bound to a losing loop later raises "bound to a different event loop"."""
        constructed = []
        real_init = async_utils.AsyncLoopThread.__init__

        def slow_init(self):
            constructed.append(self)
            time.sleep(0.2)  # hold the check-then-act window open
            real_init(self)

        monkeypatch.setattr(async_utils.AsyncLoopThread, "__init__", slow_init)
        monkeypatch.setattr(async_utils, "async_loop", None)

        barrier = threading.Barrier(2)
        results = []

        def call():
            barrier.wait()
            results.append(async_utils.get_async_loop())

        threads = [threading.Thread(target=call) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(constructed) == 1
        assert results[0] is results[1]


# ---- AsyncioGatherUtils ----

_ERR1 = RuntimeError("boom")
_ERR2 = ValueError("kaboom")


class TestAsyncioGatherUtilsHasError:
    def test_no_errors(self):
        assert AsyncioGatherUtils.has_error([1, "ok", None]) is False

    def test_empty_list(self):
        assert AsyncioGatherUtils.has_error([]) is False

    def test_single_exception(self):
        assert AsyncioGatherUtils.has_error([_ERR1]) is True

    def test_exception_among_successes(self):
        assert AsyncioGatherUtils.has_error(["ok", _ERR1, 42]) is True

    def test_multiple_exceptions(self):
        assert AsyncioGatherUtils.has_error([_ERR1, _ERR2]) is True

    def test_base_exception_detected(self):
        assert AsyncioGatherUtils.has_error([KeyboardInterrupt()]) is True

    def test_exception_subclass_detected(self):
        assert AsyncioGatherUtils.has_error([OSError("disk")]) is True


class TestAsyncioGatherUtilsLogError:
    def test_logs_nothing_on_all_success(self, caplog):
        with caplog.at_level(logging.WARNING):
            AsyncioGatherUtils.log_error(["ok", 42], debug_name="test_op")

        assert not any("test_op" in r.message for r in caplog.records)

    def test_logs_nothing_on_empty(self, caplog):
        with caplog.at_level(logging.WARNING):
            AsyncioGatherUtils.log_error([], debug_name="test_op")

        assert len(caplog.records) == 0

    def test_logs_single_error_with_index(self, caplog):
        with caplog.at_level(logging.WARNING):
            AsyncioGatherUtils.log_error(["ok", _ERR1], debug_name="test_op")

        error_records = [r for r in caplog.records if "test_op" in r.message]
        assert len(error_records) == 1
        assert "index=1" in error_records[0].message
        assert error_records[0].exc_info is not None

    def test_logs_multiple_errors_with_correct_indices(self, caplog):
        with caplog.at_level(logging.WARNING):
            AsyncioGatherUtils.log_error([_ERR1, "ok", _ERR2], debug_name="my_gather")

        error_records = [r for r in caplog.records if "my_gather" in r.message]
        assert len(error_records) == 2
        assert "index=0" in error_records[0].message
        assert "index=2" in error_records[1].message

    def test_a_caller_can_name_each_failure_itself(self, caplog):
        """A cell of a server means more to whoever reads the log than the index it happened to gather at."""
        with caplog.at_level(logging.WARNING):
            AsyncioGatherUtils.log_error([_ERR1, "ok"], describe_failure=lambda index: f"cell-{index} refused")

        assert [r.message for r in caplog.records] == ["cell-0 refused"]

    def test_a_caller_can_choose_the_level_it_is_logged_at(self, caplog):
        """A failure that is about to be raised is an error, while a gather that carries on is a warning."""
        with caplog.at_level(logging.ERROR):
            AsyncioGatherUtils.log_error([_ERR1], debug_name="test_op", log=logging.getLogger("x").error)

        assert [r.levelno for r in caplog.records] == [logging.ERROR]

    def test_logs_include_debug_name(self, caplog):
        with caplog.at_level(logging.WARNING):
            AsyncioGatherUtils.log_error([_ERR1], debug_name="refresh_cells#coop")

        assert any("refresh_cells#coop" in r.message for r in caplog.records)

    def test_logs_exc_info_is_the_exception(self, caplog):
        err = TypeError("specific")
        with caplog.at_level(logging.WARNING):
            AsyncioGatherUtils.log_error([err], debug_name="op")

        record = [r for r in caplog.records if "op" in r.message][0]
        assert record.exc_info[1] is err


# ---- AsyncLoopThread.submit / wait_futures ----


@pytest.fixture
def loop_thread():
    thread = AsyncLoopThread()
    yield thread
    thread.loop.call_soon_threadsafe(thread.loop.stop)


class TestSubmit:
    def test_submit_returns_before_the_coroutine_finishes(self, loop_thread):
        """Non-blocking dispatch is the whole point: the caller must get control back."""
        release = threading.Event()

        async def blocked():
            await asyncio.get_running_loop().run_in_executor(None, release.wait)
            return "done"

        future = loop_thread.submit(blocked())
        assert not future.done()

        release.set()
        assert future.result(timeout=10) == "done"

    def test_run_blocks_until_the_result_is_available(self, loop_thread):
        """``run`` is the blocking sibling used by the synchronous ray actor shells."""

        async def compute():
            await asyncio.sleep(0)
            return 7

        assert loop_thread.run(compute()) == 7

    def test_exceptions_surface_at_the_collection_point(self, loop_thread):
        """A failed request must not disappear into the background loop."""

        async def failing():
            raise ValueError("boom")

        future = loop_thread.submit(failing())

        with pytest.raises(ValueError, match="boom"):
            future.result(timeout=10)

    def test_run_propagates_the_coroutine_exception(self, loop_thread):
        """``run`` blocks on the future, so a failure must land on the synchronous caller."""

        async def failing():
            raise ValueError("boom")

        with pytest.raises(ValueError, match="boom"):
            loop_thread.run(failing())

    def test_cancelling_submitted_future_cancels_the_coroutine(self, loop_thread):
        """Dropping a fired request must stop the background work, not orphan it on the loop."""
        started = threading.Event()
        cancelled = threading.Event()

        async def blocked():
            started.set()
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                cancelled.set()
                raise

        future = loop_thread.submit(blocked())
        assert started.wait(timeout=10)

        assert future.cancel()
        assert cancelled.wait(timeout=10)
        assert future.cancelled()

    def test_submitting_from_inside_the_loop_thread_is_refused(self, loop_thread):
        """Blocking on that future would freeze the very loop that must resolve it."""

        async def submit_from_the_loop():
            with pytest.raises(AssertionError, match="deadlock"):
                loop_thread.submit(asyncio.sleep(0))

        loop_thread.run(submit_from_the_loop())

    def test_a_fan_out_larger_than_any_thread_pool_still_all_lands(self, loop_thread):
        """This is why the dispatch is a loop and not a thread pool."""
        arrived = threading.Semaphore(0)
        release = threading.Event()

        async def blocked():
            arrived.release()
            await asyncio.get_running_loop().run_in_executor(_UNBOUNDED_POOL, release.wait)
            return "ok"

        futures = [loop_thread.submit(blocked()) for _ in range(200)]
        for _ in range(200):
            assert arrived.acquire(timeout=30)

        release.set()
        assert [f.result(timeout=30) for f in futures] == ["ok"] * 200


_UNBOUNDED_POOL = concurrent.futures.ThreadPoolExecutor(max_workers=256)


class TestFireThenRendezvous:
    """The blocking endpoints need every engine asked before the caller joins."""

    def test_every_request_is_on_the_wire_before_the_caller_joins_the_collective(self, loop_thread):
        num_engines = 32
        barrier = threading.Barrier(num_engines + 1)

        async def engine_call(engine_index: int):
            await asyncio.get_running_loop().run_in_executor(_UNBOUNDED_POOL, barrier.wait)
            return engine_index

        futures = [loop_thread.submit(engine_call(i)) for i in range(num_engines)]

        barrier.wait(timeout=30)

        assert async_utils.wait_futures(futures) == list(range(num_engines))

    def test_collecting_before_firing_the_rest_deadlocks(self, loop_thread):
        """A caller that blocks on the first response never sends the second."""
        barrier = threading.Barrier(2)

        async def engine_call(engine_index: int):
            await asyncio.get_running_loop().run_in_executor(_UNBOUNDED_POOL, barrier.wait, 1.0)
            return engine_index

        first = loop_thread.submit(engine_call(0))

        with pytest.raises(concurrent.futures.TimeoutError):
            first.result(timeout=0.5)

        with pytest.raises(threading.BrokenBarrierError):
            first.result(timeout=10)


async def _failing(message: str):
    raise ValueError(message)


class TestWaitFutures:
    def test_it_preserves_the_submission_order(self, loop_thread):
        """Results are positional: caller i's result must stay at index i."""

        async def slow_first(delay: float, value: int):
            await asyncio.sleep(delay)
            return value

        futures = [loop_thread.submit(slow_first(0.05, 1)), loop_thread.submit(slow_first(0.0, 2))]

        assert async_utils.wait_futures(futures) == [1, 2]

    def test_it_drains_every_future_before_raising(self, loop_thread):
        """Bailing early leaves requests running against engines the caller considers done."""
        finished: list[int] = []

        async def failing():
            raise ValueError("boom")

        async def slow_success(index: int):
            await asyncio.sleep(0.1)
            finished.append(index)
            return index

        futures = [loop_thread.submit(failing()), loop_thread.submit(slow_success(1))]

        with pytest.raises(ValueError, match="boom"):
            async_utils.wait_futures(futures)

        assert finished == [1]

    def test_it_raises_the_first_error_in_submission_order(self, loop_thread):
        """A stable error keeps failures reproducible when several engines fail."""

        async def failing(message: str, delay: float):
            await asyncio.sleep(delay)
            raise ValueError(message)

        futures = [loop_thread.submit(failing("second", 0.1)), loop_thread.submit(failing("first", 0.0))]

        with pytest.raises(ValueError, match="second"):
            async_utils.wait_futures(futures)

    def test_an_empty_fan_out_is_not_an_error(self):
        """A group with no live engines must not blow up the weight update."""
        assert async_utils.wait_futures([]) == []

    def test_every_failure_is_logged_not_just_the_one_that_is_raised(self, caplog):
        """Only the first error propagates, so the others are only ever seen in the log."""
        futures = [async_utils.submit(_failing("first")), async_utils.submit(_failing("second"))]

        with caplog.at_level(logging.WARNING), pytest.raises(ValueError, match="first"):
            async_utils.wait_futures(futures)

        assert [record.message for record in caplog.records if "wait_futures" in record.message] == [
            "wait_futures index=0 failed",
            "wait_futures index=1 failed",
        ]

    def test_each_wait_future_failure_logs_its_exception_info(self, caplog):
        """The attached exception is the only detail available for failures that never propagate."""
        futures = [async_utils.submit(_failing("first")), async_utils.submit(_failing("second"))]

        with caplog.at_level(logging.WARNING), pytest.raises(ValueError, match="first"):
            async_utils.wait_futures(futures)

        records = [record for record in caplog.records if "wait_futures" in record.message]
        assert [str(record.exc_info[1]) for record in records] == ["first", "second"]

    def test_an_interrupt_is_not_held_back_by_the_remaining_futures(self):
        """One Ctrl-C must kill a hung weight update, not queue behind a silent engine."""
        touched: list[str] = []

        class _Interrupted(concurrent.futures.Future):
            def result(self, timeout=None):
                raise KeyboardInterrupt

        class _NeverFinishes(concurrent.futures.Future):
            def result(self, timeout=None):
                touched.append("second")
                raise AssertionError("the interrupt should have propagated before this")

        with pytest.raises(KeyboardInterrupt):
            async_utils.wait_futures([_Interrupted(), _NeverFinishes()])

        assert touched == []

    def test_a_module_level_submit_reaches_the_shared_background_loop(self):
        """Production fires through the module-level facade, not through a hand-built loop thread."""

        async def record():
            return threading.get_ident()

        idents = async_utils.wait_futures([async_utils.submit(record()) for _ in range(50)])

        assert len(set(idents)) == 1, "every request must run on the one background loop"
        assert threading.get_ident() not in idents, "the caller thread must stay free to enter the collective"


@pytest.mark.asyncio
class TestWaitCancellingPendingOnFirstCompletion:
    async def test_callback_runs_before_pending_tasks_are_cancelled(self) -> None:
        """The first-completion callback runs once before a pending follower observes cancellation."""
        follower_started = asyncio.Event()
        leader_release = asyncio.Event()
        events: list[str] = []

        async def leader() -> None:
            await leader_release.wait()

        async def follower() -> None:
            follower_started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                events.append("follower cancelled")
                raise

        leader_task: asyncio.Task[None] = asyncio.create_task(leader())
        follower_task: asyncio.Task[None] = asyncio.create_task(follower())
        await follower_started.wait()

        def on_first_completion() -> None:
            assert follower_task.cancelling() == 0
            events.append("callback")

        leader_release.set()
        await wait_cancelling_pending_on_first_completion(
            [leader_task, follower_task], on_first_completion=on_first_completion
        )

        assert events == ["callback", "follower cancelled"]

    async def test_the_first_task_to_return_cancels_the_rest(self):
        """The leader owns the length of a multi policy run, and its followers loop until it is over."""
        cancelled = False

        async def leader():
            await asyncio.sleep(0.01)

        async def follower():
            nonlocal cancelled
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                cancelled = True
                raise

        await wait_cancelling_pending_on_first_completion(
            [asyncio.create_task(leader()), asyncio.create_task(follower())]
        )

        assert cancelled

    async def test_the_failure_reaches_the_caller(self):
        """A member that raises must fail the whole fan-out instead of being swallowed."""

        async def failing():
            raise ValueError("boom")

        async def slow():
            await asyncio.sleep(30)

        with pytest.raises(ValueError, match="boom"):
            await wait_cancelling_pending_on_first_completion(
                [asyncio.create_task(failing()), asyncio.create_task(slow())]
            )

    async def test_a_failure_cancels_the_members_that_are_still_running(self):
        """A survivor left running would keep working for a run that is already dead."""
        cancelled = asyncio.Event()

        async def failing():
            await asyncio.sleep(0.01)
            raise ValueError("boom")

        async def slow():
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                cancelled.set()
                raise

        with pytest.raises(ValueError, match="boom"):
            await wait_cancelling_pending_on_first_completion(
                [asyncio.create_task(failing()), asyncio.create_task(slow())]
            )

        assert cancelled.is_set()

    async def test_two_members_failing_at_once_report_the_first_one_and_log_the_rest(self, caplog):
        """Which failure surfaced used to depend on set iteration order, and the other root cause vanished."""

        async def failing(message: str):
            raise ValueError(message)

        with caplog.at_level(logging.ERROR):
            with pytest.raises(ValueError, match="first"):
                await wait_cancelling_pending_on_first_completion(
                    [asyncio.create_task(failing("first")), asyncio.create_task(failing("second"))]
                )

        assert len([record for record in caplog.records if record.getMessage() == "task failed"]) == 2

    async def test_a_member_that_fails_while_being_cancelled_is_not_lost(self):
        """Cleanup that raises is the second root cause of a run that is already failing."""

        async def failing():
            await asyncio.sleep(0.01)
            raise ValueError("boom")

        async def slow():
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                raise RuntimeError("cleanup exploded") from None

        with pytest.raises(ValueError, match="boom"):
            await wait_cancelling_pending_on_first_completion(
                [asyncio.create_task(failing()), asyncio.create_task(slow())]
            )

    async def test_primary_failure_precedes_a_cleanup_failure_from_an_earlier_task(self):
        """Cancellation cleanup is attached without masking the failure that ended the run."""

        async def cleanup_failure():
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                raise RuntimeError("cleanup exploded") from None

        async def primary_failure():
            await asyncio.sleep(0.01)
            raise ValueError("training failed")

        with pytest.raises(ValueError, match="training failed") as exc_info:
            await wait_cancelling_pending_on_first_completion(
                [asyncio.create_task(cleanup_failure()), asyncio.create_task(primary_failure())]
            )

        assert any("RuntimeError: cleanup exploded" in note for note in exc_info.value.__notes__)

    async def test_the_cancelled_members_are_awaited_before_the_error_is_raised(self):
        """Raising before the cleanup lands would let a half-cancelled task outlive the caller."""
        cleaned_up = False

        async def failing():
            raise ValueError("boom")

        async def slow():
            nonlocal cleaned_up
            try:
                await asyncio.sleep(30)
            finally:
                await asyncio.sleep(0)
                cleaned_up = True

        with pytest.raises(ValueError, match="boom"):
            await wait_cancelling_pending_on_first_completion(
                [asyncio.create_task(failing()), asyncio.create_task(slow())]
            )

        assert cleaned_up


class TestGatherAndRaiseFirst:
    async def test_it_answers_every_result_when_nothing_fails(self):
        """Callers use the results, so the happy path has to hand back what a plain gather would."""

        async def answer(value: int) -> int:
            return value

        assert await async_utils.gather_and_raise_first([answer(1), answer(2)]) == [1, 2]

    async def test_it_logs_a_failure_and_raises_it(self, caplog):
        """A caller that describes its failures wants them named, and still wants the error to reach it."""
        with caplog.at_level(logging.ERROR):
            with pytest.raises(ValueError, match="only one"):
                await async_utils.gather_and_raise_first(
                    [_failing("only one")], describe_failure=lambda index: f"awaitable {index} failed"
                )

        assert "awaitable 0 failed" in caplog.text

    async def test_it_logs_every_failure_before_raising_the_first(self, caplog):
        """The point of gathering is to see the whole set of sick peers, not whichever one finished first."""

        async def answer() -> int:
            return 0

        with caplog.at_level(logging.ERROR):
            with pytest.raises(ValueError, match="first"):
                await async_utils.gather_and_raise_first(
                    [_failing("first"), answer(), _failing("second")],
                    describe_failure=lambda index: f"awaitable {index} failed",
                )

        assert "awaitable 0 failed" in caplog.text and "awaitable 2 failed" in caplog.text
        assert "awaitable 1 failed" not in caplog.text

    async def test_it_says_nothing_when_no_description_is_given(self, caplog):
        """A caller that logs its own failures would otherwise have every one of them reported twice."""
        with caplog.at_level(logging.ERROR):
            with pytest.raises(ValueError, match="quiet"):
                await async_utils.gather_and_raise_first([_failing("quiet")])

        assert caplog.text == ""


class TestGetAsyncLoop:
    def test_threads_arriving_together_share_one_loop(self, monkeypatch):
        """A second loop would strand whatever already awaits on the first, which no caller can recover from."""
        monkeypatch.setattr(async_utils, "async_loop", None)
        built: list[object] = []

        class SlowToBuild:
            def __init__(self):
                time.sleep(0.05)
                built.append(self)

        monkeypatch.setattr(async_utils, "AsyncLoopThread", SlowToBuild)

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            loops = [future.result() for future in [pool.submit(async_utils.get_async_loop) for _ in range(8)]]

        assert len(built) == 1
        assert all(loop is built[0] for loop in loops)

    def test_a_later_caller_is_answered_from_the_loop_already_built(self, monkeypatch):
        """The guard must not rebuild the loop once one exists, nor pay a lock on every rollout call."""
        monkeypatch.setattr(async_utils, "async_loop", None)
        monkeypatch.setattr(async_utils, "AsyncLoopThread", lambda: object())

        first = async_utils.get_async_loop()

        assert async_utils.get_async_loop() is first


class TestDisposer:
    async def test_everything_added_is_released_in_reverse(self):
        """The later object was built on the earlier one, so releasing it first is the only safe order."""
        events: list[str] = []

        class Engine:
            def __init__(self, name: str) -> None:
                self.name = name

            async def dispose(self) -> None:
                events.append(self.name)

        def close_reader() -> None:
            events.append("reader")

        async def close_writer() -> None:
            events.append("writer")

        async with Disposer() as disposer:
            disposer.add(Engine("first"), Engine("second"))
            disposer.add(close_reader)
            disposer.add(close_writer)

        assert events == ["writer", "reader", "second", "first"]

    async def test_a_partial_is_awaited_like_the_coroutine_function_it_wraps(self):
        """A teardown that needs an argument arrives as a partial, and dropping its await would skip it."""
        released: list[object] = []

        async def shutdown(handle: object) -> None:
            released.append(handle)

        handle = object()

        async with Disposer() as disposer:
            disposer.add(partial(shutdown, handle))

        assert released == [handle]

    async def test_everything_added_is_released_when_the_body_raises(self):
        """The exit path nobody wrote code for is the one that used to leave the whole run behind."""
        events: list[str] = []

        with pytest.raises(ValueError, match="training failed"):
            async with Disposer() as disposer:
                disposer.add(partial(events.append, "released"))
                raise ValueError("training failed")

        assert events == ["released"]

    async def test_an_async_exit_teardown_is_awaited_with_the_outcome(self):
        """An async exit teardown that is not awaited never runs and never sees the outcome."""
        outcomes: list[bool] = []

        async def close(succeeded: bool) -> None:
            outcomes.append(succeeded)

        async with Disposer() as disposer:
            disposer.add_exit(close)
        with pytest.raises(ValueError):
            async with Disposer() as disposer:
                disposer.add_exit(close)
                raise ValueError("training failed")

        assert outcomes == [True, False]

    def test_a_value_that_can_neither_dispose_nor_be_called_is_refused(self):
        """Registering one silently would leave the object it stands for released by nobody."""
        with pytest.raises(AssertionError):
            Disposer().add(object())

    async def test_an_object_that_was_never_created_is_skipped(self):
        """A driver whose critic is optional registers both models in one call instead of guarding one."""
        events: list[str] = []

        async def close_actor() -> None:
            events.append("actor")

        async with Disposer() as disposer:
            disposer.add(None, close_actor)

        assert events == ["actor"]


class TestWithDisposer:
    async def test_what_the_body_registered_is_released_once_it_returns(self):
        """The entry point owns the disposer so no driver has to remember to close one."""
        events: list[str] = []

        async def body(label: str, *, disposer: Disposer, suffix: str) -> str:
            async def release_engine() -> None:
                events.append("engine")

            disposer.add(partial(events.append, "tracking"), release_engine)
            events.append("body")
            return label + suffix

        assert await with_disposer(body, "driver", suffix="!") == "driver!"
        assert events == ["body", "engine", "tracking"]

    async def test_what_the_body_registered_is_released_when_the_body_raises(self):
        """The exit path nobody wrote code for is the one that used to leave the whole run behind."""
        events: list[str] = []

        async def body(*, disposer: Disposer) -> None:
            disposer.add(partial(events.append, "released"))
            raise ValueError("training failed")

        with pytest.raises(ValueError, match="training failed"):
            await with_disposer(body)

        assert events == ["released"]


class TestMaybeAwait:
    async def test_a_plain_result_is_handed_back_as_it_is(self):
        """An out-of-tree hook written against the older contract returns None, and awaiting it would raise."""
        assert await maybe_await(None) is None

    async def test_an_awaitable_result_is_awaited(self):
        """The in-tree hooks are coroutines, and their teardown must still finish before the caller moves on."""
        finished = False

        async def dispose():
            nonlocal finished
            finished = True
            return "done"

        assert await maybe_await(dispose()) == "done"
        assert finished


class _ErrorWithoutAddNote(Exception):
    def __getattribute__(self, name: str):
        if name == "add_note":
            raise AttributeError(name)
        return super().__getattribute__(name)


class TestKeepingASecondaryFailureWhereNotesDoNotExist:
    def test_a_secondary_failure_is_logged_when_the_primary_cannot_carry_notes(self, caplog):
        """On 3.10 the annotation raised AttributeError from the error path and replaced the failure it described."""
        primary = _ErrorWithoutAddNote("training failed")

        with caplog.at_level(logging.ERROR):
            async_utils._exception_add_note_or_log(primary, "RuntimeError: cleanup")

        assert "RuntimeError: cleanup" in caplog.text

    def test_a_primary_that_can_carry_notes_is_annotated_rather_than_logged(self, caplog):
        """On 3.11 and later the note travels with the exception, which is where a caller reads it."""
        primary = ValueError("training failed")

        with caplog.at_level(logging.ERROR):
            async_utils._exception_add_note_or_log(primary, "RuntimeError: cleanup")

        assert any("RuntimeError: cleanup" in note for note in primary.__notes__)
        assert caplog.text == ""

    async def test_the_primary_failure_still_reaches_the_caller_unreplaced(self, caplog):
        """Annotating the failure must never be able to become the failure the run reports."""

        async def cleanup_failure():
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                raise RuntimeError("cleanup exploded") from None

        async def primary_failure():
            await asyncio.sleep(0.01)
            raise _ErrorWithoutAddNote("training failed")

        with caplog.at_level(logging.ERROR):
            with pytest.raises(_ErrorWithoutAddNote, match="training failed"):
                await wait_cancelling_pending_on_first_completion(
                    [asyncio.create_task(cleanup_failure()), asyncio.create_task(primary_failure())]
                )

        assert "Additional task failure while cancelling peers" in caplog.text
        assert "RuntimeError: cleanup exploded" in caplog.text


class TestCancellableTasks:
    async def test_results_follow_input_order_and_completed_calls_survive_later_cancellation(self) -> None:
        """Completed RPC batches retain their results when later batches are cancelled."""
        calls = async_utils.CancellableTasks()
        first = asyncio.get_running_loop().create_future()
        second = asyncio.get_running_loop().create_future()
        task = asyncio.create_task(calls.gather([first, second], timeout=None))
        second.set_result("second")
        first.set_result("first")

        assert await task == ["first", "second"]
        calls.cancel()
        assert first.result() == "first"
        assert second.result() == "second"
        assert await calls.gather([], timeout=None) == []

    async def test_worker_failure_cancels_siblings_and_preserves_the_original_error(self) -> None:
        """One failed RPC cannot leave sibling futures pending after its batch exits."""
        calls = async_utils.CancellableTasks()
        failed = asyncio.get_running_loop().create_future()
        pending = asyncio.get_running_loop().create_future()
        error = RuntimeError("worker failed")
        failed.set_exception(error)

        with pytest.raises(RuntimeError) as caught:
            await calls.gather([failed, pending], timeout=None)

        assert caught.value is error
        assert pending.cancelled()

    async def test_caller_cancellation_during_cleanup_takes_precedence_over_worker_failure(self) -> None:
        cleaning = asyncio.Event()
        release = asyncio.Event()
        failed = asyncio.get_running_loop().create_future()

        async def peer():
            try:
                failed.set_exception(RuntimeError("worker failed"))
                await asyncio.Event().wait()
            finally:
                cleaning.set()
                await release.wait()

        async with asyncio.timeout(2):
            task = asyncio.create_task(peer())
            batch = asyncio.create_task(async_utils.CancellableTasks().gather([task, failed], timeout=None))
            await cleaning.wait()
            batch.cancel("caller cancelled")
            await asyncio.sleep(0)
            assert not batch.done()
            release.set()
            with pytest.raises(asyncio.CancelledError, match="caller cancelled"):
                await batch
            assert task.cancelled()

    async def test_repeated_cancellation_reaches_every_concurrent_batch_and_allows_later_calls(self) -> None:
        """Cancelling a cell drains all current batches without poisoning subsequent task registration."""
        calls = async_utils.CancellableTasks()
        pending = [asyncio.get_running_loop().create_future() for _ in range(2)]
        batches = [asyncio.create_task(calls.gather([future], timeout=None)) for future in pending]
        await asyncio.sleep(0)

        calls.cancel()
        calls.cancel()
        outcomes = await asyncio.wait_for(asyncio.gather(*batches, return_exceptions=True), timeout=1)

        assert all(isinstance(outcome, asyncio.CancelledError) for outcome in outcomes)
        assert all(future.cancelled() for future in pending)
        later = asyncio.get_running_loop().create_future()
        later.set_result("new batch")
        assert await calls.gather([later], timeout=None) == ["new batch"]

    async def test_zero_timeout_does_not_start_an_rpc(self) -> None:
        started = False

        async def submit():
            nonlocal started
            started = True

        with pytest.raises(TimeoutError):
            await async_utils.CancellableTasks().gather([submit()], timeout=0)
        assert not started

    async def test_previously_cancelled_task_is_cancelled_again_on_peer_failure(self) -> None:
        running = asyncio.Event()

        async def retry():
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                running.set()
            await asyncio.Event().wait()

        task = asyncio.create_task(retry())
        await asyncio.sleep(0)
        task.cancel()
        async with asyncio.timeout(2):
            await running.wait()
            failure = asyncio.get_running_loop().create_future()
            failure.set_exception(RuntimeError("peer failed"))
            with pytest.raises(RuntimeError, match="peer failed"):
                await async_utils.CancellableTasks().gather([task, failure], timeout=None)
        assert task.cancelled()

    async def test_timeout_bounds_a_stalled_teardown(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls = async_utils.CancellableTasks()
        monkeypatch.setattr(calls, "_CLEANUP_TIMEOUT", 0.05)
        teardown = asyncio.Event()

        async def hang():
            try:
                await asyncio.Event().wait()
            finally:
                teardown.set()
                await asyncio.Event().wait()

        task = asyncio.create_task(hang())
        async with asyncio.timeout(2):
            with pytest.raises(TimeoutError):
                await calls.gather([task], timeout=0.05)
        assert teardown.is_set()
        assert task.cancelled()

    async def test_a_second_cancel_reaches_an_rpc_that_handled_the_first(self):
        calls = async_utils.CancellableTasks()
        started = asyncio.Event()
        interrupted = asyncio.Event()

        async def rpc():
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                interrupted.set()
                await asyncio.Event().wait()

        async with asyncio.timeout(2):
            batch = asyncio.create_task(calls.gather([rpc()], timeout=None))
            await started.wait()
            calls.cancel()
            await interrupted.wait()
            calls.cancel()
            with pytest.raises(asyncio.CancelledError):
                await batch

    async def test_timeout_cancels_every_submitted_future(self) -> None:
        """A timed-out RPC batch releases all submitted work before reporting its timeout."""
        calls = async_utils.CancellableTasks()
        pending = [asyncio.get_running_loop().create_future() for _ in range(2)]

        with pytest.raises(TimeoutError):
            await calls.gather(pending, timeout=0)

        assert all(future.cancelled() for future in pending)


class TestDynamicLimitSemaphore:
    async def test_shrinking_the_limit_waits_for_existing_holders_before_admitting_more(self) -> None:
        """Scale-down preserves in-flight work and blocks new work until the observed limit permits it."""
        limit = [2]
        semaphore = async_utils.DynamicLimitSemaphore(lambda: limit[0])
        await semaphore.__aenter__()
        await semaphore.__aenter__()
        limit[0] = 1
        waiter = asyncio.create_task(semaphore.__aenter__())
        await asyncio.sleep(0)
        assert not waiter.done()

        await semaphore.__aexit__(None, None, None)
        await asyncio.sleep(0)
        assert not waiter.done()
        await semaphore.__aexit__(None, None, None)

        assert await asyncio.wait_for(waiter, timeout=1) is semaphore
        await semaphore.__aexit__(None, None, None)

    async def test_cancelling_a_waiter_does_not_consume_capacity(self) -> None:
        """A cancelled generation request cannot reduce the capacity available to future requests."""
        semaphore = async_utils.DynamicLimitSemaphore(lambda: 1)
        async with semaphore:
            waiter = asyncio.create_task(semaphore.__aenter__())
            await asyncio.sleep(0)
            waiter.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiter

        assert await asyncio.wait_for(semaphore.__aenter__(), timeout=1) is semaphore
        await semaphore.__aexit__(None, None, None)

    async def test_growing_the_limit_admits_new_work_before_existing_work_finishes(self) -> None:
        """Scale-up is read at acquisition rather than retaining the construction-time capacity."""
        limit = [1]
        semaphore = async_utils.DynamicLimitSemaphore(lambda: limit[0])
        async with semaphore:
            limit[0] = 2
            assert await asyncio.wait_for(semaphore.__aenter__(), timeout=1) is semaphore
            await semaphore.__aexit__(None, None, None)

    async def test_a_failed_holder_returns_its_capacity(self) -> None:
        """A generation error cannot leak the only slot and deadlock the next request."""
        semaphore = async_utils.DynamicLimitSemaphore(lambda: 1)
        with pytest.raises(RuntimeError, match="generation failed"):
            async with semaphore:
                raise RuntimeError("generation failed")

        assert await asyncio.wait_for(semaphore.__aenter__(), timeout=1) is semaphore
        await semaphore.__aexit__(None, None, None)
