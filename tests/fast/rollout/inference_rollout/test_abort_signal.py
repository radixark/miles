import asyncio
from contextlib import asynccontextmanager

import pytest
from tests.fast.rollout.inference_rollout.conftest import make_state
from tests.fast.rollout.test_sglang_rollout import _make_generate_args

from miles.rollout.base_types import GenerateFnInput, GenerateFnOutput
from miles.rollout.inference_rollout.inference_rollout_common import SampleAborted, generate_and_rm_group, run_sample
from miles.utils.types import Sample


class _Blocked:
    """A generate function that never returns, says when it has started, and can take a while to clean up."""

    def __init__(self, cleanup: asyncio.Event | None = None) -> None:
        self.started = asyncio.Event()
        self.cleanup = cleanup

    async def __call__(self, input: GenerateFnInput) -> GenerateFnOutput:
        self.started.set()
        try:
            await asyncio.Event().wait()
        finally:
            if self.cleanup is not None:
                await self.cleanup.wait()
        raise AssertionError("unreachable")


@asynccontextmanager
async def _cancelled_on_abort(state, sample, evaluation):
    async with state.cancel_on_abort():
        yield


def _state(generate: _Blocked, *, scoped: bool):
    state = make_state(generate, args=_make_generate_args())
    state.sample_context = _cancelled_on_abort if scoped else None
    return state


class TestAbortSignal:
    async def test_wait_aborted_returns_once_the_rollout_aborts(self):
        state = _state(_Blocked(), scoped=False)
        waiter = asyncio.create_task(state.wait_aborted())
        await asyncio.sleep(0)
        assert not waiter.done()

        state.aborted = True

        await asyncio.wait_for(waiter, timeout=1)
        assert state.aborted

    async def test_a_reset_clears_the_abort(self):
        state = _state(_Blocked(), scoped=False)
        state.aborted = True

        state.reset()

        assert not state.aborted

    async def test_samples_in_the_scope_are_returned_aborted_once_the_rollout_aborts(self):
        generate = _Blocked()
        state = _state(generate, scoped=True)
        samples = [Sample(index=0), Sample(index=1)]
        group = asyncio.create_task(generate_and_rm_group(state, samples, sampling_params={}))
        await generate.started.wait()

        state.aborted = True

        assert await asyncio.wait_for(group, timeout=1) == samples
        assert [sample.status for sample in samples] == [Sample.Status.ABORTED] * 2

    async def test_a_hook_that_raises_sample_aborted_gets_its_sample_returned_aborted(self):
        async def generate(input: GenerateFnInput) -> GenerateFnOutput:
            raise SampleAborted

        sample = Sample(index=0)

        assert await run_sample(_state(generate, scoped=False), sample, sampling_params={}) is sample
        assert sample.status == Sample.Status.ABORTED

    @pytest.mark.parametrize("scoped", [False, True])
    async def test_a_cancellation_from_elsewhere_propagates_after_the_abort_too(self, scoped):
        generate = _Blocked()
        state = _state(generate, scoped=scoped)
        task = asyncio.create_task(run_sample(state, Sample(index=0), sampling_params={}))
        await generate.started.wait()

        state.aborted = True
        task.cancel()

        with pytest.raises(asyncio.CancelledError):
            await task

    async def test_a_cancellation_from_elsewhere_propagates_when_the_abort_lands_during_its_cleanup(self):
        cleanup = asyncio.Event()
        generate = _Blocked(cleanup)
        state = _state(generate, scoped=True)
        task = asyncio.create_task(run_sample(state, Sample(index=0), sampling_params={}))
        await generate.started.wait()

        task.cancel()
        await asyncio.sleep(0)
        state.aborted = True  # the scope now cancels too, while the first cancellation is still unwinding
        await asyncio.sleep(0)
        cleanup.set()

        with pytest.raises(asyncio.CancelledError):
            await task

    async def test_the_scope_stops_cancelling_when_its_code_ends(self):
        state = _state(_Blocked(), scoped=False)

        async with state.cancel_on_abort():
            pass
        state.aborted = True
        await asyncio.sleep(0)
        await asyncio.sleep(0)  # a cancellation would be raised here
