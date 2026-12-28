"""The order in which train.py and train_async.py call a Checkpointer is one contract; a checkpointer is written
against it, not against either loop."""

import asyncio

import pytest
import tests.fast.test_train as sync_harness
import tests.fast.test_train_async as async_harness
import train as train_driver
import train_async as train_async_driver

from miles.utils.async_utils import with_disposer
from miles.utils.function_registry import function_registry

_FACTORY_PATH = "tests.fast.contract_checkpointer"
_NUM_ROLLOUT = 4
_UNPLANNED_SAVE = 0  # a sentinel-like save, not known before the rollout trains
_SCHEDULED_SAVE = 1
_EXPORTS = {2, _NUM_ROLLOUT - 1}

_LOOPS = {
    # the async loop updates every --update-weights-interval rollouts; 2 leaves some rollouts without an update
    "train": (train_driver, sync_harness, {}),
    "train_async": (train_async_driver, async_harness, {"update_weights_interval": 2}),
}


class _RecordingCheckpointer:
    """Saves through save_parts and exports on ``exports``, logging each hook into the loop's own event list."""

    def __init__(self, context, events: list[str], exports: set[int]) -> None:
        self._context = context
        self._events = events
        self._exports = exports

    def save_due(self, rollout_id: int) -> bool:
        return rollout_id in (_UNPLANNED_SAVE, _SCHEDULED_SAVE)

    def scheduled_save_due(self, rollout_id: int) -> bool:
        return rollout_id == _SCHEDULED_SAVE

    def exports_engine_weights(self, rollout_id: int) -> bool:
        return rollout_id in self._exports

    async def after_train(self, rollout_id: int) -> None:
        self._events.append(f"ckpt_after_train:{rollout_id}")
        if self.save_due(rollout_id):
            await self._context.save_parts(rollout_id, False, f"step_{rollout_id}")
        self._events.append(f"ckpt_after_train_done:{rollout_id}")

    async def engine_weights_export_dir(self, rollout_id: int) -> str | None:
        self._events.append(f"ckpt_export_dir:{rollout_id}")
        return f"/ckpt/step_{rollout_id}/weights" if rollout_id in self._exports else None

    async def after_update_weights(self, rollout_id: int) -> None:
        self._events.append(f"ckpt_after_update_weights:{rollout_id}")

    async def close(self, succeeded: bool) -> None:
        self._events.append(f"ckpt_close:{succeeded}")


async def _run(
    monkeypatch: pytest.MonkeyPatch,
    loop: str,
    *,
    events: list[str] | None = None,
    exports: set[int] = _EXPORTS,
    fail_train_at: int | None = None,
    hold_generation_of: int | None = None,
) -> list[str]:
    driver, harness, overrides = _LOOPS[loop]
    events = [] if events is None else events
    args = harness._make_args(num_rollout=_NUM_ROLLOUT, custom_checkpointer_path=_FACTORY_PATH, **overrides)
    components = harness._install_driver_fakes(monkeypatch, args, events)
    if fail_train_at is not None:
        train = components.actor_model.train

        async def train_or_fail(rollout_id, *args, **kwargs):
            if rollout_id == fail_train_at:
                raise RuntimeError("train step failed")
            return await train(rollout_id, *args, **kwargs)

        components.actor_model.train = train_or_fail
    releaser = None
    if hold_generation_of is not None:
        gate = components.rollout_executor.generation_gates[hold_generation_of] = asyncio.Event()
        releaser = asyncio.create_task(_release_when_a_save_starts_or_soon(events, gate, hold_generation_of - 1))

    with function_registry.temporary(
        _FACTORY_PATH, lambda _args, context: _RecordingCheckpointer(context, events, exports)
    ):
        try:
            await with_disposer(driver.train, harness._startup_info(args))
        finally:
            if releaser is not None:
                releaser.cancel()
    return events


async def _release_when_a_save_starts_or_soon(events: list[str], gate: asyncio.Event, rollout_id: int) -> None:
    """A loop that saves with this generation in flight gets it released only after the save started; one that waits
    for it gets it released a few hundred loop turns later."""
    for _ in range(500):
        if f"ckpt_after_train:{rollout_id}" in events:
            break
        await asyncio.sleep(0)
    gate.set()


def _at(events: list[str], event: str) -> int:
    (index,) = [i for i, e in enumerate(events) if e == event]  # each event happens exactly once
    return index


def _updated(events: list[str]) -> set[int]:
    """The rollouts followed by a weight update; the startup update has no rollout."""
    ids = [e.split(":")[1].removesuffix("+export") for e in events if e.startswith("update_weights:")]
    return {int(i) for i in ids if i != "None"}


def _update_at(events: list[str], rollout_id: int) -> int:
    (index,) = [i for i, e in enumerate(events) if e.removesuffix("+export") == f"update_weights:{rollout_id}"]
    return index


@pytest.fixture(params=list(_LOOPS))
def loop(request) -> str:
    return request.param


class TestEveryRollout:
    async def test_after_train_follows_training_and_precedes_the_update(self, monkeypatch, loop):
        events = await _run(monkeypatch, loop)
        for rollout_id in range(_NUM_ROLLOUT):
            assert _at(events, f"actor_train:{rollout_id}") < _at(events, f"ckpt_after_train:{rollout_id}")
            if rollout_id in _updated(events):
                assert _at(events, f"ckpt_after_train_done:{rollout_id}") < _update_at(events, rollout_id)

    async def test_an_update_is_bracketed_by_export_dir_and_after_update_weights(self, monkeypatch, loop):
        # no export on the last rollout, so the sync loop skips its update there
        events = await _run(monkeypatch, loop, exports={2})
        updated = _updated(events)
        assert set(range(_NUM_ROLLOUT)) - updated, "the schedule must leave a rollout without an update"
        for rollout_id in range(_NUM_ROLLOUT):
            if rollout_id not in updated:
                assert f"ckpt_export_dir:{rollout_id}" not in events
                assert f"ckpt_after_update_weights:{rollout_id}" not in events
                continue
            update = _update_at(events, rollout_id)
            assert _at(events, f"ckpt_export_dir:{rollout_id}") < update
            assert update < _at(events, f"ckpt_after_update_weights:{rollout_id}")
            if rollout_id + 1 < _NUM_ROLLOUT:
                assert _at(events, f"ckpt_after_update_weights:{rollout_id}") < _at(
                    events, f"actor_train:{rollout_id + 1}"
                )

    async def test_an_exporting_rollout_is_updated_with_its_export_dir(self, monkeypatch, loop):
        """The last rollout is updated only for the export when the loop's own schedule would skip it."""
        events = await _run(monkeypatch, loop)
        exported = {int(e.split(":")[1].removesuffix("+export")) for e in events if e.endswith("+export")}
        assert exported == _EXPORTS


class TestSaves:
    async def test_save_parts_saves_the_rollout_state_before_the_trainers(self, monkeypatch, loop):
        events = await _run(monkeypatch, loop)
        for rollout_id in (_UNPLANNED_SAVE, _SCHEDULED_SAVE):
            assert (
                _at(events, f"ckpt_after_train:{rollout_id}")
                < _at(events, f"executor_save:{rollout_id}")
                < _at(events, f"actor_save:{rollout_id}")
                < _at(events, f"ckpt_after_train_done:{rollout_id}")
            )

    async def test_no_generation_is_in_flight_while_an_unplanned_save_runs(self, monkeypatch, loop):
        """The rollout state cannot hold an in-flight rollout, so a save waits for a prefetch it did not expect."""
        events = await _run(monkeypatch, loop, hold_generation_of=_UNPLANNED_SAVE + 1)
        for rollout_id in (_UNPLANNED_SAVE, _SCHEDULED_SAVE):
            save = _at(events, f"executor_save:{rollout_id}")
            started = [i for i, e in enumerate(events[:save]) if e.startswith("generate_start:")]
            done = [i for i, e in enumerate(events[:save]) if e.startswith("generate_done:")]
            assert len(started) == len(done), events[:save]

    async def test_a_scheduled_save_holds_back_the_next_rollout(self, monkeypatch, loop):
        events = await _run(monkeypatch, loop)
        assert _at(events, f"ckpt_after_train_done:{_SCHEDULED_SAVE}") < _at(
            events, f"generate_start:{_SCHEDULED_SAVE + 1}"
        )


class TestClose:
    async def test_close_runs_once_after_every_other_hook(self, monkeypatch, loop):
        events = await _run(monkeypatch, loop)
        hooks = [e for e in events if e.startswith("ckpt_")]
        assert hooks[-1] == "ckpt_close:True"
        assert hooks.count("ckpt_close:True") == 1

    async def test_a_failed_run_closes_with_failure_and_no_later_hooks(self, monkeypatch, loop):
        failed_at = _SCHEDULED_SAVE + 1
        events: list[str] = []
        with pytest.raises(RuntimeError, match="train step failed"):
            await _run(monkeypatch, loop, events=events, fail_train_at=failed_at)
        hooks = [e for e in events if e.startswith("ckpt_")]
        assert hooks[-1] == "ckpt_close:False"
        assert not any(e.endswith(f":{failed_at}") for e in hooks), "a rollout that did not train gets no hooks"
