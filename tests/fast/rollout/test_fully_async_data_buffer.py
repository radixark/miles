import logging
import random
from argparse import Namespace

import numpy as np
import pytest

from tests.fast.fixtures.megatron_config_fixtures import encode_megatron_config

from miles.backends.megatron_utils.megatron_config import resolve_megatron_config
from miles.rollout import fully_async_data_buffer
from miles.rollout.fully_async_data_buffer import (
    DataBuffer,
    DataBufferConstructorInput,
    DataBufferInput,
    DefaultMultiDataBuffer,
)


class _RecordingBuffer(DataBuffer):
    """A custom DataBuffer of the kind --custom-async-data-buffer-path-per-model names."""

    def __init__(self, input: DataBufferConstructorInput) -> None:
        self.input = input
        self.metrics_asked_about: list[str | None] = []

    async def put(self, input: DataBufferInput) -> None:
        raise NotImplementedError

    async def get(self, **context) -> DataBufferInput:
        raise NotImplementedError

    def get_metrics(self, trainer_model_id: str | None = None) -> dict[str, float]:
        self.metrics_asked_about.append(trainer_model_id)
        return {"asked": float(len(self.metrics_asked_about))}


def _multi_buffer(monkeypatch: pytest.MonkeyPatch, *, model_ids: list[str]) -> DefaultMultiDataBuffer:
    monkeypatch.setattr(fully_async_data_buffer, "load_function", lambda path: _RecordingBuffer)
    args = _with_megatron_config(
        Namespace(
            custom_async_data_buffer_path_per_model=[f"{one}=recording.Buffer" for one in model_ids],
            megatron_config=encode_megatron_config(*model_ids),
        )
    )
    return DefaultMultiDataBuffer(
        DataBufferConstructorInput(args=args, unused_handler_fn=lambda samples, reason: None)
    )


def _with_megatron_config(args: Namespace) -> Namespace:
    args.use_critic = False
    args.raw_megatron = resolve_megatron_config(args, base_args={})
    return args


def _composed(multi: DefaultMultiDataBuffer, model_id: str) -> _RecordingBuffer:
    return multi._inners[model_id]


class TestTheMetricsOfOnePolicy:
    def test_the_policy_the_drain_asked_about_reaches_the_buffer_it_composes(self, monkeypatch):
        """A buffer that selects by policy saw None and could attribute its metrics to the wrong one."""
        multi = _multi_buffer(monkeypatch, model_ids=["solver", "verifier"])

        multi.get_metrics("solver")

        assert _composed(multi, "solver").metrics_asked_about == ["solver"]

    def test_a_policy_is_never_asked_about_another_one(self, monkeypatch):
        """Each policy keeps its own window counters, and a drain resets the ones it reads."""
        multi = _multi_buffer(monkeypatch, model_ids=["solver", "verifier"])

        multi.get_metrics("solver")
        multi.get_metrics("verifier")

        assert _composed(multi, "solver").metrics_asked_about == ["solver"]
        assert _composed(multi, "verifier").metrics_asked_about == ["verifier"]

    def test_the_metrics_returned_are_the_ones_that_policy_buffer_reported(self, monkeypatch):
        """Forwarding the policy may not cost the caller the numbers it came for."""
        multi = _multi_buffer(monkeypatch, model_ids=["solver", "verifier"])

        assert multi.get_metrics("solver") == {"asked": 1.0}
        assert multi.get_metrics("solver") == {"asked": 2.0}

    def test_a_policy_this_run_does_not_train_is_refused(self, monkeypatch):
        """The composed buffers are one per policy of the run, so any other name selects nothing."""
        multi = _multi_buffer(monkeypatch, model_ids=["solver"])

        with pytest.raises(AssertionError, match="trains no policy of this run"):
            multi.get_metrics("stranger")


from miles.utils.types import Sample


def _make_args() -> Namespace:
    return _with_megatron_config(
        Namespace(
            async_data_buffer_capacity_factor=1.0,
            async_data_buffer_selection="fifo",
            custom_async_data_buffer_path_per_model=None,
            dynamic_sampling_filter_path=None,
            max_weight_staleness=None,
            megatron_config=encode_megatron_config("solver", "verifier"),
            reward_key=None,
            rollout_batch_size=1,
            rollout_seed=0,
            use_output_store=False,
        )
    )


def _make_sample(*, index: int, reward: float, trainer_model_id: str) -> Sample:
    sample = Sample(
        index=index,
        prompt="prompt",
        response="response",
        reward=reward,
        status=Sample.Status.COMPLETED,
    )
    sample.trainer_model_id = trainer_model_id
    return sample


def _ignore_group(group: list[Sample], reason: fully_async_data_buffer.UnusedReason) -> None:
    pass


class TestPerPolicyMetrics:
    async def test_collecting_one_policy_metrics_does_not_reset_another_policy_window(self) -> None:
        """Collecting one policy preserves another policy's resettable raw-reward window."""
        buffer = DefaultMultiDataBuffer(DataBufferConstructorInput(args=_make_args(), unused_handler_fn=_ignore_group))
        group = [
            _make_sample(index=1, reward=1.0, trainer_model_id="solver"),
            _make_sample(index=2, reward=3.0, trainer_model_id="verifier"),
        ]

        await buffer.put(DataBufferInput(prompt_group=group, group=group))

        assert buffer.get_metrics("solver")["rollout/raw_reward"] == 1.0
        assert buffer.get_metrics("verifier")["rollout/raw_reward"] == 3.0
        assert "rollout/raw_reward" not in buffer.get_metrics("verifier")


# ================================ test setup ================================

import asyncio
from dataclasses import dataclass

from miles.rollout.filter_hub.base_types import DynamicFilterOutput
from miles.rollout.fully_async_data_buffer import DefaultDataBuffer, Group, UnusedReason
from miles.rollout.session.errors import FORCING_REFUSED_TURNS_KEY
from miles.utils.types import WeightVersionSpan, WeightVersionsPerCall

GROUP_SIZE = 2


def _make_single_policy_args(**overrides) -> Namespace:
    defaults = dict(
        async_data_buffer_capacity_factor=1000.0,
        async_data_buffer_selection="fifo",
        dynamic_sampling_filter_path=None,
        enable_sample_ownership_checker=False,
        max_weight_staleness=None,
        reward_key=None,
        rollout_batch_size=1,
        rollout_seed=0,
        use_output_store=False,
    )
    defaults.update(overrides)
    return Namespace(**defaults)


def _make_finished_group(
    group_index: int,
    *,
    status: Sample.Status = Sample.Status.COMPLETED,
    weight_version: int | None = None,
    reward: float = 1.0,
    response_length: int = 1,
) -> list[Sample]:
    spans = (
        [WeightVersionSpan(version=str(weight_version), abs_start=0, abs_end=1)] if weight_version is not None else []
    )
    return [
        Sample(
            group_index=group_index,
            index=group_index * 10 + i,
            prompt=f"prompt {group_index}",
            response="ok",
            response_length=response_length,
            reward=reward,
            status=status,
            weight_versions=[WeightVersionsPerCall(spans=list(spans))] if spans else [],
        )
        for i in range(GROUP_SIZE)
    ]


@dataclass
class _BufferUnderTest:
    buffer: DefaultDataBuffer
    unused: list[tuple[list[Sample], UnusedReason]]


def _make_buffer(**overrides) -> _BufferUnderTest:
    unused: list[tuple[list[Sample], UnusedReason]] = []
    buffer = DefaultDataBuffer(
        DataBufferConstructorInput(
            args=_make_single_policy_args(**overrides),
            unused_handler_fn=lambda prompt_group, reason: unused.append((prompt_group, reason)),
        )
    )
    return _BufferUnderTest(buffer=buffer, unused=unused)


async def _put(buffer: DataBuffer, group: Group) -> None:
    await buffer.put(DataBufferInput(prompt_group=group, group=group))


async def _get_one(buffer: DataBuffer, **context) -> DataBufferInput:
    [entry] = await buffer.get(num_groups=1, **context)
    return entry


async def _settle(times: int = 20) -> None:
    for _ in range(times):
        await asyncio.sleep(0)


def _reject_group_1(args, group, **kwargs) -> DynamicFilterOutput:
    keep = group[0].group_index != 1
    return DynamicFilterOutput(keep=keep, reason=None if keep else "rejected")


# =============================== staleness ================================


class TestStalenessFiltering:
    async def test_a_group_exactly_at_the_staleness_limit_is_kept(self) -> None:
        """--max-weight-staleness names the oldest version still worth training on, inclusive."""
        under_test = _make_buffer(max_weight_staleness=2)
        group = _make_finished_group(1, weight_version=8)
        await _put(under_test.buffer, group)

        assert (await _get_one(under_test.buffer, current_version=10)).group is group
        assert under_test.unused == []

    async def test_a_group_one_version_past_the_limit_is_refused(self) -> None:
        """One version beyond the limit is the first group the consumer may not see."""
        under_test = _make_buffer(max_weight_staleness=2)
        stale = _make_finished_group(1, weight_version=7)
        fresh = _make_finished_group(2, weight_version=10)
        await _put(under_test.buffer, stale)
        await _put(under_test.buffer, fresh)

        assert (await _get_one(under_test.buffer, current_version=10)).group is fresh
        assert under_test.unused == [(stale, UnusedReason.STALE)]
        assert under_test.buffer.get_metrics()["rollout/fully_async/stale_groups_filtered"] == 1

    async def test_a_group_dropped_for_staleness_is_left_out_of_the_consumed_staleness_metrics(self) -> None:
        """A recycled group was never consumed, so counting it skews the staleness the trainer trained on."""
        under_test = _make_buffer(max_weight_staleness=2)
        await _put(under_test.buffer, _make_finished_group(1, weight_version=1))
        await _put(under_test.buffer, _make_finished_group(2, weight_version=8))

        assert (await _get_one(under_test.buffer, current_version=10)).group[0].group_index == 2

        metrics = under_test.buffer.get_metrics()
        assert metrics["rollout/fully_async/avg_staleness"] == 2
        assert metrics["rollout/fully_async/max_staleness"] == 2

    async def test_an_unset_max_staleness_keeps_every_group_however_old(self) -> None:
        """The filter is opt-in, and a run without it still wants the staleness it is training on."""
        under_test = _make_buffer(max_weight_staleness=None)
        group = _make_finished_group(1, weight_version=1)
        await _put(under_test.buffer, group)

        assert (await _get_one(under_test.buffer, current_version=1000)).group is group
        assert under_test.buffer.get_metrics()["rollout/fully_async/avg_staleness"] == 999

    async def test_a_group_with_no_weight_version_is_never_counted_as_stale(self) -> None:
        """A group whose generation reported no version has unknown staleness, not zero."""
        under_test = _make_buffer(max_weight_staleness=0)
        group = _make_finished_group(1)
        await _put(under_test.buffer, group)

        assert (await _get_one(under_test.buffer, current_version=5)).group is group
        assert "rollout/fully_async/avg_staleness" not in under_test.buffer.get_metrics()

    async def test_a_stale_group_is_recycled_without_waiting_for_the_consumer_to_reach_it(self) -> None:
        """A buffer filled with stale groups would block the producer while the consumer starves."""
        under_test = _make_buffer(max_weight_staleness=2)
        fresh, stale, later = (
            _make_finished_group(1, weight_version=10),
            _make_finished_group(2, weight_version=1),
            _make_finished_group(3, weight_version=10),
        )
        for group in (fresh, stale, later):
            await _put(under_test.buffer, group)

        assert (await _get_one(under_test.buffer, current_version=10)).group is fresh
        assert under_test.unused == [(stale, UnusedReason.STALE)]

        assert (await _get_one(under_test.buffer, current_version=10)).group is later

    async def test_a_stale_group_at_the_back_frees_a_slot_for_the_producer(self) -> None:
        """A stale group behind the one being consumed still occupies capacity until the get recycles it."""
        under_test = _make_buffer(max_weight_staleness=2, async_data_buffer_capacity_factor=2.0)
        fresh, stale = _make_finished_group(1, weight_version=10), _make_finished_group(2, weight_version=1)
        await _put(under_test.buffer, fresh)
        await _put(under_test.buffer, stale)

        blocked = asyncio.create_task(_put(under_test.buffer, _make_finished_group(3, weight_version=10)))
        await _settle()
        assert not blocked.done()

        assert (await _get_one(under_test.buffer, current_version=10)).group is fresh
        await blocked

        assert under_test.unused == [(stale, UnusedReason.STALE)]
        metrics = under_test.buffer.get_metrics()
        assert metrics["rollout/fully_async/stale_groups_filtered"] == 1
        assert metrics["rollout/fully_async/queue_size"] == 1

    async def test_the_version_of_the_last_get_is_the_clock_of_the_buffered_staleness_metrics(self) -> None:
        """Nothing else tells the buffer which weights the trainer is on when it reports what it holds."""
        under_test = _make_buffer()
        for group_index, weight_version in ((1, 4), (2, 6), (3, 8)):
            await _put(under_test.buffer, _make_finished_group(group_index, weight_version=weight_version))

        await _get_one(under_test.buffer, current_version=10)
        assert under_test.buffer.get_metrics()["rollout/fully_async/buffer_max_staleness"] == 4

        await _get_one(under_test.buffer, current_version=20)
        assert under_test.buffer.get_metrics()["rollout/fully_async/buffer_max_staleness"] == 12


# ============================== batched get ===============================


class TestBatchedGet:
    async def test_a_get_takes_the_oldest_whole_batch_and_leaves_the_surplus_buffered(self) -> None:
        """One get hands out exactly the batch asked for, oldest first, and the extra group stays for the next."""
        under_test = _make_buffer(rollout_batch_size=3)
        for group_index in (1, 2, 3, 4):
            await _put(under_test.buffer, _make_finished_group(group_index))

        entries = await under_test.buffer.get(num_groups=3)

        assert [entry.group[0].group_index for entry in entries] == [1, 2, 3]
        assert (await _get_one(under_test.buffer)).group[0].group_index == 4

    async def test_a_get_waiting_for_a_whole_batch_wakes_only_once_the_batch_is_complete(self) -> None:
        """The batch is assembled inside the buffer, so a partial one may not be handed out early."""
        under_test = _make_buffer(rollout_batch_size=3)
        waiting = asyncio.create_task(under_test.buffer.get(num_groups=3))

        for group_index in (1, 2):
            await _put(under_test.buffer, _make_finished_group(group_index))
            await _settle()
            assert not waiting.done()

        await _put(under_test.buffer, _make_finished_group(3))

        assert [entry.group[0].group_index for entry in await waiting] == [1, 2, 3]


class TestRandomSelection:
    async def test_a_random_get_takes_a_seeded_subset_and_both_parts_keep_completion_order(self) -> None:
        """Random selection only changes which groups a get takes; taken and left groups stay in completion order."""
        under_test = _make_buffer(async_data_buffer_selection="random", rollout_batch_size=3, rollout_seed=7)
        for group_index in range(8):
            await _put(under_test.buffer, _make_finished_group(group_index))

        entries = await under_test.buffer.get(num_groups=3)

        taken = sorted(random.Random(7).sample(range(8), 3))
        assert [entry.group[0].group_index for entry in entries] == taken
        assert [entry.group[0].group_index for entry in under_test.buffer.state_dict()] == [
            group_index for group_index in range(8) if group_index not in taken
        ]

    async def test_stale_groups_are_dropped_before_the_random_pick(self) -> None:
        """The staleness filter runs first, so a random get picks only among groups training may still see."""
        under_test = _make_buffer(
            async_data_buffer_selection="random", max_weight_staleness=0, rollout_batch_size=2, rollout_seed=7
        )
        stale = [_make_finished_group(group_index, weight_version=9) for group_index in range(4)]
        fresh_indices = list(range(4, 8))
        for group in stale:
            await _put(under_test.buffer, group)
        for group_index in fresh_indices:
            await _put(under_test.buffer, _make_finished_group(group_index, weight_version=10))

        entries = await under_test.buffer.get(num_groups=2, current_version=10)

        taken = [fresh_indices[i] for i in sorted(random.Random(7).sample(range(4), 2))]
        assert [entry.group[0].group_index for entry in entries] == taken
        assert under_test.unused == [(group, UnusedReason.STALE) for group in stale]


# =============================== capacity =================================


class TestCapacity:
    @pytest.mark.parametrize(("factor", "rollout_batch_size", "expected"), [(1.5, 4, 6), (1.0, 3, 3), (2.0, 3, 6)])
    def test_the_capacity_is_the_floor_of_the_factor_times_the_rollout_batch_size(
        self, factor, rollout_batch_size, expected
    ) -> None:
        """The factor is expressed in training batches, and a partial group cannot be buffered."""
        under_test = _make_buffer(async_data_buffer_capacity_factor=factor, rollout_batch_size=rollout_batch_size)

        assert under_test.buffer._capacity == expected

    def test_a_capacity_factor_of_zero_is_refused(self) -> None:
        """A buffer that can hold nothing wedges the producer on its very first group."""
        with pytest.raises(AssertionError):
            _make_buffer(async_data_buffer_capacity_factor=0.0)

    def test_a_capacity_below_one_whole_batch_is_refused(self) -> None:
        """One get asks for a whole batch, so a smaller bound deadlocks the producer against the consumer."""
        with pytest.raises(AssertionError, match="below the rollout batch"):
            _make_buffer(async_data_buffer_capacity_factor=0.5, rollout_batch_size=4)

    async def test_a_blocked_put_resumes_as_soon_as_a_get_frees_a_slot(self) -> None:
        """Back pressure is the whole point of the bound, and it has to lift without a poll."""
        under_test = _make_buffer(async_data_buffer_capacity_factor=2.0)
        await _put(under_test.buffer, _make_finished_group(1))
        await _put(under_test.buffer, _make_finished_group(2))

        blocked = asyncio.create_task(_put(under_test.buffer, _make_finished_group(3)))
        await _settle()
        assert not blocked.done()

        assert (await _get_one(under_test.buffer)).group[0].group_index == 1
        await blocked

        assert under_test.buffer.get_metrics()["rollout/fully_async/queue_size"] == 2

    async def test_one_batched_get_frees_a_slot_for_every_producer_it_unblocks(self) -> None:
        """A whole batch leaves at once, so every put waiting on the bound resumes, not just the first."""
        under_test = _make_buffer(async_data_buffer_capacity_factor=1.0, rollout_batch_size=4)
        for group_index in (1, 2, 3, 4):
            await _put(under_test.buffer, _make_finished_group(group_index))

        blocked = [
            asyncio.create_task(_put(under_test.buffer, _make_finished_group(group_index)))
            for group_index in (5, 6, 7)
        ]
        await _settle()
        assert not any(task.done() for task in blocked)

        assert len(await under_test.buffer.get(num_groups=4)) == 4
        await asyncio.gather(*blocked)

        assert under_test.buffer.get_metrics()["rollout/fully_async/queue_size"] == 3

    async def test_a_put_that_is_rejected_by_a_filter_never_takes_a_capacity_slot(self) -> None:
        """Both filters return before the lock, so a rejected group may not cost the producer its bound."""
        under_test = _make_buffer(
            async_data_buffer_capacity_factor=1.0,
            dynamic_sampling_filter_path=f"{__name__}._reject_group_1",
        )
        await _put(under_test.buffer, _make_finished_group(2, status=Sample.Status.ABORTED))
        await _put(under_test.buffer, _make_finished_group(1))

        accepted = asyncio.create_task(_put(under_test.buffer, _make_finished_group(3)))
        await _settle()

        assert accepted.done()
        assert under_test.buffer.get_metrics()["rollout/fully_async/queue_size"] == 1

    async def test_a_get_waiting_on_an_empty_buffer_wakes_on_the_next_put(self) -> None:
        """A consumer that ran ahead of the producer must be woken by the group, not by a timer."""
        under_test = _make_buffer()
        waiting = asyncio.create_task(_get_one(under_test.buffer, current_version=1))
        await _settle()
        assert not waiting.done()

        group = _make_finished_group(1)
        await _put(under_test.buffer, group)

        assert (await waiting).group is group


# =========================== no progress warning ============================


class TestNoProgressWarning:
    async def test_stale_arrivals_do_not_hold_the_warning_off(self, caplog, monkeypatch) -> None:
        """The window is absolute, so a producer whose groups never fill a batch is still reported."""
        monkeypatch.setattr(fully_async_data_buffer, "NO_PROGRESS_WARN_SECS", 0.05)
        under_test = _make_buffer(max_weight_staleness=0, rollout_batch_size=2)
        waiting = asyncio.create_task(under_test.buffer.get(num_groups=2, current_version=10))

        with caplog.at_level(logging.WARNING, logger="miles.rollout.fully_async_data_buffer"):
            for group_index in range(8):
                await _put(under_test.buffer, _make_finished_group(group_index, weight_version=1))
                await asyncio.sleep(0.02)

        assert "No completed rollout groups" in caplog.text
        waiting.cancel()

    async def test_a_batch_assembled_within_the_window_is_never_reported(self, caplog, monkeypatch) -> None:
        """Puts that make real progress may not be reported as a stall however many times they wake the get."""
        monkeypatch.setattr(fully_async_data_buffer, "NO_PROGRESS_WARN_SECS", 5.0)
        under_test = _make_buffer(rollout_batch_size=3)
        waiting = asyncio.create_task(under_test.buffer.get(num_groups=3, current_version=10))

        with caplog.at_level(logging.WARNING, logger="miles.rollout.fully_async_data_buffer"):
            for group_index in (1, 2, 3):
                await _put(under_test.buffer, _make_finished_group(group_index, weight_version=10))
                await _settle()
            assert len(await waiting) == 3

        assert "No completed rollout groups" not in caplog.text


# ================================ metrics =================================


class TestMetricWindows:
    async def test_a_second_metrics_collection_reports_a_fresh_window(self) -> None:
        """Every counter here is per training step, and a cumulative one draws the wrong curve."""
        under_test = _make_buffer(max_weight_staleness=0)
        await _put(under_test.buffer, _make_finished_group(1, status=Sample.Status.ABORTED))
        await _put(under_test.buffer, _make_finished_group(2, weight_version=1))
        await _put(under_test.buffer, _make_finished_group(3, weight_version=9))
        await _get_one(under_test.buffer, current_version=9)

        first = under_test.buffer.get_metrics()
        assert first["rollout/fully_async/aborted_groups_filtered"] == 1
        assert first["rollout/fully_async/stale_groups_filtered"] == 1
        assert first["rollout/fully_async/stale_filtered_samples"] == 2
        assert first["rollout/fully_async/stale_filtered_groups_within_token_weighted_limit"] == 0
        assert first["rollout/fully_async/stale_filtered_oldest_lag_mean"] == pytest.approx(8.0)
        assert first["rollout/fully_async/stale_filtered_token_weighted_staleness"] == pytest.approx(8.0)
        assert first["rollout/raw_reward"] == 1.0

        second = under_test.buffer.get_metrics()
        assert second["rollout/fully_async/aborted_groups_filtered"] == 0
        assert second["rollout/fully_async/stale_groups_filtered"] == 0
        assert second["rollout/fully_async/stale_filtered_samples"] == 0
        assert second["rollout/fully_async/stale_filtered_groups_within_token_weighted_limit"] == 0
        assert "rollout/fully_async/avg_staleness" not in second
        assert "rollout/fully_async/stale_filtered_response_len_mean" not in second
        assert "rollout/fully_async/stale_filtered_truncated_ratio" not in second
        assert "rollout/fully_async/stale_filtered_oldest_lag_mean" not in second
        assert "rollout/fully_async/stale_filtered_token_weighted_staleness" not in second
        assert "rollout/raw_reward" not in second

    async def test_stale_filtered_length_and_truncation_match_rollout_metrics_and_ignore_kept_or_aborted(
        self, caplog
    ) -> None:
        """Dropped-stale stats let us compare filtered tails directly against rollout/response_len/mean and truncated_ratio."""
        under_test = _make_buffer(max_weight_staleness=1, async_data_buffer_capacity_factor=4.0)
        spans = [WeightVersionsPerCall(spans=[WeightVersionSpan(version="1", abs_start=0, abs_end=1)])]
        # Flat stale group: 2 samples, one COMPLETED using loss_mask (effective len = 3, raw = 5), one TRUNCATED (len = 9).
        stale_flat = [
            Sample(
                group_index=1,
                index=10,
                prompt="p1",
                response="r1",
                response_length=5,
                loss_mask=[1, 0, 1, 0, 1],
                reward=1.0,
                status=Sample.Status.COMPLETED,
                weight_versions=list(spans),
            ),
            Sample(
                group_index=1,
                index=11,
                prompt="p1",
                response="r2",
                response_length=9,
                reward=0.0,
                status=Sample.Status.TRUNCATED,
                weight_versions=list(spans),
            ),
        ]
        # Nested multi-agent stale group with unequal size (1 sample, TRUNCATED, len = 15) so sample-weighted
        # (9.0, 2/3) differs from unweighted-by-group (10.5, 3/4).
        stale_nested = [
            [
                Sample(
                    group_index=2,
                    index=20,
                    prompt="p2",
                    response="r3",
                    response_length=15,
                    reward=0.0,
                    status=Sample.Status.TRUNCATED,
                    weight_versions=list(spans),
                )
            ]
        ]
        aborted = _make_finished_group(3, status=Sample.Status.ABORTED, weight_version=1, response_length=999)
        kept = _make_finished_group(4, status=Sample.Status.COMPLETED, weight_version=10, response_length=500)

        for group in (stale_flat, stale_nested, aborted, kept):
            await _put(under_test.buffer, group)

        with caplog.at_level(logging.INFO, logger="miles.rollout.fully_async_data_buffer"):
            assert (await _get_one(under_test.buffer, current_version=10)).group is kept

        metrics = under_test.buffer.get_metrics()
        assert metrics["rollout/fully_async/stale_groups_filtered"] == 2
        assert metrics["rollout/fully_async/stale_filtered_samples"] == 3
        assert metrics["rollout/fully_async/stale_filtered_response_len_mean"] == pytest.approx((3 + 9 + 15) / 3)
        assert metrics["rollout/fully_async/stale_filtered_truncated_ratio"] == pytest.approx(2 / 3)
        assert metrics["rollout/fully_async/stale_filtered_oldest_lag_mean"] == pytest.approx(9.0)
        assert metrics["rollout/fully_async/stale_filtered_token_weighted_staleness"] == pytest.approx(9.0)
        assert metrics["rollout/fully_async/stale_filtered_groups_within_token_weighted_limit"] == 0
        assert "token_weighted_lag=9.00, sample_count=2, response_len_mean=6.0, truncated=1" in caplog.text
        assert "token_weighted_lag=9.00, sample_count=1, response_len_mean=15.0, truncated=1" in caplog.text

    async def test_stale_filtered_token_weighted_lag_and_counterfactual_keep_count(self, caplog) -> None:
        """Report token-weighted lag and how many dropped groups satisfy token_weighted_lag <= max_weight_staleness."""
        under_test = _make_buffer(max_weight_staleness=3, async_data_buffer_capacity_factor=5.0)

        def _sample(group_index: int, spans: list[WeightVersionSpan]) -> list[Sample]:
            return [
                Sample(
                    group_index=group_index,
                    index=group_index,
                    prompt=f"p{group_index}",
                    response="r",
                    response_length=sum(s.abs_end - s.abs_start for s in spans),
                    reward=1.0,
                    status=Sample.Status.COMPLETED,
                    weight_versions=[WeightVersionsPerCall(spans=spans)],
                )
            ]

        # At current_version=10, limit=3:
        # 1) oldest_lag=5 > 3, token_weighted_lag = 10 - (1*5 + 9*9)/10 = 1.4 <= 3 -> would keep
        mostly_fresh = _sample(1, [WeightVersionSpan("5", 0, 1), WeightVersionSpan("9", 1, 10)])
        # 2) oldest_lag=6 > 3, token_weighted_lag = 10 - (1*4 + 1*10)/2 = 3.0 <= 3 -> exact boundary, would keep
        at_limit = _sample(2, [WeightVersionSpan("4", 0, 1), WeightVersionSpan("10", 1, 2)])
        # 3) oldest_lag=5 > 3, token_weighted_lag = 10 - (4*5 + 1*9)/5 = 4.2 > 3 -> still stale
        mostly_old = _sample(3, [WeightVersionSpan("5", 0, 4), WeightVersionSpan("9", 4, 5)])
        # 4) zero-length span at v1: oldest_lag=9 > 3, token_weighted_lag=None -> excluded from token-weighted stats
        zero_span = _sample(4, [WeightVersionSpan("1", 0, 0)])
        kept = _sample(5, [WeightVersionSpan("10", 0, 5)])

        for group in (mostly_fresh, at_limit, mostly_old, zero_span, kept):
            await _put(under_test.buffer, group)

        with caplog.at_level(logging.INFO, logger="miles.rollout.fully_async_data_buffer"):
            assert (await _get_one(under_test.buffer, current_version=10)).group is kept

        metrics = under_test.buffer.get_metrics()
        assert metrics["rollout/fully_async/stale_groups_filtered"] == 4
        assert metrics["rollout/fully_async/stale_filtered_samples"] == 4
        assert metrics["rollout/fully_async/stale_filtered_groups_within_token_weighted_limit"] == 2
        assert metrics["rollout/fully_async/stale_filtered_oldest_lag_mean"] == pytest.approx((5 + 6 + 5 + 9) / 4)
        assert metrics["rollout/fully_async/stale_filtered_token_weighted_staleness"] == pytest.approx(
            (1.4 * 10 + 3.0 * 2 + 4.2 * 5) / 17
        )
        assert "staleness=5 > max=3, token_weighted_lag=1.40" in caplog.text
        assert "staleness=6 > max=3, token_weighted_lag=3.00" in caplog.text
        assert "staleness=5 > max=3, token_weighted_lag=4.20" in caplog.text
        assert "staleness=9 > max=3, sample_count=1" in caplog.text

        after = under_test.buffer.get_metrics()
        assert after["rollout/fully_async/stale_filtered_samples"] == 0
        assert after["rollout/fully_async/stale_filtered_groups_within_token_weighted_limit"] == 0
        assert "rollout/fully_async/stale_filtered_oldest_lag_mean" not in after
        assert "rollout/fully_async/stale_filtered_token_weighted_staleness" not in after

    async def test_stale_filtered_length_stats_are_recorded_before_unused_handler_mutates_group(self) -> None:
        """A retry handler may reset prompt_group in place (aliased to group), so stats must be read first."""
        seen: list[UnusedReason] = []

        def _mutating_handler(prompt_group: list[Sample], reason: UnusedReason) -> None:
            seen.append(reason)
            for sample in prompt_group:
                sample.response_length = 0
                sample.status = Sample.Status.PENDING
            prompt_group.clear()

        buffer = DefaultDataBuffer(
            DataBufferConstructorInput(
                args=_make_single_policy_args(max_weight_staleness=0, async_data_buffer_capacity_factor=2.0),
                unused_handler_fn=_mutating_handler,
            )
        )
        stale = _make_finished_group(1, status=Sample.Status.TRUNCATED, weight_version=1, response_length=42)
        fresh = _make_finished_group(2, status=Sample.Status.COMPLETED, weight_version=5, response_length=10)
        await _put(buffer, stale)
        await _put(buffer, fresh)
        await _get_one(buffer, current_version=5)

        metrics = buffer.get_metrics()
        assert seen == [UnusedReason.STALE]
        assert metrics["rollout/fully_async/stale_filtered_response_len_mean"] == pytest.approx(42.0)
        assert metrics["rollout/fully_async/stale_filtered_truncated_ratio"] == pytest.approx(1.0)

    async def test_stale_filtered_length_metrics_are_omitted_when_only_aborted_or_kept_groups_occur(self) -> None:
        """With zero stale drops there is no length denominator, matching the other optional window averages."""
        under_test = _make_buffer(max_weight_staleness=1, async_data_buffer_capacity_factor=2.0)
        await _put(under_test.buffer, _make_finished_group(1, status=Sample.Status.ABORTED, weight_version=1))
        await _put(under_test.buffer, _make_finished_group(2, status=Sample.Status.COMPLETED, weight_version=5))
        await _get_one(under_test.buffer, current_version=5)

        metrics = under_test.buffer.get_metrics()
        assert metrics["rollout/fully_async/stale_groups_filtered"] == 0
        assert metrics["rollout/fully_async/stale_filtered_samples"] == 0
        assert metrics["rollout/fully_async/stale_filtered_groups_within_token_weighted_limit"] == 0
        assert "rollout/fully_async/stale_filtered_response_len_mean" not in metrics
        assert "rollout/fully_async/stale_filtered_truncated_ratio" not in metrics
        assert "rollout/fully_async/stale_filtered_oldest_lag_mean" not in metrics
        assert "rollout/fully_async/stale_filtered_token_weighted_staleness" not in metrics

    async def test_the_queue_size_metric_survives_the_window_reset(self) -> None:
        """Queue depth is a snapshot of what is held, not something accumulated since the last step."""
        under_test = _make_buffer()
        await _put(under_test.buffer, _make_finished_group(1))

        assert under_test.buffer.get_metrics()["rollout/fully_async/queue_size"] == 1
        assert under_test.buffer.get_metrics()["rollout/fully_async/queue_size"] == 1


# ============================= put time filters =============================


class TestPutTimeFilters:
    async def test_an_aborted_group_reports_the_aborted_reason_to_the_unused_handler(self) -> None:
        """The configured policy can tell a failed generation from output that merely went stale."""
        under_test = _make_buffer()
        group = _make_finished_group(1, status=Sample.Status.ABORTED)

        await _put(under_test.buffer, group)

        assert under_test.unused == [(group, UnusedReason.ABORTED)]
        assert under_test.buffer.get_metrics()["rollout/fully_async/aborted_groups_filtered"] == 1

    async def test_an_aborted_group_reports_the_turns_routing_replay_forcing_refused(self) -> None:
        """The group is dropped at put time, so the buffer's metrics are the only place its refusals show."""
        under_test = _make_buffer()
        group = _make_finished_group(1, status=Sample.Status.ABORTED)
        group[0].metadata[FORCING_REFUSED_TURNS_KEY] = 1

        await _put(under_test.buffer, group)

        assert under_test.buffer.get_metrics()["rollout/r3/forcing_refused_turns"] == 1

    async def test_a_group_with_one_aborted_sample_among_finished_ones_is_refused_whole(self) -> None:
        """The group is the training unit, so a partial one is not something the trainer can use."""
        under_test = _make_buffer()
        group = _make_finished_group(1)
        group[-1].status = Sample.Status.ABORTED

        await _put(under_test.buffer, group)

        assert under_test.unused == [(group, UnusedReason.ABORTED)]
        assert under_test.buffer.get_metrics()["rollout/fully_async/queue_size"] == 0

    async def test_a_group_rejected_by_the_dynamic_filter_never_reaches_the_unused_handler(self) -> None:
        """A filtered group carries no usable gradient signal, so regenerating it would only burn rollout."""
        under_test = _make_buffer(dynamic_sampling_filter_path=f"{__name__}._reject_group_1")

        await _put(under_test.buffer, _make_finished_group(1))

        assert under_test.unused == []
        assert under_test.buffer.get_metrics()["rollout/fully_async/queue_size"] == 0

    async def test_a_dynamic_filter_rejection_is_counted_with_its_reason(self) -> None:
        """A filter that rejects for several reasons is only debuggable if each one is counted apart."""
        under_test = _make_buffer(dynamic_sampling_filter_path=f"{__name__}._reject_group_1")

        await _put(under_test.buffer, _make_finished_group(1))
        await _put(under_test.buffer, _make_finished_group(2))

        assert under_test.buffer.get_metrics()["rollout/dynamic_filter/drop_rejected"] == 1


# =========================== composed buffers ============================


def _make_multi_buffer(**overrides) -> DefaultMultiDataBuffer:
    args = _with_megatron_config(
        _make_single_policy_args(
            custom_async_data_buffer_path_per_model=None,
            megatron_config=encode_megatron_config("solver", "verifier"),
            **overrides,
        )
    )
    return DefaultMultiDataBuffer(DataBufferConstructorInput(args=args, unused_handler_fn=_ignore_group))


def _make_policy_group(group_index: int, *trainer_model_ids: str) -> list[Sample]:
    group = _make_finished_group(group_index)
    for sample, trainer_model_id in zip(group, trainer_model_ids, strict=True):
        sample.trainer_model_id = trainer_model_id
    return group


class TestComposedCapacity:
    async def test_a_full_inner_buffer_blocks_the_put_of_every_policy(self) -> None:
        """One producer walks the policies in turn, so the policy behind a full one never gets its half."""
        multi = _make_multi_buffer(async_data_buffer_capacity_factor=1.0)
        await multi.put(DataBufferInput(prompt_group=[], group=_make_policy_group(1, "solver", "solver")))

        blocked = asyncio.create_task(
            multi.put(DataBufferInput(prompt_group=[], group=_make_policy_group(2, "solver", "verifier")))
        )
        await _settle()

        assert not blocked.done()
        assert multi.get_metrics("verifier")["rollout/fully_async/queue_size"] == 0
        blocked.cancel()

    async def test_every_inner_buffer_gets_its_own_capacity(self) -> None:
        """Policies consume at their own pace, and a shared bound would let the faster one starve the slower."""
        multi = _make_multi_buffer(async_data_buffer_capacity_factor=2.0, rollout_batch_size=1)

        assert [inner._capacity for inner in multi._inners.values()] == [2, 2]

        await multi._inners["solver"].put(DataBufferInput(prompt_group=[], group=_make_finished_group(1)))
        await multi._inners["solver"].put(DataBufferInput(prompt_group=[], group=_make_finished_group(2)))
        accepted = asyncio.create_task(
            multi._inners["verifier"].put(DataBufferInput(prompt_group=[], group=_make_finished_group(3)))
        )
        await _settle()

        assert accepted.done()
        assert multi.get_metrics("verifier")["rollout/fully_async/queue_size"] == 1


class TestCheckpointQueueOrder:
    async def test_restored_queue_preserves_sample_identities_and_fifo_order(self) -> None:
        """Restoring a queue preserves every accepted group in its original order."""
        args = _make_args()
        args.rollout_batch_size = 2
        constructor = DataBufferConstructorInput(args=args, unused_handler_fn=_ignore_group)
        buffer = fully_async_data_buffer.DefaultDataBuffer(constructor)
        groups = [[_make_sample(index=index, reward=1.0, trainer_model_id="solver")] for index in (8, 3)]
        for group in groups:
            await buffer.put(DataBufferInput(prompt_group=group, group=group))

        restored = fully_async_data_buffer.DefaultDataBuffer(constructor)
        restored.load_state_dict(buffer.state_dict())
        [first] = await restored.get(num_groups=1)
        [second] = await restored.get(num_groups=1)

        assert [[sample.index for sample in entry.group] for entry in (first, second)] == [[8], [3]]
        assert restored.state_dict() == []

    def test_multi_policy_buffers_skip_their_state_with_a_warning(self, caplog) -> None:
        """Multi-policy rollout state is skipped with a warning instead of blocking the checkpoint."""
        buffer = DefaultMultiDataBuffer(DataBufferConstructorInput(args=_make_args(), unused_handler_fn=_ignore_group))

        with caplog.at_level(logging.WARNING, logger="miles.rollout.fully_async_data_buffer"):
            assert buffer.state_dict() == []
            buffer.load_state_dict([])

        assert caplog.text.count("not checkpointed") == 2


# ============================ output store refs =============================

from tests.fast.utils.output_store.test_plan import ref

from miles.utils.output_store import dropped
from miles.utils.output_store.dropped import take_dropped_refs
from miles.utils.output_store.plan import StorePlan


def _with_inline_replay(group: list[Sample]) -> list[Sample]:
    for sample in group:
        sample.rollout_routed_experts = np.zeros((1, 1, 1), dtype=np.int32)
    return group


def _with_store_refs(group: list[Sample]) -> list[Sample]:
    for sample in group:
        sample.rollout_store_plan = StorePlan(fields={}, owned_refs=(ref(f"key-{sample.index}"),))
    return group


def _recycling_buffer(**overrides) -> _BufferUnderTest:
    """A buffer whose handler resets the prompt group, as the retry policy does."""
    unused: list[tuple[list[Sample], UnusedReason]] = []

    def recycle(prompt_group: list[Sample], reason: UnusedReason) -> None:
        for sample in prompt_group:
            sample.reset_for_retry()
        unused.append((prompt_group, reason))

    buffer = DefaultDataBuffer(
        DataBufferConstructorInput(args=_make_single_policy_args(**overrides), unused_handler_fn=recycle)
    )
    return _BufferUnderTest(buffer=buffer, unused=unused)


class TestDroppedGroupsHandOverTheirOutputStoreRefs:
    @pytest.fixture(autouse=True)
    def _empty_dropped(self, monkeypatch):
        monkeypatch.setattr(dropped, "_dropped", {})

    async def test_an_aborted_group_hands_its_refs_over_before_the_handler_resets_it(self) -> None:
        under_test = _recycling_buffer()
        group = _with_store_refs(_make_finished_group(1, status=Sample.Status.ABORTED))

        await _put(under_test.buffer, group)

        assert sorted(take_dropped_refs()) == ["key-10", "key-11"]
        assert all(sample.rollout_store_plan is None for sample in group)

    async def test_a_stale_group_hands_its_refs_over_before_the_handler_resets_it(self) -> None:
        under_test = _recycling_buffer(max_weight_staleness=2)
        await _put(under_test.buffer, _with_store_refs(_make_finished_group(1, weight_version=7)))
        await _put(under_test.buffer, fresh := _make_finished_group(2, weight_version=10))

        assert (await _get_one(under_test.buffer, current_version=10)).group is fresh
        assert sorted(take_dropped_refs()) == ["key-10", "key-11"]

    async def test_a_filtered_group_hands_its_refs_over(self) -> None:
        under_test = _make_buffer(dynamic_sampling_filter_path=f"{__name__}._reject_group_1")

        await _put(under_test.buffer, _with_store_refs(_make_finished_group(1)))

        assert sorted(take_dropped_refs()) == ["key-10", "key-11"]

    def test_restored_groups_with_refs_are_handed_back_instead_of_buffered(self) -> None:
        under_test = _make_buffer()
        restored = _with_store_refs(_make_finished_group(1))
        inline = _make_finished_group(2)

        under_test.buffer.load_state_dict(
            [
                DataBufferInput(prompt_group=restored, group=restored),
                DataBufferInput(prompt_group=inline, group=inline),
            ]
        )

        assert under_test.unused == [(restored, UnusedReason.RESTORED)]
        assert [entry.group for entry in under_test.buffer.state_dict()] == [inline]
        assert sorted(take_dropped_refs()) == ["key-10", "key-11"]

    @pytest.mark.parametrize("use_output_store", [False, True])
    def test_restored_inline_replay_groups_are_handed_back_under_the_store_switch(
        self, use_output_store: bool
    ) -> None:
        """A run saved without --use-output-store holds inline replay arrays, which convert rejects under it."""
        under_test = _make_buffer(use_output_store=use_output_store)
        inline = _with_inline_replay(_make_finished_group(1))

        under_test.buffer.load_state_dict([DataBufferInput(prompt_group=inline, group=inline)])

        assert under_test.unused == ([(inline, UnusedReason.RESTORED)] if use_output_store else [])
        assert [entry.group for entry in under_test.buffer.state_dict()] == ([] if use_output_store else [inline])
