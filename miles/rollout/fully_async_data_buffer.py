"""Data buffer between fully-async rollout production and training consumption.

``DataBuffer`` is the contract (put / get / metrics / checkpoint state); ``DefaultDataBuffer``
is the built-in implementation, replaceable via ``--custom-async-data-buffer-path``.
Every group-level decision lives here — what to keep, what to hand to
``--async-unused-samples-handler`` — so a custom buffer owns all of it. Only
``--rollout-sample-filter-path`` stays outside: it runs on the assembled batch.
"""

import asyncio
import logging
import random
import time
from abc import ABC, abstractmethod
from argparse import ArgumentParser, Namespace
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from enum import Enum
from typing import Any

from miles.rollout.filter_hub.base_types import MetricGatherer, call_dynamic_filter, iter_samples
from miles.rollout.filter_hub.common_filters import (
    GroupWeightVersionStats,
    apply_aborted_filter,
    apply_missing_reward_filter,
    group_staleness,
    group_weight_version_stats,
)
from miles.utils.audit_utils.sample_ownership.recorder import SampleOwnershipRecorder
from miles.utils.function_registry import load_function
from miles.utils.output_store.dropped import record_dropped_samples, regenerated_on_restore
from miles.utils.types import Sample

logger = logging.getLogger(__name__)

# A finished group is list[Sample], or list[list[Sample]] when a generate function
# returns multiple samples per trajectory (e.g. multi-agent).
Group = list[Sample | list[Sample]]

DATA_BUFFER_PATH_PER_MODEL_FLAG = "--custom-async-data-buffer-path-per-model"

NO_PROGRESS_WARN_SECS = 30.0


class UnusedReason(str, Enum):
    ABORTED = "aborted"
    STALE = "stale"
    # Restored from a checkpoint with output store refs, whose objects did not survive the restart.
    RESTORED = "restored"


def add_data_buffer_arguments(parser: ArgumentParser) -> None:
    parser.add_argument(
        DATA_BUFFER_PATH_PER_MODEL_FLAG,
        type=str,
        nargs="+",
        default=None,
        metavar="MODEL_ID=PATH",
        help=(
            "Per policy form of --custom-async-data-buffer-path, e.g. "
            "--custom-async-data-buffer-path-per-model solver=pkg.SolverBuffer. A run training several "
            "policies composes one buffer per policy (see DefaultMultiDataBuffer); each model id named "
            "here gets that class instead of the built-in one, and every model id left out keeps it. "
            "The model ids are the --megatron-config ones."
        ),
    )


# =================================== shared ===================================


def first_sample(group: Group) -> Sample:
    return group[0][0] if isinstance(group[0], list) else group[0]


@dataclass(frozen=True)
# ================================== contract ==================================


class DataBufferConstructorInput:
    args: Namespace
    unused_handler_fn: Callable[
        [list[Sample], UnusedReason], None
    ]  # --async-unused-samples-handler, applied to unused groups


@dataclass
class DataBufferInput:
    prompt_group: list[Sample]  # resubmittable, for recycling
    group: Group  # finished samples


MULTI_POLICY_CHECKPOINT_UNSUPPORTED = "multi-policy rollout state is not checkpointed"


class DataBuffer(ABC):
    """Store for finished groups between rollout production and training consumption.

    The producer puts each finished group as it completes; the consumer gets a whole
    training batch at once; get_metrics is collected once per training step. Storage,
    ordering, and filtering are invisible to callers — an implementation is free
    to reject a group on put, on get, or not at all.
    """

    @abstractmethod
    async def put(self, input: DataBufferInput) -> None:
        """Accept a finished group; may store it, reject it, or evict to make room."""

    @abstractmethod
    async def get(self, *, num_groups: int, **context) -> list[DataBufferInput]:
        """Return exactly ``num_groups`` groups at once, waiting until that many are available.

        ``context`` is the extra information for sample processing at get() time,
        including the ``trainer_model_id`` whose groups are asked for.
        """

    @abstractmethod
    def get_metrics(self, trainer_model_id: str | None = None) -> dict[str, float]:
        """Report the metrics of one policy since its previous call (its window counters reset here)."""

    def state_dict(self) -> Any:
        raise NotImplementedError(f"{type(self).__name__} must implement state_dict() for checkpointing")

    def load_state_dict(self, state: Any) -> None:
        raise NotImplementedError(f"{type(self).__name__} must implement load_state_dict() for checkpointing")

    def held_prompt_groups(self) -> list[list[Sample]]:
        """The prompt groups of the finished groups it holds, for a checkpoint that regenerates them."""
        raise NotImplementedError(f"{type(self).__name__} must implement held_prompt_groups() for checkpointing")

    def admits(self, *, in_flight: int) -> bool:
        """Whether the producer may submit one more group while ``in_flight`` groups are generating.

        Asked again whenever a group finishes, a get() starts, or a group goes to the unused handler.
        """
        return True

    def on_group_submit(self, task_id: int, weight_version: int | None) -> None:
        """Notify the buffer that an in-flight group started generating at ``weight_version``."""
        return None

    async def on_group_complete(self, task_id: int) -> None:
        """Notify the buffer that an in-flight group finished (called after ``put``)."""
        return None

    def drop_saved_state(self, state: Any, *, reason: str) -> None:
        """Instead of ``load_state_dict``: record the saved groups as dropped, e.g. after a data source reset."""
        raise NotImplementedError(f"{type(self).__name__} must implement drop_saved_state() for a data reset")


# ============================= one policy buffer ==============================


class DefaultDataBuffer(DataBuffer):
    """Buffer of finished groups, filtering out what training should not see.

    Rejected on put, because the verdict is fixed once the group is generated:

    - aborted groups (the generate function gave up, e.g. an agentic collect timeout)
    - groups with a missing reward
    - groups ``--dynamic-sampling-filter-path`` does not keep

    Rejected on get, because staleness depends on when the group is consumed:

    - groups beyond ``--max-weight-staleness``

    Dataflow control options:

    (1) capacity: ``--async-data-buffer-capacity-factor`` bounds the buffer at
        floor(factor * rollout_batch_size) groups; when full, put blocks until
        training consumes.
    (2) selection: ``--async-data-buffer-selection`` hands a get the earliest
        finished groups (fifo) or a random subset of the buffered ones.
    (3) unused handling: ``--async-unused-samples-handler`` decides what happens
        to aborted and stale groups: drop discards them, retry recycles their
        prompts for regeneration. Missing-reward and custom-filter rejections
        are discarded directly.
    """

    def __init__(self, input: DataBufferConstructorInput):
        args = input.args
        self._args = args

        self._buffer: list[DataBufferInput] = []
        assert args.async_data_buffer_capacity_factor > 0
        self._capacity = int(args.async_data_buffer_capacity_factor * args.rollout_batch_size)
        assert self._capacity >= args.rollout_batch_size, (
            f"buffer capacity {self._capacity} is below the rollout batch of {args.rollout_batch_size} groups that "
            f"one get asks for, so --async-data-buffer-capacity-factor must be at least 1.0"
        )

        self._unused_handler_fn = input.unused_handler_fn
        self._dynamic_filter = load_function(args.dynamic_sampling_filter_path)
        self._staleness_strategy = args.max_weight_staleness_strategy
        assert self._staleness_strategy in (
            "drop",
            "wait",
        ), f"Unsupported max_weight_staleness_strategy: {self._staleness_strategy!r}"
        self._cond = asyncio.Condition()
        self._rng = random.Random(args.rollout_seed)
        self._current_version: int | None = None
        self._get_pending = False
        self._inflight_versions: dict[int, int] = {}
        self._waiting_for_inflight_drain = False

        self._metric_gatherer = MetricGatherer()
        self._metric_aborted_groups = 0
        self._metric_stale_groups = 0
        self._metric_stale_groups_kept = 0
        self._metric_backpressure_wait_s = 0.0
        self._metric_backpressure_events = 0
        self._metric_consumed_staleness: list[int] = []
        self._metric_selected_newest_lag: list[int] = []
        self._metric_selected_version_span: list[int] = []
        self._metric_selected_token_lag_sum = 0.0
        self._metric_selected_versioned_tokens = 0
        self._metric_selected_samples = 0
        self._metric_selected_versioned_samples = 0

    def on_group_submit(self, task_id: int, weight_version: int | None) -> None:
        if weight_version is not None:
            self._inflight_versions[task_id] = weight_version

    async def on_group_complete(self, task_id: int) -> None:
        if self._inflight_versions.pop(task_id, None) is not None:
            async with self._cond:
                self._cond.notify_all()

    def _oldest_inflight_version(self) -> int | None:
        return min(self._inflight_versions.values()) if self._inflight_versions else None

    def _has_stale_inflight(self, current_version: int | None) -> bool:
        limit = self._args.max_weight_staleness
        if self._staleness_strategy != "wait" or limit is None or current_version is None:
            return False
        oldest = self._oldest_inflight_version()
        return oldest is not None and (current_version - oldest) >= limit

    async def put(self, input: DataBufferInput) -> None:
        if not self._preput_filter(input):
            return

        async with self._cond:
            while len(self._buffer) >= self._capacity and not self._waiting_for_inflight_drain:
                await self._cond.wait()
            self._buffer.append(input)
            self._cond.notify_all()

    def _preput_filter(self, input: DataBufferInput) -> bool:
        self._metric_gatherer.on_forcing_refusals(input.group)
        output = apply_aborted_filter(self._args, input.group)
        if not output.keep:
            self._metric_aborted_groups += 1
            # Before the handler: a retry resets the prompt group, plans included.
            record_dropped_samples([input.prompt_group, input.group])
            self._unused_handler_fn(input.prompt_group, UnusedReason.ABORTED)
            return False

        output = apply_missing_reward_filter(self._args, input.group)
        if not output.keep:
            self._metric_gatherer.on_dynamic_filter_drop(reason=output.reason)
            record_dropped_samples([input.prompt_group, input.group])
            SampleOwnershipRecorder.log_dropped_samples(
                args=self._args, samples=input.prompt_group, reason="missing_reward"
            )
            return False

        self._metric_gatherer.on_group_before_dynamic_filter(self._args, input.group)
        output = call_dynamic_filter(self._dynamic_filter, self._args, input.group)
        if not output.keep:
            self._metric_gatherer.on_dynamic_filter_drop(reason=output.reason)
            record_dropped_samples([input.prompt_group, input.group])
            SampleOwnershipRecorder.log_dropped_samples(
                args=self._args, samples=input.prompt_group, reason="dynamic_filter"
            )
            return False
        return True

    async def get(self, *, num_groups: int, current_version: int | None = None, **_) -> list[DataBufferInput]:
        self._get_pending = True
        try:
            return await self._take(num_groups=num_groups, current_version=current_version)
        finally:
            self._get_pending = False

    async def _take(self, *, num_groups: int, current_version: int | None) -> list[DataBufferInput]:
        if current_version is not None:
            self._current_version = current_version
        async with self._cond:
            deadline = time.monotonic() + NO_PROGRESS_WARN_SECS
            bp_wait_start: float | None = None
            try:
                while True:
                    # filters at retrieving sample: staleness filter (no-op under strategy="wait")
                    self._drop_stale(current_version)
                    waiting_for_stale = self._has_stale_inflight(current_version)
                    if waiting_for_stale:
                        if not self._waiting_for_inflight_drain:
                            self._waiting_for_inflight_drain = True
                            self._metric_backpressure_events += 1
                            bp_wait_start = time.monotonic()
                            # Wake any put() parked on buffer capacity so in-flight groups can finish without deadlock.
                            self._cond.notify_all()
                    else:
                        if self._waiting_for_inflight_drain:
                            self._waiting_for_inflight_drain = False
                            if bp_wait_start is not None:
                                self._metric_backpressure_wait_s += time.monotonic() - bp_wait_start
                                bp_wait_start = None
                        if len(self._buffer) >= num_groups:
                            break
                    if (remaining := deadline - time.monotonic()) <= 0:
                        logger.warning(f"No completed rollout groups for {NO_PROGRESS_WARN_SECS}s")
                        deadline = time.monotonic() + NO_PROGRESS_WARN_SECS
                        remaining = NO_PROGRESS_WARN_SECS
                    try:
                        await asyncio.wait_for(self._cond.wait(), timeout=remaining)
                    except asyncio.TimeoutError:
                        pass
            finally:
                if self._waiting_for_inflight_drain:
                    self._waiting_for_inflight_drain = False
                    if bp_wait_start is not None:
                        self._metric_backpressure_wait_s += time.monotonic() - bp_wait_start
                    self._cond.notify_all()

            entries = self._select_entries(num_groups=num_groups, current_version=current_version)
            self._cond.notify_all()  # wake producers blocked on a full buffer
            limit = self._args.max_weight_staleness
            for entry in entries:
                version_stats = group_weight_version_stats(entry.group)
                if (staleness := version_stats.oldest_lag(current_version)) is not None:
                    self._metric_consumed_staleness.append(staleness)
                    if self._staleness_strategy == "wait" and limit is not None and staleness > limit:
                        self._metric_stale_groups_kept += 1
                self._record_selected_version_stats(version_stats, current_version)
            return entries

    def _select_entries(self, *, num_groups: int, current_version: int | None) -> list[DataBufferInput]:
        if (
            self._staleness_strategy == "wait"
            and (limit := self._args.max_weight_staleness) is not None
            and current_version is not None
        ):
            # Prioritize completed groups at or beyond the staleness limit (oldest version first, preserving
            # completion order on ties) so long-tail trajectories are consumed before weights advance further.
            due = [
                (i, staleness)
                for i, entry in enumerate(self._buffer)
                if (staleness := group_staleness(entry.group, current_version)) is not None and staleness >= limit
            ]
            if due:
                due.sort(key=lambda item: -item[1])
                chosen = {i for i, _ in due[:num_groups]}
                remaining_needed = num_groups - len(chosen)
                if remaining_needed > 0:
                    rest = [i for i in range(len(self._buffer)) if i not in chosen]
                    if self._args.async_data_buffer_selection == "random":
                        chosen.update(self._rng.sample(rest, remaining_needed))
                    else:
                        chosen.update(rest[:remaining_needed])
                entries = [entry for i, entry in enumerate(self._buffer) if i in chosen]
                self._buffer = [entry for i, entry in enumerate(self._buffer) if i not in chosen]
                return entries

        if self._args.async_data_buffer_selection == "random":
            taken = set(self._rng.sample(range(len(self._buffer)), num_groups))
            entries = [entry for i, entry in enumerate(self._buffer) if i in taken]
            self._buffer = [entry for i, entry in enumerate(self._buffer) if i not in taken]
            return entries
        entries = self._buffer[:num_groups]
        del self._buffer[:num_groups]
        return entries

    def _drop_stale(self, current_version: int | None) -> None:
        if self._staleness_strategy == "wait":
            return
        limit = self._args.max_weight_staleness
        kept: list[DataBufferInput] = []
        for entry in self._buffer:
            staleness = group_staleness(entry.group, current_version)
            if limit is None or staleness is None or staleness <= limit:
                kept.append(entry)
            else:
                logger.info(f"Filtered stale group ({staleness=} > max={limit})")
                self._metric_stale_groups += 1
                record_dropped_samples([entry.prompt_group, entry.group])
                self._unused_handler_fn(entry.prompt_group, UnusedReason.STALE)

        if len(kept) != len(self._buffer):
            self._buffer = kept
            self._cond.notify_all()

    def _record_selected_version_stats(
        self,
        stats: GroupWeightVersionStats,
        current_version: int | None,
    ) -> None:
        self._metric_selected_samples += stats.sample_count
        self._metric_selected_versioned_samples += stats.versioned_sample_count

        if stats.oldest_version is not None and stats.newest_version is not None:
            self._metric_selected_version_span.append(stats.newest_version - stats.oldest_version)

        newest_lag = stats.newest_lag(current_version)
        if newest_lag is not None:
            self._metric_selected_newest_lag.append(newest_lag)

        token_weighted_lag = stats.token_weighted_lag(current_version)
        if token_weighted_lag is not None:
            self._metric_selected_token_lag_sum += token_weighted_lag * stats.versioned_token_count
            self._metric_selected_versioned_tokens += stats.versioned_token_count

    def state_dict(self) -> list[DataBufferInput]:
        return list(self._buffer)

    def held_prompt_groups(self) -> list[list[Sample]]:
        return [entry.prompt_group for entry in self._buffer]

    def load_state_dict(self, state: list[DataBufferInput]) -> None:
        assert not self._buffer
        for entry in state:
            if regenerated_on_restore(entry.group, use_output_store=self._args.use_output_store):
                record_dropped_samples([entry.prompt_group, entry.group])
                self._unused_handler_fn(entry.prompt_group, UnusedReason.RESTORED)
            else:
                self._buffer.append(entry)

    def admits(self, *, in_flight: int) -> bool:
        if self._staleness_strategy == "wait" and (limit := self._args.max_weight_staleness) is not None:
            oldest = self._oldest_inflight_version()
            if oldest is not None and self._current_version is not None:
                oldest_lag = self._current_version - oldest
                if oldest_lag > limit or (
                    oldest_lag >= limit and len(self._buffer) + in_flight >= self._args.rollout_batch_size
                ):
                    return False
            # Keep total buffered + in-flight groups within the staleness window so draining stragglers
            # cannot accumulate an unbounded buffer backlog behind newer admissions.
            window = limit + int(self._get_pending)
            if len(self._buffer) + in_flight >= window * self._args.rollout_batch_size:
                return False
        if not self._args.async_submit_within_staleness:
            return True
        # With fifo selection get() hands out groups in completion order, one weight version per call, so a group
        # that enters the buffer is trained at most max_weight_staleness versions later; random selection can keep
        # a group longer, until the staleness filter drops it.
        window = self._args.max_weight_staleness + int(self._get_pending)
        return len(self._buffer) + in_flight < window * self._args.rollout_batch_size

    def drop_saved_state(self, state: list[DataBufferInput], *, reason: str) -> None:
        record_dropped_samples([[entry.prompt_group, entry.group] for entry in state])
        samples = [sample for entry in state for sample in entry.prompt_group]
        SampleOwnershipRecorder.log_dropped_samples(args=self._args, samples=samples, reason=reason)

    def get_metrics(self, trainer_model_id: str | None = None) -> dict[str, float]:
        prefix = "rollout/fully_async/"
        metrics = {
            f"{prefix}queue_size": len(self._buffer),
            f"{prefix}aborted_groups_filtered": self._metric_aborted_groups,
            f"{prefix}stale_groups_filtered": self._metric_stale_groups,
            **self._metric_gatherer.collect(),
        }
        if (
            self._staleness_strategy == "wait"
            or self._metric_stale_groups_kept
            or self._metric_backpressure_events
            or self._metric_backpressure_wait_s > 0.0
        ):
            metrics[f"{prefix}stale_groups_kept"] = self._metric_stale_groups_kept
            metrics[f"{prefix}backpressure_wait_s"] = self._metric_backpressure_wait_s
            metrics[f"{prefix}backpressure_events"] = self._metric_backpressure_events
        if consumed := self._metric_consumed_staleness:
            metrics[f"{prefix}avg_staleness"] = sum(consumed) / len(consumed)
            metrics[f"{prefix}max_staleness"] = max(consumed)
        if newest_lag := self._metric_selected_newest_lag:
            metrics[f"{prefix}avg_post_generation_staleness"] = sum(newest_lag) / len(newest_lag)
            metrics[f"{prefix}max_post_generation_staleness"] = max(newest_lag)
        if version_span := self._metric_selected_version_span:
            metrics[f"{prefix}avg_generation_version_span"] = sum(version_span) / len(version_span)
            metrics[f"{prefix}max_generation_version_span"] = max(version_span)
        if self._metric_selected_versioned_tokens:
            metrics[f"{prefix}token_weighted_staleness"] = (
                self._metric_selected_token_lag_sum / self._metric_selected_versioned_tokens
            )
        if self._metric_selected_samples:
            metrics[f"{prefix}weight_version_sample_coverage"] = (
                self._metric_selected_versioned_samples / self._metric_selected_samples
            )
        buffered = [
            s for entry in self._buffer if (s := group_staleness(entry.group, self._current_version)) is not None
        ]
        if buffered:
            metrics[f"{prefix}buffer_avg_staleness"] = sum(buffered) / len(buffered)
            metrics[f"{prefix}buffer_max_staleness"] = max(buffered)

        self._metric_gatherer = MetricGatherer()
        self._metric_consumed_staleness = []
        self._metric_selected_newest_lag = []
        self._metric_selected_version_span = []
        self._metric_selected_token_lag_sum = 0.0
        self._metric_selected_versioned_tokens = 0
        self._metric_selected_samples = 0
        self._metric_selected_versioned_samples = 0
        self._metric_aborted_groups = self._metric_stale_groups = 0
        self._metric_stale_groups_kept = self._metric_backpressure_events = 0
        self._metric_backpressure_wait_s = 0.0
        return metrics


# ============================ multi policy buffer =============================


class DefaultMultiDataBuffer(DataBuffer):
    """One plain ``DefaultDataBuffer`` per policy model, composed.

    Each policy consumes at its own pace, so each gets its own capacity, staleness accounting and
    metrics, and the single-policy buffer stays untouched.
    """

    def __init__(self, input: DataBufferConstructorInput):
        paths = _parse_data_buffer_paths(input.args.custom_async_data_buffer_path_per_model)
        model_ids = input.args.raw_megatron.model_ids
        assert not (unknown := sorted(set(paths) - set(model_ids))), (
            f"{DATA_BUFFER_PATH_PER_MODEL_FLAG} names {unknown}, which train no policy of this run "
            f"({sorted(model_ids)})"
        )
        self._inners: dict[str, DataBuffer] = {
            model_id: (load_function(paths.get(model_id)) or DefaultDataBuffer)(input) for model_id in model_ids
        }

    async def put(self, input: DataBufferInput) -> None:
        # TODO: a full inner blocks the one producer for every policy; give each policy its own dispatcher
        for trainer_model_id, entry in _split_by_trainer_model_id(input).items():
            await self._inner_of(trainer_model_id).put(entry)

    async def get(self, *, trainer_model_id: str | None = None, **context) -> list[DataBufferInput]:
        return await self._inner_of(trainer_model_id).get(trainer_model_id=trainer_model_id, **context)

    def get_metrics(self, trainer_model_id: str | None = None) -> dict[str, float]:
        return self._inner_of(trainer_model_id).get_metrics(trainer_model_id=trainer_model_id)

    def on_group_submit(self, task_id: int, weight_version: int | None) -> None:
        for inner in self._inners.values():
            inner.on_group_submit(task_id, weight_version)

    async def on_group_complete(self, task_id: int) -> None:
        for inner in self._inners.values():
            await inner.on_group_complete(task_id)

    def state_dict(self) -> Any:
        logger.warning(MULTI_POLICY_CHECKPOINT_UNSUPPORTED)
        return []

    def load_state_dict(self, state: Any) -> None:
        logger.warning(MULTI_POLICY_CHECKPOINT_UNSUPPORTED)

    def held_prompt_groups(self) -> list[list[Sample]]:
        logger.warning(MULTI_POLICY_CHECKPOINT_UNSUPPORTED)
        return []

    def drop_saved_state(self, state: Any, *, reason: str) -> None:
        logger.warning(MULTI_POLICY_CHECKPOINT_UNSUPPORTED)

    def _inner_of(self, trainer_model_id: str | None) -> DataBuffer:
        assert trainer_model_id in self._inners, (
            f"trainer_model_id {trainer_model_id!r} trains no policy of this run ({sorted(self._inners)}), so "
            f"its groups would queue up in a buffer nobody drains"
        )
        return self._inners[trainer_model_id]


# TODO: a policy absent from a trajectory shortens its group below n_samples_per_prompt, which the drain refuses
def _parse_data_buffer_paths(values: Iterable[str] | None) -> dict[str, str]:
    ans: dict[str, str] = {}
    for value in values or []:
        model_id, separator, path = value.partition("=")
        model_id, path = model_id.strip(), path.strip()
        if not separator or not model_id or not path:
            raise ValueError(f"Invalid {DATA_BUFFER_PATH_PER_MODEL_FLAG} entry {value!r}; expected MODEL_ID=PATH.")
        if model_id in ans:
            raise ValueError(f"Duplicate model id {model_id!r} in {DATA_BUFFER_PATH_PER_MODEL_FLAG}.")
        ans[model_id] = path
    return ans


def _split_by_trainer_model_id(input: DataBufferInput) -> dict[str, DataBufferInput]:
    trainer_model_ids = list(dict.fromkeys(sample.trainer_model_id for sample in iter_samples(input.group)))
    assert None not in trainer_model_ids, (
        f"a multi policy run routes every group by the policy it belongs to, so the generate function must stamp "
        f"every sample with its trainer_model_id, but this group carries {trainer_model_ids}"
    )
    return {
        trainer_model_id: DataBufferInput(
            prompt_group=input.prompt_group, group=_filter_group(input.group, trainer_model_id=trainer_model_id)
        )
        for trainer_model_id in trainer_model_ids
    }


def _filter_group(group: Group, *, trainer_model_id: str) -> Group:
    ans: Group = []
    for item in group:
        if isinstance(item, list):
            if kept := [sample for sample in item if sample.trainer_model_id == trainer_model_id]:
                ans.append(kept)
        else:
            if item.trainer_model_id == trainer_model_id:
                ans.append(item)
    return ans
