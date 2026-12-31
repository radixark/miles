import copy
import enum
import logging
from argparse import Namespace
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from miles.utils.audit_utils.sample_ownership.recorder import SampleOwnershipRecorder
from miles.utils.output_store.dropped import record_dropped_samples, regenerated_on_restore, store_refs_of
from miles.utils.simple_checkpointer import load_simple_checkpoint, save_simple_checkpoint
from miles.utils.types import Sample

logger = logging.getLogger(__name__)
_MAX_RETAINED_OUTPUTS = 3
_IMMUTABLE_REPLAY_FIELDS = ("rollout_routed_experts", "rollout_indexer_topk")


def _is_immutably_backed(arr: np.ndarray) -> bool:
    """Return True if ``arr`` is read-only all the way to its owning ndarray or an immutable ``bytes`` buffer."""
    base: Any = arr
    while isinstance(base, np.ndarray):
        if base.flags.writeable:
            return False
        if base.flags.owndata:
            return True
        base = base.base
    return isinstance(base, bytes)


def _share_readonly_replay_arrays(data: list[Sample]) -> dict[int, Any]:
    """Build a ``deepcopy`` memo sharing replay ndarrays whose backing buffers cannot be mutated in place.

    Rollout routing/indexer replay tensors can exceed several GiB per batch on large MoE models and are never
    mutated in place once captured. Marking owned arrays read-only enforces snapshot isolation without stalling
    the ``RolloutExecutor`` event loop on a full buffer copy.
    """
    memo: dict[int, Any] = {}
    for sample in data:
        if not isinstance(sample, Sample):
            continue
        for field in _IMMUTABLE_REPLAY_FIELDS:
            arr = getattr(sample, field)  # config-access-exempt: fixed Sample replay ndarray fields
            if not isinstance(arr, np.ndarray) or arr.dtype.hasobject:
                continue
            if arr.flags.writeable:
                if not arr.flags.owndata:
                    continue
                arr.setflags(write=False)
                memo[id(arr)] = arr
            elif _is_immutably_backed(arr):
                memo[id(arr)] = arr
    return memo


class _RolloutExecutorOutputSnapshotter:
    def __init__(self, *, args: Namespace) -> None:
        self._args = args
        self._snapshots: dict[_OutputSnapshotKey, _OutputSnapshotEntry] = {}

    def capture(
        self, *, trainer_model_id: str | None, rollout_id: int, data: list[Sample], metadata: dict[str, Any]
    ) -> None:
        key = _OutputSnapshotKey(trainer_model_id=trainer_model_id, rollout_id=rollout_id)
        assert key not in self._snapshots, (
            f"rollout {rollout_id} of trainer model {trainer_model_id} was captured before; "
            "a replayed batch must not be captured again"
        )

        self._snapshots[key] = copy.deepcopy(
            _OutputSnapshotEntry(data=data, metadata=metadata, phase=_OutputSnapshotPhase.CAPTURED),
            _share_readonly_replay_arrays(data),
        )
        captured = [one for one, entry in self._snapshots.items() if entry.phase is _OutputSnapshotPhase.CAPTURED]
        for stale in captured[: max(len(captured) - _MAX_RETAINED_OUTPUTS, 0)]:
            del self._snapshots[stale]

    def get(self, *, trainer_model_id: str | None, rollout_id: int) -> "_OutputSnapshotEntry | None":
        if self._args.ci_inject_missing_prefetched_batch_bug:
            assert self._args.ci_test
            logger.info(
                f"Injected CI bug: refusing to replay rollout {rollout_id} of trainer model {trainer_model_id}"
            )
            self._snapshots.pop(_OutputSnapshotKey(trainer_model_id=trainer_model_id, rollout_id=rollout_id), None)
            return None

        key = _OutputSnapshotKey(trainer_model_id=trainer_model_id, rollout_id=rollout_id)
        if (entry := self._snapshots.get(key)) is None:
            return None
        assert entry.phase is not _OutputSnapshotPhase.CAPTURED, (
            f"rollout {rollout_id} of trainer model {trainer_model_id} was captured by this process "
            "and must not be replayed"
        )
        assert (
            entry.phase is not _OutputSnapshotPhase.REPLAYED
        ), f"rollout {rollout_id} of trainer model {trainer_model_id} was already replayed"

        self._snapshots[key] = replace(entry, phase=_OutputSnapshotPhase.REPLAYED)
        return copy.deepcopy(entry, _share_readonly_replay_arrays(entry.data))

    def discard_completed(self, *, completed_rollout_ids: dict[str | None, int]) -> None:
        self._snapshots = {
            key: entry
            for key, entry in self._snapshots.items()
            if key.trainer_model_id not in completed_rollout_ids
            or key.rollout_id > completed_rollout_ids[key.trainer_model_id]
        }

    def save(self, directory: Path) -> None:
        save_simple_checkpoint(
            directory=directory,
            data={key: (entry.data, entry.metadata) for key, entry in self._snapshots.items()},
        )

    def load(self, directory: Path) -> None:
        assert not any(
            entry.phase is _OutputSnapshotPhase.CAPTURED for entry in self._snapshots.values()
        ), "the executor restores its untrained outputs before it generates any"
        outputs = load_simple_checkpoint(directory=directory)
        for key, (data, _) in list(outputs.items()):
            if regenerated_on_restore(data, use_output_store=self._args.use_output_store):
                # The batch is neither replayed nor handed back to the data source: output store refs may not
                # outlive the run, and the executor deletes them once loading ends, if it has a store client.
                reason = "restored_output_store_refs" if store_refs_of(data) else "restored_inline_replay"
                logger.warning(
                    f"Dropping untrained rollout batch {key} ({reason}); its {len(data)} samples are not replayed"
                )
                record_dropped_samples(data)
                SampleOwnershipRecorder.log_dropped_samples(args=self._args, samples=data, reason=reason)
                del outputs[key]

        self._snapshots.update(
            {
                key: _OutputSnapshotEntry(data=data, metadata=metadata, phase=_OutputSnapshotPhase.LOADED)
                for key, (data, metadata) in outputs.items()
            }
        )
        logger.info(f"Loaded {len(outputs)} untrained rollout batches")

    def drop_loaded(self, *, reason: str) -> None:
        """Drop the restored untrained batches, e.g. because the data source they came from was reset."""
        for key in [key for key, entry in self._snapshots.items() if entry.phase is _OutputSnapshotPhase.LOADED]:
            data = self._snapshots.pop(key).data
            logger.warning(
                f"Dropping untrained rollout batch {key} ({reason}); its {len(data)} samples are not trained"
            )
            record_dropped_samples(data)
            SampleOwnershipRecorder.log_dropped_samples(args=self._args, samples=data, reason=reason)


class _OutputSnapshotKey(NamedTuple):
    trainer_model_id: str | None
    rollout_id: int


class _OutputSnapshotPhase(enum.Enum):
    CAPTURED = "captured"
    LOADED = "loaded"
    REPLAYED = "replayed"


@dataclass(frozen=True)
class _OutputSnapshotEntry:
    data: list[Sample]
    metadata: dict[str, Any]
    phase: _OutputSnapshotPhase
