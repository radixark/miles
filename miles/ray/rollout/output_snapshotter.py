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
_SCALAR_LIST_FIELDS = frozenset(
    {
        "tokens",
        "loss_mask",
        "rollout_log_probs",
        "teacher_log_probs",
        "opd_reverse_kl",
    }
)
_IMMUTABLE_SCALAR_TYPES = (bool, int, float, str, bytes)


def _has_immutable_base(array: np.ndarray) -> bool:
    base = array.base
    while isinstance(base, np.ndarray):
        if base.flags.writeable:
            return False
        base = base.base
    return base is None or type(base) is bytes


def _freeze_ndarray(array: np.ndarray) -> np.ndarray:
    """Return a read-only numeric array, sharing standalone owned or immutable-base buffers without copying."""
    if not array.flags.writeable and _has_immutable_base(array):
        return array
    if array.base is None and array.flags.owndata:
        array.setflags(write=False)
        return array
    copied = array.copy()
    copied.setflags(write=False)
    return copied


def _clone_sample(sample: Any, memo: dict[int, Any]) -> Any:
    if type(sample) is not Sample:
        return copy.deepcopy(sample, memo)
    cloned = copy.copy(sample)
    for name, value in cloned.__dict__.items():
        if value is None or type(value) in _IMMUTABLE_SCALAR_TYPES or isinstance(value, enum.Enum):
            continue
        if name in _SCALAR_LIST_FIELDS and type(value) is list:
            cloned.__dict__[name] = value.copy()
        elif type(value) is np.ndarray and not value.dtype.hasobject:
            cloned.__dict__[name] = _freeze_ndarray(value)
        else:
            cloned.__dict__[name] = copy.deepcopy(value, memo)
    return cloned


def _clone_entry(entry: "_OutputSnapshotEntry") -> "_OutputSnapshotEntry":
    """Isolate a snapshot entry without deep-walking millions of scalar list elements or copying large arrays.

    Standalone numeric ``np.ndarray`` fields on ``Sample`` (e.g. ``rollout_routed_experts``) are marked read-only in
    place and shared; views backed by writable buffers and all other mutable fields are copied.
    """
    memo: dict[int, Any] = {}
    if type(entry.data) is list:
        data = [_clone_sample(item, memo) for item in entry.data]
    else:
        data = copy.deepcopy(entry.data, memo)
    return _OutputSnapshotEntry(data=data, metadata=copy.deepcopy(entry.metadata, memo), phase=entry.phase)


class _RolloutExecutorOutputSnapshotter:
    def __init__(self, *, args: Namespace) -> None:
        self._args = args
        self._snapshots: dict[_OutputSnapshotKey, _OutputSnapshotEntry] = {}

    def capture(
        self, *, trainer_model_id: str | None, rollout_id: int, data: list[Sample], metadata: dict[str, Any]
    ) -> None:
        """Store an isolated snapshot of a newly generated rollout batch for checkpoint replay.

        Standalone owned numeric ``np.ndarray`` fields on exact ``Sample`` instances (e.g.
        ``rollout_routed_experts``) are marked read-only in place via ``setflags(write=False)`` and shared
        zero-copy with the snapshot; views backed by writable buffers are copied and marked read-only. Callers
        that need to edit such an array must replace the attribute with a copy (e.g.
        ``sample.x = sample.x.copy()``) rather than mutating it in place.

        Note: NumPy's read-only flag is a convention, not a hard barrier; calling ``setflags(write=True)`` or
        writing in place through ``torch.from_numpy()`` / ``torch.as_tensor()`` (which only emits a warning)
        bypasses it and will corrupt the retained snapshot.
        """
        key = _OutputSnapshotKey(trainer_model_id=trainer_model_id, rollout_id=rollout_id)
        assert key not in self._snapshots, (
            f"rollout {rollout_id} of trainer model {trainer_model_id} was captured before; "
            "a replayed batch must not be captured again"
        )

        self._snapshots[key] = _clone_entry(
            _OutputSnapshotEntry(data=data, metadata=metadata, phase=_OutputSnapshotPhase.CAPTURED)
        )
        captured = [one for one, entry in self._snapshots.items() if entry.phase is _OutputSnapshotPhase.CAPTURED]
        for stale in captured[: max(len(captured) - _MAX_RETAINED_OUTPUTS, 0)]:
            del self._snapshots[stale]

    def get(self, *, trainer_model_id: str | None, rollout_id: int) -> "_OutputSnapshotEntry | None":
        """Return an isolated clone of a restored batch for single-use replay, or ``None`` if absent.

        Numeric ``np.ndarray`` fields on exact ``Sample`` instances are likewise read-only and shared with the
        retained ``REPLAYED`` snapshot under the same replace-on-write convention as :meth:`capture`.
        """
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
        return _clone_entry(entry)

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
