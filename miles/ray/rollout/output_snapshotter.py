import copy
import enum
import logging
from argparse import Namespace
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import torch

from miles.utils.audit_utils.sample_ownership.recorder import SampleOwnershipRecorder
from miles.utils.output_store.dropped import (
    has_inline_replay,
    record_dropped_samples,
    regenerated_on_restore,
    store_refs_of,
)
from miles.utils.simple_checkpointer import load_simple_checkpoint, save_simple_checkpoint
from miles.utils.types import Sample, WeightVersionsPerCall

logger = logging.getLogger(__name__)
_MAX_RETAINED_OUTPUTS = 3

# Primitive list[int] / list[float] fields on Sample: list(x) copies in C (~10,000x faster than copy.deepcopy).
_PRIMITIVE_LIST_FIELDS = frozenset(
    {
        "tokens",
        "loss_mask",
        "rollout_log_probs",
        "teacher_log_probs",
        "opd_reverse_kl",
    }
)
# Scalars, frozen dataclasses (SampleLineage, RewardSpec, RolloutSamplingMask, StorePlan), and large
# post-generation replay numpy arrays that conversion never mutates in place (sharing avoids duplicating
# tens of GB per rollout step while Sample attribute rebinding stays isolated).
_SHARED_SAMPLE_FIELDS = frozenset(
    {
        "group_index",
        "index",
        "lineage",
        "rollout_id",
        "response",
        "response_length",
        "label",
        "remove_sample",
        "status",
        "generate_function_path",
        "max_response_len",
        "agent_function_path",
        "max_seq_len",
        "reward_spec",
        "routing_key",
        "trainer_model_id",
        "kv_cache_namespace",
        "request_priority",
        "non_generation_time",
        "rollout_sampling_mask",
        "rollout_store_plan",
        "rollout_routed_experts",
        "rollout_topk_token_ids",
        "rollout_topk_log_probs",
        "rollout_indexer_topk",
    }
)


def _clone_sample(sample: Sample) -> Sample:
    """Fast, exact Sample copy for output snapshotting without Python-level deepcopy over token/logprob lists.

    Unlike pickle, this keeps copy.deepcopy semantics for arbitrary user metadata (including lambdas and
    local classes) while avoiding O(N) Python-loop deepcopy over million-element int/float lists and
    redundant copies of immutable replay buffers.
    """
    cloned = object.__new__(type(sample))
    dst = cloned.__dict__
    for name, value in sample.__dict__.items():
        if value is None or name in _SHARED_SAMPLE_FIELDS:
            dst[name] = value
        elif name in _PRIMITIVE_LIST_FIELDS:
            dst[name] = list(value) if isinstance(value, list) else copy.deepcopy(value)
        elif name == "weight_versions" and isinstance(value, list):
            dst[name] = [
                WeightVersionsPerCall(
                    spans=list(call.spans),
                    prefill_spans=list(call.prefill_spans),
                    output_start=call.output_start,
                    prompt_tokens=call.prompt_tokens,
                )
                for call in value
            ]
        elif name in ("spec_info", "prefix_cache_info"):
            dst[name] = replace(value)
        elif name == "multimodal_train_inputs" and isinstance(value, dict):
            dst[name] = {k: v.clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v) for k, v in value.items()}
        elif name == "prompt" and isinstance(value, str):
            dst[name] = value
        elif name == "reward" and isinstance(value, (int, float, bool)):
            dst[name] = value
        else:
            dst[name] = copy.deepcopy(value)
    return cloned


def _clone_samples(node: Any) -> Any:
    if isinstance(node, Sample):
        return _clone_sample(node)
    if isinstance(node, list):
        return [_clone_samples(item) for item in node]
    return copy.deepcopy(node)


def _clone_entry(
    entry: "_OutputSnapshotEntry", *, phase: "_OutputSnapshotPhase | None" = None
) -> "_OutputSnapshotEntry":
    return _OutputSnapshotEntry(
        data=_clone_samples(entry.data),
        metadata=copy.deepcopy(entry.metadata),
        phase=entry.phase if phase is None else phase,
    )


def _minimal_samples_for_drop(node: Any) -> Any:
    """Keep only identity and store-ref metadata for batches that load() drops without replaying."""
    if isinstance(node, Sample):
        stub = Sample(
            group_index=node.group_index,
            index=node.index,
            lineage=node.lineage,
            rollout_id=node.rollout_id,
            rollout_store_plan=node.rollout_store_plan,
        )
        if node.rollout_store_plan is None and has_inline_replay(node):
            # Zero-byte marker so load() still classifies this batch as restored_inline_replay.
            stub.rollout_routed_experts = np.empty((0, 0, 0), dtype=np.int32)
        return stub
    if isinstance(node, list):
        return [_minimal_samples_for_drop(item) for item in node]
    return copy.deepcopy(node)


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

        if regenerated_on_restore(data, use_output_store=self._args.use_output_store):
            # load() discards this batch on restore rather than replaying it: avoid copying tokens/payloads,
            # keeping only lightweight stubs when store refs or sample-ownership logging need them on load().
            if not store_refs_of(data) and not self._args.enable_sample_ownership_checker:
                return
            self._snapshots[key] = _OutputSnapshotEntry(
                data=_minimal_samples_for_drop(data),
                metadata={},
                phase=_OutputSnapshotPhase.CAPTURED,
            )
        else:
            self._snapshots[key] = _clone_entry(
                _OutputSnapshotEntry(data=data, metadata=metadata, phase=_OutputSnapshotPhase.CAPTURED)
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
