import logging
from typing import Any

from miles.utils.audit_utils.sample_ownership.recorder import SampleOwnershipRecorder
from miles.utils.dp_schedule import DynamicGlobalBatch, TrainParallelConfig, compute_dynamic_global_batch
from miles.utils.output_store.dropped import record_dropped_samples
from miles.utils.types import Sample

logger = logging.getLogger(__name__)


def postprocess_rollout_data(
    args: Any, data: list[Any], train_parallel_config: TrainParallelConfig | None
) -> tuple[list[Sample], dict[str, Any]]:
    metadata = {}

    validate_compact_rollout_ids(data)

    # groups can mix depths: a compact rollout is a list of samples, a single-turn one is a bare sample
    data = list(_iter_samples(data))

    # Compact rollouts must not be trimmed by sample count; the schedule drops
    # whole trailing rollouts instead.
    is_compact = any(s.rollout_id is not None for s in data)

    if is_compact and args.use_dynamic_global_batch_size:
        # The DP schedule counts a compact batch in rollouts, so this is one step over all of them.
        if args.dynamic_global_batch_steps != 1:
            # refuse instead of training one step, which would silently ignore the flag
            raise ValueError(
                f"--dynamic-global-batch-steps {args.dynamic_global_batch_steps} does not apply to compact rollouts: "
                "a compact batch trains as one step over all of its rollouts"
            )
        metadata["dynamic_global_batch_size"] = len(
            {s.rollout_id if s.rollout_id is not None else s.index for s in data}
        )

    if not args.disable_rollout_trim_samples and not is_compact:
        if args.use_dynamic_global_batch_size:
            logger.info(f"Collected {len(data)} samples from rollout to train with dynamic global batch size")
            global_batch_size, num_steps = _compute_dynamic_global_batch(
                args, train_parallel_config=train_parallel_config, num_samples=len(data)
            )
            metadata["dynamic_global_batch_size"] = global_batch_size
        else:
            global_batch_size = args.global_batch_size
            num_steps = len(data) // global_batch_size

        # the trainer runs one step per global batch it receives, so keep exactly num_steps of them
        trim_len = num_steps * global_batch_size
        if trim_len != len(data):
            if trim_len == 0:
                raise ValueError(f"Not enough samples {len(data)} for global_batch_size {global_batch_size}")
            origin_data_length = len(data)
            record_dropped_samples(data[trim_len:])
            SampleOwnershipRecorder.log_dropped_groups(args=args, before=data, after=data[:trim_len], reason="trim")
            data = data[:trim_len]
            logger.info(f"trim number of samples from {origin_data_length} to {trim_len}")
        logger.info(f"Final collected {len(data)} samples from rollout to train")

    return data, metadata


def validate_compact_rollout_ids(node, depth=0):
    """Require compact leaves (``list[Sample]`` at depth >= 2, >1 sibling) to
    share a non-None ``rollout_id``; default rollout shapes skip validation."""
    if isinstance(node, Sample):
        return
    assert isinstance(node, list), f"unexpected rollout output node type: {type(node).__name__}"
    # a mixed-dataset group can hold bare samples next to compact lists; only an all-sample list is a leaf
    if node and all(isinstance(item, Sample) for item in node):
        if depth >= 2 and len(node) > 1:
            rids = [s.rollout_id for s in node]
            missing = [i for i, r in enumerate(rids) if r is None]
            assert not missing, (
                f"Compact rollout returned {len(node)} samples but rollout_id is unset on "
                f"positions {missing}. Set Sample.rollout_id on every sibling so the loss "
                "reducer can aggregate them as one rollout instead of N."
            )
            assert len(set(rids)) == 1, f"Sibling samples from one compact rollout must share rollout_id; got {rids}."
        return
    for item in node:
        validate_compact_rollout_ids(item, depth + 1)


def _iter_samples(node):
    if isinstance(node, Sample):
        yield node
        return
    for item in node:
        yield from _iter_samples(item)


def _first_sample(group):
    return _first_sample(group[0]) if isinstance(group[0], list) else group[0]


def _nested_sample_count(group) -> int:
    if not isinstance(group, list):
        return 1
    return sum(_nested_sample_count(item) for item in group)


def _compute_dynamic_global_batch(
    args: Any, train_parallel_config: TrainParallelConfig | None, num_samples: int
) -> DynamicGlobalBatch:
    """The global batch size and step count for ``--dynamic-global-batch-steps``; the rule is in
    ``compute_dynamic_global_batch``."""
    assert train_parallel_config is not None
    dp_size = train_parallel_config.dp_size
    steps = args.dynamic_global_batch_steps
    original_gbs = args.global_batch_size

    batch = compute_dynamic_global_batch(num_samples=num_samples, dp_size=dp_size, steps=steps)
    if num_samples < steps * dp_size:
        logger.warning(
            f"num_samples={num_samples} < steps * dp_size={steps * dp_size}, using dp_size as global_batch_size "
            f"for {batch.num_steps} steps"
        )

    wasted = num_samples - batch.num_steps * batch.global_batch_size

    if batch.global_batch_size != original_gbs or wasted > 0:
        logger.info(
            f"Dynamic global_batch_size: {original_gbs} -> {batch.global_batch_size} "
            f"(num_samples={num_samples}, dp_size={dp_size}, "
            f"num_steps={batch.num_steps}, wasted={wasted})"
        )

    return batch
