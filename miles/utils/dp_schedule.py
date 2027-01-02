"""Per-rollout DP/microbatch scheduling (pack first, distribute second), computed on the rollout side."""

from __future__ import annotations

import functools
import logging
from collections.abc import Collection, Sequence
from typing import NamedTuple

from miles.utils.args.runtime import RolloutConfig, TrainerConfig
from miles.utils.flops_utils import ModelFlops, model_flops_from_hf_config
from miles.utils.hf_utils.config import load_hf_config
from miles.utils.pydantic_utils import FrozenStrictBaseModel
from miles.utils.seqlen_balancing import (
    expand_bins_by_splitting,
    first_fit_decreasing_pack,
    get_seqlen_balanced_partitions,
)
from miles.utils.trie.pack import pack_trie_schedule, trie_token_count

logger = logging.getLogger(__name__)


class TrainParallelConfig(FrozenStrictBaseModel):
    dp_size: int
    cp_size: int
    vpp_size: int | None
    microbatch_group_size_per_vp_stage: int | None
    independent_dp: bool
    supports_precomputed_schedule: bool
    # > 0: the backend computes a prefix of at least this many tokens shared by samples of one micro-batch once,
    # so the token budget counts shared prefixes once via pack_trie_bins
    share_prefix_min_tokens: int = 0

    @property
    def micro_batch_alignment(self) -> int:
        """Every step's micro-batch count is a multiple of this: one group per DP rank, of
        microbatch_group_size_per_vp_stage micro-batches under VPP."""
        return self.dp_size * (self.microbatch_group_size_per_vp_stage if (self.vpp_size or 1) > 1 else 1)


class DPSchedule(NamedTuple):
    partitions: list[list[int]]  # (num_ranks, num_local_samples): global sample indices
    # (num_ranks, num_local_microbatches, num_samples_in_microbatch): indices into partitions[rank]
    micro_batch_indices: list[list[list[int]]]
    num_microbatches: list[int]  # (num_steps,): shared micro-batch counts for every rank
    num_rollouts: list[int]  # (num_steps,): distinct rollout counts
    # (num_steps,): rollouts with at least one row in the step's micro-batches; the others cannot change the gradient
    num_trained_rollouts: list[int]
    # Micro-batches at the end of every rank's micro_batch_indices that are scored but never trained on.
    num_score_only_microbatches: int
    # rollouts with at least one row in any micro-batch, which the per-rollout rollout/* means average over
    num_scored_rollouts: int


class DynamicGlobalBatch(NamedTuple):
    global_batch_size: int  # samples per optimizer step, a multiple of the DP size
    num_steps: int  # optimizer steps; the samples after num_steps * global_batch_size are dropped


def compute_dynamic_global_batch(*, num_samples: int, dp_size: int, steps: int) -> DynamicGlobalBatch:
    """The batch of a rollout of ``num_samples`` under ``--use-dynamic-global-batch-size``.

    The batch is ``num_samples // steps`` rounded down to a multiple of ``dp_size``, never below ``dp_size``. Rounding
    down can fit more than ``steps`` batches (7 samples, DP size 2, 2 steps: a batch of 2 fits 3 times), so the step
    count is capped at ``steps``. A rollout trains ``steps`` steps when ``num_samples >= steps * dp_size``, and
    otherwise ``num_samples // dp_size`` steps of one sample per DP rank; at most ``steps * dp_size - 1`` samples are
    dropped. The rollout side trims each rollout with it, and the trainer replays the LR scheduler with it on resume.
    """
    assert num_samples >= 0 and dp_size >= 1 and steps >= 1, (num_samples, dp_size, steps)
    global_batch_size = max((num_samples // (steps * dp_size)) * dp_size, dp_size)
    return DynamicGlobalBatch(
        global_batch_size=global_batch_size, num_steps=min(num_samples // global_batch_size, steps)
    )


@functools.cache
def _model_flops(hf_checkpoint: str) -> ModelFlops | None:
    hf_config = load_hf_config(hf_checkpoint)
    try:
        return model_flops_from_hf_config(hf_config)
    except Exception as e:
        logger.warning(f"--balance-by-flops balances by token count, the HF config could not be sized: {e!r}")
        return None


def _calculate_workloads(step_lengths: list[int], args: TrainerConfig | RolloutConfig) -> list[float]:
    model_flops = _model_flops(args.hf_checkpoint)
    if model_flops is None:
        return list(step_lengths)
    return [model_flops.fwd_flops([sl]) for sl in step_lengths]


def rows_left_out(
    rows: list[int], rows_without_gradient: Collection[int], *, lengths: list[int], multiple_of: int
) -> set[int]:
    """The rows without gradient that leave training: the shortest of them stay to keep the row count a multiple
    of ``multiple_of``, at least one multiple, since every rank needs its micro-batches even without gradient."""
    without_gradient = [row for row in rows if row in rows_without_gradient]
    num_trained = len(rows) - len(without_gradient)
    num_kept = max(-(-num_trained // multiple_of), 1) * multiple_of
    return set(sorted(without_gradient, key=lambda row: (lengths[row], row))[num_kept - num_trained :])


def _expand_trie_bins_by_splitting(
    bins: list[list[int]],
    weights: list[int],
    target_count: int,
    lengths: list[int],
    trie_tokens: Sequence[Sequence[int]],
) -> None:
    """Grow trie bins in place to ``target_count`` by cutting along DFS prefix order.

    A contiguous cut in DFS order keeps sibling subtrees together instead of alternating
    samples from the same prompt into both halves.
    """
    while len(bins) < target_count:
        candidates = [(weights[idx], idx) for idx, batch in enumerate(bins) if len(batch) > 1]
        if not candidates:
            break
        _, idx = max(candidates)
        batch = bins[idx]
        total = sum(lengths[i] for i in batch)
        best_cut = 1
        best_diff = total
        prefix_sum = 0
        for cut in range(1, len(batch)):
            prefix_sum += lengths[batch[cut - 1]]
            diff = abs(total - 2 * prefix_sum)
            if diff < best_diff:
                best_diff = diff
                best_cut = cut
        left, right = batch[:best_cut], batch[best_cut:]
        bins[idx] = left
        bins.append(right)
        weights[idx] = trie_token_count([trie_tokens[i] for i in left])
        weights.append(trie_token_count([trie_tokens[i] for i in right]))


def _pack_dynamic_batches(
    lengths: list[int],
    *,
    max_tokens: int,
    align_to: int,
    rows: list[int],
    tokens: Sequence[Sequence[int]] | None,
    pad_multiple: int,
    workloads: list[float] | None = None,
) -> tuple[list[list[int]], list[int | float]]:
    """Pack step-local rows and weigh the final micro-batches after DP alignment."""
    if tokens is not None:
        # FSDP has TP=CP=1, so get_batch pads each row directly to this multiple.
        width = max_tokens // pad_multiple * pad_multiple
        if max(lengths) > width:
            raise ValueError(
                f"--trie-packing: longest sample ({max(lengths)}) exceeds usable width {width} "
                f"(--max-tokens-per-gpu={max_tokens}, padding multiple={pad_multiple})"
            )
        trie_tokens = [tokens[i] for i in rows]
        scheduled = pack_trie_schedule(trie_tokens, width)
        bins = [tags for tags, _ in scheduled]
        weights: list[int] = [num_tokens for _, num_tokens in scheduled]
        target = max((len(bins) + align_to - 1) // align_to * align_to, align_to)
        if target != len(bins):
            _expand_trie_bins_by_splitting(bins, weights, target, lengths, trie_tokens)
            assert (
                len(bins) == target
            ), f"{len(lengths)} rows cannot fill {target} micro-batches after maximal splitting"
        bins = [sorted(batch) for batch in bins]
        logger.info(f"Trie packing: {sum(lengths)} tokens -> {sum(weights)} distinct tokens in {len(bins)} rows")
        return bins, weights

    if workloads is not None:
        # FLOPs balancing estimates the bin count without enforcing a per-bin token cap.
        count = max(1, (sum(lengths) + max_tokens - 1) // max_tokens)
        if count >= len(lengths):
            bins = [[i] for i in range(len(lengths))]
        else:
            bins = get_seqlen_balanced_partitions(workloads, count, equal_size=False)
    else:
        bins = first_fit_decreasing_pack(lengths, max_tokens)

    target = max((len(bins) + align_to - 1) // align_to * align_to, align_to)
    if target != len(bins):
        expand_bins_by_splitting(bins, target, lengths)
        assert len(bins) == target, f"{len(lengths)} rows cannot fill {target} micro-batches after maximal splitting"

    costs = workloads if workloads is not None else lengths
    return bins, [sum(costs[i] for i in batch) for batch in bins]


def build_dp_schedule(
    args: TrainerConfig | RolloutConfig,
    train_parallel_config: TrainParallelConfig,
    total_lengths: list[int],
    *,
    global_batch_size: int,
    rollout_indices: list[int],
    tokens: Sequence[Sequence[int]] | None = None,
    rows_without_gradient: Collection[int] = (),
    score_rows_without_gradient: bool = False,
) -> DPSchedule:
    """Compute ``DPSchedule``;
    ``global_batch_size`` counts rollouts, not training samples.

    ``rows_without_gradient`` are samples whose loss cannot change the gradient. They stay in their step's
    rollout count, which normalizes the loss, and are left out of its micro-batches; with
    ``score_rows_without_gradient`` they come back as forward-only micro-batches after the last step."""
    dp_size = train_parallel_config.dp_size
    cp_size = train_parallel_config.cp_size
    vpp_size = train_parallel_config.vpp_size or 1
    mb_group = train_parallel_config.microbatch_group_size_per_vp_stage

    # micro-batch size per step must divide evenly across dp and vpp
    align_to = train_parallel_config.micro_batch_alignment

    if args.use_dynamic_batch_size:
        assert args.max_tokens_per_gpu is not None
        use_prefix_trie = train_parallel_config.share_prefix_min_tokens > 0
        if use_prefix_trie:
            assert tokens is not None and not args.balance_by_flops
        pack_rows = functools.partial(
            _pack_dynamic_batches,
            max_tokens=args.max_tokens_per_gpu * cp_size,
            tokens=tokens if use_prefix_trie else None,
            pad_multiple=args.data_pad_size_multiplier if use_prefix_trie else 1,
        )

    # Rollout can include multiple samples (compaction, subagent, fork, etc.)
    # Samples in the same rollout should be trained in the same step, or dropped together.
    rollout_id_to_sample_index: dict[int, list[int]] = {}
    for sample_pos, rid in enumerate(rollout_indices):
        rollout_id_to_sample_index.setdefault(rid, []).append(sample_pos)
    rollout_ids = list(rollout_id_to_sample_index.keys())

    # Plan the rollout count of each training step: full steps of global_batch_size,
    # plus (under --allow-partial-train-step) one smaller final step for the trailing
    # rollouts that would otherwise be dropped.
    num_full_steps = len(rollout_ids) // global_batch_size
    assert num_full_steps >= 1, (
        f"total rollouts ({len(rollout_ids)}) < global_batch_size ({global_batch_size}); "
        f"need at least one rollout per step."
    )
    num_rollouts = [global_batch_size] * num_full_steps
    leftover = len(rollout_ids) - num_full_steps * global_batch_size
    if leftover and args.allow_partial_train_step and args.use_dynamic_batch_size:
        leftover_samples = sum(len(rollout_id_to_sample_index[rid]) for rid in rollout_ids[-leftover:])
        if leftover_samples >= dp_size:
            num_rollouts.append(leftover)
        else:
            logger.info(f"partial step skipped: {leftover_samples} samples < dp_size {dp_size}")

    partitions: list[list[int]] = [[] for _ in range(dp_size)]
    micro_batch_indices: list[list[list[int]]] = [[] for _ in range(dp_size)]
    num_microbatches: list[int] = []
    num_trained_rollouts: list[int] = []
    untrained_indices: list[int] = []

    step_start = 0
    for step_num_rollouts in num_rollouts:
        picked_rollouts = rollout_ids[step_start : step_start + step_num_rollouts]
        step_start += step_num_rollouts
        sample_indices = [pos for rid in picked_rollouts for pos in rollout_id_to_sample_index[rid]]
        # The token cap is what lets a step be repacked after rows leave it. Rows that each fill a micro-batch
        # can only be split into as many micro-batches as there are rows, so the count stays a multiple of align_to.
        if args.use_dynamic_batch_size:
            left_out = rows_left_out(
                sample_indices, rows_without_gradient, lengths=total_lengths, multiple_of=align_to
            )
            untrained_indices += [pos for pos in sample_indices if pos in left_out]
            sample_indices = [pos for pos in sample_indices if pos not in left_out]
        num_trained_rollouts.append(len({rollout_indices[pos] for pos in sample_indices}))
        step_lengths = [total_lengths[i] for i in sample_indices]
        assert len(sample_indices) >= dp_size, (
            f"step of {step_num_rollouts} rollouts has {len(sample_indices)} samples < dp_size {dp_size}; "
            f"each step needs at least one sample per rank."
        )

        if args.use_dynamic_batch_size:
            workloads = _calculate_workloads(step_lengths, args) if args.balance_by_flops else None
            step_micro_batches, weights = pack_rows(
                step_lengths, rows=sample_indices, align_to=align_to, workloads=workloads
            )
        else:
            # Fixed-size chunks of micro_batch_size samples.
            assert args.micro_batch_size is not None
            n = len(step_lengths)
            step_micro_batches = [
                list(range(i, min(i + args.micro_batch_size, n))) for i in range(0, n, args.micro_batch_size)
            ]
            if len(step_micro_batches) % align_to != 0:
                raise AssertionError(
                    f"static path: micro-batch count ({len(step_micro_batches)}) is not a multiple of "
                    f"dp_size * mb_group ({align_to}); got "
                    f"step_size={len(sample_indices)}, micro_batch_size={args.micro_batch_size}, "
                    f"dp_size={dp_size}, mb_group={mb_group if vpp_size > 1 else 1}. "
                    f"Splitting static micro-batches would break the fixed-size invariant; adjust the config "
                    f"so step_size % (dp_size * micro_batch_size * mb_group) == 0."
                )

        num_microbatches.append(len(step_micro_batches) // dp_size)

        # Distribute the micro-batches across DP ranks, len(step_micro_batches) / dp_size each: strided
        # round-robin, or Karmarkar-Karp on micro-batch weights (tokens under --balance-data,
        # FLOPs under --balance-by-flops).
        if args.balance_data or args.balance_by_flops:
            if not args.use_dynamic_batch_size:
                weights = [sum(step_lengths[i] for i in micro_batch) for micro_batch in step_micro_batches]
            rank_micro_batch_ids = get_seqlen_balanced_partitions(weights, dp_size, equal_size=True)
        else:
            rank_micro_batch_ids = [list(range(rank, len(step_micro_batches), dp_size)) for rank in range(dp_size)]

        for rank, micro_batch_ids in enumerate(rank_micro_batch_ids):
            for k in micro_batch_ids:
                micro_batch = step_micro_batches[k]
                local_start = len(partitions[rank])
                partitions[rank].extend(sample_indices[i] for i in micro_batch)
                micro_batch_indices[rank].append(list(range(local_start, local_start + len(micro_batch))))

    num_score_only_microbatches = 0
    if score_rows_without_gradient and len(untrained_indices) >= dp_size:
        # rows that each fill a micro-batch give every rank the same count only in multiples of dp_size
        untrained_indices = untrained_indices[: len(untrained_indices) // dp_size * dp_size]
        lengths = [total_lengths[i] for i in untrained_indices]
        score_micro_batches, weights = pack_rows(lengths, rows=untrained_indices, align_to=dp_size)
        num_score_only_microbatches = len(score_micro_batches) // dp_size
        for rank, micro_batch_ids in enumerate(get_seqlen_balanced_partitions(weights, dp_size, equal_size=True)):
            for k in micro_batch_ids:
                local_start = len(partitions[rank])
                partitions[rank].extend(untrained_indices[i] for i in score_micro_batches[k])
                micro_batch_indices[rank].append(list(range(local_start, local_start + len(score_micro_batches[k]))))

    return DPSchedule(
        partitions=partitions,
        micro_batch_indices=micro_batch_indices,
        num_microbatches=num_microbatches,
        num_rollouts=num_rollouts,
        num_trained_rollouts=num_trained_rollouts,
        num_score_only_microbatches=num_score_only_microbatches,
        num_scored_rollouts=len({rollout_indices[pos] for partition in partitions for pos in partition}),
    )
