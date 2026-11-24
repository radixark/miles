"""Trie-packed micro-batches (--trie-packing): the step schedule, and each scheduled micro-batch as one trie row.

They take standard packing's places: ``get_data_iterator`` schedules a rollout's micro-batches with
``schedule_trie_micro_batches``, and ``get_batch`` lays each out as one trie row with ``fill_trie_batch``.
"""

import logging
from collections.abc import Mapping, Sequence

import torch
import torch.distributed as dist

from miles.backends.training_utils.data.trie_packing import (
    TriePackedLayout,
    pack_trie_bins,
    pack_trie_row,
    trie_logits_to_keep,
)
from miles.platforms import current_platform
from miles.utils.ft_utils.process_group_utils import GeneralPGUtil
from miles.utils.seqlen_balancing import expand_bins_by_splitting
from miles.utils.types import RolloutBatch

logger = logging.getLogger(__name__)

# The per-sample fields a micro-batch's trie row is laid out from
TRIE_ROW_KEYS = ("tokens", "response_lengths")


def trie_row_layout(samples: Mapping[str, Sequence], *, pad_multiple: int) -> TriePackedLayout:
    """The trie row of a micro-batch, from its samples' ``TRIE_ROW_KEYS`` fields, padded to a multiple of
    ``pad_multiple`` tokens."""
    return pack_trie_row(
        [tokens.tolist() for tokens in samples["tokens"]],
        samples["response_lengths"],
        pad_multiple=pad_multiple,
    )


def fill_trie_batch(batch: dict, *, pad_multiple: int) -> dict:
    """Fill a micro-batch as its trie row: shared prefixes stored once, at their logical positions.

    The model scores only the rows that predict a response (``logits_to_keep``), so the logits
    hold the responses back to back, in sample order (``response_only_logits``).
    """
    for key in ("adapter_slots", "multimodal_train_inputs", "witness_ids", "mrope_position_ids"):
        assert batch.get(key) is None, f"trie packing does not support {key}"
    layout = trie_row_layout(batch, pad_multiple=pad_multiple)
    device = current_platform.current_device()
    batch["unconcat_tokens"] = batch["tokens"]
    batch["tokens"] = layout.tokens.to(device).unsqueeze(0)
    batch["position_ids"] = layout.positions.to(device).unsqueeze(0)
    batch["trie_layout"] = layout
    batch["logits_to_keep"] = trie_logits_to_keep(layout, batch["response_lengths"]).to(device)
    batch["response_only_logits"] = True
    return batch


def schedule_trie_micro_batches(
    rollout_data: RolloutBatch,
    *,
    num_steps: int,
    num_local_gbs: int,
    max_tokens_per_gpu: int,
    dp_group,
) -> tuple[list[list[int]], list[int]]:
    """Per step, this rank's samples as prefix tries of at most ``max_tokens_per_gpu`` distinct tokens, split until
    every DP rank runs the same number of micro-batches: each micro-batch's samples, and the number of micro-batches
    per step."""
    tokens, total_lengths = rollout_data["tokens"], rollout_data["total_lengths"]
    steps, logical, physical = [], 0, 0
    for step in range(num_steps):
        start, end = step * num_local_gbs, (step + 1) * num_local_gbs
        tries = pack_trie_bins(
            [tokens[i].tolist() for i in range(start, end)],
            max_tokens_per_gpu,
        )
        steps.append([list(packed.tags) for packed in tries])
        logical += sum(total_lengths[start:end])
        physical += sum(packed.trie.num_tokens for packed in tries)
    logger.info(
        f"trie packing: {logical} tokens -> {physical} on this rank "
        f"({logical / max(physical, 1):.2f}x), tries per step {[len(bins) for bins in steps]}"
    )
    counts = torch.tensor([len(bins) for bins in steps], dtype=torch.int, device=current_platform.current_device())
    GeneralPGUtil.create(dp_group).all_reduce(counts, dp_group, op=dist.ReduceOp.MAX)
    num_microbatches = counts.tolist()
    micro_batch_indices = []
    for step, (bins, target) in enumerate(zip(steps, num_microbatches, strict=True)):
        start = step * num_local_gbs
        # splitting a trie gives up only the sharing between its two halves
        expand_bins_by_splitting(bins, target, total_lengths[start : start + num_local_gbs])
        assert len(bins) == target, f"step {step}: {num_local_gbs} samples cannot fill {target} trie micro-batches"
        micro_batch_indices.extend([[start + i for i in sorted(trie_bin)] for trie_bin in bins])
    return micro_batch_indices, num_microbatches
