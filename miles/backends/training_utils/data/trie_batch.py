"""Trie-packed micro-batches (--trie-packing): the step schedule, and each scheduled micro-batch as one trie row.

They take standard packing's places: ``get_data_iterator`` schedules a rollout's micro-batches with
``schedule_trie_micro_batches``, and ``get_batch`` lays each out as one trie row with ``fill_trie_batch``.
"""

import logging
from collections.abc import Mapping, Sequence

import torch
import torch.distributed as dist

from miles.backends.training_utils.data.token_space_media_process import resolved_media_items
from miles.backends.training_utils.data.trie_packing import (
    TriePackedLayout,
    pack_trie_bins,
    pack_trie_row,
    trie_logits_to_keep,
    trie_media_inputs,
    trie_packing_keys,
)
from miles.platforms import current_platform
from miles.utils.ft_utils.process_group_utils import GeneralPGUtil
from miles.utils.output_store.plan import is_segments_column
from miles.utils.seqlen_balancing import expand_bins_by_splitting
from miles.utils.types import RolloutBatch

logger = logging.getLogger(__name__)

# The per-sample fields a micro-batch's trie row is built from: trie_packing_keys only with media or under rollout
# routing replay, trie_media_items (the media its row feeds) only with media (trie_sample_fields)
TRIE_ROW_KEYS = ("tokens", "response_lengths", "trie_media_items", "trie_packing_keys")


def trie_row_layout(samples: Mapping[str, Sequence], *, pad_multiple: int) -> TriePackedLayout:
    """The trie row of a micro-batch, from its samples' ``TRIE_ROW_KEYS`` fields, padded to a multiple of
    ``pad_multiple`` tokens."""
    return pack_trie_row(
        [tokens.tolist() for tokens in samples["tokens"]],
        samples["response_lengths"],
        pad_multiple=pad_multiple,
        packing_keys=samples.get("trie_packing_keys"),
    )


def fill_trie_batch(batch: dict, *, pad_multiple: int) -> dict:
    """Fill a micro-batch as its trie row: shared prefixes stored once, at their logical positions.

    The model scores only the rows that predict a response (``logits_to_keep``), so the logits
    hold the responses back to back, in sample order (``response_only_logits``).
    The row's media are each item once, in token order (``trie_media_inputs``).
    """
    for key in ("adapter_slots", "witness_ids", "mrope_position_ids"):
        assert batch.get(key) is None, f"trie packing does not support {key}"
    layout = trie_row_layout(batch, pad_multiple=pad_multiple)
    device = current_platform.current_device()
    if batch.get("multimodal_train_inputs") is not None:
        assert batch.get("trie_media_items") is not None, "trie packing lays out no media for this model"
        batch["multimodal_train_inputs"] = trie_media_inputs(
            layout, batch["trie_media_items"], batch["multimodal_train_inputs"]
        )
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
    # the schedule packs as the trie rows will (trie_sample_fields), so their budget holds
    packing_keys = rollout_data.get("trie_packing_keys")
    tokens, total_lengths = rollout_data["tokens"], rollout_data["total_lengths"]
    steps, logical, physical = [], 0, 0
    for step in range(num_steps):
        start, end = step * num_local_gbs, (step + 1) * num_local_gbs
        tries = pack_trie_bins(
            [tokens[i].tolist() for i in range(start, end)],
            max_tokens_per_gpu,
            None if packing_keys is None else packing_keys[start:end],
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


def trie_sample_fields(rollout_data: RolloutBatch) -> dict[str, list]:
    """The per-sample fields trie rows are built from beyond tokens, computed once per rollout for the schedule and
    every pass's rows (``TRIE_ROW_KEYS``): with media or under rollout routing replay, each sample's packing keys
    as ``trie_packing_keys``; with media, each sample's media items, which the trainer's token-space processor built
    with its inputs (``resolved_media_items``), as ``trie_media_items``, for the rows to feed.

    Routing rows held in the output store are read per micro-batch, after the schedule, so their samples' keys leave
    the routing out.
    """
    fields, media = {}, None
    if (multimodal := rollout_data.get("multimodal_train_inputs")) is not None:
        media = fields["trie_media_items"] = resolved_media_items(multimodal)
    routed_experts = rollout_data.get("rollout_routed_experts")
    if routed_experts is not None and is_segments_column(routed_experts):
        routed_experts = None
    if routed_experts is not None or any(media or ()):
        tokens = rollout_data["tokens"]
        fields["trie_packing_keys"] = trie_packing_keys(tokens, media=media, routed_experts=routed_experts)
    return fields
