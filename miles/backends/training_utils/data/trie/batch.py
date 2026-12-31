"""Lay out a scheduled micro-batch as one trie row."""

from collections.abc import Mapping, Sequence

import torch

from miles.backends.training_utils.data.token_space_media_process import resolved_media_items
from miles.backends.training_utils.data.trie.layout import TriePackedLayout, pack_trie_row, trie_logits_to_keep
from miles.backends.training_utils.data.trie.media import trie_media_inputs, trie_packing_keys
from miles.platforms import current_platform
from miles.utils.media_refs import has_media
from miles.utils.output_store.plan import is_segments_column
from miles.utils.types import RolloutBatch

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


def trie_schedule_keys(data: Mapping[str, Sequence]) -> Sequence[Sequence[int]]:
    """Rollout-side packing keys for ``build_dp_schedule``: incorporate inline rollout routing when present, and give
    each sample with unprocessed media a unique root key so budgeting does not assume sharing before the trainer
    hashes processed media."""
    schedule_tokens: Sequence[Sequence[int]] = data["tokens"]
    if "rollout_routed_experts" in data:
        schedule_tokens = trie_packing_keys(
            [torch.as_tensor(row) for row in schedule_tokens],
            routed_experts=[torch.as_tensor(row) for row in data["rollout_routed_experts"]],
        )
    if "multimodal_inputs" in data:
        schedule_tokens = [
            [-1 - i, *row[1:]] if has_media(media) else row
            for i, (row, media) in enumerate(zip(schedule_tokens, data["multimodal_inputs"], strict=True))
        ]
    return schedule_tokens
