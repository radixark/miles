"""Lay out a scheduled micro-batch as one trie row."""

from collections.abc import Mapping, Sequence

from miles.backends.training_utils.data.trie_packing import (
    TriePackedLayout,
    pack_trie_row,
    trie_logits_to_keep,
)
from miles.platforms import current_platform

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
