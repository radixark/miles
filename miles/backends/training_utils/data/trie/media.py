"""Media item identity, packing keys, and deduplicated tower inputs for trie-packed micro-batches.

Media placeholders merge on their item's content and whole span, so a trie row holds each item once, as one run.
With rollout routing replay, samples share a token only where their rollouts also routed it alike.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch

from miles.backends.training_utils.data.trie.layout import TriePackedLayout

# Above every vocabulary, so a media span's key never equals a token id.
_MEDIA_ID_BASE = 1 << 32


@dataclass(frozen=True)
class MediaItem:
    """One image or video of a sample: the token its placeholders hold, their runs of tokens in the sample, half-open
    and ascending (``placeholder_spans``; a video has one per frame, as text separates its frames), and its rows of
    each of the sample's processor tensors, half-open, under the processor's keys (``rows``): its slices of them are
    all the model's vision tower needs for it. ``content_id`` hashes those slices, equal for two items exactly when
    their inputs are.

    The trainer's token-space processor builds them (``token_space_media_process._sample_media_items``): the spans
    from where it placed each item in the sample, the rows as SGLang returns them (``return_item_rows``,
    sgl-project/sglang#55668).
    """

    placeholder_token_id: int
    placeholder_spans: tuple[tuple[int, int], ...]
    rows: dict[str, tuple[int, int]]
    content_id: int

    @classmethod
    def from_rows(
        cls,
        placeholder_token_id: int,
        placeholder_spans: tuple[tuple[int, int], ...],
        rows: dict[str, tuple[int, int]],
        sample_inputs: Mapping[str, torch.Tensor],
    ) -> MediaItem:
        """The item at ``rows`` of its sample's processor tensors ``sample_inputs``, its content hashed once."""
        digest = hashlib.blake2b(digest_size=8)
        for key, (start, end) in sorted(rows.items()):
            tensor = sample_inputs[key][start:end].detach().cpu().contiguous()
            digest.update(f"{key}:{tensor.dtype}:{tuple(tensor.shape)}:".encode())
            digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
        return cls(placeholder_token_id, placeholder_spans, rows, int.from_bytes(digest.digest(), "little"))

    @property
    def span(self) -> tuple[int, int]:
        """Its first placeholder to its last, half-open, with the text between a video's frames."""
        return self.placeholder_spans[0][0], self.placeholder_spans[-1][1]

    def inputs(self, sample_inputs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """The item's slices of its sample's processor tensors ``sample_inputs``."""
        return {key: sample_inputs[key][start:end] for key, (start, end) in self.rows.items()}


def trie_packing_keys(
    tokens: Sequence[torch.Tensor],
    *,
    media: Sequence[Sequence[MediaItem]] | None = None,
    routed_experts: Sequence[torch.Tensor] | None = None,
) -> list[list[int]]:
    """Each sample's packing key per token, which ``pack_trie_bins`` merges samples on in place of their tokens:
    samples share a token only where their keys agree.

    A token's key is its id. Across a media item's span, its first placeholder to its last (with the text between
    a video's frames), the keys are ids of the item's content and of the whole span, so samples share an item whole
    or not at all, as each item a trie row holds must be one run. Under rollout routing replay, a key also carries
    the routing the rollout recorded for its token (across a media item's span, the whole span's): a shared token
    replays one routing, but the rollout can route it differently for two samples (prefilled on different engines,
    or decoded in different batches).

    ``tokens[i]`` holds sample ``i``'s token ids (lengths vary by sample), ``media[i]`` its media items, and
    ``routed_experts[i]`` the experts the rollout routed each of them but the last to,
    ``[len(tokens[i]) - 1, layers, top_k]``.
    """
    packing_keys = []
    for index, sample in enumerate(tokens):
        token_ids = sample.tolist()
        rows = None
        if routed_experts is not None:
            rows = [row.tobytes() for row in routed_experts[index].flatten(1).numpy()] + [b""]
        keys = list(token_ids)
        for item in [] if media is None else media[index]:
            first, end = item.span
            span_id = _media_span_id(item, token_ids[first:end], None if rows is None else rows[first:end])
            keys[first:end] = [_MEDIA_ID_BASE + (span_id + offset) % (1 << 64) for offset in range(end - first)]
        if rows is not None:
            keys = [
                int.from_bytes(hashlib.blake2b(key.to_bytes(16, "little") + row, digest_size=8).digest(), "little")
                for key, row in zip(keys, rows, strict=True)
            ]
        packing_keys.append(keys)
    return packing_keys


def _media_span_id(item: MediaItem, span_tokens: Sequence[int], span_rows: Sequence[bytes] | None) -> int:
    """An id of a media item's content and of its span's tokens (and their replay rows, if any)."""
    digest = hashlib.blake2b(item.content_id.to_bytes(8, "little"), digest_size=8)
    for token in span_tokens:
        digest.update(token.to_bytes(8, "little"))
    if span_rows is not None:
        digest.update(b"".join(span_rows))
    return int.from_bytes(digest.digest(), "little")


def trie_media_inputs(
    layout: TriePackedLayout,
    media: Sequence[Sequence[MediaItem]],
    inputs: Sequence[Mapping[str, torch.Tensor]],
) -> dict[str, torch.Tensor] | None:
    """The micro-batch's media as its trie row holds them: each item once per run of the row, in row order, its
    slices of its sample's processor tensors concatenated key by key as standard packing concatenates samples'.

    ``media[i]`` holds sample ``i``'s items and ``inputs[i]`` its processor tensors, in micro-batch (pool) order.

    A model places an item's features at its placeholders in row order, so each item's span must be one run of the
    row, the items' runs must not interleave, and every placeholder of the row must be one of theirs. An item is fed
    once per run, not once per content: the same image after different text, or routed apart, is two runs.
    """
    # each run's item, its sample's tensors and its placeholder indices, by its start
    runs: dict[int, tuple[MediaItem, Mapping[str, torch.Tensor], torch.Tensor]] = {}
    for path, items, sample_inputs in zip(layout.sample_paths, media, inputs, strict=True):
        for item in items:
            first, end = item.span
            span = path[first:end]
            if not bool((span.diff() == 1).all()):
                raise AssertionError("a media item's span is split across the trie row")
            placeholder_rows = torch.cat([path[start:stop] for start, stop in item.placeholder_spans])
            runs.setdefault(int(span[0]), (item, sample_inputs, placeholder_rows))
    if not runs:
        return None
    ordered = [runs[start] for start in sorted(runs)]
    token_indices = torch.cat([item_token_indices for _, _, item_token_indices in ordered])
    if not bool((token_indices.diff() > 0).all()):
        raise AssertionError("media items' tokens interleave in the trie row")
    items = [item for item, _, _ in ordered]
    for placeholder_token_id in dict.fromkeys(item.placeholder_token_id for item in items):
        placeholders = int((layout.tokens == placeholder_token_id).sum())
        held = sum(
            stop - start
            for item in items
            if item.placeholder_token_id == placeholder_token_id
            for start, stop in item.placeholder_spans
        )
        if placeholders != held:
            raise AssertionError(
                f"the trie row holds {placeholders} placeholders {placeholder_token_id}, its items {held}"
            )
    fed = [item.inputs(sample_inputs) for item, sample_inputs, _ in ordered]
    keys = dict.fromkeys(key for item_inputs in fed for key in item_inputs)
    return {key: torch.cat([item_inputs[key] for item_inputs in fed if key in item_inputs]) for key in keys}
