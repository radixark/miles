"""Shared-prefix (trie) packing for training micro-batches.

GRPO rollout sequences can share long system prompts. Packing a micro-batch's samples into one prefix trie
stores and trains each shared token once: a token attends to its ancestors and itself, which one masked attention
call computes over the row in place (``TriePackedLayout.subtree_ends``).
Samples merge wherever their tokens agree, responses included, and each reads its rows back along its own
path through the trie, so its per-token values stay its own.

Media placeholders merge on their item's content and whole span, so a trie row holds each item once, as one run.

With rollout routing replay, samples share a token only where their rollouts also routed it alike.
"""

from __future__ import annotations

import dataclasses
import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch

from miles.utils.compressed_trie import CompressedTrie, TriePackedSequences
from miles.utils.token_trie_builder import TokenTrieBuilder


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
            data = sample_inputs[key][start:end].detach().cpu().contiguous().reshape(-1)
            digest.update(key.encode())
            digest.update(data.view(torch.uint8).numpy().tobytes())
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


def _pack_trie_bins_on_packing_keys(
    token_seqs: Sequence[Sequence[int]], max_bin_width: int | None, packing_keys: Sequence[Sequence[int]]
) -> list[TriePackedSequences]:
    """``pack_trie_bins`` on each sample's packing keys, with the token ids put back in the tries it returns."""
    token_ids = {}
    for sample, sample_packing_keys in zip(token_seqs, packing_keys, strict=True):
        token_ids.update(zip(sample_packing_keys, sample, strict=True))
    tries = pack_trie_bins(packing_keys, max_bin_width)
    return [
        dataclasses.replace(
            packed,
            trie=CompressedTrie(
                segments=tuple(
                    dataclasses.replace(segment, token_ids=tuple(token_ids[key] for key in segment.token_ids))
                    for segment in packed.trie.segments
                )
            ),
        )
        for packed in tries
    ]


def _find_best_fit_bin(
    bin_builders: Sequence[TokenTrieBuilder],
    token_seq: tuple[int, ...],
    max_bin_width: int,
) -> int | None:
    """The bin with the least room left after adding ``token_seq``, or ``None`` if it fits in none."""
    best: tuple[int, int] | None = None
    for bin_index, builder in enumerate(bin_builders):
        remaining = max_bin_width - builder.size - builder.insertion_cost(token_seq)
        if remaining < 0:
            continue
        candidate = (remaining, bin_index)
        if best is None or candidate < best:
            best = candidate
    return None if best is None else best[1]


def pack_trie_bins(
    token_seqs: Sequence[Sequence[int]],
    max_bin_width: int | None,
    packing_keys: Sequence[Sequence[int]] | None = None,
) -> list[TriePackedSequences]:
    """Best-fit samples into tries of at most ``max_bin_width`` tokens before padding; ``None`` sets no bound, so
    every sample goes in one trie.

    Each trie becomes one micro-batch row, whose memory grows with the tokens it stores, so the micro-batch
    schedule (``schedule_trie_micro_batches``) passes ``--max-tokens-per-gpu``, the budget set to what one GPU
    can train on at once.

    A sample longer than ``max_bin_width`` gets a trie of its own, as it trains alone under standard packing: no
    other sample fits beside it. Samples merge where their ``packing_keys`` agree (``trie_packing_keys``),
    else where their tokens do.
    """
    if packing_keys is not None:
        return _pack_trie_bins_on_packing_keys(token_seqs, max_bin_width, packing_keys)
    if max_bin_width is not None and max_bin_width <= 0:
        raise ValueError(f"max_bin_width must be positive, got {max_bin_width}")
    token_seqs = [tuple(token_seq) for token_seq in token_seqs]
    if not all(token_seqs):
        raise ValueError("samples must contain at least one token")

    # TODO: choosing the bins is a combinatorial optimization problem, and better strategies than this greedy one
    # likely exist. A sample costs less in a bin that already holds its prefix, so its size depends on the bin,
    # unlike in classic bin packing; best-fit's tightest fit can even pass over the bin that shares the most.
    bin_builders: list[TokenTrieBuilder] = []
    # Best-fit decreasing: place the long samples while the bins are still empty
    # and let short ones fill the gaps. Sorting on raw length rather than
    # insertion cost is deliberate, since that cost depends on what a bin
    # already holds, which is what this loop is still deciding.
    for sample_index in sorted(range(len(token_seqs)), key=lambda index: len(token_seqs[index]), reverse=True):
        token_seq = token_seqs[sample_index]
        if max_bin_width is None:  # no bound: the one trie
            bin_index = 0 if bin_builders else None
        else:
            bin_index = _find_best_fit_bin(bin_builders, token_seq, max_bin_width)
        if bin_index is None:
            bin_index = len(bin_builders)
            bin_builders.append(TokenTrieBuilder())
        bin_builders[bin_index].add(token_seq, tag=sample_index)
    return [builder.flatten() for builder in bin_builders]


@dataclass(frozen=True)
class TriePackedLayout:
    """A ``TriePackedSequences`` tensorized as one model-ready row: the trie's tokens flattened depth-first, plus what
    attention and the loss need to treat each sample as if it were alone.

    Entry ``p`` of ``tokens``, ``positions`` and ``subtree_ends`` is token ``p``'s id, logical position, and the end
    of its subtree: depth-first order puts a token's descendants right after it, up to ``subtree_ends[p]``. Attention
    reads the row in place: key ``p`` is visible to query ``q`` iff ``p <= q < subtree_ends[p]``. The positions alone
    fix the tree: a token's parent is the token before it if its position is one more, else the latest earlier token
    one position back. Trailing padding is a sequence of its own, at positions 0, 1, ....
    A sample is one rollout (miles' ``Sample``: a prompt and its response), packed as one sequence of the trie. Samples
    are named by their index in the pool handed to ``pack_trie_bins``, and the per-sample fields run in that order: in
    a row holding the whole pool, entry ``i`` is sample ``i``, as in standard packing. ``sample_paths[i]`` is sample
    ``sample_indices[i]``'s path through the trie: its tokens' indices in ``tokens``, position by position.
    """

    tokens: torch.Tensor
    positions: torch.Tensor
    subtree_ends: torch.Tensor
    sample_indices: tuple[int, ...]
    sample_paths: tuple[torch.Tensor, ...]

    @property
    def num_tokens(self) -> int:
        return self.tokens.numel()


def _subtree_ends(starts: list[int], lengths: list[int], ancestors: list[list[int]]) -> torch.Tensor:
    """Each token's ``TriePackedLayout.subtree_ends`` entry, from the segments' row starts, lengths and ancestor
    chains."""
    ends = [start + length for start, length in zip(starts, lengths, strict=True)]
    segment_subtree_ends = list(ends)
    for segment, chain in enumerate(ancestors):
        for ancestor in chain:
            segment_subtree_ends[ancestor] = max(segment_subtree_ends[ancestor], ends[segment])
    return torch.repeat_interleave(
        torch.tensor(segment_subtree_ends, dtype=torch.int32), torch.tensor(lengths, dtype=torch.long)
    )


def build_trie_layout(packed: TriePackedSequences, *, pad_multiple: int = 1) -> TriePackedLayout:
    """Lay out one packed trie for a micro-batch, padded to a multiple of ``pad_multiple`` tokens."""
    segments = packed.trie.segments
    lengths = [segment.length for segment in segments]
    start_positions = [segment.start_depth for segment in segments]
    physical_starts = [0] * len(segments)
    for index in range(1, len(segments)):
        physical_starts[index] = physical_starts[index - 1] + lengths[index - 1]
    ancestors: list[list[int]] = []
    for segment in segments:
        ancestors.append(
            [] if segment.parent_index is None else ancestors[segment.parent_index] + [segment.parent_index]
        )
    segment_token_indices = [
        torch.arange(start, start + length) for start, length in zip(physical_starts, lengths, strict=True)
    ]
    # a sample's path: its last segment's ancestors' tokens, then the first of that segment's own
    sample_paths = tuple(
        torch.cat([segment_token_indices[segment] for segment in [*ancestors[last], last]])[:length]
        for last, length in zip(packed.last_segment_indices, packed.lengths, strict=True)
    )

    unpadded_width = packed.trie.num_tokens
    padding = (-unpadded_width) % pad_multiple
    if padding:
        lengths = lengths + [padding]
        start_positions = start_positions + [0]
        physical_starts = physical_starts + [unpadded_width]
        ancestors = ancestors + [[]]
    token_ids = [token for segment in segments for token in segment.token_ids]
    tokens = torch.tensor(token_ids + [0] * padding, dtype=torch.long)
    positions = torch.cat(
        [torch.arange(start, start + length) for start, length in zip(start_positions, lengths, strict=True)]
    )
    return TriePackedLayout(
        tokens=tokens,
        positions=positions,
        subtree_ends=_subtree_ends(physical_starts, lengths, ancestors),
        sample_indices=tuple(packed.tags),
        sample_paths=sample_paths,
    )


def pack_trie_row(
    tokens: Sequence[Sequence[int]],
    response_lengths: Sequence[int],
    *,
    pad_multiple: int,
    packing_keys: Sequence[Sequence[int]] | None = None,
) -> TriePackedLayout:
    """The samples packed into one trie, laid out as one row, in their order: sample ``i``'s path is
    ``sample_paths[i]``."""
    # a response's first token is predicted from the last prompt token's row
    if any(len(sample) - response < 1 for sample, response in zip(tokens, response_lengths, strict=True)):
        raise ValueError("trie packing needs at least one prompt token per sample")
    (packed,) = pack_trie_bins(tokens, None, packing_keys)  # no bound: one trie
    return build_trie_layout(packed, pad_multiple=pad_multiple)


def trie_logits_to_keep(layout: TriePackedLayout, response_lengths: Sequence[int]) -> torch.Tensor:
    """The rows of a trie row (``pack_trie_row``) that predict each response's tokens, responses back to back.

    Row ``i`` of a sample predicts its token ``i + 1``, so a response of ``R`` tokens ending a sample of ``T``
    tokens is predicted by the sample's rows at positions ``T - R - 1 .. T - 2``. A row several samples share
    appears once for each, so each sample's loss reads its own copy.
    """
    rows = [path[-response - 1 : -1] for path, response in zip(layout.sample_paths, response_lengths, strict=True)]
    return torch.cat(rows) if rows else torch.empty(0, dtype=torch.long)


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


def trie_replay_rows(layout: TriePackedLayout, rows: Sequence[torch.Tensor]) -> torch.Tensor:
    """A trie row's per-token replay rows, from each sample's per-token rows in micro-batch (pool) order.

    ``rows[i]`` holds one row per token of sample ``i`` (``-1`` rows where the rollout recorded none, as for
    its final token). A token takes the row of a sample that holds it, at the token's logical
    position; padding tokens take ``-1`` rows. A token several samples share replays that one sample's
    rollout routing, which is each sharing sample's own when the row was packed on ``trie_packing_keys``.
    """
    missing = rows[0].new_full((1, *rows[0].shape[1:]), -1)
    offsets = torch.tensor([0] + [sample_rows.size(0) for sample_rows in rows]).cumsum(0)
    flat = torch.cat([*rows, missing])
    index = torch.full((layout.num_tokens,), flat.size(0) - 1)
    for sample, path in zip(layout.sample_indices, layout.sample_paths, strict=True):
        index[path] = offsets[sample] + torch.arange(path.numel())
    return flat.index_select(0, index.to(flat.device))
