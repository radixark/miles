"""Prefix tries of token sequences, stored flat and compressed for custom attention layouts.

Every token sequence starts at position 0, never a suffix or a window. That is
what makes a token's depth in the trie equal its position in every sequence
running through it, which in turn is what lets the physical layout carry logical
positions. ``miles.utils.token_trie_builder`` builds these tries.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CompressedTrie:
    """A trie of token sequences, compressed and stored flat.

    Compressed: wherever the trie runs as a chain, tokens the sequences pass
    through without forking, the whole chain is one segment (``CompressedTrieSegment``)
    rather than one node per token. A segment ends where the sequences fork.

    Flat, in the sense of Abseil's ``flat_hash_map`` as against its
    ``node_hash_map``: the segments are one tuple in depth-first order, each
    naming its parent by index, instead of nodes linked by pointers.

    For example, three sequences that share their first tokens make a trie of
    five segments, one per box:

        [A B]-+-[C]-+-[D E]    A B C D E
              |     +-[F G]    A B C F G
              +-[H]            A B H

    Stored flat:

        segment       0  | 1 |  2  |  3  | 4
        token_ids    A B | C | D E | F G | H
        parent_index  -  | 0 |  1  |  1  | 0
        start_depth   0  | 2 |  3  |  3  | 2
    """

    segments: tuple[CompressedTrieSegment, ...]

    @property
    def num_tokens(self) -> int:
        """Tokens the trie stores: a token several sequences share counts once."""
        return sum(segment.length for segment in self.segments)

    def __post_init__(self) -> None:
        if not self.segments:
            raise ValueError("compressed trie requires at least one segment")
        active_ancestors: list[int] = []
        for index, segment in enumerate(self.segments):
            if not segment.token_ids:
                raise ValueError(f"trie segment {index} holds no tokens")
            if segment.parent_index is None:
                expected_start = 0
                active_ancestors = []
            else:
                if segment.parent_index >= index or segment.parent_index < 0:
                    raise ValueError(f"trie segment {index} has invalid parent {segment.parent_index}")
                if segment.parent_index not in active_ancestors:
                    raise ValueError(
                        "trie segments must be in depth-first order: "
                        f"parent {segment.parent_index} is not active for segment {index}"
                    )
                parent = self.segments[segment.parent_index]
                expected_start = parent.start_depth + parent.length
                active_ancestors = active_ancestors[: active_ancestors.index(segment.parent_index) + 1]
            if segment.start_depth != expected_start:
                raise ValueError(
                    f"trie segment {index} starts at depth {segment.start_depth}, expected {expected_start}"
                )
            active_ancestors.append(index)


@dataclass(frozen=True)
class CompressedTrieSegment:
    """One segment of a ``CompressedTrie`` (see its example): a chain of tokens with no
    fork inside, which a radix tree stores as one node. A sequence that enters it
    takes all of it or ends inside it: adding the sequence A B C D to the example
    changes no segment, since it ends inside [D E] rather than forking there."""

    # Index of the parent segment in ``CompressedTrie.segments``; None for a root.
    parent_index: int | None
    # The segment's tokens. They need not be vocabulary ids: building the trie
    # only compares them. A caller can key an image's or video's placeholders
    # on a hash of its content, for example, so that two prompts that differ
    # only in their image or video do not share it.
    token_ids: tuple[int, ...]
    # Depth of the segment's first token in the trie, which is its position in
    # every sequence through it.
    start_depth: int

    @property
    def length(self) -> int:
        return len(self.token_ids)


@dataclass(frozen=True)
class TriePackedSequences:
    """Token sequences packed into one capacity-bounded trie.

    ``trie`` holds their tokens, each once however many sequences share it. The
    other three fields hold one entry per sequence, even for a prefix or a copy
    of an earlier one, which changes no segment. Packed from the
    ``CompressedTrie`` example's sequences and then A B C D, tagged 0 to 3 in
    that order, ``trie`` is the example's and:

        sequence              A B C D E | A B C F G | A B H | A B C D
        tags                      0     |     1     |   2   |    3
        last_segment_indices      2     |     3     |   4   |    2
        lengths                   5     |     5     |   3   |    4

    A B C D reads back as the ancestors of segment 2 (``[A B]``, ``[C]``), then
    the first 4 - 3 = 1 token of ``[D E]``.

    The three per-sequence fields are parallel: entry ``i`` of each describes
    the same sequence, in ascending tag order.
    """

    trie: CompressedTrie
    # Each sequence's tag, as given to ``TokenTrieBuilder.add``: ``pack_trie_bins``
    # tags a sample with its position in the list it was handed. Bins partition
    # the sequences, so a bin has to record which ones it holds.
    tags: tuple[int, ...]
    # The index of the segment of ``trie`` holding each sequence's last token,
    # and the sequence's length. A sequence is a walk down from a root, so the
    # two locate all of it: the segment's ancestors, then its first
    # ``length - start_depth`` tokens.
    last_segment_indices: tuple[int, ...]
    lengths: tuple[int, ...]
