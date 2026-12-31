"""A prefix trie must lay out every sequence exactly, storing each shared prefix once."""

from __future__ import annotations

import random
from collections import Counter

import pytest

from miles.utils.compressed_trie import CompressedTrieSegment, TriePackedSequences
from miles.utils.token_trie_builder import TokenTrieBuilder, _common_prefix_end


def _read_back(packed: TriePackedSequences) -> list[tuple[int, ...]]:
    """Each sequence's tokens, rebuilt from the segment holding its last token and its length.

    The trie stores only those two per sequence, on the claim that they locate the whole sequence through the
    segments' parents. Every assertion about the layout below runs through this, so that claim is under test
    rather than assumed.
    """
    sequences = []
    for segment_index, length in zip(packed.last_segment_indices, packed.lengths, strict=True):
        segment = packed.trie.segments[segment_index]
        tokens = segment.token_ids[: length - segment.start_depth]
        while segment.parent_index is not None:
            segment = packed.trie.segments[segment.parent_index]
            tokens = segment.token_ids + tokens
        sequences.append(tokens)
    return sequences


def _ends_by_tag(packed: TriePackedSequences) -> list[tuple[int, int]]:
    """Each sequence's (last segment, length), in the order the sequences were added."""
    ends = dict(zip(packed.tags, zip(packed.last_segment_indices, packed.lengths, strict=True), strict=True))
    return [ends[tag] for tag in range(len(ends))]


def _pack_one(token_seqs: tuple[tuple[int, ...], ...]) -> TriePackedSequences:
    builder = TokenTrieBuilder()
    for index, token_seq in enumerate(token_seqs):
        builder.add(token_seq, tag=index)
    return builder.flatten()


def _assert_layout_matches_token_seqs(token_seqs: tuple[tuple[int, ...], ...]) -> None:
    """Every sequence reads back from its last segment and length, the trie holds each distinct prefix once, and
    its segments are maximal: none has exactly one child."""
    packed = _pack_one(token_seqs)
    for tag, sequence in zip(packed.tags, _read_back(packed), strict=True):
        assert sequence == token_seqs[tag]
    prefixes = {token_seq[:end] for token_seq in token_seqs for end in range(1, len(token_seq) + 1)}
    assert packed.trie.num_tokens == len(prefixes)
    children = Counter(segment.parent_index for segment in packed.trie.segments)
    assert all(children[index] != 1 for index in range(len(packed.trie.segments)))


def test_arbitrary_depth_trie_layout():
    token_seqs = ((1, 2, 3, 4), (1, 2, 3, 5), (1, 2, 6))

    packed = _pack_one(token_seqs)

    assert packed.trie.segments == (
        CompressedTrieSegment(None, (1, 2), 0),
        CompressedTrieSegment(0, (3,), 2),
        CompressedTrieSegment(1, (4,), 3),
        CompressedTrieSegment(1, (5,), 3),
        CompressedTrieSegment(0, (6,), 2),
    )
    assert _ends_by_tag(packed) == [(2, 4), (3, 4), (4, 3)]


def test_branching_mid_run_splits_the_shared_prefix():
    # The second sequence diverges inside the first sequence's run, so the run has
    # to be broken in two rather than the shared tokens re-emitted.
    token_seqs = ((1, 2, 3, 4, 5), (1, 2, 8, 9))

    packed = _pack_one(token_seqs)

    assert packed.trie.segments == (
        CompressedTrieSegment(None, (1, 2), 0),
        CompressedTrieSegment(0, (3, 4, 5), 2),
        CompressedTrieSegment(0, (8, 9), 2),
    )
    assert _ends_by_tag(packed) == [(1, 5), (2, 4)]
    _assert_layout_matches_token_seqs(token_seqs)


def test_duplicate_and_prefix_sequences_add_no_tokens():
    token_seqs = ((1, 2, 3), (1, 2, 3), (1, 2))

    packed = _pack_one(token_seqs)

    assert packed.trie.segments == (CompressedTrieSegment(None, (1, 2, 3), 0),)
    assert _ends_by_tag(packed) == [(0, 3), (0, 3), (0, 2)]
    _assert_layout_matches_token_seqs(token_seqs)


def test_a_sequence_ending_inside_another_leaves_its_run_whole():
    # A run is cut only where sequences fork, whichever of the two arrives first.
    for token_seqs in (((1, 2), (1, 2, 3)), ((1, 2, 3), (1, 2))):
        packed = _pack_one(token_seqs)

        assert packed.trie.segments == (CompressedTrieSegment(None, (1, 2, 3), 0),)
        _assert_layout_matches_token_seqs(token_seqs)


def test_a_fork_splits_the_sequences_ending_in_the_run_it_cuts():
    # (1, 2) ends inside the run (1, 2, 3); a later fork cuts that run before (1, 4) or right after (1, 2, 4) its end.
    for fork, expected in (
        (
            (1, 4),
            (
                CompressedTrieSegment(None, (1,), 0),
                CompressedTrieSegment(0, (2, 3), 1),
                CompressedTrieSegment(0, (4,), 1),
            ),
        ),
        (
            (1, 2, 4),
            (
                CompressedTrieSegment(None, (1, 2), 0),
                CompressedTrieSegment(0, (3,), 2),
                CompressedTrieSegment(0, (4,), 2),
            ),
        ),
    ):
        token_seqs = ((1, 2, 3), (1, 2), fork)
        packed = _pack_one(token_seqs)

        assert packed.trie.segments == expected
        _assert_layout_matches_token_seqs(token_seqs)


def test_insertion_cost_counts_only_the_tokens_a_sequence_adds():
    # Bin packing budgets on these numbers, so they have to stay exact.
    builder = TokenTrieBuilder()
    builder.add((1, 2, 3, 4), tag=0)

    assert builder.insertion_cost((1, 2, 9, 9)) == 2
    assert builder.insertion_cost((1, 2, 3, 4)) == 0
    assert builder.insertion_cost((1, 2)) == 0
    assert builder.insertion_cost((1, 2, 3, 4, 5, 6, 7)) == 3
    assert builder.insertion_cost((8, 9)) == 2
    assert builder.size == 4

    builder.add((1, 2, 9, 9), tag=1)
    assert builder.size == 6
    assert builder.flatten().trie.num_tokens == 6


def test_unrelated_sequences_form_independent_roots():
    token_seqs = ((1, 2, 3), (4, 5), (1, 2, 6))

    packed = _pack_one(token_seqs)

    assert packed.trie.segments == (
        CompressedTrieSegment(None, (1, 2), 0),
        CompressedTrieSegment(0, (3,), 2),
        CompressedTrieSegment(0, (6,), 2),
        CompressedTrieSegment(None, (4, 5), 0),
    )
    assert _ends_by_tag(packed) == [(1, 3), (3, 2), (2, 3)]
    _assert_layout_matches_token_seqs(token_seqs)


@pytest.mark.parametrize("seed", range(20))
def test_randomized_layout_matches_independent_sequences(seed):
    rng = random.Random(seed)
    next_token = 1
    token_seqs: list[tuple[int, ...]] = []
    for _ in range(12):
        if token_seqs and rng.random() < 0.8:
            source = rng.choice(token_seqs)
            token_seq = list(source[: rng.randrange(len(source) + 1)])
        else:
            token_seq = []
        extension_length = rng.randint(1, 8)
        token_seq.extend(range(next_token, next_token + extension_length))
        next_token += extension_length
        token_seqs.append(tuple(token_seq))
    token_seqs.extend((token_seqs[0], token_seqs[1][:-1] or token_seqs[1]))

    _assert_layout_matches_token_seqs(tuple(token_seqs))


def test_sequences_come_back_in_tag_order_whatever_order_they_were_added_in():
    builder = TokenTrieBuilder()
    for tag, token_seq in ((2, (1, 2, 8)), (0, (1, 2, 3, 4, 5)), (1, (1, 2, 3, 6, 7))):
        builder.add(token_seq, tag=tag)
    packed = builder.flatten()
    assert packed.tags == (0, 1, 2)
    assert _read_back(packed) == [(1, 2, 3, 4, 5), (1, 2, 3, 6, 7), (1, 2, 8)]


def test_common_prefix_end_finds_the_first_difference():
    rng = random.Random(2)
    for _ in range(500):
        seq_a = tuple(rng.randrange(2) for _ in range(rng.randint(1, 40)))
        seq_b = tuple(token if rng.random() < 0.95 else 1 - token for token in seq_a)
        start = rng.randint(0, len(seq_a) - 1)
        end = rng.randint(start, len(seq_a))

        expected = next((position for position in range(start, end) if seq_a[position] != seq_b[position]), end)

        assert _common_prefix_end(seq_a, seq_b, start, end) == expected
