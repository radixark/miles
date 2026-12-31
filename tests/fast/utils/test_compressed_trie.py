"""A compressed trie must refuse segments that do not each start where their parent ends."""

import pytest

from miles.utils.compressed_trie import CompressedTrie, CompressedTrieSegment


@pytest.mark.parametrize(
    ("segments", "message"),
    [
        pytest.param(
            (
                CompressedTrieSegment(parent_index=None, token_ids=(1,), start_depth=0),
                CompressedTrieSegment(parent_index=None, token_ids=(2, 3), start_depth=5),
            ),
            "segment 1 starts at depth 5, expected 0",
            id="root-off-depth-0",
        ),
        pytest.param(
            (
                CompressedTrieSegment(parent_index=None, token_ids=(1, 2), start_depth=0),
                CompressedTrieSegment(parent_index=0, token_ids=(3,), start_depth=1),
            ),
            "segment 1 starts at depth 1, expected 2",
            id="child-not-continuing-its-parent",
        ),
    ],
)
def test_a_malformed_compressed_trie_is_rejected(segments, message):
    """The layout gathers a segment's ancestors as its first ``start_depth`` keys, so a segment that does not start
    where its parent ends would gather keys that are not there."""
    with pytest.raises(ValueError, match=message):
        CompressedTrie(segments=segments)
