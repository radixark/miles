import random

import pytest

from miles.rollout.session.token_space import lcp_len


def _loop_lcp_len(a: list[int], b: list[int]) -> int:
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return n


@pytest.mark.parametrize(
    "a, b, expected",
    [
        ([], [], 0),
        ([], [1, 2], 0),
        ([1, 2, 3], [1, 2, 3], 3),
        ([1, 2], [1, 2, 3, 4], 2),
        ([1, 2, 3, 4], [1, 2], 2),
        ([9, 2, 3], [1, 2, 3], 0),
        ([1, 2, 9, 4], [1, 2, 3, 4], 2),
        ([1, 2, 3, 9], [1, 2, 3, 4], 3),
        ([1, 2, 3, 9], [1, 2, 3, 4, 5], 3),
        ([7], [8], 0),
    ],
    ids=[
        "both-empty",
        "one-empty",
        "equal",
        "strict-prefix",
        "strict-prefix-reversed",
        "mismatch-at-0",
        "mismatch-at-n-2",
        "mismatch-at-n-1",
        "mismatch-at-n-1-longer",
        "single-element-diff",
    ],
)
def test_lcp_len(a, b, expected):
    assert lcp_len(a, b) == expected


def test_lcp_len_matches_the_plain_loop():
    rng = random.Random(0)
    for _ in range(2000):
        a = [rng.randrange(3) for _ in range(rng.randrange(12))]
        b = a[: rng.randrange(len(a) + 1)] + [rng.randrange(3) for _ in range(rng.randrange(12))]
        assert lcp_len(a, b) == _loop_lcp_len(a, b), (a, b)
