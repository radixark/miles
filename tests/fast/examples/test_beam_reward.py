import asyncio
from types import SimpleNamespace

import pytest

from examples.beam.reward import reward

ANALYSIS = "<|channel|>analysis<|message|>"
FINAL = "<|end|><|start|>assistant<|channel|>final<|message|>"


def _score(response: str) -> dict:
    sample = SimpleNamespace(response=response, label="2", response_length=64)
    return asyncio.run(reward(SimpleNamespace(rollout_max_response_len=4096), sample))


@pytest.mark.parametrize(
    "response,correct",
    [
        (ANALYSIS + "1+1 is 2." + FINAL + "Answer: \\boxed{2}<|return|>", True),
        (ANALYSIS + "so the answer is \\boxed{2}", False),
        (ANALYSIS + "so \\boxed{2}." + FINAL + "It is 2.<|return|>", False),
    ],
    ids=["boxed_in_final", "cut_in_analysis", "final_without_a_box"],
)
def test_only_the_final_channel_is_scored(response, correct):
    """A response cut while still thinking must not be credited for an answer boxed in its analysis."""
    result = _score(response)
    assert result["acc"] is correct
    assert result["score"] == (1.0 if correct else -1.0)
