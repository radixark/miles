"""Infrastructure failures discard groups without changing task rewards."""

import pytest

from examples.experimental.beam_swe.rollout import generate
from miles.utils.types import Sample


@pytest.mark.parametrize("metadata", [{"status": "sandbox_failed"}, {}], ids=["sandbox_failed", "agent_died"])
def test_partial_trajectory_is_aborted_without_reward(metadata):
    """An episode with no verifier outcome must not reach the reward, which fails the run on it."""
    sample = Sample(tokens=[1, 2], reward=1, metadata=metadata)
    generate.apply_sandbox_outcome([sample])
    assert sample.status == Sample.Status.ABORTED
    assert sample.reward is None


@pytest.mark.parametrize("reward", [0, 1])
def test_valid_task_reward_is_preserved(reward):
    sample = Sample(status=Sample.Status.COMPLETED, reward=reward, metadata={"status": "completed"})
    generate.apply_sandbox_outcome([sample])
    assert sample.status == Sample.Status.COMPLETED
    assert sample.reward == reward
