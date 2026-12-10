"""Infrastructure failures discard groups without changing task rewards."""

from argparse import Namespace
from dataclasses import dataclass

import pytest

from examples.experimental.beam_swe.rollout import generate
from miles.rollout.generate_hub import agentic_tool_call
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


@dataclass(frozen=True)
class _EvalInput:
    sample: Sample
    sampling_params: dict
    args: Namespace
    evaluation: bool = True


@pytest.mark.asyncio
async def test_a_contract_violation_stops_the_run_on_its_first_attempt(monkeypatch):
    """An eval retry or an abort would hide a grade the task breaks on every episode."""
    attempts = []

    async def violate(input):
        attempts.append(input)
        input.sample.metadata.update(status="contract_violation", error="SWE rewards must be binary")
        return Namespace(samples=input.sample)

    monkeypatch.setattr(agentic_tool_call, "generate", violate)
    input = _EvalInput(
        sample=Sample(index=0, prompt="fix task", metadata={"instance_id": "python__mypy-1"}),
        sampling_params={},
        args=Namespace(swe_eval_max_retries=2),
    )
    with pytest.raises(RuntimeError, match="python__mypy-1: SWE rewards must be binary"):
        await generate.generate(input)
    assert len(attempts) == 1
