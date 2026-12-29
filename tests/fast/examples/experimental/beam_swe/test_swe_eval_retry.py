"""Evaluation retries replace technical failures, never valid zero rewards."""

import asyncio
from argparse import Namespace
from dataclasses import dataclass

import pytest

from examples.experimental.beam_swe.rollout.eval_retry import generate_with_retries
from miles.utils.types import Sample


@dataclass(frozen=True)
class EpisodeInput:
    sample: Sample
    sampling_params: dict
    evaluation: bool
    args: Namespace


class EpisodeSequence:
    def __init__(self, rewards):
        self.rewards = iter(rewards)
        self.inputs = []

    async def __call__(self, input):
        self.inputs.append(input)
        assert input.sample.response == ""
        assert input.sampling_params == {"sampling_seed": 42}
        reward = next(self.rewards)
        input.sample.response = "attempt trace"
        input.sample.metadata.update(status="sandbox_failed" if reward is None else "completed", reward=reward)
        return Namespace(samples=input.sample)


def _input(evaluation=True, retries=2):
    return EpisodeInput(
        args=Namespace(swe_eval_max_retries=retries),
        sample=Sample(index=7, prompt="fix task", metadata={"instance_id": "task"}),
        sampling_params={"sampling_seed": 42},
        evaluation=evaluation,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("reward", [0.0, 1.0])
async def test_retry_stops_at_first_scored_episode(reward):
    episodes = EpisodeSequence([None, reward])
    input = _input()
    output = await generate_with_retries(input, episodes)
    assert len(episodes.inputs) == 2
    assert output.samples.index == 7
    assert output.samples.metadata["reward"] == reward
    assert output.samples.metadata["eval_retry_count"] == 1
    assert output.samples.metadata["eval_failed_attempts"][0][0]["response"] == "attempt trace"
    assert input.sample.response == ""
    assert "reward" not in input.sample.metadata


@pytest.mark.asyncio
async def test_exhaustion_preserves_missing_reward():
    episodes = EpisodeSequence([None, None, None])
    output = await generate_with_retries(_input(), episodes)
    assert len(episodes.inputs) == 3
    assert output.samples.reward is None
    assert output.samples.status == Sample.Status.ABORTED
    assert output.samples.metadata["eval_retry_exhausted"] is True
    assert len(output.samples.metadata["eval_failed_attempts"]) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("evaluation,reward", [(True, 0.0), (True, 1.0), (False, None)])
async def test_scored_episodes_and_training_are_not_retried(evaluation, reward):
    episodes = EpisodeSequence([reward])
    await generate_with_retries(_input(evaluation=evaluation), episodes)
    assert len(episodes.inputs) == 1


@pytest.mark.asyncio
async def test_cancellation_propagates():
    async def cancelled(input):
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await generate_with_retries(_input(), cancelled)


@pytest.mark.asyncio
async def test_invalid_retry_limit_is_rejected():
    with pytest.raises(ValueError, match="non-negative"):
        await generate_with_retries(_input(retries=-1), EpisodeSequence([]))


@pytest.mark.asyncio
async def test_list_outputs_and_collection_abort_are_retried():
    episodes = EpisodeSequence([None, 0.0])

    async def collect(input):
        output = await episodes(input)
        if len(episodes.inputs) == 1:
            output.samples.metadata = {"instance_id": "task"}
            output.samples.status = Sample.Status.ABORTED
        return Namespace(samples=[output.samples])

    output = await generate_with_retries(_input(), collect)
    assert len(episodes.inputs) == 2
    assert len(output.samples) == 1
    assert output.samples[0].metadata["reward"] == 0.0


@pytest.mark.asyncio
async def test_zero_retries_preserves_unscored_episode():
    episodes = EpisodeSequence([None])
    output = await generate_with_retries(_input(retries=0), episodes)
    assert len(episodes.inputs) == 1
    assert output.samples.status == Sample.Status.ABORTED
    assert output.samples.reward is None


@pytest.mark.asyncio
async def test_unexpected_exception_propagates():
    async def broken(input):
        raise ValueError("invalid provenance")

    with pytest.raises(ValueError, match="invalid provenance"):
        await generate_with_retries(_input(), broken)
