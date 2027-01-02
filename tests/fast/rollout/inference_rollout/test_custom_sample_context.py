from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import pytest
from tests.fast.rollout.inference_rollout.conftest import make_eval_args, make_eval_prompt_dataset_cache, make_state
from tests.fast.rollout.test_sglang_rollout import _make_generate_args

from miles.rollout.base_types import GenerateFnInput, GenerateFnOutput
from miles.rollout.inference_rollout.inference_rollout_common import GenerateState, generate_and_rm_group
from miles.rollout.inference_rollout.inference_rollout_eval import eval_rollout_single_dataset
from miles.utils.types import Sample


async def _generate(input: GenerateFnInput) -> GenerateFnOutput:
    assert input.sample.metadata["in_context"]
    input.sample.response = "answer"
    input.sample.status = Sample.Status.COMPLETED
    input.sample.reward = 1.0
    return GenerateFnOutput(samples=input.sample)


async def _fail(input: GenerateFnInput) -> GenerateFnOutput:
    raise RuntimeError("generation failed")


def _make_args() -> Any:
    args = _make_generate_args()
    vars(args).update(make_eval_args())
    return args


class _RecordingContext:
    def __init__(self) -> None:
        self.entered: list[tuple[int, bool]] = []
        self.exited: list[int] = []

    @asynccontextmanager
    async def __call__(self, state: GenerateState, sample: Sample, evaluation: bool) -> AsyncIterator[None]:
        self.entered.append((sample.index, evaluation))
        sample.metadata["in_context"] = True
        try:
            yield
        finally:
            self.exited.append(sample.index)


class TestCustomSampleContext:
    async def test_a_group_runs_each_sample_inside_the_context(self):
        state = make_state(_generate, args=_make_args())
        state.sample_context = context = _RecordingContext()

        group = await generate_and_rm_group(state, [Sample(index=0), Sample(index=1)], sampling_params={})

        assert context.entered == [(0, False), (1, False)]
        assert sorted(context.exited) == [0, 1]
        assert [sample.response for sample in group] == ["answer", "answer"]

    async def test_evaluation_runs_each_sample_inside_the_context(self):
        args = _make_args()
        [dataset] = args.eval_datasets
        state = make_state(_generate, args=args)
        state.sample_context = context = _RecordingContext()

        result = await eval_rollout_single_dataset(state, dataset, make_eval_prompt_dataset_cache(args))

        assert context.entered == [(0, True), (1, True)]
        assert result[dataset.name]["rewards"] == [1.0, 1.0]

    async def test_the_context_exits_when_the_sample_fails(self):
        state = make_state(_fail, args=_make_args())
        state.sample_context = context = _RecordingContext()

        with pytest.raises(RuntimeError, match="generation failed"):
            await generate_and_rm_group(state, [Sample(index=0)], sampling_params={})

        assert context.exited == [0]
