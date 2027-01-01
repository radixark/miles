from types import SimpleNamespace

import pytest
from tests.fast.rollout.inference_rollout.conftest import make_eval_args, make_eval_prompt_dataset_cache, make_state
from tests.fast.rollout.test_sglang_rollout import _make_generate_args

from miles.ray.rollout.metrics import _compute_zero_std_metrics
from miles.rollout import sglang_rollout
from miles.rollout.base_types import GenerateFnInput, GenerateFnOutput
from miles.rollout.inference_rollout.inference_rollout_eval import eval_rollout_single_dataset
from miles.utils.args.component_rollout import InferenceRuntimeMutState
from miles.utils.args.custom_function import CustomFunctionConfig
from miles.utils.function_registry import function_registry
from miles.utils.types import Sample


class TestEvalDatasetHook:
    @pytest.mark.parametrize("legacy", [False, True])
    async def test_dataset_hook_path_reaches_the_real_generation_dispatch(
        self, monkeypatch: pytest.MonkeyPatch, legacy: bool
    ) -> None:
        """Both evaluation engines unwrap typed dataset hooks before dispatching every generated sample."""
        captured: list[Sample] = []

        async def generate(input: GenerateFnInput) -> GenerateFnOutput:
            captured.append(input.sample)
            input.sample.response = "answer"
            input.sample.status = Sample.Status.COMPLETED
            input.sample.reward = 1.0
            return GenerateFnOutput(samples=input.sample)

        async def fallback(input: GenerateFnInput) -> GenerateFnOutput:
            raise AssertionError("Dataset generator must override the global generator")

        args = _make_generate_args()
        vars(args).update(make_eval_args())
        args.inference_runtime_mut_state = InferenceRuntimeMutState(engine_count=1, gpu_count=1)
        [dataset] = args.eval_datasets
        dataset.custom_generate_function_path = CustomFunctionConfig(path="test-dataset-generator")
        cache = make_eval_prompt_dataset_cache(args)
        state = make_state(fallback, args=args)
        monkeypatch.setattr(sglang_rollout.SingletonMeta, "_instances", {})
        monkeypatch.setattr(sglang_rollout, "load_tokenizer", lambda *args, **kwargs: object())
        monkeypatch.setattr(sglang_rollout, "load_processor", lambda *args, **kwargs: None)
        monkeypatch.setattr(sglang_rollout, "EVAL_PROMPT_DATASET", cache)

        with function_registry.temporary("test-dataset-generator", generate):
            if legacy:
                result = await sglang_rollout.eval_rollout_single_dataset(args, 0, dataset)
            else:
                result = await eval_rollout_single_dataset(state, dataset, cache)

        assert len(captured) == 2
        assert [sample.generate_function_path for sample in captured] == ["test-dataset-generator"] * 2
        assert result[dataset.name]["rewards"] == [1.0, 1.0]
        assert [sample.index for sample in result[dataset.name]["samples"]] == [0, 1]
        assert next(iter(cache.values())).samples[0].generate_function_path is None

    @pytest.mark.parametrize("legacy", [False, True])
    async def test_eval_samples_carry_prompt_group_index_for_zero_std(
        self, monkeypatch: pytest.MonkeyPatch, legacy: bool
    ) -> None:
        """Eval samples of one prompt share a group_index, so zero_std is per
        prompt instead of over the whole dataset as a single None group."""
        rewards_by_prompt = {"all-one": [1.0] * 4, "all-zero": [0.0] * 4, "mixed": [1.0, 0.0, 1.0, 0.0]}
        seen: dict[str, int] = {}

        async def generate(input: GenerateFnInput) -> GenerateFnOutput:
            prompt = input.sample.prompt
            nth = seen.get(prompt, 0)
            seen[prompt] = nth + 1
            input.sample.response = "answer"
            input.sample.status = Sample.Status.COMPLETED
            input.sample.reward = rewards_by_prompt[prompt][nth]
            return GenerateFnOutput(samples=input.sample)

        async def fallback(input: GenerateFnInput) -> GenerateFnOutput:
            raise AssertionError("Dataset generator must override the global generator")

        args = _make_generate_args()
        vars(args).update(make_eval_args())
        args.inference_runtime_mut_state = InferenceRuntimeMutState(engine_count=1, gpu_count=1)
        [dataset] = args.eval_datasets
        dataset.n_samples_per_eval_prompt = 4
        dataset.custom_generate_function_path = CustomFunctionConfig(path="test-dataset-generator")
        cache = make_eval_prompt_dataset_cache(args)
        next(iter(cache.values())).samples = [Sample(prompt=prompt) for prompt in rewards_by_prompt]
        state = make_state(fallback, args=args)
        monkeypatch.setattr(sglang_rollout.SingletonMeta, "_instances", {})
        monkeypatch.setattr(sglang_rollout, "load_tokenizer", lambda *args, **kwargs: object())
        monkeypatch.setattr(sglang_rollout, "load_processor", lambda *args, **kwargs: None)
        monkeypatch.setattr(sglang_rollout, "EVAL_PROMPT_DATASET", cache)

        # Second of two datasets: ids interleave (1, 3, 5) so they cannot
        # collide with the first dataset's prompts in a flattened eval dump.
        with function_registry.temporary("test-dataset-generator", generate):
            if legacy:
                result = await sglang_rollout.eval_rollout_single_dataset(
                    args, 0, dataset, dataset_index=1, num_datasets=2
                )
            else:
                result = await eval_rollout_single_dataset(state, dataset, cache, dataset_index=1, num_datasets=2)

        samples = result[dataset.name]["samples"]
        assert [sample.group_index for sample in samples] == [1] * 4 + [3] * 4 + [5] * 4
        metrics = _compute_zero_std_metrics(SimpleNamespace(advantage_estimator="grpo", reward_key=None), samples)
        assert metrics["zero_std/percentage"] == pytest.approx(2 / 3)
        assert metrics["zero_std/all_zero_percentage"] == pytest.approx(1 / 3)
        assert metrics["zero_std/all_one_percentage"] == pytest.approx(1 / 3)
        assert metrics["zero_std/count_0.0"] == 1
        assert metrics["zero_std/count_1.0"] == 1
