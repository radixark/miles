from typing import Any

import pytest
from tests.fast.rollout.inference_rollout.conftest import make_eval_args, make_eval_prompt_dataset_cache, make_state
from tests.fast.rollout.test_sglang_rollout import _make_generate_args

from miles.ray.rollout.metrics import log_eval_rollout_data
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
        args.sglang.base_args["dp_size"] = 1
        args.sglang.base_args["attn_dp_size"] = 1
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


async def _run_eval(
    monkeypatch: pytest.MonkeyPatch,
    *,
    legacy: bool,
    scored_reward: float | dict,
    reward_key: str | None = None,
    eval_reward_key: str | None = None,
    abort_first: bool = True,
) -> tuple[Any, dict]:
    """Evaluate one prompt twice; sample 0 aborts unscored unless ``abort_first`` is off."""

    async def generate(input: GenerateFnInput) -> GenerateFnOutput:
        input.sample.response = "answer"
        if abort_first and input.sample.index == 0:
            input.sample.status = Sample.Status.ABORTED
        else:
            input.sample.status = Sample.Status.COMPLETED
            input.sample.reward = scored_reward
        return GenerateFnOutput(samples=input.sample)

    args = _make_generate_args()
    vars(args).update(make_eval_args())
    args.reward_key = reward_key
    args.eval_reward_key = eval_reward_key
    args.sglang.base_args["dp_size"] = 1
    args.sglang.base_args["attn_dp_size"] = 1
    args.sglang.base_args["speculative_algorithm"] = None  # read by the eval metrics
    args.inference_runtime_mut_state = InferenceRuntimeMutState(engine_count=1, gpu_count=1)
    [dataset] = args.eval_datasets
    dataset.custom_generate_function_path = CustomFunctionConfig(path="test-dataset-generator")
    cache = make_eval_prompt_dataset_cache(args)
    state = make_state(generate, args=args)
    monkeypatch.setattr(sglang_rollout.SingletonMeta, "_instances", {})
    monkeypatch.setattr(sglang_rollout, "load_tokenizer", lambda *args, **kwargs: object())
    monkeypatch.setattr(sglang_rollout, "load_processor", lambda *args, **kwargs: None)
    monkeypatch.setattr(sglang_rollout, "EVAL_PROMPT_DATASET", cache)

    with function_registry.temporary("test-dataset-generator", generate):
        if legacy:
            result = await sglang_rollout.eval_rollout_single_dataset(args, 0, dataset)
        else:
            result = await eval_rollout_single_dataset(state, dataset, cache)
    return args, result


def _log_eval(monkeypatch: pytest.MonkeyPatch, args: Any, result: dict) -> dict:
    monkeypatch.setattr("miles.ray.rollout.metrics.tracking.log", lambda *args, **kwargs: None)
    return log_eval_rollout_data(0, args, result)


class TestAbortedSampleUnderARewardKey:
    """generate_and_rm leaves an aborted sample unscored, and the eval metrics count its None reward as 0."""

    @pytest.mark.parametrize("legacy", [False, True])
    async def test_the_aborted_sample_is_reported_as_without_a_reward_key(
        self, monkeypatch: pytest.MonkeyPatch, legacy: bool
    ) -> None:
        """--reward-key also sets --eval-reward-key, so eval and its metrics both read the key."""
        args, result = await _run_eval(
            monkeypatch,
            legacy=legacy,
            scored_reward={"reward_value": 1.0, "reward_cat": "success"},
            reward_key="reward_value",
            eval_reward_key="reward_value",
        )
        args.log_reward_category = "reward_cat"
        plain_args, plain_result = await _run_eval(monkeypatch, legacy=legacy, scored_reward=1.0)
        for eval_args in (args, plain_args):
            eval_args.log_passrate = True
            eval_args.n_samples_per_eval_prompt = 2

        rewards = result["fake_ds"]["rewards"]
        assert rewards == plain_result["fake_ds"]["rewards"] == [None, 1.0]
        metrics = _log_eval(monkeypatch, args, result)
        assert metrics == _log_eval(monkeypatch, plain_args, plain_result) | {"eval/fake_ds/error_cat/success": 0.5}
        assert metrics["eval/fake_ds"] == 0.5
        assert metrics["eval/fake_ds-none_reward_ratio"] == 0.5
        assert metrics["eval/fake_ds-pass@1"] == 0.5
        assert metrics["eval/fake_ds-pass@2"] == 1.0

    @pytest.mark.parametrize("legacy", [False, True])
    async def test_the_aborted_sample_is_reported_under_an_eval_only_reward_key(
        self, monkeypatch: pytest.MonkeyPatch, legacy: bool
    ) -> None:
        args, result = await _run_eval(
            monkeypatch, legacy=legacy, scored_reward={"score": 1.0, "acc": 0.0}, eval_reward_key="score"
        )

        assert result["fake_ds"]["rewards"] == [None, 1.0]
        assert result["fake_ds"]["rewards"][0] is None
        metrics = _log_eval(monkeypatch, args, result)
        assert metrics["eval/fake_ds"] == 0.5
        assert metrics["eval/fake_ds-none_reward_ratio"] == 0.5

    async def test_a_scored_reward_without_the_category_still_fails(self, monkeypatch: pytest.MonkeyPatch) -> None:
        args, result = await _run_eval(monkeypatch, legacy=False, scored_reward={"score": 1.0}, reward_key="score")
        args.log_reward_category = "reward_cat"

        with pytest.raises(KeyError, match="reward_cat"):
            _log_eval(monkeypatch, args, result)

    @pytest.mark.parametrize("legacy", [False, True])
    async def test_a_scored_reward_without_the_key_still_fails(
        self, monkeypatch: pytest.MonkeyPatch, legacy: bool
    ) -> None:
        with pytest.raises(KeyError, match="score"):
            await _run_eval(
                monkeypatch, legacy=legacy, scored_reward={"acc": 1.0}, eval_reward_key="score", abort_first=False
            )
