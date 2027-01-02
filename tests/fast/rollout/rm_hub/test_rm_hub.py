from unittest.mock import MagicMock

import pytest

from miles.rollout.rm_hub import async_rm, batched_async_rm
from miles.utils.args.custom_function import CustomFunctionConfig
from miles.utils.async_utils import run
from miles.utils.function_registry import function_registry
from miles.utils.types import RewardSpec, Sample


@pytest.fixture
def mock_args():
    args = MagicMock()
    args.custom_rm_path = None
    args.rm_type = None
    args.rm_url = None
    return args


class TestAsyncRm:
    @pytest.mark.parametrize(
        "rm_type,response,label,expected",
        [
            ("math", r"\boxed{42}", "42", 1),
            (
                "math",
                r"<|open|>think<|sep|>work<|close|>think<|open|>response<|sep|>Answer: \boxed{42}<|close|>response",
                "42",
                1,
            ),
            ("math", r"\boxed{wrong}", "42", 0),
            ("math", r"so the answer is $\fbox{42}$.", "42", 1),
            ("f1", "hello world", "hello world", 1.0),
            ("dapo", "Answer: 42", "42", {"score": 1.0}),
            ("deepscaler", r"</think>\boxed{42}", "42", 1),
            ("gpqa", "Answer: A", "A", 1.0),
            ("boxed_f1", r"Final answer is \boxed{hello world}", "hello world", 1.0),
            ("boxed_math", r"<think>2+3=5</think> So the result is \boxed{5}.", "5", 1),
            ("boxed_math", r"<think>2+3=5</think> So the result is \boxed{6}.", "5", 0),
            ("boxed_deepscaler", r"<think>2+3=5</think> So the result is \boxed{5}.", "5", 1),
            ("boxed_gemma_math", r"thinking<channel|>So the result is \boxed{\frac{1}{2}}.", "0.5", 1),
            ("boxed_dapo", r"<think>2+3=5</think> So the result is \boxed{5}.", "5", {"score": 1.0}),
            ("boxed_dapo", r"<think>2+3=5</think> So the result is \boxed{6}.", "5", {"score": -1.0}),
            ("boxed_math", "no box here", "5", 0),
            # A box only inside unfinished reasoning must not count for graders that need a closer.
            ("boxed_deepscaler", r"<think>so \boxed{5} maybe", "5", 0),
            ("boxed_gemma_math", r"\boxed{5} thinking<channel|>the answer is 5", "5", 0),
        ],
    )
    def test_rm_types(self, mock_args, rm_type, response, label, expected):
        mock_args.rm_type = rm_type
        sample = Sample(prompt="", response=response, label=label)
        reward = run(async_rm(mock_args, sample))
        if isinstance(expected, dict):
            for k, v in expected.items():
                assert reward[k] == v
        else:
            assert reward == expected

    def test_f1_rm_partial(self, mock_args):
        mock_args.rm_type = "f1"
        sample = Sample(prompt="", response="hello", label="hello world")
        reward = run(async_rm(mock_args, sample))
        assert 0 < reward < 1

    def test_random_rm(self, mock_args):
        mock_args.rm_type = "random"
        sample = Sample(prompt="", response="anything", label="anything")
        reward = run(async_rm(mock_args, sample))
        assert reward in [0, 1]

    def test_deterministic_random_rm_returns_binary(self, mock_args):
        mock_args.rm_type = "deterministic_random"
        sample = Sample(prompt="", response="hello", label="", tokens=[1, 2, 3])
        reward = run(async_rm(mock_args, sample))
        assert reward in [0, 1]

    def test_deterministic_random_rm_is_deterministic(self, mock_args):
        mock_args.rm_type = "deterministic_random"
        sample = Sample(prompt="", response="hello world", label="", tokens=[10, 20])
        rewards = [run(async_rm(mock_args, sample)) for _ in range(5)]
        assert len(set(rewards)) == 1

    def test_deterministic_random_rm_differs_by_response(self, mock_args):
        mock_args.rm_type = "deterministic_random"
        samples = [Sample(prompt="", response=f"response_{i}", label="", tokens=[1, 2, 3]) for i in range(20)]
        rewards = [run(async_rm(mock_args, s)) for s in samples]
        assert 0 in rewards and 1 in rewards

    def test_deterministic_random_rm_differs_by_tokens(self, mock_args):
        """Same response with different tokens yields both reward values across many samples."""
        mock_args.rm_type = "deterministic_random"
        samples = [Sample(prompt="", response="same", label="", tokens=[i, i + 1, i + 2]) for i in range(20)]
        rewards = [run(async_rm(mock_args, s)) for s in samples]
        assert 0 in rewards and 1 in rewards

    def test_rm_type_from_metadata(self, mock_args):
        mock_args.rm_type = None
        sample = Sample(prompt="", response=r"\boxed{42}", label="42", metadata={"rm_type": "math"})
        reward = run(async_rm(mock_args, sample))
        assert reward == 1

    @pytest.mark.parametrize(
        "rm_type,match",
        [
            ("unknown_type", "not implemented"),
            ("", "not specified"),
        ],
    )
    def test_invalid_rm_type_raises(self, mock_args, rm_type, match):
        mock_args.rm_type = rm_type
        sample = Sample(prompt="", response="test", label="test")
        with pytest.raises(NotImplementedError, match=match):
            run(async_rm(mock_args, sample))


class TestBatchedAsyncRm:
    @pytest.mark.parametrize(
        "rm_type,samples_data,expected",
        [
            (
                "math",
                [(r"\boxed{42}", "42"), (r"\boxed{100}", "100"), (r"\boxed{wrong}", "42")],
                [1, 1, 0],
            ),
            (
                "f1",
                [("hello world", "hello world"), ("different", "something else")],
                [1.0, 0],
            ),
        ],
    )
    def test_batched_rm(self, mock_args, rm_type, samples_data, expected):
        mock_args.rm_type = rm_type
        samples = [Sample(prompt="", response=r, label=label) for r, label in samples_data]
        rewards = run(batched_async_rm(mock_args, samples))
        assert rewards == expected

    def test_group_rm_rejects_another_spec_custom_rm_path(self, mock_args):
        mock_args.group_rm = True
        mock_args.custom_rm_path = "global.batched_fn"
        samples = [
            Sample(prompt="", response="a", label="a"),
            Sample(prompt="", response="b", label="b", reward_spec=RewardSpec(custom_rm_path="row.fn")),
        ]
        with pytest.raises(ValueError, match=r"group samples \[1\]"):
            run(batched_async_rm(mock_args, samples))

    def test_without_group_rm_a_spec_function_scores_each_of_its_samples_alone(self, mock_args):
        mock_args.group_rm = False
        mock_args.custom_rm_path = CustomFunctionConfig(path="test.run_hook")
        samples = [Sample(response=r, reward_spec=RewardSpec(custom_rm_path="test.row_fn")) for r in ("a", "bb")]

        async def run_hook(args, value, **kwargs):
            pytest.fail("no sample is left for the run hook")

        async def row_fn(args, sample, **kwargs):
            assert isinstance(sample, Sample)
            return len(sample.response)

        with function_registry.temporary("test.run_hook", run_hook), function_registry.temporary(
            "test.row_fn", row_fn
        ):
            assert run(batched_async_rm(mock_args, samples)) == [1, 2]

    def _run_mixed_specs(self, args, run_hook, **kwargs):
        args.group_rm = False
        args.custom_rm_path = CustomFunctionConfig(path="test.run_hook")
        paths = [None, "test.row_fn", "test.run_hook", "test.row_fn"]
        samples = [Sample(index=i, reward_spec=RewardSpec(custom_rm_path=path)) for i, path in enumerate(paths)]

        async def row_fn(args, sample, *, scale=1):
            return -sample.index * scale

        with function_registry.temporary("test.run_hook", run_hook), function_registry.temporary(
            "test.row_fn", row_fn
        ):
            return run(batched_async_rm(args, samples, **kwargs))

    def test_without_group_rm_the_run_hook_gets_one_list_of_the_samples_no_spec_overrides(self, mock_args):
        run_hook_calls = []

        async def run_hook(args, samples, *, scale):
            run_hook_calls.append([sample.index for sample in samples])
            return [(100 + sample.index) * scale for sample in samples]

        assert self._run_mixed_specs(mock_args, run_hook, scale=10) == [1000, -10, 1020, -30]
        assert run_hook_calls == [[0, 2]]

    @pytest.mark.parametrize("count", [1, 3])
    def test_a_run_hook_returning_the_wrong_number_of_rewards_fails_among_spec_overrides(self, mock_args, count):
        async def run_hook(args, samples, **kwargs):
            return [0.5] * count

        with pytest.raises(ValueError, match="zip"):
            self._run_mixed_specs(mock_args, run_hook)

    def test_inplace_set_reward_field(self, mock_args):
        mock_args.rm_type = "math"
        samples = [
            Sample(prompt="", response=r"\boxed{42}", label="42"),
            Sample(prompt="", response=r"\boxed{100}", label="100"),
        ]
        result = run(batched_async_rm(mock_args, samples, inplace_set_reward_field=True))
        assert result is None
        assert samples[0].reward == 1
        assert samples[1].reward == 1

    def test_inplace_raises_on_existing_reward(self, mock_args):
        mock_args.rm_type = "math"
        samples = [Sample(prompt="", response=r"\boxed{42}", label="42", reward=0.5)]
        with pytest.raises(AssertionError, match="Overriding"):
            run(batched_async_rm(mock_args, samples, inplace_set_reward_field=True))

    def test_empty_samples(self, mock_args):
        mock_args.rm_type = "math"
        rewards = run(batched_async_rm(mock_args, []))
        assert rewards == []

    def test_mixed_rm_types_via_metadata(self, mock_args):
        mock_args.rm_type = None
        samples = [
            Sample(prompt="", response=r"\boxed{42}", label="42", metadata={"rm_type": "math"}),
            Sample(prompt="", response="hello", label="hello", metadata={"rm_type": "f1"}),
        ]
        rewards = run(batched_async_rm(mock_args, samples))
        assert rewards[0] == 1
        assert rewards[1] == 1.0
