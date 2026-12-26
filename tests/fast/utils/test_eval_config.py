from tests.fast.fixtures.attribute_fixtures import AttributeProbe

from miles.utils.eval_config import EvalDatasetConfig, pick_from_args
from miles.utils.types import RewardSpec


class TestPickFromArgs:
    def test_pick_from_args_keeps_its_first_non_none_contract(self) -> None:
        """The existing picker skips missing and None values while retaining False."""
        assert pick_from_args(AttributeProbe(), ("missing", "value", "false_value")) is False
        assert pick_from_args(AttributeProbe(), ("missing", "value")) is None


class TestEvalDatasetRewardSpec:
    def test_only_a_dataset_custom_rm_path_becomes_a_reward_spec(self) -> None:
        """rm_type alone stays sample metadata, so --custom-rm-path keeps grading the dataset as before."""
        assert EvalDatasetConfig(name="aime", path="aime.jsonl", rm_type="math").reward_spec is None
        dataset = EvalDatasetConfig(name="aime", path="aime.jsonl", rm_type="math", custom_rm_path="pkg.grade")
        assert dataset.reward_spec == RewardSpec(custom_rm_path="pkg.grade")
