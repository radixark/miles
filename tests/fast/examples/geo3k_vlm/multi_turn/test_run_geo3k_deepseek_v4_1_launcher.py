import pytest
from examples.geo3k_vlm.multi_turn.run_geo3k_deepseek_v4_1_multi_turn import ScriptArgs


def test_script_args_rejects_non_positive_lora_rank_in_lora_mode() -> None:
    with pytest.raises(ValueError, match="--lora-rank"):
        ScriptArgs(hardware="B300", train_mode="lora", lora_rank=0)
    with pytest.raises(ValueError, match="--lora-rank"):
        ScriptArgs(hardware="B300", train_mode="lora", lora_rank=-4)
    # full-parameter mode ignores lora_rank
    assert ScriptArgs(hardware="B300", train_mode="full", lora_rank=0).train_mode == "full"


def test_script_args_rejects_single_sample_for_grpo() -> None:
    with pytest.raises(ValueError, match="--n-samples-per-prompt"):
        ScriptArgs(hardware="B300", enable_dynamic_sampling=True, n_samples_per_prompt=1)
    with pytest.raises(ValueError, match="--n-samples-per-prompt"):
        ScriptArgs(hardware="B300", enable_dynamic_sampling=False, n_samples_per_prompt=1)
    assert ScriptArgs(hardware="B300", enable_dynamic_sampling=False, n_samples_per_prompt=2).n_samples_per_prompt == 2
