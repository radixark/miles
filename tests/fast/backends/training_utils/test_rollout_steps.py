"""Rollouts that return several samples train whole, from the DP split to the trainer's optimizer steps."""

from types import SimpleNamespace

import pytest
import torch
from tests.fast.ray.rollout.conftest import make_args
from tests.fast.train_parallel_config_utils import make_train_parallel_config

from miles.backends.training_utils.data import rollout as data_rollout
from miles.backends.training_utils.data.rollout import get_data_iterator, get_num_rollouts
from miles.ray.rollout.train_data_conversion import process_rollout_data_shard, split_train_data_by_dp

_DP_SIZE = 2


def _data(samples_per_rollout: list[int], **columns) -> dict:
    rollout_ids = [rollout for rollout, count in enumerate(samples_per_rollout) for _ in range(count)]
    n = len(rollout_ids)
    return {
        "tokens": [torch.tensor([1, 2, 3, 4])] * n,
        "response_lengths": [2] * n,
        "rewards": [1.0] * n,
        "truncated": [0] * n,
        "loss_masks": [torch.tensor([1, 1])] * n,
        "sample_indices": list(range(n)),
        "rollout_ids": rollout_ids,
        **{key: [value] * n for key, value in columns.items()},
    }


def _rollouts_and_divisor_per_step(monkeypatch, data: dict, *, global_batch_size: int, **overrides):
    """Per optimizer step, the rollouts every rank trains together and the count the loss divides by."""
    args = make_args(
        global_batch_size=global_batch_size,
        use_dynamic_batch_size=True,
        max_tokens_per_gpu=8,
        multi_lora=False,
        qkv_format="thd",
        multimodal_token_space_processing="multimodal_inputs" in data,
        **overrides,
    )
    args.backend = SimpleNamespace(global_batch_size=global_batch_size)
    state = SimpleNamespace(
        effective_dp=SimpleNamespace(size=_DP_SIZE, group=None),
        vpp_size=1,
        microbatch_group_size_per_vp_stage=None,
        cp=SimpleNamespace(size=1),
    )
    monkeypatch.setattr(data_rollout, "get_parallel_state", lambda: state)
    monkeypatch.setattr(data_rollout.current_platform, "current_device", lambda: torch.device("cpu"))
    # samples of one length give every rank the same micro-batch counts, so the reduction has nothing to change
    reduce = SimpleNamespace(all_reduce=lambda *args, **kwargs: None)
    monkeypatch.setattr(data_rollout.GeneralPGUtil, "create", lambda group: reduce)

    config = make_train_parallel_config(dp_size=_DP_SIZE, supports_precomputed_schedule=True)
    steps_per_rank, divisors = [], []
    for shard in split_train_data_by_dp(args, data, config):
        rows = list(shard["partition"])
        shard = process_rollout_data_shard(args, shard)
        (iterator,), counts = get_data_iterator(args, None, shard)
        micro_batches, steps = iter(iterator.microbatch_indices(sum(counts))), []
        for count in counts:
            steps.append({data["rollout_ids"][rows[i]] for _ in range(count) for i in next(micro_batches)})
        steps_per_rank.append(steps)
        divisors.append(get_num_rollouts(args, shard, len(counts)))
    assert divisors[0] == divisors[1]
    return [set.union(*ranks) for ranks in zip(*steps_per_rank, strict=True)], divisors[0]


_QWEN_VL = {"multimodal_train_inputs": {"image_grid_thw": torch.tensor([[1, 2, 2]])}}
_TOKEN_SPACE = {"multimodal_inputs": {"images": ["/shared/0.png"]}}
_KIMI_VL = {"multimodal_train_inputs": {"grid_thws": torch.tensor([[1, 2, 2]])}}


@pytest.mark.parametrize("media", [{}, _QWEN_VL, _TOKEN_SPACE], ids=["text", "tensors", "token_space"])
@pytest.mark.parametrize("samples_per_rollout", [[3, 1, 2, 2], [3, 1, 2, 1]], ids=["even", "odd"])
def test_the_global_batch_counts_rollouts(monkeypatch, media, samples_per_rollout):
    data = _data(samples_per_rollout, **media)
    assert _rollouts_and_divisor_per_step(monkeypatch, data, global_batch_size=2) == ([{0, 1}, {2, 3}], [2, 2])


def test_image_rollouts_take_a_dynamic_global_batch_size(monkeypatch):
    data = _data([3, 1, 2, 2], **_TOKEN_SPACE) | {"dynamic_global_batch_size": 4}
    steps = _rollouts_and_divisor_per_step(monkeypatch, data, global_batch_size=2, use_dynamic_global_batch_size=True)
    assert steps == ([{0, 1, 2, 3}], [4])


def test_media_the_trainer_expands_trains_whole_when_the_round_is_one_step(monkeypatch):
    data = _data([3, 1, 2, 2], **_KIMI_VL)
    assert _rollouts_and_divisor_per_step(monkeypatch, data, global_batch_size=8) == ([{0, 1, 2, 3}], [4])
    with pytest.raises(ValueError, match="4 rollouts arrived as 8 samples"):
        _rollouts_and_divisor_per_step(monkeypatch, _data([3, 1, 2, 2], **_KIMI_VL), global_batch_size=4)
