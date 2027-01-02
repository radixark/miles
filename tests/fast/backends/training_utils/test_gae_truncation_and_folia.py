"""CPU coverage for continuing-state GAE and counterfactual turn credit."""

from argparse import Namespace

import pytest
import torch
from tests.fast.backends.training_utils.loss.loss_test_utils import make_args, make_parallel_state

from miles.backends.training_utils import parallel
from miles.backends.training_utils.loss.hub.folia_credit import compute_folia_credit
from miles.backends.training_utils.loss.hub.math_utils import (
    get_advantages_and_returns,
    get_advantages_and_returns_batch,
)
from miles.backends.training_utils.loss.objective import compute_advantages_and_returns


@pytest.fixture(autouse=True)
def _parallel_state(monkeypatch):
    monkeypatch.setattr(parallel, "_parallel_state", None)
    return make_parallel_state()


def _single(**kwargs):
    # Two decisions, gamma = lambda = 1/2. With V_T = 4, delta_1 increases
    # by 2 and A_0 increases by 1/2. All values are exactly representable.
    return get_advantages_and_returns(5, 2, torch.tensor([1.0, 2.0]), torch.tensor([0.5, 3.0]), 0.5, 0.5, **kwargs)


def test_default_is_bit_identical_to_terminal_gae():
    # Frozen output of the original zero-bootstrap recursion.
    for kwargs in ({}, {"truncated": False, "bootstrap_value": 4.0}, {"truncated": True, "bootstrap_value": None}):
        advantages, returns = _single(**kwargs)
        assert torch.equal(advantages, torch.tensor([0.75, 1.0]))
        assert torch.equal(returns, torch.tensor([1.75, 3.0]))


@pytest.mark.parametrize("value", [4.0, torch.tensor([4.0], requires_grad=True)])
def test_continuing_state_changes_only_the_boundary_delta(value):
    advantages, returns = _single(truncated=True, bootstrap_value=value)
    assert torch.equal(advantages, torch.tensor([1.25, 3.0]))
    assert torch.equal(returns, torch.tensor([2.25, 5.0]))
    assert not advantages.requires_grad and not returns.requires_grad


def _batch(chunked, **kwargs):
    return get_advantages_and_returns_batch(
        total_lengths=[7, 6, 4],
        response_lengths=[4, 3, 1],
        values_list=[torch.tensor([1.0, 99.0, 2.0, 99.0]), torch.ones(3), torch.ones(1)],
        rewards_list=[torch.tensor([0.5, 99.0, 1.0, 99.0]), torch.zeros(3), torch.ones(1)],
        terminal_rewards=[2.0, 1.0, 2.0],
        qkv_format="thd",
        max_seq_lens=None,
        loss_masks=[torch.tensor([1, 0, 1, 0]), torch.ones(3), torch.zeros(1)],
        gamma=0.5,
        lambd=0.5,
        chunked=chunked,
        **kwargs,
    )


@pytest.mark.parametrize("chunked", [True, False])
def test_only_truncated_rows_bootstrap_at_last_trainable_token(chunked):
    terminal = _batch(chunked)
    advantages, returns = _batch(
        chunked, truncated=[True, False, True], bootstrap_values=[torch.tensor(4.0), 99.0, 99.0]
    )
    assert torch.equal(advantages[0], torch.tensor([1.25, 0.0, 3.0, 0.0]))
    assert torch.equal(returns[0], torch.tensor([2.25, 0.0, 5.0, 0.0]))
    for actual, baseline in zip((advantages, returns), terminal, strict=True):
        assert torch.equal(actual[1], baseline[1])
        assert torch.equal(actual[2], torch.zeros(1))


def test_bootstrap_input_must_be_scalar_and_batch_aligned():
    with pytest.raises(ValueError, match="scalar"):
        _single(truncated=True, bootstrap_value=torch.ones(2))
    with pytest.raises(ValueError, match="bootstrap_values"):
        _batch(True, truncated=[True] * 3, bootstrap_values=[1.0])
    with pytest.raises(ValueError, match="truncated"):
        _batch(True, truncated=[True], bootstrap_values=[1.0] * 3)


def _turns(normalization="conserve"):
    return dict(
        turn_spans=[(0, 3), (3, 5), (5, 7)],
        turn_rewards=[4.0, 100.0, 1.0],
        baselines=[1.0, 0.0, 2.0],
        normalization=normalization,
    )


@pytest.mark.parametrize(
    "normalization, expected",
    [
        ("broadcast", [3.0, 0.0, 3.0, 0.0, 0.0, -1.0, 0.0, 0.0]),
        ("conserve", [1.5, 0.0, 1.5, 0.0, 0.0, -1.0, 0.0, 0.0]),
        ("zero_mean", [1.0, 0.0, 1.0, 0.0, 0.0, -2.0, 0.0, 0.0]),
    ],
)
def test_counterfactual_credit_ignores_observations_and_empty_turns(normalization, expected):
    mask = torch.tensor([1, 0, 1, 0, 0, 1, 0, 0])
    credit = compute_folia_credit(mask, **_turns(normalization))
    assert torch.equal(credit, torch.tensor(expected))
    assert torch.equal(compute_folia_credit(torch.zeros_like(mask), **_turns(normalization)), torch.zeros(8))


def test_folia_respects_branch_baselines_and_does_not_change_value_targets():
    # Two sibling branches supply each other's outcome as their baseline.
    data = dict(
        log_probs=[torch.zeros(2) for _ in range(3)],
        rewards=[1.0, 0.0, 0.5],
        response_lengths=[2] * 3,
        total_lengths=[3] * 3,
        loss_masks=[torch.tensor([1, 0])] * 3,
        folia_credit=[
            dict(turn_spans=[(0, 2)], turn_rewards=[1.0], baselines=[0.0]),
            dict(turn_spans=[(0, 2)], turn_rewards=[0.0], baselines=[1.0]),
            None,
        ],
    )
    compute_advantages_and_returns(make_args(kl_coef=0.0), data)
    for adv, ret, delta, reward in zip(data["advantages"], data["returns"], [1, -1, 0], data["rewards"], strict=True):
        assert torch.equal(ret, torch.full((2,), reward))
        assert torch.equal(adv - ret, torch.tensor([delta, 0.0]))


def test_ppo_bootstrap_and_folia_compose_at_the_objective_boundary():
    data = dict(
        values=[torch.zeros(3)],
        rewards=[1.0],
        response_lengths=[3],
        total_lengths=[5],
        loss_masks=[torch.tensor([1, 0, 1])],
        truncated=[1],
        bootstrap_values=[4.0],
        folia_credit=[dict(turn_spans=[(0, 1), (2, 3)], turn_rewards=[2, 0], baselines=[1, 1])],
    )
    compute_advantages_and_returns(make_args(advantage_estimator="ppo", gamma=0.5, lambd=1.0, kl_coef=0.0), data)
    assert torch.equal(data["returns"][0], torch.tensor([1.5, 0.0, 3.0]))
    assert torch.equal(data["advantages"][0], torch.tensor([2.5, 0.0, 2.0]))


@pytest.mark.parametrize("spans", [[(-1, 1)], [(1, 1)], [(0, 4)], [(0, 2), (1, 3)]])
def test_rejects_invalid_or_overlapping_spans(spans):
    with pytest.raises(ValueError, match="span"):
        compute_folia_credit(
            torch.ones(3), turn_spans=spans, turn_rewards=[1] * len(spans), baselines=[0] * len(spans)
        )


def test_single_turn_centering_and_empty_trajectories():
    mask = torch.tensor([1, 0, 1])
    turns = dict(turn_spans=[(0, 3)], turn_rewards=[4.0], baselines=[1.0])
    assert torch.equal(compute_folia_credit(mask, **turns, normalization="zero_mean"), torch.zeros(3))
    assert torch.equal(compute_folia_credit(mask, turn_spans=[], turn_rewards=[], baselines=[]), torch.zeros(3))
    with pytest.raises(ValueError, match="one reward"):
        compute_folia_credit(mask, turn_spans=[(0, 1)], turn_rewards=[], baselines=[0.0])


def test_credit_is_normalized_before_context_parallel_slicing(_parallel_state):
    # T=8, prompt=2. Rank 0 sees response indices [0, 5], rank 1 sees [1, 2, 3, 4].
    for rank, expected in enumerate(([1.0, 1.0], [0.0, 1.0, 1.0, 0.0])):
        _parallel_state.cp = parallel.GroupInfo(rank=rank, size=2, group=None)
        data = dict(
            log_probs=[torch.zeros(len(expected))],
            rewards=[0.0],
            response_lengths=[6],
            total_lengths=[8],
            loss_masks=[torch.tensor([1, 0, 1, 1, 0, 1])],
            folia_credit=[dict(turn_spans=[(0, 6)], turn_rewards=[5.0], baselines=[1.0])],
        )
        compute_advantages_and_returns(make_args(kl_coef=0.0), data)
        assert torch.equal(data["advantages"][0], torch.tensor(expected))


def test_optional_columns_follow_the_rollout_partition():
    from miles.ray.rollout.train_data_conversion import split_train_data_by_dp_raw

    args = Namespace(balance_data=False, use_dynamic_batch_size=False)
    data = dict(tokens=[[i] for i in range(4)], truncated=[1, 0, 0, 1])
    for shard in split_train_data_by_dp_raw(args, data, dp_size=2):
        assert "bootstrap_values" not in shard and "folia_credit" not in shard
    data.update(bootstrap_values=[2.5, None, None, 1.0], folia_credit=[None, _turns(), None, _turns("broadcast")])
    for shard in split_train_data_by_dp_raw(args, data, dp_size=2):
        for key in ("truncated", "bootstrap_values", "folia_credit"):
            assert shard[key] == [data[key][i] for i in shard["partition"]]
