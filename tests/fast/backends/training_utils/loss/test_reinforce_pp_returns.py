"""CPU regression test for KL loss-masking in REINFORCE++ returns."""

import pytest
import torch

from miles.backends.training_utils.loss.hub.math_utils import get_reinforce_plus_plus_returns

from .loss_test_utils import make_parallel_state


@pytest.mark.parametrize("masked_value", [1.0, float("nan")])
def test_reinforce_pp_returns_gates_kl_by_loss_mask(masked_value):
    # Masked tokens (positions 1,2) carry KL; without gating their KL leaks backward
    # into the valid leading token, giving G_0 == -3.439 instead of the gated -1.729.
    make_parallel_state()
    returns = get_reinforce_plus_plus_returns(
        rewards=torch.tensor([0.0]),
        kl=[torch.tensor([1.0, masked_value, masked_value, 1.0])],
        loss_masks=[torch.tensor([1.0, 0.0, 0.0, 1.0])],
        response_lengths=[4],
        total_lengths=[4],
        kl_coef=1.0,
        gamma=0.9,
    )
    assert returns[0][0].item() == pytest.approx(-1.729)
