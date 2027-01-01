import torch
from tests.fast.backends.training_utils.backend_owner_fixtures import native_backend_owner_state

from miles.backends.training_utils.loss.hub.advantages import compute_advantages

from .loss_test_utils import make_args

__all__ = ["native_backend_owner_state"]


def test_reinforce_plus_plus_keeps_fully_masked_rows_without_assigning_a_terminal_reward(
    native_backend_owner_state: None,
) -> None:
    args = make_args(advantage_estimator="reinforce_plus_plus", gamma=0.5, kl_coef=0.25)
    kl = [torch.ones(2), torch.tensor([2.0, 4.0, 0.0]), torch.empty(0)]
    advantages, returns = compute_advantages(
        args=args,
        kl=kl,
        rewards=[10.0, 5.0, 20.0],
        log_probs=None,
        loss_masks=[torch.zeros(2), torch.tensor([1, 1, 0]), torch.empty(0)],
        total_lengths=[4, 5, 2],
        response_lengths=[2, 3, 0],
    )

    # The active row gets 5 - 1 at the last trainable token, then -0.5 + 0.5 * 4 at the first.
    expected = [torch.zeros(2), torch.tensor([1.5, 4.0, 0.0]), torch.empty(0)]
    torch.testing.assert_close(returns, expected)
    torch.testing.assert_close(advantages, expected)
