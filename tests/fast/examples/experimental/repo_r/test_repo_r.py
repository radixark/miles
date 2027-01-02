from types import SimpleNamespace

import pytest
import torch

from examples.experimental.repo_r.repo_r_loss import RepoRConfig, compute_repo_r_policy_loss
from tests.fast.backends.training_utils.loss.loss_test_utils import make_args, make_parallel_state
from tests.fast.backends.training_utils.loss.test_training_logprob_reuse import process_group

from miles.backends.training_utils.loss import objective
from miles.backends.training_utils.loss.hub.math_utils import compute_policy_loss
from miles.utils.args.custom_function import CustomFunctionConfig
from miles.utils.args.custom_view import ImmutableNamespace

__all__ = ["process_group"]


@pytest.mark.parametrize("zeta", [0.0, 0.025, -0.025])
def test_repo_r_rescales_without_backpropagating_through_logp(zeta):
    logp = torch.tensor([-4.0, -4.0, -50.0, 0.0], requires_grad=True)
    old_logp = logp.detach().clone()
    advantages = torch.tensor([1.0, -1.0, -1.0, 0.0])
    args = SimpleNamespace(repo_r_zeta=zeta, eps_clip=0.2, eps_clip_high=0.28, eps_clip_c=None)

    actual, actual_clip = compute_repo_r_policy_loss(
        args=args, log_probs=logp, old_log_probs=old_logp, ppo_kl=old_logp - logp, advantages=advantages
    )
    expected_advantages = torch.tensor([1 + 4 * zeta, -1 + 4 * zeta, min(0.0, -1 + 50 * zeta), 0.0])
    expected, expected_clip = compute_policy_loss(
        old_logp - logp, expected_advantages, args.eps_clip, args.eps_clip_high
    )

    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual_clip, expected_clip)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), logp)[0], torch.autograd.grad(expected.sum(), logp)[0]
    )


@pytest.mark.parametrize("zeta", [float("nan"), float("inf"), -0.06, 0.06])
def test_repo_r_rejects_invalid_zeta(zeta):
    with pytest.raises(ValueError, match="repo_r_zeta"):
        RepoRConfig(repo_r_zeta=zeta)


def test_repo_r_dispatches_through_custom_loss(process_group):
    make_parallel_state()
    hook = CustomFunctionConfig(
        path="examples.experimental.repo_r.repo_r_loss.repo_r_loss_function",
        config=RepoRConfig(repo_r_zeta=0.025),
    )
    args = ImmutableNamespace(
        **dict(
            make_args(
                loss_type="custom_loss",
                custom_loss_function_path=hook,
                use_rollout_logprobs=True,
                observe_training_entropy=False,
                entropy_coef=0.0,
                true_on_policy_mode=False,
            )
        )
    )
    logits = torch.zeros(1, 4, 2, requires_grad=True)
    old_logp = torch.full((3,), -torch.log(torch.tensor(2.0)))
    batch = dict(
        unconcat_tokens=[torch.tensor([0, 1, 1, 0])],
        total_lengths=[4],
        response_lengths=[3],
        loss_masks=[torch.tensor([1, 0, 1])],
        advantages=[torch.tensor([1.0, 100.0, -1.0])],
        rollout_log_probs=[old_logp],
    )

    loss, _, _ = objective.loss_function(args, batch, 1, logits, num_rollouts=1)
    reference_logp = logits[0, [0, 2]].log_softmax(-1)[[0, 1], [1, 0]]
    expected_advantages = torch.tensor([1.0, -1.0]) - 0.025 * old_logp[[0, 2]]
    expected = -((reference_logp - old_logp[[0, 2]]).exp() * expected_advantages).mean()

    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(torch.autograd.grad(loss, logits)[0], torch.autograd.grad(expected, logits)[0])
