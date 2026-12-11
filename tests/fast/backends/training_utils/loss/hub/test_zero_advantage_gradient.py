from argparse import Namespace

import pytest
import torch
from tests.fast.backends.training_utils.backend_owner_fixtures import native_backend_owner_state, policy_backend_args

from miles.backends.training_utils.loss.objective import compute_advantages_and_returns, loss_function

__all__ = ["native_backend_owner_state", "policy_backend_args"]

_VOCAB = 5
_ADVANTAGES = (0.75, 0.0, -1.25, 0.0)
_RESPONSE_LENGTHS = (3, 6, 4, 2)


def _micro_batch(row: int) -> dict:
    length = _RESPONSE_LENGTHS[row]
    generator = torch.Generator().manual_seed(row)
    return {
        "advantages": [torch.full((length,), _ADVANTAGES[row])],
        "log_probs": [torch.log(torch.rand(length, generator=generator) * 0.8 + 0.1)],
        "rollout_log_probs": [torch.log(torch.rand(length, generator=generator) * 0.8 + 0.1)],
        "unconcat_tokens": [torch.randint(_VOCAB, (length + 1,), generator=generator)],
        "response_lengths": [length],
        "total_lengths": [length + 1],
        "loss_masks": [torch.ones(length)],
    }


def _accumulated_gradient(args: Namespace, rows: list[int], *, megatron_loss_scaling: bool = False) -> torch.Tensor:
    weight = torch.linspace(-1.0, 1.0, _VOCAB * _VOCAB).reshape(_VOCAB, _VOCAB).requires_grad_()
    for row in rows:
        batch = _micro_batch(row)
        logits = weight[batch["unconcat_tokens"][0]].unsqueeze(0)
        loss, _, _ = loss_function(
            args=args,
            batch=batch,
            num_microbatches=len(rows),
            logits=logits,
            apply_megatron_loss_scaling=megatron_loss_scaling,
            num_rollouts=len(_ADVANTAGES),
        )
        # megatron's schedule averages the micro-batch losses, which its loss scaling multiplies back
        (loss / len(rows) if megatron_loss_scaling else loss).backward()
    return weight.grad


class TestZeroAdvantageGradient:
    def test_leaving_zero_advantage_samples_out_keeps_the_gradient_bit_for_bit(
        self, native_backend_owner_state: None, policy_backend_args: Namespace
    ) -> None:
        """The schedule leaves such samples out of training; that is only sound if each one adds exactly zero
        to the gradient, with the rollout count normalizing the loss either way. One sample per micro-batch,
        in the same order, so the two sums differ by the zero-advantage terms alone."""
        with_every_row = _accumulated_gradient(policy_backend_args, rows=[0, 1, 2, 3])
        without_zero_advantage_rows = _accumulated_gradient(policy_backend_args, rows=[0, 2])

        assert with_every_row.abs().sum() > 0
        assert torch.equal(with_every_row, without_zero_advantage_rows)

    def test_a_zero_advantage_sample_alone_has_a_zero_gradient(
        self, native_backend_owner_state: None, policy_backend_args: Namespace
    ) -> None:
        assert not _accumulated_gradient(policy_backend_args, rows=[1, 3]).any()

    def test_megatron_loss_scaling_does_not_depend_on_the_micro_batch_count(
        self, native_backend_owner_state: None, policy_backend_args: Namespace
    ) -> None:
        """megatron multiplies the loss by the micro-batch count and its schedule divides it back, so fewer
        micro-batches leave each remaining sample's share of the gradient unchanged."""
        with_every_row = _accumulated_gradient(policy_backend_args, rows=[0, 1, 2, 3], megatron_loss_scaling=True)
        without_zero_advantage_rows = _accumulated_gradient(
            policy_backend_args, rows=[0, 2], megatron_loss_scaling=True
        )

        assert with_every_row.abs().sum() > 0
        torch.testing.assert_close(with_every_row, without_zero_advantage_rows, rtol=1e-6, atol=0)


@pytest.mark.parametrize("estimator", ["grpo", "gspo", "ppo", "reinforce_plus_plus_baseline"])
def test_a_repeated_row_without_loss_keeps_the_other_advantages(
    native_backend_owner_state: None, monkeypatch: pytest.MonkeyPatch, estimator: str
) -> None:
    """``_can_repeat_rows`` lets the DP schedule repeat a row under these estimators, whitening included."""
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *args, **kwargs: None)  # one process
    args = Namespace(
        advantage_estimator=estimator,
        normalize_advantages=True,
        kl_coef=0,
        gamma=0.9,
        lambd=0.8,
        qkv_format="thd",
        use_opd=False,
        use_rollout_logprobs=False,
        skip_actor_forward_only=False,
    )

    def advantages(rows: list[int], masks: list[int]) -> list[torch.Tensor]:
        lengths = [_RESPONSE_LENGTHS[row] for row in rows]
        rollout_data = {
            "log_probs": [torch.zeros(length) for length in lengths],
            "values": [torch.linspace(0.0, 1.0, length) for length in lengths],
            "rewards": [_ADVANTAGES[row] for row in rows],
            "response_lengths": lengths,
            "total_lengths": [length + 1 for length in lengths],
            "loss_masks": [torch.full((length,), float(mask)) for length, mask in zip(lengths, masks, strict=True)],
        }
        compute_advantages_and_returns(args, rollout_data)
        return rollout_data["advantages"]

    alone = advantages([0, 1, 2], [1, 1, 1])
    with_repeat = advantages([0, 1, 2, 2], [1, 1, 1, 0])

    for expected, actual in zip(alone, with_repeat[:3], strict=True):
        torch.testing.assert_close(actual, expected)
