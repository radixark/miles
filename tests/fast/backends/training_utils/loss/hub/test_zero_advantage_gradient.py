import threading
from argparse import Namespace

import pytest
import torch
from tests.fast.backends.training_utils.backend_owner_fixtures import native_backend_owner_state, policy_backend_args

from miles.backends.training_utils.loss.hub.advantages import normalize_advantages
from miles.backends.training_utils.loss.objective import count_loss_tokens, loss_function
from miles.backends.training_utils.parallel import get_parallel_state
from miles.utils import distributed_utils
from miles.utils.ft_utils.process_group_utils import GroupInfo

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


def _accumulated_gradient(
    args: Namespace,
    rows: list[int],
    *,
    megatron_loss_scaling: bool = False,
    num_step_tokens: torch.Tensor | None = None,
    masked_rows: frozenset[int] = frozenset(),
) -> torch.Tensor:
    weight = torch.linspace(-1.0, 1.0, _VOCAB * _VOCAB).reshape(_VOCAB, _VOCAB).requires_grad_()
    for row in rows:
        batch = _micro_batch(row)
        if row in masked_rows:
            batch["loss_masks"] = [torch.zeros(_RESPONSE_LENGTHS[row])]
        logits = weight[batch["unconcat_tokens"][0]].unsqueeze(0)
        loss, _, _ = loss_function(
            args=args,
            batch=batch,
            num_microbatches=len(rows),
            logits=logits,
            apply_megatron_loss_scaling=megatron_loss_scaling,
            num_rollouts=len(_ADVANTAGES),
            num_step_tokens=num_step_tokens,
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

    def test_leaving_rows_out_preserves_per_token_loss_gradient_bit_for_bit(
        self, native_backend_owner_state: None, policy_backend_args: Namespace
    ) -> None:
        """Under --calculate-per-token-loss, passing the pre-drop num_step_tokens (with an all-zero mask counting
        as one) keeps the torch-native gradient bit-for-bit identical after dropping zero-advantage and masked rows."""
        policy_backend_args.backend.calculate_per_token_loss = True
        masked_rows = frozenset({2})
        all_masks = [
            (
                torch.zeros(_RESPONSE_LENGTHS[r], dtype=torch.int32)
                if r in masked_rows
                else torch.ones(_RESPONSE_LENGTHS[r], dtype=torch.int32)
            )
            for r in range(len(_ADVANTAGES))
        ]
        step_tokens = count_loss_tokens(all_masks)
        assert int(step_tokens) == 3 + 6 + 1 + 2

        with_every_row = _accumulated_gradient(
            policy_backend_args, rows=[0, 1, 2, 3], num_step_tokens=step_tokens, masked_rows=masked_rows
        )
        kept_only = _accumulated_gradient(
            policy_backend_args, rows=[0], num_step_tokens=step_tokens, masked_rows=masked_rows
        )

        assert with_every_row.abs().sum() > 0
        assert torch.equal(with_every_row, kept_only)


def test_normalize_advantages_empty_local_mask_joins_collective(
    native_backend_owner_state: None,
    policy_backend_args: Namespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When row trimming leaves one DP rank with only empty-response rows, it must still join the whitening
    all-reduce with zero contribution so peer ranks do not deadlock."""
    barrier = threading.Barrier(2, timeout=5.0)
    lock = threading.Lock()
    received: list[torch.Tensor] = []
    call_counts = [0, 0]

    class _TwoRankPGUtil:
        def all_reduce(self, tensor: torch.Tensor, group: int, op: object) -> None:
            with lock:
                call_counts[group] += 1
                received.append(tensor.clone())
            barrier.wait()
            with lock:
                total = sum(received)
            tensor.copy_(total)

    monkeypatch.setattr(distributed_utils.GeneralPGUtil, "create", staticmethod(lambda _group: _TwoRankPGUtil()))

    rank_inputs = [
        ([torch.tensor([1.0, 3.0])], [torch.tensor([1, 1])], [4], [2]),
        ([torch.empty(0, dtype=torch.float32)], [torch.empty(0, dtype=torch.int64)], [2], [0]),
    ]
    outputs: list[list[torch.Tensor] | None] = [None, None]
    errors: list[BaseException] = []

    def _worker(rank: int) -> None:
        try:
            advs, masks, total_lens, resp_lens = rank_inputs[rank]
            outputs[rank] = normalize_advantages(
                policy_backend_args,
                advs,
                masks,
                total_lens,
                resp_lens,
                whiten_group=rank,
            )
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(rank,)) for rank in (0, 1)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=6.0)
        assert not thread.is_alive(), "normalize_advantages deadlocked waiting on an empty-mask rank"

    assert not errors, f"worker raised: {errors}"
    assert call_counts == [1, 1]
    assert outputs[0] is not None and outputs[1] is not None
    # Mean 2.0, Bessel-corrected variance 2.0 -> ([-1, 1]) / sqrt(2 + 1e-8).
    expected_r0 = torch.tensor([-1.0, 1.0]) * torch.rsqrt(torch.tensor(2.0 + 1e-8))
    torch.testing.assert_close(outputs[0][0], expected_r0, rtol=1e-6, atol=1e-6)
    assert len(outputs[1]) == 1 and outputs[1][0].numel() == 0


def test_normalize_advantages_prompt_only_cp_slice_joins_empty_dp_group(
    native_backend_owner_state: None, policy_backend_args: Namespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    # THD splits 16 tokens into four chunks. CP1 owns the middle two, before both responses.
    state = get_parallel_state()
    monkeypatch.setattr(state, "cp", GroupInfo(rank=1, size=2, group=None))
    calls = []

    monkeypatch.setattr(torch.distributed, "all_reduce", lambda tensor, op, group: calls.append(group))
    advantages = [torch.empty(0), torch.empty(0)]
    result = normalize_advantages(policy_backend_args, advantages, [torch.ones(2), torch.ones(1)], [16, 16], [2, 1])
    assert calls == [state.effective_dp.group]
    torch.testing.assert_close(result, advantages)


def test_normalize_advantages_rejects_nonempty_fully_masked_group(
    native_backend_owner_state: None, policy_backend_args: Namespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *args, **kwargs: None)
    with pytest.raises(ValueError, match="global mask sum"):
        normalize_advantages(policy_backend_args, [torch.ones(2)], [torch.zeros(2)], [4], [2])
