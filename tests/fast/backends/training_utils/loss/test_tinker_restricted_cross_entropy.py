"""The native restricted loss matches the two-pass 128-bin objective and its gradient."""

import pytest
import torch

from miles.backends.training_utils.loss.hub.tinker_losses import restricted_cross_entropy_loss_function
from miles.tinker.core.input_validation import validate_batch_payload
from miles.tinker.core.types import CommandOp, GatewayConfig, UserInputError
from miles.tinker.server.encoding import build_datum

from .loss_test_utils import make_args, make_parallel_state


def test_restricted_cross_entropy_matches_dense_reference_with_padding():
    make_parallel_state()
    torch.manual_seed(7)
    candidate_ids = list(range(32, 160))
    total_lengths = [6, 5, 4]
    response_lengths = [length - 1 for length in total_lengths]
    answer_positions = [3, 1, 2]
    selected_ids = [candidate_ids[10], candidate_ids[50], candidate_ids[90]]
    targets = [[0] * position + [selected] + [0] * (length - position - 1) for length, position, selected in zip(response_lengths, answer_positions, selected_ids, strict=True)]
    weights = [torch.softmax(torch.randn(128), dim=0) for _ in total_lengths]
    masks = [torch.ones(length) for length in response_lengths]
    masks[-1].zero_()  # DP padding must contribute neither loss nor gradient.
    global_batch_size = 8
    batch = {
        "loss_fn": "restricted_cross_entropy",
        "loss_fn_config": {
            "candidate_token_ids": ",".join(map(str, candidate_ids)),
            "global_batch_size": float(global_batch_size),
        },
        "unconcat_tokens": [torch.arange(length) for length in total_lengths],
        "target_tokens": targets,
        "answer_position": [[position] for position in answer_positions],
        "loss_weights": [weight.tolist() for weight in weights],
        "loss_masks": masks,
        "total_lengths": total_lengths,
        "response_lengths": response_lengths,
        "sample_indices": [7, 8, 9],
    }
    args = make_args(
        true_on_policy_mode=False,
        rollout_temperature=1.0,
        multi_lora=True,
        vocab_size=192,
    )
    logits = torch.randn(1, sum(total_lengths), 192, requires_grad=True)
    reference_logits = logits.detach().clone().requires_grad_(True)

    loss, logging = restricted_cross_entropy_loss_function(args, batch, logits, None)
    reference_losses = []
    reference_chosen = []
    offset = 0
    for length, position, selected, weight, mask in zip(total_lengths, answer_positions, selected_ids, weights, masks, strict=True):
        logprobs = reference_logits[0, offset + position, candidate_ids].log_softmax(-1)
        reference_losses.append(-(weight * logprobs).sum() * mask[position])
        reference_chosen.append(logprobs[candidate_ids.index(selected)] * mask[position])
        offset += length
    reference = torch.stack(reference_losses).sum() / global_batch_size
    torch.testing.assert_close(loss, reference)
    loss.backward()
    reference.backward()
    torch.testing.assert_close(logits.grad, reference_logits.grad, rtol=1e-5, atol=1e-6)

    outputs = logging["per_datum"]
    assert [output["sample_index"] for output in outputs] == [7, 8, 9]
    torch.testing.assert_close(torch.stack([output["loss"] for output in outputs]), torch.stack(reference_losses).detach())
    for output, length, position, chosen in zip(outputs, response_lengths, answer_positions, reference_chosen, strict=True):
        assert output["logprobs"].shape == (length,)
        expected = torch.zeros(length)
        expected[position] = chosen.detach()
        torch.testing.assert_close(output["logprobs"], expected)


def test_restricted_datum_validates_128_bin_distribution_and_answer_token():
    candidates = list(range(128))
    config = GatewayConfig(base_model="test", n_slots=1, checkpoint_root="/tmp", vocab_size=256, exports_tinker_names=False)
    datum = build_datum(
        [192, 193, 194],
        {"target_tokens": [193, 194, 42], "weights": [1 / 128] * 128, "answer_position": [2]},
        0,
    )
    payload = {
        "loss_fn": "restricted_cross_entropy",
        "loss_fn_config": {
            "candidate_token_ids": ",".join(map(str, candidates)),
            "global_batch_size": 4096.0,
        },
        "datums": [datum],
    }
    validate_batch_payload(CommandOp.FORWARD_BACKWARD, payload, config)
    assert datum["answer_position"] == [2]
    two_bins = {**datum, "weights": [0.25, 0.75]}
    two_bin_payload = {
        **payload,
        "loss_fn_config": {**payload["loss_fn_config"], "candidate_token_ids": "41,42"},
        "datums": [two_bins],
    }
    validate_batch_payload(CommandOp.FORWARD_BACKWARD, two_bin_payload, config)
    bad = {**datum, "target_tokens": [193, 194, 200]}
    with pytest.raises(UserInputError, match="selected answer token"):
        validate_batch_payload(CommandOp.FORWARD_BACKWARD, {**payload, "datums": [bad]}, config)


@pytest.mark.parametrize("dp_size", [1, 4, 8])
@pytest.mark.parametrize("num_microbatches", [1, 3])
def test_restricted_loss_global_mean_survives_dp_and_microbatch_scaling(dp_size, num_microbatches):
    from dataclasses import replace

    from miles.backends.training_utils.loss.objective import loss_function
    from miles.backends.training_utils.parallel import GroupInfo, set_parallel_state

    torch.manual_seed(19)
    batch_size, vocab_size = 24, 192
    candidates = list(range(32, 160))
    noise = torch.randn(batch_size, 2, vocab_size)
    targets = torch.softmax(torch.randn(batch_size, 128), -1)
    parameter = torch.randn(vocab_size, requires_grad=True)
    reference_parameter = parameter.detach().clone().requires_grad_(True)
    reference = -(
        (reference_parameter + noise[:, 0])[:, candidates].log_softmax(-1) * targets
    ).sum() / batch_size
    reference.backward()
    aggregate_gradient = torch.zeros_like(parameter)
    args = make_args(true_on_policy_mode=False, multi_lora=True, vocab_size=vocab_size)
    rows_per_microbatch = batch_size // dp_size // num_microbatches
    for rank in range(dp_size):
        state = make_parallel_state()
        dp = GroupInfo(rank=rank, size=dp_size, group=None)
        set_parallel_state(replace(state, intra_dp=dp, intra_dp_cp=dp))
        for microbatch in range(num_microbatches):
            start = (rank * num_microbatches + microbatch) * rows_per_microbatch
            end = start + rows_per_microbatch
            logits = (parameter + noise[start:end]).reshape(1, -1, vocab_size)
            batch = {
                "loss_fn": "restricted_cross_entropy",
                "loss_fn_config": {
                    "candidate_token_ids": ",".join(map(str, candidates)),
                    "global_batch_size": float(batch_size),
                },
                "unconcat_tokens": [torch.arange(2) for _ in range(rows_per_microbatch)],
                "target_tokens": [[candidates[0]] for _ in range(rows_per_microbatch)],
                "answer_position": [[0] for _ in range(rows_per_microbatch)],
                "loss_weights": targets[start:end].tolist(),
                "loss_masks": [torch.ones(1) for _ in range(rows_per_microbatch)],
                "total_lengths": [2] * rows_per_microbatch,
                "response_lengths": [1] * rows_per_microbatch,
                "sample_indices": list(range(start, end)),
            }
            loss, _, _ = loss_function(
                args, batch, num_microbatches, logits,
                apply_megatron_loss_scaling=True, num_rollouts=batch_size,
            )
            gradient = torch.autograd.grad(loss, parameter)[0]
            aggregate_gradient += gradient / num_microbatches / dp_size
    torch.testing.assert_close(aggregate_gradient, reference_parameter.grad, rtol=1e-5, atol=1e-6)
    make_parallel_state()
