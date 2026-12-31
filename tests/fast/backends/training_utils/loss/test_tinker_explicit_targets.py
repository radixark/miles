"""target_tokens are explicit gather labels; shifted targets reproduce next-token scoring."""

from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from tests.fast.backends.training_utils.loss.loss_test_utils import make_args, make_parallel_state
from tests.fast.dist_utils import init_gloo, run_multiprocess

from miles.backends.training_utils.data.context_parallel import slice_with_cp
from miles.backends.training_utils.loss.hub import math_utils, tinker_losses
from miles.backends.training_utils.parallel import GroupInfo

VOCAB = 32


def _naive_compute_log_probs(logits, tokens, _tp_group, *, sampling_mask=None, debug_unified_grad_fused_logprob=False):
    return torch.log_softmax(logits, dim=-1).gather(-1, tokens.unsqueeze(-1))


def _target_logprobs(batch, logits):
    args = make_args(true_on_policy_mode=False, rollout_temperature=1.0, log_probs_chunk_size=64)
    return tinker_losses._target_logprobs(args, batch, logits)


def _batch(sequences: list[list[int]], targets: list) -> dict:
    return {
        "unconcat_tokens": [torch.tensor(sequence) for sequence in sequences],
        "target_tokens": targets,
        "total_lengths": [len(sequence) for sequence in sequences],
        "response_lengths": [len(target) for target in targets],
    }


def test_targets_replace_the_sequence_as_gather_labels(monkeypatch):
    monkeypatch.setattr(math_utils, "compute_log_probs", _naive_compute_log_probs)
    make_parallel_state()
    generator = torch.Generator().manual_seed(0)
    sequences = [[1, 2, 3, 4, 5], [6, 7, 8]]
    targets = [[9, 10, 11], [12, 13]]  # rl_loop-style: labels differ from the sequence
    logits = torch.randn((1, 8, VOCAB), generator=generator)

    log_probs = _target_logprobs(_batch(sequences, targets), logits)

    flat = torch.log_softmax(logits.squeeze(0), dim=-1)
    offset = 0
    for sequence, target, log_prob in zip(sequences, targets, log_probs, strict=True):
        start = offset + len(sequence) - len(target) - 1
        expected = [flat[start + i, label] for i, label in enumerate(target)]
        torch.testing.assert_close(log_prob, torch.stack(expected))
        offset += len(sequence)


def test_shifted_targets_degenerate_to_next_token_scoring(monkeypatch):
    monkeypatch.setattr(math_utils, "compute_log_probs", _naive_compute_log_probs)
    make_parallel_state()
    generator = torch.Generator().manual_seed(1)
    sequence = torch.randint(0, VOCAB, (6,), generator=generator).tolist()
    logits = torch.randn((1, 6, VOCAB), generator=generator)

    (log_probs,) = _target_logprobs(_batch([sequence], [sequence[1:]]), logits)

    expected = torch.log_softmax(logits.squeeze(0)[:-1], dim=-1).gather(-1, torch.tensor(sequence[1:]).unsqueeze(-1))
    torch.testing.assert_close(log_probs, expected.squeeze(-1))


@pytest.fixture
def single_rank(tmp_path):
    if dist.is_initialized():
        make_parallel_state()
        yield dist.group.WORLD
        return
    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'group'}", rank=0, world_size=1)
    try:
        make_parallel_state()
        yield dist.group.WORLD
    finally:
        dist.destroy_process_group()


def _check_target_gradients(group, dtype):
    targets = torch.tensor([[0, 0, 15], [16, 31, 31], [15, 16, 0], [31, 0, 31]])
    generator = torch.Generator().manual_seed(4498)
    full = torch.randn(4, VOCAB, generator=generator, dtype=dtype, requires_grad=True)
    weights = torch.randn(targets.shape, generator=generator)
    expected = full.float().log_softmax(-1).gather(-1, targets)
    expected.backward(weights)
    local = full.detach().chunk(group.size(), dim=-1)[group.rank()].clone().requires_grad_()
    expected_grad = full.grad.chunk(group.size(), dim=-1)[group.rank()]

    with patch.object(dist, "all_reduce", wraps=dist.all_reduce) as reduce:
        actual = math_utils.compute_log_probs(local.clone(), targets, group)
        actual.backward(weights)
    assert [(call.kwargs["op"], call.args[0].numel()) for call in reduce.call_args_list] == [
        (dist.ReduceOp.MAX, len(targets)),
        (dist.ReduceOp.SUM, targets.numel() + len(targets)),
    ]
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
    assert local.grad.dtype == dtype
    torch.testing.assert_close(local.grad, expected_grad, atol=1e-6, rtol=1e-6)

    separate = local.detach().requires_grad_()
    columns = [math_utils.compute_log_probs(separate.clone(), column, group) for column in targets.unbind(1)]
    reference = torch.cat(columns, dim=1)
    reference.backward(weights)
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    tolerance = 1e-2 if dtype == torch.bfloat16 else 1e-6
    torch.testing.assert_close(local.grad, separate.grad, rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_multi_target_gradients(single_rank, dtype):
    _check_target_gradients(single_rank, dtype)


def test_single_column_preserves_single_label_scoring(single_rank):
    logits = torch.randn(3, VOCAB, generator=torch.Generator().manual_seed(11), requires_grad=True)
    tokens = torch.tensor([3, 7, 19])
    expected = -math_utils.vocab_parallel_cross_entropy(logits.clone().unsqueeze(1), tokens[:, None], single_rank)
    expected_grad = torch.autograd.grad(expected.sum(), logits)[0]
    for labels in (tokens, tokens[:, None]):
        result = math_utils.compute_log_probs(logits.clone(), labels, single_rank)
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        torch.testing.assert_close(torch.autograd.grad(result.sum(), logits)[0], expected_grad, rtol=0, atol=0)


@pytest.mark.parametrize("second", [[[1, 2], [3, 3]], [[1], [3]], [1, 3]], ids=["same", "ragged", "mixed"])
def test_weighted_candidates_preserve_per_datum_shapes(single_rank, second):
    args = make_args(true_on_policy_mode=False)
    batch = _batch([[5, 6, 7, 8], [1, 2, 3]], [[[0, 0], [4, 9], [7, 11]], second])
    batch.update(
        sample_indices=[7, 11],
        loss_masks=[torch.tensor([1, 0, 1]), torch.ones(2)],
        loss_weights=[[[1, -2], [3, 5], [-4, 0.5]], [0.25, 2]],
    )
    logits = torch.randn(1, 7, VOCAB, generator=torch.Generator().manual_seed(3), requires_grad=True)
    original = logits.detach().clone()
    with patch.object(math_utils, "compute_log_probs", wraps=math_utils.compute_log_probs) as score:
        loss, metrics = tinker_losses.cross_entropy_loss_function(args, batch, logits, None)
    assert score.call_count == (2 if torch.as_tensor(second).shape == (2, 2) else 4)
    dense = logits.log_softmax(-1)[0]
    first = dense[:3].gather(-1, torch.tensor(batch["target_tokens"][0]))
    indices = torch.tensor(second)
    last = dense[4:6].gather(-1, indices.reshape(2, -1)).view_as(indices)
    expected = [
        -(first * torch.tensor(batch["loss_weights"][0]) * batch["loss_masks"][0][:, None]).sum(),
        -(last.reshape(2, -1) * torch.tensor([[0.25], [2]])).sum(),
    ]
    torch.testing.assert_close(loss, sum(expected))
    torch.testing.assert_close(torch.autograd.grad(loss, logits)[0], torch.autograd.grad(sum(expected), logits)[0])
    torch.testing.assert_close(logits, original, rtol=0, atol=0)
    for output, labels, value in zip(metrics["per_datum"], [first, last], expected, strict=True):
        assert not output["logprobs"].requires_grad
        torch.testing.assert_close(output["logprobs"], labels)
        torch.testing.assert_close(output["loss"], value)


def _run_distributed_targets(rank, world_size, port):
    init_gloo(rank, world_size, port=port)
    try:
        for dtype in (torch.float32, torch.bfloat16):
            _check_target_gradients(dist.group.WORLD, dtype)

        state = make_parallel_state()
        state.tp = GroupInfo(rank=0, size=1, group=[dist.new_group([index]) for index in range(world_size)][rank])
        state.cp = GroupInfo(rank=rank, size=world_size, group=dist.group.WORLD)
        full = torch.randn(8, VOCAB, generator=torch.Generator().manual_seed(17), requires_grad=True)
        targets = torch.tensor([[0, 0], [5, 4], [7, 17], [11, 8], [31, 2]])
        batch = _batch([list(range(8))], [targets])
        batch.update(sample_indices=[8], loss_masks=[torch.ones(5)], loss_weights=[torch.ones_like(targets)])
        expected = full[2:7].log_softmax(-1).gather(-1, targets)
        expected_grad = torch.autograd.grad(-expected.sum(), full)[0]
        for allgather in (False, True):
            args = make_args(true_on_policy_mode=False, allgather_cp=allgather)
            local = full.chunk(world_size)[rank] if allgather else slice_with_cp(full, 0.0)
            local_grad = expected_grad.chunk(world_size)[rank] if allgather else slice_with_cp(expected_grad, 0.0)
            logits = local.detach().unsqueeze(0).requires_grad_()
            loss, metrics = tinker_losses.cross_entropy_loss_function(args, batch, logits, None)
            loss.backward()
            torch.testing.assert_close(logits.grad[0], local_grad)
            (output,) = metrics["per_datum"]
            torch.testing.assert_close(output["logprobs"], expected)
            torch.testing.assert_close(output["loss"], -expected.sum())
    finally:
        dist.destroy_process_group()


def test_multi_target_tp2_and_cp2():
    run_multiprocess(_run_distributed_targets)


@pytest.mark.parametrize("true_on_policy", [False, True])
@pytest.mark.parametrize("width", [1, 2])
def test_chunked_candidates_with_sampling_support(single_rank, true_on_policy, width):
    args = make_args(true_on_policy_mode=true_on_policy, use_sampling_support_replay=True, log_probs_chunk_size=1)
    targets = torch.tensor([[0, 1], [1, 2]])[:, :width]
    batch = _batch([[1, 2, 3]], [targets])
    batch.update(rollout_sampling_mask_ids=[[0, 1, 1, 2]], rollout_sampling_mask_offsets=[[0, 2, 4]])
    logits = torch.randn(1, 3, VOCAB, generator=torch.Generator().manual_seed(10), requires_grad=True)
    (actual,) = tinker_losses._target_logprobs(args, batch, logits)
    expected = torch.stack([logits[0, 0, :2], logits[0, 1, 1:3]]).log_softmax(-1)[:, :width]
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), logits)[0], torch.autograd.grad(expected.sum(), logits)[0]
    )
