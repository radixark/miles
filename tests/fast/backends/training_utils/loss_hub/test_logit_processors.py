from argparse import Namespace
from types import SimpleNamespace

import pytest
import torch
from tests.fast.backends.training_utils.loss.loss_test_utils import make_args, make_parallel_state

from miles.backends.training_utils.data import context_parallel
from miles.backends.training_utils.loss.hub import logit_processors, math_utils


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "lengths,responses,padding",
    [([17, 13, 9, 12], [16, 6, 0, 11], 7), ([5, 4], [4, 4], 0), ([7], [0], 0)],
)
def test_packed_response_views_preserve_values_and_gradients(monkeypatch, dtype, lengths, responses, padding):
    monkeypatch.setattr(logit_processors, "get_parallel_state", lambda: SimpleNamespace(cp=SimpleNamespace(size=1)))
    monkeypatch.setattr(context_parallel, "get_parallel_state", lambda: SimpleNamespace(cp=SimpleNamespace(size=1)))
    args = Namespace(qkv_format="thd", true_on_policy_mode=False, allgather_cp=False)
    logits = torch.randn(1, sum(lengths) + padding, 16, dtype=dtype, requires_grad=True)
    reference = logits.detach().clone().requires_grad_()
    tokens = [torch.arange(length) for length in lengths]
    chunks = list(
        logit_processors._iter_response_chunks(
            logits,
            args=args,
            unconcat_tokens=tokens,
            total_lengths=lengths,
            response_lengths=responses,
            include_response_indices=True,
        )
    )
    expected = []
    end = 0
    for i, (length, response) in enumerate(zip(lengths, responses, strict=True)):
        end += length
        expected.append(reference[0, end - response - 1 : end - 1])
        torch.testing.assert_close(chunks[i][0], expected[-1], rtol=0, atol=0)
        torch.testing.assert_close(chunks[i][1], tokens[i][-response:] if response else tokens[i][:0])
        assert list(chunks[i][2]) == list(range(response))
    sum((i + 1) * chunk[0].square().sum() for i, chunk in enumerate(chunks)).backward()
    sum((i + 1) * chunk.square().sum() for i, chunk in enumerate(expected)).backward()
    torch.testing.assert_close(logits.grad, reference.grad, rtol=0, atol=0)


def test_packed_response_backward_does_not_allocate_a_full_gradient_per_sample(monkeypatch):
    monkeypatch.setattr(logit_processors, "get_parallel_state", lambda: SimpleNamespace(cp=SimpleNamespace(size=1)))
    monkeypatch.setattr(context_parallel, "get_parallel_state", lambda: SimpleNamespace(cp=SimpleNamespace(size=1)))
    logits = torch.ones(1, 16 * 17 + 7, 256, requires_grad=True)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True) as profiler:
        chunks = logit_processors._iter_response_chunks(
            logits,
            args=Namespace(qkv_format="thd", true_on_policy_mode=False, allgather_cp=False),
            unconcat_tokens=[torch.arange(17) for _ in range(16)],
            total_lengths=[17] * 16,
            response_lengths=[16] * 16,
            include_response_indices=False,
        )
        sum(chunk.sum() for chunk, _, _ in chunks).backward()
    gradient_allocations = sum(
        event.cpu_memory_usage for event in profiler.events() if event.name == "aten::slice_backward"
    )
    assert gradient_allocations <= 2 * logits.numel() * logits.element_size()


class TestGetLogProbsAndEntropy:
    def test_stored_log_probs_forward_the_debug_grad_switch_from_training_args(
        self,
        monkeypatch: pytest.MonkeyPatch,
        fused_cross_entropy_calls: list[tuple[bool, bool]],
    ) -> None:
        """Stored log probabilities forward the debug grad contract from training arguments."""
        parallel_state = SimpleNamespace(
            tp=SimpleNamespace(rank=0, group=None),
            cp=SimpleNamespace(rank=0, size=1),
        )
        monkeypatch.setattr(logit_processors, "get_parallel_state", lambda: parallel_state)
        monkeypatch.setattr(context_parallel, "get_parallel_state", lambda: parallel_state)
        args = Namespace(
            log_probs_backend="torch",
            loss_type="policy_loss",
            qkv_format="thd",
            rollout_temperature=1.0,
            true_on_policy_mode=False,
            log_probs_chunk_size=-1,
            allgather_cp=False,
            debug_unified_grad_fused_logprob=True,
            train_backend="fsdp",
        )

        with torch.no_grad():
            result = logit_processors.get_log_probs_and_entropy(
                torch.randn(1, 4, 8),
                args=args,
                unconcat_tokens=[torch.tensor([0, 1, 2, 3])],
                total_lengths=[4],
                response_lengths=[3],
            )

        assert fused_cross_entropy_calls == [(True, True)]
        assert not result["log_probs"][0].requires_grad


def _naive_compute_log_probs(logits, tokens, _tp_group, *, sampling_mask=None, debug_unified_grad_fused_logprob=False):
    return torch.log_softmax(logits, dim=-1).gather(-1, tokens.unsqueeze(-1))


def test_response_only_logits_score_each_response_as_packed_logits_do(monkeypatch):
    """Logits kept only at the rows that predict a response, back to back, give each sample the log-probs its packed
    rows give; a reader handed the other layout fails on its row count."""
    monkeypatch.setattr(math_utils, "compute_log_probs", _naive_compute_log_probs)
    make_parallel_state()
    args = make_args(true_on_policy_mode=False, rollout_temperature=1.0, log_probs_chunk_size=4)
    totals, responses = [9, 6, 11, 5], [3, 0, 4, 4]  # an empty response, and one after a single prompt token
    generator = torch.Generator().manual_seed(0)
    tokens = [torch.randint(1, 64, (total,), generator=generator) for total in totals]
    packed = torch.randn(1, sum(totals), 64, generator=generator)
    offsets = [sum(totals[:i]) for i in range(len(totals))]
    rows = torch.cat(
        [
            torch.arange(offset + total - response - 1, offset + total - 1)
            for offset, total, response in zip(offsets, totals, responses, strict=True)
        ]
    )
    kwargs = dict(args=args, unconcat_tokens=tokens, total_lengths=totals, response_lengths=responses)

    expected = logit_processors.get_log_probs_and_entropy(packed, **kwargs)
    actual = logit_processors.get_log_probs_and_entropy(packed[:, rows], response_only_logits=True, **kwargs)

    for got, want in zip(actual["log_probs"], expected["log_probs"], strict=True):
        torch.testing.assert_close(got, want, rtol=0, atol=0)
    # Read as packed logits, the response-only rows run out before the last sample.
    with pytest.raises(AssertionError):
        logit_processors.get_log_probs_and_entropy(packed[:, rows], **kwargs)
    # Read as response-only logits, the packed rows are more than the responses hold.
    with pytest.raises(AssertionError, match="logit rows for"):
        logit_processors.get_log_probs_and_entropy(packed, response_only_logits=True, **kwargs)


def test_support_rows_accept_unique_ids_that_hold_the_target():
    # the last row has no support, so it scores 0 and needs no target
    support = torch.tensor([[5, 2, -1], [7, -1, -1], [-1, -1, -1]])
    logit_processors.check_support_rows(torch.tensor([2, 7, 3]), support)


def test_support_rows_reject_a_repeated_id():
    with pytest.raises(ValueError, match="same token ID twice"):
        logit_processors.check_support_rows(torch.tensor([2]), torch.tensor([[2, 4, 2]]))


def test_support_rows_reject_a_row_without_its_target():
    with pytest.raises(ValueError, match="^1 sampling-support rows do not contain their own token"):
        logit_processors.check_support_rows(torch.tensor([2, 9]), torch.tensor([[2, 4], [5, 6]]))
