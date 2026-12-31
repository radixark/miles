"""Unit tests for SelectedTokenLogProbs support-replay scoring, candidate packing, and log skipping."""

from argparse import Namespace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from miles.backends.training_utils.data.rollout import DataIterator
from miles.backends.training_utils.data.sampling_mask import pack_selected_candidate_ids
from miles.backends.training_utils.loss.hub.logit_processors import SelectedTokenLogProbs, get_log_probs_and_entropy
from miles.backends.training_utils.metrics import log_utils
from miles.backends.training_utils.torch_native.actor import SAMPLING_MASK_KEYS, TRAIN_KEYS
from miles.utils.sampling_mask import RolloutSamplingMask


def _make_args(*, use_support_replay: bool) -> Namespace:
    return Namespace(
        qkv_format="thd",
        true_on_policy_mode=False,
        log_probs_backend="torch",
        log_probs_chunk_size=16384,
        loss_type="score_centering",
        use_sampling_support_replay=use_support_replay,
        rollout_temperature=1.0,
        debug_unified_grad_fused_logprob=False,
        backend=SimpleNamespace(calculate_per_token_loss=False, vocab_size=64),
        train_backend="megatron",
        ci_test=False,
        ci_disable_logprobs_checker=True,
        trainer_model_id=0,
        log_multi_turn=False,
        log_correct_samples=False,
    )


def test_selected_token_logprobs_renormalizes_over_sampling_mask(native_single_rank) -> None:
    torch.manual_seed(7)
    vocab_size = 64
    total_lengths = [10, 12]
    response_lengths = [5, 6]
    total_tokens = sum(total_lengths)
    max_width = 16

    dense_logits = torch.randn(1, total_tokens, vocab_size, dtype=torch.float32) * 0.7
    tokens_list = [torch.randint(0, vocab_size, (length,)) for length in total_lengths]
    concat_tokens = torch.cat(tokens_list, dim=0)
    target_ids = torch.zeros(total_tokens, dtype=torch.long)
    target_ids[:-1] = concat_tokens[1:]

    full_lp = F.log_softmax(dense_logits[0], dim=-1)
    selected = torch.full((1, total_tokens, 1 + max_width), -torch.inf, dtype=torch.float32)
    selected[0, :, 0] = full_lp.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)

    masks: list[RolloutSamplingMask] = []
    end = 0
    for total_len, resp_len in zip(total_lengths, response_lengths, strict=True):
        end += total_len
        start = end - resp_len
        ids_parts = []
        offsets = [0]
        for r in range(resp_len):
            pos = start - 1 + r
            sup_len = 1 if r == 0 else (max_width if r == 1 else (r * 3) % max_width + 1)
            perm = torch.randperm(vocab_size)[:sup_len]
            tgt = int(target_ids[pos].item())
            if tgt not in perm.tolist():
                perm[0] = tgt
            ids_parts.append(perm.to(torch.int32))
            selected[0, pos, 1 : 1 + sup_len] = full_lp[pos, perm]
            offsets.append(offsets[-1] + sup_len)
        masks.append(RolloutSamplingMask(ids=torch.cat(ids_parts), offsets=torch.tensor(offsets, dtype=torch.int64)))

    args = _make_args(use_support_replay=True)
    args.use_kl_loss = False
    result = get_log_probs_and_entropy(
        SelectedTokenLogProbs(selected=selected, entropy=torch.zeros(1, total_tokens)),
        args=args,
        unconcat_tokens=tokens_list,
        total_lengths=total_lengths,
        response_lengths=response_lengths,
        with_entropy=True,
        rollout_sampling_mask=masks,
    )

    end = 0
    for i, (total_len, resp_len, mask) in enumerate(zip(total_lengths, response_lengths, masks, strict=True)):
        end += total_len
        start = end - resp_len
        mask_ids, mask_offsets = mask._as_tensors()
        for r in range(resp_len):
            pos = start - 1 + r
            sup_ids = mask_ids[mask_offsets[r] : mask_offsets[r + 1]].long()
            ref_dist = F.log_softmax(dense_logits[0, pos, sup_ids], dim=-1)
            ref_ent = -(ref_dist.exp() * ref_dist).sum()
            norm = torch.logsumexp(full_lp[pos, sup_ids], dim=-1)
            ref_lp = full_lp[pos, target_ids[pos]] - norm
            torch.testing.assert_close(result["log_probs"][i][r], ref_lp, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(result["entropy"][i][r], ref_ent, atol=1e-5, rtol=1e-5)


def test_pack_selected_candidate_ids_all_three_modes() -> None:
    labels = torch.tensor([10, 11, 12, 13, 14, 15], dtype=torch.long)
    cu_seqlens = [0, 6]
    rows = torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.long)

    # Case 1: train pass with rollout_topk_log_probs + rollout_topk_token_ids
    batch_train = {
        "response_lengths": [3],
        "rollout_topk_token_ids": [torch.tensor([[20, 21, -1], [22, -1, -1], [23, 24, 25]], dtype=torch.int32)],
        "rollout_topk_log_probs": [
            torch.tensor([[-1.0, -2.0, -torch.inf], [-0.5, -torch.inf, -torch.inf], [-1.0, -1.0, -1.0]])
        ],
    }
    out_train = pack_selected_candidate_ids(batch_train, labels=labels, rows=rows, cu_seqlens=cu_seqlens)
    assert out_train.shape == (6, 4)
    assert torch.equal(out_train[:, 0], labels)
    assert (out_train[:2, 1:] == -1).all()
    assert torch.equal(out_train[2, 1:], torch.tensor([20, 21, -1]))
    assert torch.equal(out_train[3, 1:], torch.tensor([22, -1, -1]))
    assert torch.equal(out_train[4, 1:], torch.tensor([23, 24, 25]))
    assert (out_train[5, 1:] == -1).all()

    # Case 2: _log_probs pass with only rollout_sampling_mask_{ids,offsets}
    batch_mask = {
        "response_lengths": [3],
        "rollout_sampling_mask_ids": [torch.tensor([30, 31, 32, 33, 34], dtype=torch.int32)],
        "rollout_sampling_mask_offsets": [torch.tensor([0, 2, 3, 5], dtype=torch.int64)],
    }
    out_mask = pack_selected_candidate_ids(batch_mask, labels=labels, rows=rows, cu_seqlens=cu_seqlens)
    assert out_mask.shape == (6, 3)
    assert torch.equal(out_mask[:, 0], labels)
    assert (out_mask[:2, 1:] == -1).all()
    assert torch.equal(out_mask[2, 1:], torch.tensor([30, 31]))
    assert torch.equal(out_mask[3, 1:], torch.tensor([32, -1]))
    assert torch.equal(out_mask[4, 1:], torch.tensor([33, 34]))
    assert (out_mask[5, 1:] == -1).all()

    # Case 3: neither topk nor sampling mask (target-only)
    batch_target_only = {"response_lengths": [3]}
    out_target = pack_selected_candidate_ids(batch_target_only, labels=labels, rows=rows, cu_seqlens=cu_seqlens)
    assert out_target.shape == (6, 1)
    assert torch.equal(out_target[:, 0], labels)


@pytest.mark.parametrize("with_mask", [False, True], ids=["no-candidates", "sampling-mask-only"])
def test_pack_takes_a_train_batch_whose_topk_fields_are_absent(with_mask: bool) -> None:
    """The train pass asks for TRAIN_KEYS, and get_next returns None for each one the rollout does not carry."""
    rollout_data = {"response_lengths": [3]}
    if with_mask:
        rollout_data["rollout_sampling_mask_ids"] = [torch.tensor([30, 31, 32, 33, 34], dtype=torch.int32)]
        rollout_data["rollout_sampling_mask_offsets"] = [torch.tensor([0, 2, 3, 5], dtype=torch.int64)]
    batch = DataIterator(rollout_data, micro_batch_size=1).get_next(TRAIN_KEYS + SAMPLING_MASK_KEYS)
    assert batch["rollout_topk_log_probs"] is None
    labels = torch.arange(10, 16)

    packed = pack_selected_candidate_ids(batch, labels=labels, rows=torch.arange(6), cu_seqlens=[0, 6])

    assert torch.equal(packed[:, 0], labels)
    assert packed[:, 1:].tolist() == (
        [[-1, -1], [-1, -1], [30, 31], [32, -1], [33, 34], [-1, -1]] if with_mask else [[]] * 6
    )


def test_log_rollout_data_skips_rollout_topk_tensors(native_single_rank) -> None:
    captured: list[dict] = []
    rollout_data = {
        "response_lengths": [2],
        "total_lengths": [4],
        "loss_masks": [torch.ones(2, dtype=torch.int32)],
        "rollout_topk_token_ids": [torch.tensor([[1, -1], [2, 3]], dtype=torch.int32)],
        "rollout_topk_lengths": [torch.tensor([1, 2], dtype=torch.int32)],
        "rollout_topk_log_probs": [torch.tensor([[-0.1, -torch.inf], [-0.5, -0.5]], dtype=torch.float32)],
        "raw_reward": [0.75],
    }
    with patch.object(
        log_utils, "gather_log_data", side_effect=lambda ns, a, rid, d: (captured.append(dict(d)) or {})
    ):
        log_utils.log_rollout_data(20, _make_args(use_support_replay=True), rollout_data)
    assert len(captured) == 1
    assert "rollout_topk_token_ids" not in captured[0]
    assert "rollout_topk_lengths" not in captured[0]
    assert "rollout_topk_log_probs" not in captured[0]
    assert "raw_reward_filtered" in captured[0]


def test_support_replay_detaches_recomputed_entropy_when_grad_disabled_and_allows_none_stored_entropy(
    native_single_rank,
) -> None:
    """With use_sampling_support_replay=True, entropy is recomputed from selected, so self.entropy may be None
    and entropy_requires_grad=False must return a detached entropy tensor."""
    selected = torch.tensor(
        [[[-1.0, -0.5, -1.2], [-0.4, -0.4, -1.1], [-0.8, -0.6, -0.9], [-0.3, -0.3, -1.5]]],
        dtype=torch.float32,
        requires_grad=True,
    )
    candidate_ids = torch.tensor([[1, 2], [3, -1]], dtype=torch.int32)
    packed = SelectedTokenLogProbs(selected=selected, entropy=None)
    args = _make_args(use_support_replay=True)

    out_no_grad = packed.response_slices(
        args=args,
        total_lengths=[4],
        response_lengths=[2],
        with_entropy=True,
        entropy_requires_grad=False,
        candidate_ids=candidate_ids,
    )
    assert out_no_grad["selected"].requires_grad
    assert not out_no_grad["entropy"].requires_grad

    out_with_grad = packed.response_slices(
        args=args,
        total_lengths=[4],
        response_lengths=[2],
        with_entropy=True,
        entropy_requires_grad=True,
        candidate_ids=candidate_ids,
    )
    assert out_with_grad["entropy"].requires_grad
    torch.testing.assert_close(out_no_grad["entropy"], out_with_grad["entropy"].detach())
