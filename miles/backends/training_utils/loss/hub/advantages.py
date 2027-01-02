from argparse import Namespace

import torch
import torch.distributed as dist

from miles.backends.training_utils.data.context_parallel import (
    get_logits_and_tokens_offset_with_cp,
    slice_log_prob_with_cp,
)
from miles.backends.training_utils.loss.hub.folia_credit import FoliaCredit, compute_folia_credit
from miles.backends.training_utils.loss.hub.math_utils import (
    get_advantages_and_returns_batch,
    get_grpo_returns,
    get_reinforce_plus_plus_baseline_advantages,
    get_reinforce_plus_plus_returns,
)
from miles.backends.training_utils.parallel import get_parallel_state
from miles.utils.distributed_utils import distributed_masked_whiten


def compute_advantages(
    args: Namespace,
    kl: list[torch.Tensor],
    rewards: list[float],
    log_probs: list[torch.Tensor],
    loss_masks: list[torch.Tensor],
    total_lengths: list[int],
    response_lengths: list[int],
    values: list[torch.Tensor] | None = None,
    max_seq_lens: list[int] | None = None,
    *,
    truncated: list[bool] | None = None,
    bootstrap_values: list[float | torch.Tensor | None] | None = None,
    folia_credit: list[FoliaCredit | None] | None = None,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Dispatch to the configured advantage estimator.

    Shape symbols:
        `B`: Number of samples in the current local batch.
        `T_i`: Prompt-plus-response length of sample `i`, excluding BSHD padding.
        `R_i`: Full response length of sample `i` before CP splitting.
        `C_i`: Number of response-aligned positions of sample `i` stored on this CP rank; prompt and padding positions are excluded.
        `P_i`: Padded sequence length of sample `i` used by BSHD CP splitting.

    Args:
        args: `Namespace`; no tensor shape.
        kl: List length `B`; `kl[i]` has shape `[C_i]`.
        rewards: List length `B`; `rewards[i]` is a scalar.
        log_probs: `None` or list length `B`; `log_probs[i]` has shape `[C_i]`.
        loss_masks: List length `B`; `loss_masks[i]` has shape `[R_i]`.
        total_lengths: List length `B`; `total_lengths[i] = T_i`.
        response_lengths: List length `B`; `response_lengths[i] = R_i`.
        values: `None` or list length `B`; `values[i]` has shape `[C_i]`. PPO requires this input.
        max_seq_lens: `None` or list length `B`; `max_seq_lens[i] = P_i`. Required for BSHD with CP.
        truncated: Optional per-row token-budget cutoff flags for PPO.
        bootstrap_values: Optional continuing-state values for truncated PPO rows.
        folia_credit: Optional per-row turn data. A missing row keeps its original advantages.

    `C_i = R_i` when CP size is 1. With CP size greater than 1, `0 <= C_i <= R_i`; `C_i` can be zero and can differ across ranks. THD partitions a sequence of length `T_i`, while BSHD partitions the padded maximum sequence length, so the two formats do not guarantee the same `C_i`.

    Returns:
        `advantages`: List length `B`; `advantages[i]` has shape `[C_i]`.
        `returns`: List length `B`; `returns[i]` has shape `[C_i]`.
    """
    if args.advantage_estimator in ["grpo", "gspo"]:
        rewards = torch.tensor(rewards, dtype=torch.float32, device=kl[0].device)
        returns = get_grpo_returns(rewards, kl)
        # TODO: is the copy necessary?
        advantages = [r for r in returns]

    elif args.advantage_estimator == "ppo":
        terminal_rewards = rewards
        token_rewards = []
        kl_coef = -args.kl_coef
        for k in kl:
            k *= kl_coef
            token_rewards.append(k)
        advantages, returns = get_advantages_and_returns_batch(
            total_lengths=total_lengths,
            response_lengths=response_lengths,
            values_list=values,
            rewards_list=token_rewards,
            terminal_rewards=terminal_rewards,
            qkv_format=args.qkv_format,
            max_seq_lens=max_seq_lens,
            loss_masks=loss_masks,
            gamma=args.gamma,
            lambd=args.lambd,
            truncated=truncated,
            bootstrap_values=bootstrap_values,
        )

    elif args.advantage_estimator == "reinforce_plus_plus":
        rewards = torch.tensor(rewards, dtype=torch.float32, device=kl[0].device)
        returns = get_reinforce_plus_plus_returns(
            rewards=rewards,
            kl=kl,
            loss_masks=loss_masks,
            response_lengths=response_lengths,
            total_lengths=total_lengths,
            kl_coef=args.kl_coef,
            gamma=args.gamma,
        )
        advantages = [r for r in returns]

    elif args.advantage_estimator == "reinforce_plus_plus_baseline":
        rewards = torch.tensor(rewards, dtype=torch.float32, device=kl[0].device)
        advantages = get_reinforce_plus_plus_baseline_advantages(
            rewards=rewards,
            kl=kl,
            loss_masks=loss_masks,
            kl_coef=args.kl_coef,
        )
        returns = advantages

    else:
        raise NotImplementedError(f"advantage_estimator {args.advantage_estimator} is not supported. ")

    if folia_credit is not None:
        # Some estimators alias advantages and returns. Leave their targets intact.
        advantages = list(advantages)
        for i, (advantage, turns) in enumerate(zip(advantages, folia_credit, strict=True)):
            if turns is None:
                continue
            # Normalize once in full response coordinates, including turns split across CP ranks.
            credit = compute_folia_credit(loss_masks[i], **turns)
            local = slice_log_prob_with_cp(
                credit,
                total_lengths[i],
                response_lengths[i],
                qkv_format=args.qkv_format,
                max_token_len=max_seq_lens[i] if max_seq_lens is not None else None,
            )
            advantages[i] = advantage + local.to(advantage)

    return advantages, returns


def normalize_advantages(
    args: Namespace,
    advantages: list[torch.Tensor],
    loss_masks: list[torch.Tensor],
    total_lengths: list[int],
    response_lengths: list[int],
    max_seq_lens: list[int] | None = None,
    *,
    whiten_group: dist.ProcessGroup | None = None,
) -> list[torch.Tensor]:
    """Whiten advantages across the DP group using `loss_masks` for weighting.

    Under CP > 1 the mask is sliced to this rank's tokens; when the local
    mask is empty the inputs pass through unchanged. Output shapes match
    `advantages`. `whiten_group` is the data-parallel group the statistics
    reduce over; None is the effective DP group, whose backend reduces device
    tensors (a caller with host-resident advantages passes its gloo group).
    """
    num_samples = len(advantages)
    assert len(loss_masks) == num_samples
    assert len(total_lengths) == num_samples
    assert len(response_lengths) == num_samples
    if max_seq_lens is not None:
        assert len(max_seq_lens) == num_samples

    parallel_state = get_parallel_state()
    all_advs = torch.cat(advantages)
    cp_size = parallel_state.cp.size
    if cp_size == 1:
        all_masks = torch.cat(loss_masks)
    else:
        mask_chunks = []
        max_seq_lens_iter = max_seq_lens if max_seq_lens is not None else [None] * num_samples
        for total_len, response_len, full_mask, max_seq_len in zip(
            total_lengths, response_lengths, loss_masks, max_seq_lens_iter, strict=True
        ):
            prompt_len = total_len - response_len

            _, _, _, token_offsets = get_logits_and_tokens_offset_with_cp(
                total_len, response_len, args.qkv_format, max_seq_len
            )

            # Convert global offsets to response-space offsets
            (s0, e0), (s1, e1) = token_offsets
            res_s0, res_e0 = max(0, s0 - prompt_len), max(0, e0 - prompt_len)
            res_s1, res_e1 = max(0, s1 - prompt_len), max(0, e1 - prompt_len)

            local_mask_parts = []
            if res_e0 > res_s0:
                local_mask_parts.append(full_mask[res_s0:res_e0])
            if res_e1 > res_s1:
                local_mask_parts.append(full_mask[res_s1:res_e1])

            # Concatenate the parts to form the final mask chunk for this rank and this sequence
            local_mask_chunk = (
                torch.cat(local_mask_parts)
                if local_mask_parts
                else torch.tensor([], device=all_advs.device, dtype=full_mask.dtype)
            )
            mask_chunks.append(local_mask_chunk)

        all_masks = torch.cat(mask_chunks)

    if all_masks.numel() > 0:
        assert (
            all_advs.size() == all_masks.size()
        ), f"Shape mismatch before whitening: advantages {all_advs.size()}, masks {all_masks.size()}"
        whitened_advs_flat = distributed_masked_whiten(
            all_advs,
            all_masks,
            process_group=parallel_state.effective_dp.group if whiten_group is None else whiten_group,
            shift_mean=True,
        )
        chunk_lengths = [chunk.size(0) for chunk in advantages]
        advantages = list(torch.split(whitened_advs_flat, chunk_lengths))

    return advantages
