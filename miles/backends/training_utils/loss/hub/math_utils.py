# Adapt from https://github.com/OpenRLHF/OpenRLHF/blob/10c733694ed9fbb78a0a2ff6a05efc7401584d46/openrlhf/models/utils.py
# and https://github.com/OpenRLHF/OpenRLHF/blob/10c733694ed9fbb78a0a2ff6a05efc7401584d46/openrlhf/trainer/ppo_utils/experience_maker.py

from argparse import Namespace
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F

from miles import platforms
from miles.backends.training_utils.data.context_parallel import (
    all_gather_with_cp,
    slice_log_prob_with_cp,
    slice_loss_masks_for_local_cp,
)
from miles.backends.training_utils.parallel import get_parallel_state

_LOG_RATIO_EXP_CLAMP = 20.0


def _safe_clamp_log_ratio(log_ratio: torch.Tensor) -> torch.Tensor:
    log_ratio = torch.nan_to_num(
        log_ratio.float(),
        nan=0.0,
        posinf=_LOG_RATIO_EXP_CLAMP,
        neginf=-_LOG_RATIO_EXP_CLAMP,
    )
    return torch.clamp(log_ratio, min=-_LOG_RATIO_EXP_CLAMP, max=_LOG_RATIO_EXP_CLAMP)


def _safe_exp_neg_ppo_kl(ppo_kl: torch.Tensor) -> torch.Tensor:
    return _safe_clamp_log_ratio(-ppo_kl).exp()


def compute_ess_ratio_contribution(
    ppo_kl: torch.Tensor,
    loss_masks: list[torch.Tensor],
    total_lengths: list[int],
    response_lengths: list[int],
    qkv_format: str,
    max_seq_lens: list[int] | None,
    calculate_per_token_loss: bool,
) -> torch.Tensor:
    """Return an ESS contribution compatible with ``aggregate_train_losses``.

    ESS needs full-sample sums before applying the nonlinear ratio.  Under CP we
    reconstruct those sums first, then let only CP rank 0 emit the final
    contribution so the generic CP metric aggregation does not double count it.
    """
    parallel_state = get_parallel_state()
    cp_size = parallel_state.cp.size

    local_masks = slice_loss_masks_for_local_cp(
        loss_masks,
        total_lengths,
        response_lengths,
        qkv_format,
        max_seq_lens,
    )
    local_lengths = [mask.size(0) for mask in local_masks]
    is_weights_per_sample = _safe_exp_neg_ppo_kl(ppo_kl.detach()).split(local_lengths, dim=0)

    partial_sums = torch.zeros(len(loss_masks), 2, device=ppo_kl.device, dtype=torch.float32)
    for i, (weights, mask) in enumerate(zip(is_weights_per_sample, local_masks, strict=False)):
        if weights.numel() != mask.numel():
            raise ValueError(f"ESS weight/mask length mismatch for sample {i}: {weights.numel()} vs {mask.numel()}")
        masked_weights = weights * mask.to(device=weights.device, dtype=weights.dtype)
        partial_sums[i, 0] = masked_weights.sum()
        partial_sums[i, 1] = (masked_weights * masked_weights).sum()

    if cp_size > 1:
        dist.all_reduce(partial_sums, op=dist.ReduceOp.SUM, group=parallel_state.cp.group)

    ess_ratio_sum = torch.zeros((), device=ppo_kl.device, dtype=torch.float32)
    for i, loss_mask in enumerate(loss_masks):
        num_valid_tokens = torch.clamp_min(loss_mask.to(device=ppo_kl.device, dtype=torch.float32).sum(), 1)
        sum_w = partial_sums[i, 0]
        sum_w2 = partial_sums[i, 1]
        ess_ratio = (sum_w * sum_w) / (num_valid_tokens * torch.clamp_min(sum_w2, 1e-8))
        ess_ratio_sum += ess_ratio * num_valid_tokens if calculate_per_token_loss else ess_ratio

    if cp_size > 1 and parallel_state.cp.rank != 0:
        ess_ratio_sum = ess_ratio_sum * 0

    return ess_ratio_sum


_TOP_LOGPROB_BWD_DUMP_COUNTER = 0


def _maybe_dump_top_logprob_backward(name: str, tensor: torch.Tensor) -> None:
    dump_dir = None
    try:
        import os

        dump_dir = os.environ.get("MILES_LOGPROB_BACKWARD_DEBUG_DIR")
    except Exception:
        dump_dir = None
    if not dump_dir or not tensor.requires_grad:
        return

    def hook(grad: torch.Tensor) -> torch.Tensor:
        global _TOP_LOGPROB_BWD_DUMP_COUNTER
        rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
        stats = {
            "rank": rank,
            "name": name,
            "shape": tuple(grad.shape),
            "dtype": str(grad.dtype),
            "numel": grad.numel(),
            "finite": torch.isfinite(grad).sum().item(),
            "nan": torch.isnan(grad).sum().item(),
            "inf": torch.isinf(grad).sum().item(),
        }
        finite = grad[torch.isfinite(grad)]
        if finite.numel() > 0:
            finite_f = finite.float()
            stats.update(
                {
                    "max_abs_finite": finite_f.abs().max().item(),
                    "min_finite": finite_f.min().item(),
                    "max_finite": finite_f.max().item(),
                }
            )
        else:
            stats.update({"max_abs_finite": None, "min_finite": None, "max_finite": None})
        counter = _TOP_LOGPROB_BWD_DUMP_COUNTER
        _TOP_LOGPROB_BWD_DUMP_COUNTER += 1
        path = Path(dump_dir) / f"rank_{rank}_{counter:05d}_{name}.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"stats": stats, "grad": grad.detach().cpu()}, path)
        print(f"[MILES_LOGPROB_BACKWARD_DEBUG] {stats} wrote {path}", flush=True)
        return grad

    tensor.register_hook(hook)


@platforms.torch_compile(dynamic=True)
def compute_approx_kl(
    log_probs: torch.Tensor,
    log_probs_base: torch.Tensor,
    kl_loss_type: str,
    importance_ratio: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Compute the approximate KL divergence between two distributions.
    Schulman blog: http://joschu.net/blog/kl-approx.html

    Args:
        log_probs: Log probabilities of the new distribution.
        log_probs_base: Log probabilities of the base distribution.
        kl_loss_type: Type of KL estimator (k1, k2, k3, low_var_kl).
        importance_ratio: Optional IS ratio (π_θ/π_old) for unbiased KL estimation.
    """
    log_ratio = log_probs.float() - log_probs_base.float()

    if kl_loss_type == "k1":
        kl = log_ratio
    elif kl_loss_type == "k2":
        kl = log_ratio**2 / 2.0
    elif kl_loss_type in ["k3", "low_var_kl"]:
        # The non negative kl approximation in
        # http://joschu.net/blog/kl-approx.html
        # Besides non negative, it is also unbiased and have lower variance.
        log_ratio = -log_ratio
        if kl_loss_type == "low_var_kl":
            log_ratio = _safe_clamp_log_ratio(log_ratio)
        kl = log_ratio.exp() - 1 - log_ratio
    else:
        raise ValueError(f"Unknown kl_loss_type: {kl_loss_type}")

    # Apply IS ratio for unbiased KL estimation (DeepSeek-V3.2)
    if importance_ratio is not None:
        kl = importance_ratio * kl

    # Clamp only for low_var_kl for numerical stability
    if kl_loss_type == "low_var_kl":
        kl = torch.clamp(kl, min=-10, max=10)

    return kl


def compute_opsm_mask(
    args: Namespace,
    full_log_probs: list[torch.Tensor],
    full_old_log_probs: list[torch.Tensor],
    advantages: list[torch.Tensor],
    loss_masks: list[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Off-Policy Sequence Masking (OPSM) mask.

    Args:
        args: Configuration containing `opsm_delta` threshold.
        full_log_probs: Current policy log-probs per sample.
        full_old_log_probs: Old policy log-probs per sample.
        advantages: Advantage values per sample.
        loss_masks: Loss masks per sample.

    Returns:
        Tuple of `(opsm_mask, opsm_clipfrac)` where `opsm_mask` is a
        concatenated tensor of per-token masks and
        `opsm_clipfrac` is the count of masked sequences.
    """
    opsm_mask_list = []
    device = advantages[0].device
    opsm_clipfrac = torch.tensor(0.0, device=device)

    for full_log_prob, full_old_log_prob, advantage, loss_mask in zip(
        full_log_probs, full_old_log_probs, advantages, loss_masks, strict=False
    ):
        # Calculate sequence-level KL
        seq_kl = ((full_old_log_prob - full_log_prob) * loss_mask).sum() / torch.clamp_min(loss_mask.sum(), 1)

        # Create mask: 0 if (advantage < 0 and seq_kl > delta), else 1
        mask = ((advantage < 0) & (seq_kl > args.opsm_delta)).float()
        opsm_clipfrac += mask.sum() / torch.clamp_min(loss_mask.sum(), 1)

        opsm_mask_list.append(1 - mask)

    opsm_mask = torch.cat(opsm_mask_list, dim=0)
    return opsm_mask, opsm_clipfrac


def compute_gspo_kl(
    full_log_probs: list[torch.Tensor],
    full_old_log_probs: list[torch.Tensor],
    local_log_probs: list[torch.Tensor],
    loss_masks: list[torch.Tensor],
) -> torch.Tensor:
    """Compute GSPO-style per-sequence KL divergence.

    Args:
        full_log_probs: Current policy log-probs per sample (full or CP-local).
        full_old_log_probs: Old policy log-probs per sample (full or CP-local).
        local_log_probs: Local (CP-local) log-probs for expansion shape reference.
        loss_masks: Loss masks per sample.

    Returns:
        Concatenated tensor of per-token KL values where each token in a
        sequence has the same KL value (the sequence-level KL).
    """
    # Compute sequence-level KL and expand to per-token
    ppo_kl = [
        ((old_logprob - log_prob) * loss_mask).sum() / torch.clamp_min(loss_mask.sum(), 1)
        for log_prob, old_logprob, loss_mask in zip(full_log_probs, full_old_log_probs, loss_masks, strict=False)
    ]
    ppo_kl = [kl.expand_as(log_prob) for kl, log_prob in zip(ppo_kl, local_log_probs, strict=False)]
    ppo_kl = torch.cat(ppo_kl, dim=0)

    return ppo_kl


@platforms.torch_compile(dynamic=True)
def compute_policy_loss(
    ppo_kl: torch.Tensor,
    advantages: torch.Tensor,
    eps_clip: float,
    eps_clip_high: float,
    eps_clip_c: float | None = None,
):
    ratio = _safe_exp_neg_ppo_kl(ppo_kl)
    pg_losses1 = -ratio * advantages
    pg_losses2 = -ratio.clamp(1 - eps_clip, 1 + eps_clip_high) * advantages
    clip_pg_losses1 = torch.maximum(pg_losses1, pg_losses2)
    clipfrac = torch.gt(pg_losses2, pg_losses1).float()

    if eps_clip_c is not None:
        assert (
            eps_clip_c > 1.0
        ), f"The lower bound of the clip_ratio_c for dual-clip PPO should be greater than 1.0, but get the value: {eps_clip_c}."
        pg_losses3 = -eps_clip_c * advantages
        clip_pg_losses2 = torch.min(pg_losses3, clip_pg_losses1)
        pg_losses = torch.where(advantages < 0, clip_pg_losses2, clip_pg_losses1)
    else:
        pg_losses = clip_pg_losses1

    return pg_losses, clipfrac


def compute_log_probs(
    logits: torch.Tensor,
    tokens: torch.Tensor,
    process_group: dist.ProcessGroup | None,
    *,
    true_on_policy_mode: bool = False,
    vocab_size: int | None = None,
    sampling_mask: torch.Tensor | None = None,
    debug_unified_grad_fused_logprob: bool = False,
):
    logits = _apply_sampling_mask(logits, sampling_mask, inplace=not true_on_policy_mode)
    if true_on_policy_mode:
        full_logits = _gather_true_on_policy_full_logits(logits, process_group, vocab_size=vocab_size)
        log_probs = torch.log_softmax(full_logits, dim=-1)
        return log_probs.gather(dim=-1, index=tokens.unsqueeze(-1)).squeeze(-1)

    # [seq, 1]: the shape callers have always received
    logits = logits.unsqueeze(1)
    tokens = tokens.unsqueeze(1)

    if debug_unified_grad_fused_logprob and not torch.is_grad_enabled():
        with torch.enable_grad():
            log_probs = -vocab_parallel_cross_entropy(logits.detach().requires_grad_(True), tokens, process_group)
        return log_probs.detach()

    return -vocab_parallel_cross_entropy(logits, tokens, process_group)


class _VocabParallelCrossEntropy(torch.autograd.Function):
    """Cross entropy over logits split along the vocabulary over ``group``, in plain torch.

    Megatron's unfused vocab-parallel cross entropy, bit for bit, so every backend and install runs one
    implementation. Like it, the forward works in place on fp32 ``logits`` (callers pass a copy).
    The gradient comes back in the input's dtype; Megatron's fused version always rounds it to bf16.
    """

    @staticmethod
    def forward(ctx, logits: torch.Tensor, target: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
        ctx.input_dtype = logits.dtype
        logits = logits.float()
        logits_max = logits.max(dim=-1)[0]
        dist.all_reduce(logits_max, op=dist.ReduceOp.MAX, group=group)
        logits.sub_(logits_max.unsqueeze(-1))

        partition_vocab_size = logits.size(-1)
        # group.rank(), as Megatron: None or a rank outside the group fails here instead of reducing over the world
        vocab_start = group.rank() * partition_vocab_size
        target_mask = (target < vocab_start) | (target >= vocab_start + partition_vocab_size)
        masked_target = (target - vocab_start).masked_fill(target_mask, 0)
        predicted_logits = logits.gather(-1, masked_target.unsqueeze(-1)).squeeze(-1).masked_fill(target_mask, 0.0)
        exp_logits = logits.exp_()
        sum_exp_logits = exp_logits.sum(dim=-1)

        # one all-reduce for both, as in Megatron
        predicted_and_sum = torch.cat((predicted_logits, sum_exp_logits))
        dist.all_reduce(predicted_and_sum, op=dist.ReduceOp.SUM, group=group)
        predicted_logits, sum_exp_logits = predicted_and_sum.split(predicted_logits.size(0))

        softmax = exp_logits.div_(sum_exp_logits.unsqueeze(-1))
        ctx.save_for_backward(softmax, target_mask, masked_target)
        return torch.log(sum_exp_logits) - predicted_logits

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        softmax, target_mask, masked_target = ctx.saved_tensors
        # softmax - one_hot(target); the one-hot lives on the rank owning the target
        grad_input = softmax.scatter_add_(-1, masked_target.unsqueeze(-1), -(~target_mask).unsqueeze(-1).float())
        return grad_input.mul_(grad_output.unsqueeze(-1)).to(ctx.input_dtype), None, None


class _OneHotVocabParallelCrossEntropy(torch.autograd.Function):
    """The same loss for platforms whose gather backward is unsafe: the target is picked with a one-hot select.

    It saves the logits instead of the fp32 softmax and recomputes the softmax in backward, so a long microbatch
    keeps one [tokens, vocab / tp] fp32 buffer fewer alive between forward and backward.
    """

    @staticmethod
    def forward(ctx, logits: torch.Tensor, target: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
        logits_fp32 = logits.float()
        logits_max = logits_fp32.amax(dim=-1, keepdim=True)
        dist.all_reduce(logits_max, op=dist.ReduceOp.MAX, group=group)
        shifted = logits_fp32 - logits_max
        sum_exp_logits = shifted.exp().sum(dim=-1)
        dist.all_reduce(sum_exp_logits, group=group)

        local_target = target - group.rank() * logits.size(-1)
        one_hot = torch.arange(logits.size(-1), device=target.device) == local_target.unsqueeze(-1)
        predicted_logits = (shifted * one_hot).sum(dim=-1)
        dist.all_reduce(predicted_logits, group=group)

        ctx.save_for_backward(logits, local_target, logits_max, sum_exp_logits)
        return sum_exp_logits.log() - predicted_logits

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        logits, local_target, logits_max, sum_exp_logits = ctx.saved_tensors
        # softmax - one_hot(target), on this rank's slice of the vocabulary
        grad_input = (logits.float() - logits_max).exp_().div_(sum_exp_logits.unsqueeze(-1))
        one_hot = torch.arange(logits.size(-1), device=logits.device) == local_target.unsqueeze(-1)
        grad_input.sub_(one_hot.float())
        return grad_input.mul_(grad_output.unsqueeze(-1)).to(logits.dtype), None, None


def vocab_parallel_cross_entropy(logits: torch.Tensor, target: torch.Tensor, group: dist.ProcessGroup):
    if not platforms.current_platform.gather_backward:
        return _OneHotVocabParallelCrossEntropy.apply(logits, target, group)
    return _VocabParallelCrossEntropy.apply(logits, target, group)


def _apply_sampling_mask(
    logits: torch.Tensor,
    sampling_mask: torch.Tensor | None,
    *,
    inplace: bool = False,
) -> torch.Tensor:
    if sampling_mask is None:
        return logits
    if sampling_mask.shape != logits.shape:
        raise ValueError(f"sampling mask shape {sampling_mask.shape} != logits shape {logits.shape}")
    if inplace:
        return logits.masked_fill_(~sampling_mask, float("-inf"))
    return logits.masked_fill(~sampling_mask, float("-inf"))


def _prepare_true_on_policy_full_logits(
    logits_or_shards: torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor, ...],
    *,
    vocab_size: int | None = None,
) -> torch.Tensor:
    if isinstance(logits_or_shards, (list, tuple)):
        full_logits = torch.cat([shard.contiguous() for shard in logits_or_shards], dim=-1)
    else:
        full_logits = logits_or_shards.contiguous()

    if vocab_size is not None and full_logits.size(-1) > vocab_size:
        full_logits = full_logits[..., :vocab_size]

    return full_logits


def _gather_true_on_policy_full_logits(
    logits: torch.Tensor,
    process_group: dist.ProcessGroup | None,
    *,
    vocab_size: int | None = None,
) -> torch.Tensor:
    if process_group is None:
        return _prepare_true_on_policy_full_logits(logits, vocab_size=vocab_size)

    tp_size = dist.get_world_size(process_group)
    if tp_size <= 1:
        return _prepare_true_on_policy_full_logits(logits, vocab_size=vocab_size)

    full_logits = _ReplicatedLossAllGatherLastDim.apply(logits.contiguous(), process_group)
    return _prepare_true_on_policy_full_logits(full_logits, vocab_size=vocab_size)


def _split_replicated_loss_gather_grad(
    grad_output: torch.Tensor,
    *,
    rank: int,
    world_size: int,
    local_last_dim: int,
) -> torch.Tensor:
    if world_size <= 1:
        return grad_output.contiguous()

    expected_last_dim = local_last_dim * world_size
    if grad_output.size(-1) != expected_last_dim:
        raise RuntimeError(
            "True-on-policy replicated-loss gather backward expected the full padded "
            f"vocab dimension to be {expected_last_dim}, got {grad_output.size(-1)}."
        )

    return torch.narrow(grad_output, dim=-1, start=rank * local_last_dim, length=local_last_dim).contiguous()


class _ReplicatedLossAllGatherLastDim(torch.autograd.Function):
    """All-gather vocab shards for a loss replicated on every TP rank.

    Megatron's standard all-gather autograd uses reduce-scatter in backward,
    which is correct when each rank contributes a distinct output gradient. In
    the true-on-policy logprob path every TP rank computes the same scalar loss
    from the gathered full vocabulary, so reduce-scatter would sum identical
    gradients and scale the local logits gradient by TP size.
    """

    @staticmethod
    def forward(ctx, input_: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
        world_size = group.size()
        ctx.group = group
        ctx.local_last_dim = input_.shape[-1]
        ctx.world_size = world_size

        if world_size == 1:
            return input_.contiguous()

        gather_shape = list(input_.shape)
        gather_shape[0] *= world_size
        gathered = torch.empty(gather_shape, dtype=input_.dtype, device=input_.device)
        dist.all_gather_into_tensor(gathered, input_.contiguous(), group=group)
        return torch.cat(gathered.chunk(world_size, dim=0), dim=-1).contiguous()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return (
            _split_replicated_loss_gather_grad(
                grad_output,
                rank=ctx.group.rank(),
                world_size=ctx.world_size,
                local_last_dim=ctx.local_last_dim,
            ),
            None,
        )


# from https://github.com/volcengine/verl/blob/0bdf7f469854815177e73dcfe9e420836c952e6e/verl/utils/megatron/tensor_parallel.py#L99
class _VocabParallelEntropy(torch.autograd.Function):

    @staticmethod
    def forward(ctx, vocab_parallel_logits: torch.Tensor, process_group: dist.ProcessGroup) -> torch.Tensor:

        @platforms.torch_compile(dynamic=True)
        def mul_reduce(a, b):
            return (a * b).sum(dim=-1, keepdim=True)

        logits_max = vocab_parallel_logits.max(dim=-1, keepdim=True).values
        dist.all_reduce(logits_max, op=dist.ReduceOp.MAX, group=process_group)
        normalized_vocab_parallel_logits = vocab_parallel_logits - logits_max
        normalized_exp_logits = normalized_vocab_parallel_logits.exp_()
        normalized_sum_exp_logits = normalized_exp_logits.sum(dim=-1, keepdim=True)
        dist.all_reduce(normalized_sum_exp_logits, group=process_group)
        softmax_logits = normalized_exp_logits.div_(normalized_sum_exp_logits)
        sum_softmax_times_logits = mul_reduce(softmax_logits, vocab_parallel_logits)
        dist.all_reduce(sum_softmax_times_logits, group=process_group)
        entropy = logits_max + normalized_sum_exp_logits.log() - sum_softmax_times_logits
        ctx.save_for_backward(vocab_parallel_logits, softmax_logits, sum_softmax_times_logits)
        return entropy.squeeze(dim=-1)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        vocab_parallel_logits, softmax_logits, sum_softmax_times_logits = ctx.saved_tensors
        # reuse softmax_logits as grad
        vocab_parallel_logits.sub_(sum_softmax_times_logits)
        softmax_logits.mul_(vocab_parallel_logits)
        softmax_logits.mul_(grad_output.unsqueeze(dim=-1))
        # recover vocab_parallel_logits
        vocab_parallel_logits.add_(sum_softmax_times_logits)
        softmax_logits.mul_(-1)
        return softmax_logits, None


def compute_entropy_from_logits(logits: torch.Tensor, process_group) -> torch.Tensor:
    return _VocabParallelEntropy.apply(logits, process_group)


def get_grpo_returns(
    rewards: torch.Tensor,
    kl: list[torch.Tensor],
):
    returns = []
    for i in range(len(rewards)):
        returns.append(torch.ones_like(kl[i]) * rewards[i])
    return returns


def get_reinforce_plus_plus_returns(
    rewards: torch.Tensor,
    kl: list[torch.Tensor],
    loss_masks: list[torch.Tensor],
    response_lengths: list[int],
    total_lengths: list[int],
    kl_coef: float,
    gamma: float,
) -> list[torch.Tensor]:
    """
    Calculates discounted returns for REINFORCE++ (https://arxiv.org/pdf/2501.03262)

    Args:
        rewards (Tensor): A tensor of scalar rewards for each sequence.
        kl (List[Tensor]): List of per-token KL divergence tensors for sequence chunks.
        loss_masks (List[Tensor]): List of response-only loss masks for each full sequence.
        response_lengths (List[int]): The full length of each response sequence.
        total_lengths (List[int]): The full length of each sequence (prompt + response).
        kl_coef (float): Coefficient for the KL penalty.
        gamma (float): The discount factor.

    Returns:
        List[torch.Tensor]: A list of return (G_t) tensors for the
                            local sequence chunks owned by the current GPU rank.
    """

    cp_size = get_parallel_state().cp.size

    final_returns_chunks = []
    for i in range(len(rewards)):
        local_kl_chunk = kl[i]
        total_len, response_len = total_lengths[i], response_lengths[i]

        if cp_size > 1:
            # Step 1,2:Gather all chunks and token_offsets from all ranks and reconstruct the full response tensor by splitting and placing each part
            full_kl_response = all_gather_with_cp(local_kl_chunk, total_len, response_len)
        else:
            full_kl_response = local_kl_chunk

        # Step 3: Compute returns on full response kl tensor.
        token_level_rewards = -kl_coef * full_kl_response
        full_mask = loss_masks[i]
        assert full_mask.sum().item() > 0, f"Sequence at index {i} is fully masked."
        last_idx = full_mask.nonzero(as_tuple=True)[0][-1]
        token_level_rewards[last_idx] += rewards[i]

        returns_for_seq = torch.zeros_like(token_level_rewards)
        running_return = 0.0
        for t in reversed(range(token_level_rewards.size(0))):
            # G_t = r_t + gamma * G_{t+1}
            running_return = token_level_rewards[t] + gamma * running_return
            returns_for_seq[t] = running_return

        # Step 4: Pick up the results corresponding to our local chunk's parts.
        if cp_size > 1:
            local_returns_chunk = slice_log_prob_with_cp(returns_for_seq, total_len, response_len)
        else:
            local_returns_chunk = returns_for_seq

        final_returns_chunks.append(local_returns_chunk)

    return final_returns_chunks


def get_reinforce_plus_plus_baseline_advantages(
    rewards: torch.Tensor,
    kl: list[torch.Tensor],
    loss_masks: list[torch.Tensor],
    kl_coef: float,
) -> list[torch.Tensor]:
    """
    Calculates the unwhitened advantages for the REINFORCE++-baseline algorithm.
    Broadcasting the scalar (reward - group_baseline) to each token.

    Args:
        rewards (Tensor): A tensor of scalar rewards, where the group-wise
                                baseline has already been subtracted.
        kl (list[Tensor]): A list of per-token KL divergence tensors. Used to
                                 get the shape for broadcasting.
        loss_masks (list[Tensor]): A list of per-token loss masks.
        kl_coef (float): Coefficient for the KL penalty.

    Returns:
        list[Tensor]: A list of tensors containing the unwhitened advantages.
    """
    # Broadcast to get unwhitened advantages
    unwhitened_advantages = [
        torch.ones_like(kl_tensor) * reward_val - kl_coef * kl_tensor
        for kl_tensor, reward_val in zip(kl, rewards, strict=False)
    ]

    return unwhitened_advantages


def get_advantages_and_returns(
    total_len: int,
    response_len: int,
    values: torch.Tensor,
    rewards: torch.Tensor,
    gamma: float,
    lambd: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Function that computes advantages and returns from rewards and values.
    Calculated as in the original PPO paper: https://arxiv.org/abs/1707.06347
    Note that rewards may include a KL divergence loss term.

    Advantages looks like this:
    Adv1 =  R1 + γ * λ * R2     + γ^2 * λ^2 * R3       + ...
            - V1 + γ * (1 - λ) V2 + γ^2 * λ * (1 - λ) V3 + ...

    Returns looks like this:
    Ret1 =  R1 + γ * λ * R2     + γ^2 * λ^2 * R3       + ...
                + γ * (1 - λ) V2 + γ^2 * λ * (1 - λ) V3 + ...

    Input:
    - values: Tensor of shape (response_size,)
    - rewards: Tensor of shape (response_size,)

    Output:
    - advantages: Tensor of shape (response_size,)
    - returns: Tensor of shape (response_size,)
    """

    cp_size = get_parallel_state().cp.size
    if cp_size > 1:
        full_rewards = all_gather_with_cp(rewards, total_len, response_len)
        full_values = all_gather_with_cp(values, total_len, response_len)
    else:
        full_rewards = rewards
        full_values = values

    lastgaelam = 0
    advantages_reversed = []

    for t in reversed(range(response_len)):
        nextvalues = full_values[t + 1] if t < response_len - 1 else 0.0
        delta = full_rewards[t] + gamma * nextvalues - full_values[t]
        lastgaelam = delta + gamma * lambd * lastgaelam
        advantages_reversed.append(lastgaelam)
    full_advantages = torch.tensor(advantages_reversed[::-1], dtype=full_values.dtype, device=full_values.device)
    full_returns = full_advantages + full_values

    if cp_size > 1:
        advantages = slice_log_prob_with_cp(full_advantages, total_len, response_len)
        returns = slice_log_prob_with_cp(full_returns, total_len, response_len)
    else:
        advantages = full_advantages
        returns = full_returns

    return advantages.detach(), returns


def get_advantages_and_returns_batch(
    total_lengths,
    response_lengths,
    values_list,
    rewards_list,
    terminal_rewards,
    qkv_format,
    max_seq_lens,
    loss_masks,
    gamma,
    lambd,
    chunked: bool = True,
):
    """
    Batched GAE with CP support, computed over trainable tokens only.

    Semantics:
      - Masked tokens (`loss_mask == 0`, e.g. tool/env observations in
        multi-turn rollouts) are not MDP transitions. GAE runs on the
        subsequence of trainable tokens, so masked tokens carry no reward
        (including KL shaping), contribute no value delta, and the GAE carry
        crosses them without extra `gamma * lambd` decay.
      - The terminal reward is added at the last trainable token, not the last
        response token.
      - Fully masked samples get zero advantages and returns; their terminal
        reward is dropped.
      - Truncated sequences use the same zero bootstrap as terminated ones:
        the value after the last trainable token is taken as 0 and the
        observed terminal reward is still applied.
      - This function outputs zero advantages and returns at masked positions.
        Downstream transforms may still shift these entries to nonzero values
        (advantage whitening applies its affine transform to every position,
        and the on-policy distillation KL penalty is added per token), but the
        whitening statistics themselves are mask-weighted, so the injected
        zeros do not bias them. Correctness relies on the policy and value
        losses masking these positions out (the policy loss re-zeros
        advantages at inactive tokens and all loss reducers weight by
        `loss_mask`), so masked positions never receive gradient.

    C_i is the length of values_list[i] and rewards_list[i] on the current CP rank.
    Input:
        total_lengths:     list[int], each sample's total_len
        response_lengths:  list[int], each sample's response_len
        values_list:       list[Tensor], each current-CP-rank tensor has shape [C_i]
        rewards_list:      list[Tensor], same shape as values_list
        terminal_rewards:  list[float], one scalar sequence reward per sample
        qkv_format:        str, sequence layout used to split tensors across CP ranks
        max_seq_lens:      list[int] of BSHD padded lengths, or None for THD
        loss_masks:        list[Tensor], full-response masks, each has shape [R_i]
    Output:
        advantages_list:   list[Tensor], each current-CP-rank tensor has shape [C_i]
        returns_list:      list[Tensor], same shape
    """

    with torch.no_grad():
        B = len(response_lengths)
        assert B == len(values_list)
        assert B == len(rewards_list)
        assert B == len(terminal_rewards)
        assert B == len(loss_masks)

        cp_size = get_parallel_state().cp.size
        if cp_size > 1 and qkv_format == "bshd":
            assert max_seq_lens is not None, "max_seq_lens is required for BSHD with CP"
            assert B == len(max_seq_lens)
            max_seq_lens_per_sample = max_seq_lens
        else:  # qkv_format == "thd" or cp_size == 1
            max_seq_lens_per_sample = [None] * B

        device = values_list[0].device
        dtype = values_list[0].dtype

        if cp_size > 1:
            full_values_list = []
            full_rewards_list = []

            for total_len, resp_len, v, r, max_seq_len in zip(
                total_lengths,
                response_lengths,
                values_list,
                rewards_list,
                max_seq_lens_per_sample,
                strict=False,
            ):
                full_v = all_gather_with_cp(v, total_len, resp_len, qkv_format=qkv_format, max_seq_len=max_seq_len)
                full_r = all_gather_with_cp(r, total_len, resp_len, qkv_format=qkv_format, max_seq_len=max_seq_len)
                full_values_list.append(full_v)
                full_rewards_list.append(full_r)

            # full_values_list[i].shape = [resp_len_i]
        else:
            full_values_list = values_list
            full_rewards_list = rewards_list

        # Compress each sample to its trainable positions so that masked
        # tokens do not act as MDP transitions in the GAE recursion.
        trainable_indices = [
            loss_masks[i][: response_lengths[i]].to(device).nonzero(as_tuple=True)[0] for i in range(B)
        ]
        trainable_lengths = [idx.numel() for idx in trainable_indices]

        # pad to max_len for batched GAE
        max_len = max(trainable_lengths)

        packed_values = torch.zeros(B, max_len, device=device, dtype=dtype)
        packed_rewards = torch.zeros(B, max_len, device=device, dtype=dtype)

        for i in range(B):
            K = trainable_lengths[i]
            if K > 0:
                idx = trainable_indices[i]
                packed_values[i, :K] = full_values_list[i][idx]
                packed_rewards[i, :K] = full_rewards_list[i][idx]
                packed_rewards[i, K - 1] += terminal_rewards[i]

        if max_len == 0:
            packed_advantages = torch.zeros(B, 0, device=device, dtype=dtype)
            packed_returns = torch.zeros(B, 0, device=device, dtype=dtype)
        elif not chunked:
            packed_advantages, packed_returns = vanilla_gae(
                rewards=packed_rewards,
                values=packed_values,
                gamma=gamma,
                lambd=lambd,
            )
        else:
            packed_advantages, packed_returns = chunked_gae(
                rewards=packed_rewards,
                values=packed_values,
                gamma=gamma,
                lambd=lambd,
            )

        advantages_list = []
        returns_list = []

        for i in range(B):
            resp_len = response_lengths[i]
            K = trainable_lengths[i]

            adv_full = torch.zeros(resp_len, device=device, dtype=dtype)
            ret_full = torch.zeros(resp_len, device=device, dtype=dtype)
            if K > 0:
                idx = trainable_indices[i]
                adv_full[idx] = packed_advantages[i, :K]
                ret_full[idx] = packed_returns[i, :K]

            if cp_size > 1:
                max_seq_len = max_seq_lens_per_sample[i]
                adv_full = slice_log_prob_with_cp(
                    adv_full,
                    total_lengths[i],
                    resp_len,
                    qkv_format=qkv_format,
                    max_token_len=max_seq_len,
                )
                ret_full = slice_log_prob_with_cp(
                    ret_full,
                    total_lengths[i],
                    resp_len,
                    qkv_format=qkv_format,
                    max_token_len=max_seq_len,
                )

            advantages_list.append(adv_full)
            returns_list.append(ret_full)

    return advantages_list, returns_list


def vanilla_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    gamma: float,
    lambd: float,
):
    B, T = rewards.shape
    device = rewards.device
    dtype = rewards.dtype

    lastgaelam = torch.zeros(B, device=device, dtype=dtype)
    adv_rev = []

    for t in reversed(range(T)):
        next_value = values[:, t + 1] if t < T - 1 else 0.0
        delta = rewards[:, t] + gamma * next_value - values[:, t]
        lastgaelam = delta + gamma * lambd * lastgaelam
        adv_rev.append(lastgaelam)

    full_advantages = torch.stack(adv_rev[::-1], dim=1)  # [B, max_len]
    full_returns = full_advantages + values  # [B, max_len]
    return full_advantages, full_returns


def chunked_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    gamma: float,
    lambd: float,
    chunk_size: int = 128,
):
    """
    Compute Generalized Advantage Estimation (GAE) using a FlashLinearAttention-
    inspired algorithm: parallel prefix scan within chunks and recurrent state
    propagation across chunks.

    This reduces the sequential dependency length from O(T) to O(T / chunk_size),
    while keeping chunk computations fully parallelizable (O(C^2) per chunk).

    Args:
        rewards (Tensor): [B, T] reward sequence.
        values (Tensor):  [B, T] value predictions. The next-value of the final
                          step is assumed to be zero (standard PPO convention).
        gamma (float): discount factor.
        lam (float): GAE lambda.
        chunk_size (int): sequence chunk length for parallel scan.

    Returns:
        advantages (Tensor): [B, T] computed advantages.
        returns (Tensor):    [B, T] advantages + values.
    """

    # -------------------------------------------------------------------------
    # Validate inputs
    # -------------------------------------------------------------------------
    assert rewards.ndim == 2 and values.ndim == 2
    B, T = rewards.shape
    assert values.shape == (B, T)

    device = rewards.device
    dtype = rewards.dtype

    # -------------------------------------------------------------------------
    # Build δ_t = r_t + γ * V_{t+1} - V_t   with V_{T} = 0
    # -------------------------------------------------------------------------
    next_values = torch.cat(
        [values[:, 1:], torch.zeros(B, 1, device=device, dtype=dtype)],
        dim=1,
    )
    deltas = rewards + gamma * next_values - values

    # Reformulate backward GAE as a forward scan on the reversed sequence:
    #   S[i] = Δ[i] + w * S[i - 1],   w = γλ
    w = gamma * lambd
    deltas_rev = torch.flip(deltas, dims=[1])  # [B, T]

    # -------------------------------------------------------------------------
    # Pad to a multiple of chunk_size
    # -------------------------------------------------------------------------
    if T % chunk_size != 0:
        pad = chunk_size - (T % chunk_size)
        deltas_rev = F.pad(deltas_rev, (0, pad))
    else:
        pad = 0

    B, T_pad = deltas_rev.shape
    n_chunks = T_pad // chunk_size

    deltas_chunks = deltas_rev.view(B, n_chunks, chunk_size)

    # -------------------------------------------------------------------------
    # Construct the intra-chunk parallel scan kernel M
    #
    # For a chunk Δ[0..C-1], we want:
    #   S_local[t] = sum_{k=0..t} w^(t-k) * Δ[k]
    #
    # This is implemented as:
    #   S_local = Δ @ M
    #
    # where:
    #   M[i, j] = w^(j - i)    if j >= i
    #             0            otherwise
    # -------------------------------------------------------------------------
    idx = torch.arange(chunk_size, device=device)
    row = idx[:, None]
    col = idx[None, :]
    diff = col - row

    M = torch.zeros(chunk_size, chunk_size, device=device, dtype=dtype)
    mask = diff >= 0

    if w == 0.0:
        M[mask & (diff == 0)] = 1.0
    else:
        M[mask] = w ** diff[mask].to(dtype)

    # pow_vec[t] = w^(t+1), used to inject the recurrent state s_prev
    if w == 0.0:
        pow_vec = torch.zeros(chunk_size, device=device, dtype=dtype)
    else:
        pow_vec = w ** torch.arange(1, chunk_size + 1, device=device, dtype=dtype)

    # -------------------------------------------------------------------------
    # Parallel compute local chunk results (assuming initial state = 0)
    # -------------------------------------------------------------------------
    deltas_flat = deltas_chunks.reshape(B * n_chunks, chunk_size)
    S_local_flat = deltas_flat @ M
    S_local_chunks = S_local_flat.view(B, n_chunks, chunk_size)

    # Effective length of each chunk (the last chunk may be padded)
    lengths = [chunk_size] * n_chunks
    if pad > 0:
        lengths[-1] = chunk_size - pad

    # -------------------------------------------------------------------------
    # Recurrent propagation between chunks
    #
    # Each chunk contributes:
    #   S_global[t] = S_local[t] + w^(t+1) * s_prev
    #
    # And updates:
    #   s_prev = S_global[last_t]
    # -------------------------------------------------------------------------
    S_rev = deltas_rev.new_zeros(B, T_pad)
    s_prev = torch.zeros(B, device=device, dtype=dtype)

    for c in range(n_chunks):
        Lc = lengths[c]
        start = c * chunk_size
        end = start + Lc

        S_local = S_local_chunks[:, c, :Lc]
        S_global = S_local + s_prev.unsqueeze(1) * pow_vec[:Lc]

        S_rev[:, start:end] = S_global
        s_prev = S_global[:, -1]  # state for next chunk

    # Remove padding and flip back to original time order
    if pad > 0:
        S_rev = S_rev[:, :T]

    advantages = torch.flip(S_rev, dims=[1])
    returns = advantages + values

    return advantages, returns


def _upcast_chunk_to_fp32(logits_chunk: torch.Tensor, temperature: float) -> torch.Tensor:
    # copy=True: the TP cross-entropy mutates its input. Scaling after the upcast
    # keeps the division in fp32 when the caller hands model-precision logits.
    chunk = logits_chunk.to(torch.float32, copy=True)
    if temperature > 0 and temperature != 1.0:
        chunk.div_(temperature)
    return chunk


def calculate_log_probs_and_entropy(
    logits,
    tokens,
    tp_group,
    with_entropy: bool = False,
    entropy_requires_grad: bool = True,
    chunk_size: int = -1,
    true_on_policy: bool = False,
    vocab_size: int | None = None,
    sampling_mask: torch.Tensor | None = None,
    temperature: float = 1.0,
    debug_unified_grad_fused_logprob: bool = False,
):
    if true_on_policy:
        assert temperature == 1.0, "true-on-policy scales logits in _iter_response_chunks"
        return _calculate_log_probs_and_entropy_true_on_policy(
            logits,
            tokens,
            tp_group,
            with_entropy=with_entropy,
            entropy_requires_grad=entropy_requires_grad,
            chunk_size=chunk_size,
            vocab_size=vocab_size,
            sampling_mask=sampling_mask,
        )

    logits = logits.contiguous()
    entropy = None

    def compute_entropy(logits_chunk: torch.Tensor) -> torch.Tensor:
        if entropy_requires_grad:
            return compute_entropy_from_logits(_upcast_chunk_to_fp32(logits_chunk, temperature), tp_group)
        with torch.no_grad():
            return compute_entropy_from_logits(_upcast_chunk_to_fp32(logits_chunk.detach(), temperature), tp_group)

    if logits.size(0) != 0:
        if chunk_size > 0:
            num_chunks = (logits.size(0) - 1) // chunk_size + 1
            tokens_chunks = tokens.chunk(num_chunks, dim=0)
            logits_chunks = logits.chunk(num_chunks, dim=0)
            sampling_mask_chunks = (
                sampling_mask.chunk(num_chunks, dim=0) if sampling_mask is not None else [None] * num_chunks
            )
            log_probs = []
            for tokens_chunk, logits_chunk, sampling_mask_chunk in zip(
                tokens_chunks, logits_chunks, sampling_mask_chunks, strict=True
            ):
                log_prob = compute_log_probs(
                    _upcast_chunk_to_fp32(logits_chunk, temperature),
                    tokens_chunk,
                    tp_group,
                    sampling_mask=sampling_mask_chunk,
                    debug_unified_grad_fused_logprob=debug_unified_grad_fused_logprob,
                )
                log_probs.append(log_prob)
            log_prob = torch.cat(log_probs, dim=0)
            if with_entropy:
                entropys = []
                for _, logits_chunk in zip(tokens_chunks, logits_chunks, strict=True):
                    entropy = compute_entropy(logits_chunk)
                    entropys.append(entropy)
                entropy = torch.cat(entropys, dim=0)
        else:
            log_prob = compute_log_probs(
                _upcast_chunk_to_fp32(logits, temperature),
                tokens,
                tp_group,
                sampling_mask=sampling_mask,
                debug_unified_grad_fused_logprob=debug_unified_grad_fused_logprob,
            )
            if with_entropy:
                entropy = compute_entropy(logits)
    else:
        log_prob = logits.new_zeros((0,), dtype=torch.float32)
        if with_entropy:
            entropy = logits.new_zeros((0,), dtype=torch.float32)

    return log_prob, entropy


# Rows per chunk for the row-chunked TOP log-prob when --log-probs-chunk-size is unset; a [4096, 248k] FP32 chunk is 4 GiB.
_TOP_LOG_PROB_CHUNK_ROWS = 4096


def _top_scaled_full_logits(logits, temperature, vocab_size, sampling_mask):
    """Serving's scoring input for these rows: a BF16 copy divided by the temperature, masked, at the true vocab."""
    from sglang.srt.true_on_policy.sampling import scale_logits_for_sampling

    scaled = logits.to(torch.bfloat16, copy=True)
    temperatures = torch.full((scaled.shape[0], 1), temperature, dtype=torch.float32, device=scaled.device)
    scaled = scale_logits_for_sampling(scaled, temperatures)
    return _prepare_true_on_policy_full_logits(_apply_sampling_mask(scaled, sampling_mask), vocab_size=vocab_size)


class _TopRowChunkedLogProb(torch.autograd.Function):
    """TOP log-prob of the target token, ``chunk_rows`` rows at a time.

    The value is the unchunked TOP computation's, row for row (every step is row-wise). Backward keeps only the
    BF16 logits and recomputes each chunk's softmax, instead of retaining every chunk's FP32 log-softmax."""

    @staticmethod
    def forward(ctx, logits, tokens, temperature, vocab_size, sampling_mask, chunk_rows):
        out = torch.empty(logits.shape[0], dtype=torch.float32, device=logits.device)
        for lo in range(0, logits.shape[0], chunk_rows):
            hi = min(lo + chunk_rows, logits.shape[0])
            mask = None if sampling_mask is None else sampling_mask[lo:hi]
            full = _top_scaled_full_logits(logits[lo:hi], temperature, vocab_size, mask)
            log_probs = torch.log_softmax(full, dim=-1)
            out[lo:hi] = torch.gather(log_probs, -1, tokens[lo:hi, None]).squeeze(-1).float()
        ctx.save_for_backward(logits, tokens, sampling_mask)
        ctx.temperature, ctx.vocab_size, ctx.chunk_rows = temperature, vocab_size, chunk_rows
        return out

    @staticmethod
    def backward(ctx, grad):
        logits, tokens, sampling_mask = ctx.saved_tensors
        grad_logits = torch.zeros_like(logits)
        for lo in range(0, logits.shape[0], ctx.chunk_rows):
            hi = min(lo + ctx.chunk_rows, logits.shape[0])
            mask = None if sampling_mask is None else sampling_mask[lo:hi]
            full = _top_scaled_full_logits(logits[lo:hi], ctx.temperature, ctx.vocab_size, mask).float()
            # d log p[y] / d z = onehot(y) - softmax(z); z = logits / T on the true vocabulary.
            d = torch.softmax(full, dim=-1).mul_(-grad[lo:hi, None].float())
            d.scatter_add_(-1, tokens[lo:hi, None], grad[lo:hi, None].float())
            grad_logits[lo:hi, : d.shape[-1]] = d.div_(ctx.temperature).to(logits.dtype)
        return grad_logits, None, None, None, None, None


# Vocab rows per weight-gradient block: a [16384, H] FP32 temporary instead of a second [V, H] buffer.
_HEAD_WGRAD_BLOCK = 16384


def _accumulate_head_wgrad(grad_weight, d, h):
    """grad_weight[:V] += d.T @ h in FP32, one vocab-row block at a time. Each block runs the batch-invariant mm
    (aten::mm.dtype; addmm's out= overload would reach cuBLAS), whose output rows do not depend on how many rows it
    computes, so the bytes are the unblocked product's."""
    vocab = d.shape[-1]
    for lo in range(0, vocab, _HEAD_WGRAD_BLOCK):
        hi = min(lo + _HEAD_WGRAD_BLOCK, vocab)
        grad_weight[lo:hi] += torch.mm(d[:, lo:hi].t(), h, out_dtype=torch.float32)


class _TopHeadChunkedLogProb(torch.autograd.Function):
    """``_TopRowChunkedLogProb`` behind a deferred LM head: each chunk's logits come from its input rows, so neither
    the logits nor their gradient ever exist for every row at once."""

    @staticmethod
    def forward(ctx, hidden, weight, tokens, temperature, vocab_size, sampling_mask, chunk_rows, head):
        out = torch.empty(hidden.shape[0], dtype=torch.float32, device=hidden.device)
        for lo in range(0, hidden.shape[0], chunk_rows):
            hi = min(lo + chunk_rows, hidden.shape[0])
            mask = None if sampling_mask is None else sampling_mask[lo:hi]
            full = _top_scaled_full_logits(head.logits(lo, hi), temperature, vocab_size, mask)
            out[lo:hi] = torch.gather(torch.log_softmax(full, dim=-1), -1, tokens[lo:hi, None]).squeeze(-1).float()
        ctx.save_for_backward(hidden, weight, tokens, sampling_mask)
        ctx.temperature, ctx.vocab_size, ctx.chunk_rows = temperature, vocab_size, chunk_rows
        return out

    @staticmethod
    def backward(ctx, grad):
        hidden, weight, tokens, sampling_mask = ctx.saved_tensors
        grad_hidden = torch.empty_like(hidden) if ctx.needs_input_grad[0] else None
        grad_weight = (
            torch.zeros(weight.shape, dtype=torch.float32, device=weight.device) if ctx.needs_input_grad[1] else None
        )
        for lo in range(0, hidden.shape[0], ctx.chunk_rows):
            hi = min(lo + ctx.chunk_rows, hidden.shape[0])
            h = hidden[lo:hi]
            mask = None if sampling_mask is None else sampling_mask[lo:hi]
            full = _top_scaled_full_logits(h @ weight.t(), ctx.temperature, ctx.vocab_size, mask).float()
            d = torch.softmax(full, dim=-1).mul_(-grad[lo:hi, None].float())
            d.scatter_add_(-1, tokens[lo:hi, None], grad[lo:hi, None].float())
            d = d.div_(ctx.temperature).to(weight.dtype)
            w = weight[: d.shape[-1]]
            if grad_hidden is not None:
                grad_hidden[lo:hi] = d @ w
            if grad_weight is not None:
                _accumulate_head_wgrad(grad_weight, d, h)
        if grad_weight is not None:
            grad_weight = grad_weight.to(weight.dtype)
        return grad_hidden, grad_weight, None, None, None, None, None, None


def top_log_probs_and_entropy(
    logits,
    tokens,
    *,
    temperature: float,
    chunk_size: int,
    vocab_size: int | None,
    with_entropy: bool,
    sampling_mask: torch.Tensor | None = None,
):
    """TOP v1 scoring at trainer TP1 from unscaled logits [R, V]: log-probs with gradient, entropy detached."""
    from miles_plugins.top.lm_head import TopLMHeadRows

    chunk_rows = chunk_size if chunk_size > 0 else _TOP_LOG_PROB_CHUNK_ROWS
    deferred = isinstance(logits, TopLMHeadRows)
    if deferred:
        log_prob = _TopHeadChunkedLogProb.apply(
            logits.hidden, logits.weight, tokens, temperature, vocab_size, sampling_mask, chunk_rows, logits
        )
    else:
        log_prob = _TopRowChunkedLogProb.apply(logits, tokens, temperature, vocab_size, sampling_mask, chunk_rows)
    if not with_entropy:
        return log_prob, None
    entropy = torch.empty_like(log_prob)
    with torch.no_grad():
        for lo in range(0, logits.shape[0], chunk_rows):
            hi = min(lo + chunk_rows, logits.shape[0])
            rows = logits.logits(lo, hi) if deferred else logits[lo:hi]
            # Entropy stays normalized over the full vocabulary, as in the unchunked path.
            log_probs = torch.log_softmax(_top_scaled_full_logits(rows, temperature, vocab_size, None), -1)
            entropy[lo:hi] = -log_probs.exp().mul_(log_probs).sum(dim=-1)
    return log_prob, entropy


def _calculate_log_probs_and_entropy_true_on_policy(
    logits: torch.Tensor,
    tokens: torch.Tensor,
    tp_group: dist.ProcessGroup | None,
    with_entropy: bool = False,
    entropy_requires_grad: bool = True,
    chunk_size: int = -1,
    vocab_size: int | None = None,
    sampling_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """True-on-policy log-prob and entropy computation matching SGLang's scoring contract.

    Args:
        logits: Aligned local logits of shape ``[R, V_local]`` (already
            response-sliced and temperature-scaled by ``_iter_response_chunks``).
        tokens: Target tokens of shape ``[R]``.
        tp_group: Tensor-parallel process group for vocab gather.
        with_entropy: If True, also compute entropy.
        entropy_requires_grad: If False, compute entropy as an observed metric
            without attaching it to the autograd graph.
        chunk_size: Maximum number of response rows processed at once. A
            non-positive value processes all rows together.
        vocab_size: Real tokenizer vocab size. If provided, padded logits are
            truncated after the full-vocab gather and before ``log_softmax``.
        sampling_mask: Optional local-vocabulary support used to normalize
            log-probabilities. Entropy remains normalized over the full vocab.

    Returns:
        Tuple of ``(log_probs, entropy)`` where *log_probs* has shape ``[R]``
        and *entropy* has shape ``[R]`` or is ``None``.
    """
    if logits.size(0) == 0:
        # Keep empty CP response slices connected so backward produces zero
        # gradients and joins the same parameter-reduction schedule.
        log_prob = logits.sum(dim=-1)
        entropy = log_prob if with_entropy else None
        if entropy is not None and not entropy_requires_grad:
            entropy = entropy.detach()
        return log_prob, entropy

    log_prob_logits = _apply_sampling_mask(logits, sampling_mask)
    full_logits = _gather_true_on_policy_full_logits(log_prob_logits, tp_group, vocab_size=vocab_size)
    _maybe_dump_top_logprob_backward("full_logits", full_logits)
    entropy_logits = None
    if with_entropy:
        entropy_logits = (
            full_logits
            if sampling_mask is None
            else _gather_true_on_policy_full_logits(logits, tp_group, vocab_size=vocab_size)
        )
    if chunk_size > 0:
        full_logits_chunks = full_logits.split(chunk_size, dim=0)
        tokens_chunks = tokens.split(chunk_size, dim=0)
        entropy_logits_chunks = (
            full_logits_chunks
            if entropy_logits is full_logits
            else entropy_logits.split(chunk_size, dim=0) if entropy_logits is not None else ()
        )
    else:
        full_logits_chunks = (full_logits,)
        tokens_chunks = (tokens,)
        entropy_logits_chunks = (entropy_logits,) if entropy_logits is not None else ()

    log_prob_chunks = []
    entropy_chunks = []
    for chunk_index, (full_logits_chunk, tokens_chunk) in enumerate(
        zip(full_logits_chunks, tokens_chunks, strict=True)
    ):
        log_probs_full = torch.log_softmax(full_logits_chunk, dim=-1)
        _maybe_dump_top_logprob_backward("log_probs_full", log_probs_full)
        log_prob_chunks.append(torch.gather(log_probs_full, dim=-1, index=tokens_chunk.unsqueeze(-1)).squeeze(-1))

        if with_entropy:
            entropy_logits_chunk = entropy_logits_chunks[chunk_index]
            entropy_log_probs = (
                log_probs_full
                if entropy_logits_chunk is full_logits_chunk
                else torch.log_softmax(entropy_logits_chunk, dim=-1)
            )
            if not entropy_requires_grad:
                entropy_log_probs = entropy_log_probs.detach()
            probs = entropy_log_probs.exp()
            if entropy_requires_grad:
                entropy_chunks.append(-(probs * entropy_log_probs).sum(dim=-1))
            else:
                entropy_chunks.append(-probs.mul_(entropy_log_probs).sum(dim=-1))

    log_prob = log_prob_chunks[0] if len(log_prob_chunks) == 1 else torch.cat(log_prob_chunks, dim=0)
    _maybe_dump_top_logprob_backward("log_prob", log_prob)
    entropy = None
    if with_entropy:
        entropy = entropy_chunks[0] if len(entropy_chunks) == 1 else torch.cat(entropy_chunks, dim=0)

    return log_prob, entropy
