"""Detached per-response Future-KL weights for the PPO policy-gradient term."""

import math
from collections.abc import Sequence
from contextlib import nullcontext

import torch

from miles.backends.training_utils.data.context_parallel import all_gather_with_cp, slice_log_prob_with_cp
from miles.backends.training_utils.loss.hub.math_utils import _LOG_RATIO_EXP_CLAMP
from miles.backends.training_utils.parallel import get_parallel_state
from miles.utils.fipo import (
    FIPO_DEFAULT_DECAY_RATE,
    FIPO_DEFAULT_GAMMA,
    FIPO_VALID_KL_MODES,
    FipoConfig,
    half_life_to_gamma,
    validate_fipo_args,
    validate_fipo_eps_clip_c,
    validate_fipo_scan,
)

__all__ = [
    "FIPO_DEFAULT_DECAY_RATE",
    "FIPO_DEFAULT_GAMMA",
    "FIPO_VALID_KL_MODES",
    "FipoConfig",
    "compute_discounted_future_kl",
    "compute_fipo_influence",
    "compute_fipo_influence_per_sample",
    "compute_fipo_token_kl",
    "half_life_to_gamma",
    "validate_fipo_args",
]


def _compute_dtype(tensor: torch.Tensor) -> torch.dtype:
    return torch.float64 if tensor.dtype == torch.float64 else torch.float32


def compute_fipo_token_kl(log_ratio: torch.Tensor, kl_mode: str = "k1") -> torch.Tensor:
    """Evaluate the estimator on a sanitized, bounded current-minus-old log ratio."""
    match kl_mode:
        case "k1":
            return log_ratio
        case "k2":
            return 0.5 * log_ratio * log_ratio
        case "k3":
            return (-log_ratio).expm1() + log_ratio
        case _:
            raise ValueError(f"Unknown FIPO kl_mode: {kl_mode}")


def compute_discounted_future_kl(
    token_kl: torch.Tensor,
    response_mask: torch.Tensor,
    gamma: float,
    participation_mask: torch.Tensor | None = None,
    chunk_size: int = FipoConfig.chunk_size,
) -> torch.Tensor:
    """Inclusive discounted suffixes of [L] or [B, L]. Gaps consume time even across block boundaries."""
    validate_fipo_scan(gamma, chunk_size)
    if token_kl.ndim not in (1, 2) or token_kl.shape != response_mask.shape:
        raise ValueError("token_kl and response_mask must have matching [L] or [B, L] shapes")
    if participation_mask is not None and participation_mask.shape != token_kl.shape:
        raise ValueError("participation_mask must match token_kl")
    active = response_mask > 0
    participating = active if participation_mask is None else active & (participation_mask > 0)
    delta = torch.where(participating, token_kl.to(_compute_dtype(token_kl)), 0.0)
    length = delta.size(-1)
    if gamma == 0 or delta.numel() == 0 or length == 1:
        return delta
    if gamma == 1:
        return torch.where(active, delta.flip(-1).cumsum(-1).flip(-1), 0.0)

    with torch.autocast(device_type=delta.device.type, enabled=False):
        width = min(chunk_size, length)
        positions = torch.arange(width, device=delta.device, dtype=delta.dtype)
        log_gamma = math.log(gamma)
        distance = positions[None, :] - positions[:, None]
        decay = (distance.clamp_min(0) * log_gamma).exp().triu()
        tail_pow = ((width - positions) * log_gamma).exp()

        rows = delta.reshape(-1, length)
        suffix = torch.empty_like(rows)
        carry = rows.new_zeros(rows.size(0))
        for end in range(length, 0, -width):
            start = max(0, end - width)
            w = end - start
            # The leftmost block may be short. Its last token is still one step from the carry.
            block = rows[:, start:end] @ decay[:w, :w].T + carry[:, None] * tail_pow[-w:]
            suffix[:, start:end] = block
            carry = block[:, 0]
        return torch.where(active, suffix.reshape_as(delta), 0.0)


def _influence_weights(
    future_kl: torch.Tensor,
    *,
    log_ratio: torch.Tensor,
    advantages: torch.Tensor,
    active: torch.Tensor,
    config: FipoConfig,
    out_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    compute_max = torch.finfo(future_kl.dtype).max
    target_max = min(compute_max, torch.finfo(out_dtype).max)
    upper = min(config.max_future_kl, 0.5 * math.log(target_max))
    scaled = float(config.alpha) * future_kl
    if config.alpha > compute_max:
        # An otherwise finite Python scalar can round to infinity, making zero drift produce NaN.
        scaled = torch.where(future_kl == 0, 0.0, scaled)
    raw_weight = scaled.clamp(min=-min(config.max_future_kl, compute_max), max=upper).exp()
    weight = raw_weight
    if config.clip_low is not None:
        weight = weight.clamp_min(min(config.clip_low, target_max))
    if config.clip_high is not None:
        weight = weight.clamp_max(min(config.clip_high, target_max))
    clipped = active & (weight != raw_weight)

    safety_triggered = torch.zeros_like(active)
    if config.safety_threshold is not None:
        safety_triggered = (
            active & torch.isfinite(advantages) & (advantages < 0) & (log_ratio > math.log(config.safety_threshold))
        )
        weight = torch.where(safety_triggered, weight.clamp(min=config.safety_min_weight, max=1.0), weight)
    return torch.where(active, weight.clamp_max(target_max), 1.0), clipped, safety_triggered


@torch.no_grad()
def compute_fipo_influence(
    log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    config: FipoConfig,
    *,
    eps_clip_c: float | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute stop-gradient weights and token statistics, retaining full precision for reduction."""
    if not log_probs.shape == old_log_probs.shape == advantages.shape == response_mask.shape:
        raise ValueError("FIPO inputs must have matching shapes")
    validate_fipo_eps_clip_c(eps_clip_c, dual_clip=config.dual_clip_participation_mask)
    dtype = _compute_dtype(log_probs)
    # Empty batches can also live on devices without an autocast implementation.
    with torch.autocast(device_type=log_probs.device.type, enabled=False) if log_probs.numel() else nullcontext():
        active = response_mask > 0
        log_ratio = log_probs.to(dtype) - old_log_probs.to(dtype)
        log_ratio = torch.where(active & torch.isfinite(log_ratio), log_ratio, 0.0)
        # Compare before bounding the estimator so clipping cannot hide an outlier (Eq. 5).
        participating = active
        if config.dual_clip_participation_mask and eps_clip_c is not None:
            participating = active & (log_ratio <= math.log(eps_clip_c))
        bounded = log_ratio.clamp(-_LOG_RATIO_EXP_CLAMP, _LOG_RATIO_EXP_CLAMP)
        future_kl = compute_discounted_future_kl(
            compute_fipo_token_kl(bounded, config.kl_mode),
            active,
            gamma=config.gamma,
            participation_mask=participating,
            chunk_size=config.chunk_size,
        )
        weight, clipped, safety_triggered = _influence_weights(
            future_kl,
            log_ratio=log_ratio,
            advantages=advantages,
            active=active,
            config=config,
            out_dtype=log_probs.dtype,
        )
    return weight.to(log_probs.dtype).detach(), {
        "future_kl": future_kl,
        "influence_weight": weight,
        "clipped": clipped,
        "safety_triggered": safety_triggered,
        "participating": participating,
    }


@torch.no_grad()
def compute_fipo_influence_per_sample(
    log_probs: Sequence[torch.Tensor],
    old_log_probs: Sequence[torch.Tensor],
    advantages: Sequence[torch.Tensor],
    loss_masks: Sequence[torch.Tensor],
    config: FipoConfig,
    *,
    eps_clip_c: float | None = None,
    total_lengths: Sequence[int] | None = None,
    response_lengths: Sequence[int] | None = None,
    qkv_format: str = "thd",
    max_seq_lens: Sequence[int] | None = None,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Scan full responses, then restore zigzag order. Device and dtype apply only to empty batches."""
    count = len(log_probs)
    if not count == len(old_log_probs) == len(advantages) == len(loss_masks):
        raise ValueError("FIPO inputs must have matching sample counts")
    if not count:
        empty = torch.empty(0, device=device, dtype=dtype)
        return compute_fipo_influence(empty, empty, empty, empty, config, eps_clip_c=eps_clip_c)

    use_cp = get_parallel_state().cp.size > 1
    if use_cp:
        if (
            total_lengths is None
            or response_lengths is None
            or not len(total_lengths) == len(response_lengths) == count
        ):
            raise ValueError("FIPO with CP requires total_lengths and response_lengths for each sample")
        if qkv_format == "bshd" and (max_seq_lens is None or len(max_seq_lens) != count):
            raise ValueError("FIPO with bshd CP requires max_seq_lens for each sample")

    weights = []
    stats: dict[str, list[torch.Tensor]] = {}
    for i, (lp, old_lp, adv, mask) in enumerate(zip(log_probs, old_log_probs, advantages, loss_masks, strict=True)):
        mask = mask.to(device=lp.device)
        if use_cp and response_lengths[i] > 0:
            total, length = total_lengths[i], response_lengths[i]
            max_len = max_seq_lens[i] if max_seq_lens is not None else None
            # Even a rank with no local tokens participates in the one collective per nonempty response.
            gather_dtype = _compute_dtype(lp)
            local = torch.stack([x.to(gather_dtype) for x in (lp, old_lp, adv)], dim=-1)
            full = all_gather_with_cp(local, total, length, qkv_format=qkv_format, max_seq_len=max_len)
            full_lp, full_old, full_adv = full.unbind(dim=-1)
            # Restore the original output precision before choosing the pre-exp ceiling.
            weight, sample_stats = compute_fipo_influence(
                full_lp.to(lp.dtype), full_old, full_adv, mask, config, eps_clip_c=eps_clip_c
            )
            weight = slice_log_prob_with_cp(weight, total, length, qkv_format, max_len)
            sample_stats = {
                key: slice_log_prob_with_cp(value, total, length, qkv_format, max_len)
                for key, value in sample_stats.items()
            }
        else:
            weight, sample_stats = compute_fipo_influence(lp, old_lp, adv, mask, config, eps_clip_c=eps_clip_c)
        weights.append(weight)
        for key, value in sample_stats.items():
            stats.setdefault(key, []).append(value)
    return torch.cat(weights), {key: torch.cat(values) for key, values in stats.items()}
