from collections.abc import Mapping, Sequence
from functools import partial

import torch

from miles.utils.sampling_mask import RolloutSamplingMask
from miles.utils.types import RolloutBatch


def get_rollout_sampling_masks(batch: Mapping[str, object]) -> list[RolloutSamplingMask]:
    """Reconstruct the per-sample masks carried by the training-data wire."""
    ids_batch = batch.get("rollout_sampling_mask_ids")
    offsets_batch = batch.get("rollout_sampling_mask_offsets")
    if ids_batch is None or offsets_batch is None:
        raise ValueError("sampling-support actor scoring requires both sampling-mask wire fields")
    if not isinstance(ids_batch, Sequence) or not isinstance(offsets_batch, Sequence):
        raise TypeError("rollout sampling-mask ids and offsets must be sequences with one entry per sample")
    if len(ids_batch) != len(offsets_batch):
        raise ValueError(f"sampling-mask ids batch size {len(ids_batch)} != offsets batch size {len(offsets_batch)}")
    return [
        RolloutSamplingMask(ids=torch.as_tensor(ids), offsets=torch.as_tensor(offsets))
        for ids, offsets in zip(ids_batch, offsets_batch, strict=True)
    ]


def build_local_sampling_mask(
    logits: torch.Tensor,
    sampling_mask: RolloutSamplingMask,
    response_indices: Sequence[int] | torch.Tensor,
    *,
    tp_rank: int,
) -> torch.Tensor:
    """Build the dense local-vocabulary mask consumed by the log-prob primitive.

    Args:
        logits: ``[local_rows, local_vocab_size]`` response-row logits this
            rank holds (TP vocab shard, CP row subset).
        sampling_mask: the sample's complete sampling mask.
        response_indices: ``[local_rows]`` global response position of each row.
        tp_rank: this rank's index in the TP group.

    Returns:
        Bool mask shaped like ``logits``; True marks ids inside the support.
    """
    if isinstance(response_indices, torch.Tensor) and (
        response_indices.ndim != 1
        or response_indices.dtype == torch.bool
        or torch.is_floating_point(response_indices)
        or torch.is_complex(response_indices)
    ):
        raise ValueError("sampling-mask ids, offsets, and response indices must be one-dimensional integers")
    if len(response_indices) != logits.size(0):
        raise ValueError(
            f"sampling-mask rows must align with logits: indices={len(response_indices)}, logits={logits.size(0)}"
        )

    if logits.size(0) == 0:
        return torch.zeros(logits.numel(), dtype=torch.bool, device=logits.device).view_as(logits)

    # CP response rows form a small number of contiguous runs, so the CSR
    # gather is a handful of CPU slices before the GPU expansion.
    selected_ids, lengths = sampling_mask._select_masks(response_indices)
    selected_ids = selected_ids.to(logits.device)
    row_indices = torch.repeat_interleave(
        torch.arange(len(response_indices), dtype=torch.long, device=logits.device),
        lengths.to(device=logits.device, dtype=torch.long),
    )
    local_vocab_size = logits.size(-1)
    vocab_start = tp_rank * local_vocab_size
    is_local = (selected_ids >= vocab_start) & (selected_ids < vocab_start + local_vocab_size)
    flat_local_indices = row_indices[is_local] * local_vocab_size + selected_ids[is_local].to(torch.long) - vocab_start
    mask = torch.zeros(logits.numel(), dtype=torch.bool, device=logits.device)
    mask[flat_local_indices] = True
    return mask.view_as(logits)


def rollout_topk_candidate_ids(batch: RolloutBatch, sample: int, indices: torch.Tensor) -> torch.Tensor:
    """``[len(indices), k]`` rollout top-k candidate ids of one sample's response rows; -1 pads unused slots.

    Selected mode carries the ids; support mode carries per-row lengths into the sampling-mask support.
    """
    if batch.get("rollout_topk_token_ids") is not None:
        return torch.as_tensor(batch["rollout_topk_token_ids"][sample])[indices].long()
    return _padded_support_rows(
        torch.as_tensor(batch["rollout_sampling_mask_ids"][sample]),
        starts=torch.as_tensor(batch["rollout_sampling_mask_offsets"][sample])[indices],
        lengths=torch.as_tensor(batch["rollout_topk_lengths"][sample])[indices],
        width=batch["rollout_topk_log_probs"][sample].shape[-1],
    )


def pack_selected_candidate_ids(
    batch: RolloutBatch, *, labels: torch.Tensor, rows: torch.Tensor, cu_seqlens: Sequence[int]
) -> torch.Tensor:
    """``[T_local, 1 + K]`` ids to score per local row: its target from ``labels``, then its rollout candidates.

    ``rows`` holds each local row's index in the input packed by ``cu_seqlens``, -1 on padding. Slots without a
    candidate (padding, prompt rows, rows with fewer than K) are -1. ``DataIterator`` fills a field the rollout does
    not carry with None, which counts as absent.
    """
    labels = labels.long().unsqueeze(-1)
    if batch.get("rollout_topk_log_probs") is not None:
        width = batch["rollout_topk_log_probs"][0].shape[-1]
        candidate_ids = partial(rollout_topk_candidate_ids, batch)
    elif batch.get("rollout_sampling_mask_ids") is not None:
        offsets = [torch.as_tensor(x).cpu() for x in batch["rollout_sampling_mask_offsets"]]
        width = max([1, *(int(x.diff().max()) for x in offsets if x.numel() > 1)])
        candidate_ids = partial(_sampling_support_ids, batch["rollout_sampling_mask_ids"], offsets, width=width)
    else:
        return labels

    rows = rows.cpu()
    candidates = torch.full((rows.numel(), width), -1, dtype=torch.int32)
    for sample, response_length in enumerate(batch["response_lengths"]):
        # the row before a token scores it
        end = cu_seqlens[sample + 1] - 1
        start = end - response_length
        in_response = (rows >= start) & (rows < end)
        if in_response.any():
            candidates[in_response] = candidate_ids(sample, rows[in_response] - start).to(torch.int32)
    return torch.cat((labels, candidates.to(device=labels.device, dtype=torch.long)), dim=-1)


def _sampling_support_ids(
    supports: Sequence[torch.Tensor], offsets: list[torch.Tensor], sample: int, indices: torch.Tensor, *, width: int
) -> torch.Tensor:
    starts = offsets[sample][indices]
    return _padded_support_rows(
        torch.as_tensor(supports[sample]).cpu(),
        starts=starts,
        lengths=offsets[sample][indices + 1] - starts,
        width=width,
    )


def _padded_support_rows(
    support: torch.Tensor, *, starts: torch.Tensor, lengths: torch.Tensor, width: int
) -> torch.Tensor:
    """Rows ``support[start : start + length]`` as ``[len(starts), width]`` ids, padded with -1."""
    columns = torch.arange(width)
    valid = columns < lengths[:, None]
    ids = torch.full((len(starts), width), -1, dtype=torch.long)
    ids[valid] = support[(starts[:, None] + columns)[valid]].long()
    return ids
