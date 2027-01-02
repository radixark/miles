from argparse import Namespace
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Protocol

import torch
import torch.distributed as dist

from miles.backends.training_utils.data.context_parallel import (
    LocalResponseRows,
    allgather_cp_redistribute,
    iter_local_response_rows,
)
from miles.backends.training_utils.data.sampling_mask import (
    build_local_sampling_mask,
    get_rollout_sampling_masks,
    rollout_topk_candidate_ids,
)
from miles.backends.training_utils.loss.hub.math_utils import (
    calculate_log_probs_and_entropy,
    true_on_policy_full_log_probs,
)
from miles.backends.training_utils.loss.hub.score_centering import selected_log_probs_and_entropy
from miles.backends.training_utils.parallel import get_parallel_state
from miles.utils.sampling_mask import RolloutSamplingMask
from miles.utils.types import RolloutBatch

# [4096, V / TP] bf16 logits: 0.5 GiB at a 128K vocabulary over TP 2
DEFAULT_LM_HEAD_TILE_ROWS = 4096


def lm_head_tile_rows(log_probs_chunk_size: int) -> int:
    """Rows the output layer projects per tile: ``--log-probs-chunk-size`` when set, else the default."""
    return log_probs_chunk_size if log_probs_chunk_size > 0 else DEFAULT_LM_HEAD_TILE_ROWS


class LMHead(Protocol):
    """The micro-batch's output layer under `--log-probs-backend fused_lm_head` (megatron_utils.lm_head.LMHeadContext)."""

    def project(self, hidden_rows: torch.Tensor) -> torch.Tensor:  # [n, H] -> this rank's [n, V / TP] logits
        ...


@dataclass
class TokenLogProbs:
    """Backend-computed per-token log-probs (and entropies) passed in place of [1, T, V] logits.

    log_probs[0, p] is the log-prob of token p + 1 under the logits at position p.
    """

    log_probs: torch.Tensor
    entropy: torch.Tensor | None = None

    @property
    def device(self) -> torch.device:
        return self.log_probs.device

    def sum(self, dtype: torch.dtype | None = None) -> torch.Tensor:
        total = self.log_probs.sum(dtype=dtype)
        return total if self.entropy is None else total + self.entropy.sum(dtype=dtype)

    def response_slices(
        self,
        *,
        args: Namespace,
        total_lengths: list[int],
        response_lengths: list[int],
        with_entropy: bool,
        entropy_requires_grad: bool,
    ) -> dict[str, list[torch.Tensor]]:
        assert (
            args.qkv_format == "thd" and get_parallel_state().cp.size == 1 and not args.true_on_policy_mode
        ), "TokenLogProbs supports thd packing without context parallelism only"
        assert not with_entropy or self.entropy is not None, "entropy was requested but the backend did not compute it"
        log_probs, entropy, end = [], [], 0
        for total_length, response_length in zip(total_lengths, response_lengths, strict=True):
            end += total_length
            start = end - response_length
            log_probs.append(self.log_probs[0, start - 1 : end - 1])
            if with_entropy:
                chunk = self.entropy[0, start - 1 : end - 1]
                entropy.append(chunk if entropy_requires_grad else chunk.detach())
        return {"log_probs": log_probs, **({"entropy": entropy} if with_entropy else {})}


@dataclass
class SelectedTokenLogProbs:
    """Backend-computed candidate log-probs [1, T, 1 + K] (and entropy [1, T]) in place of [1, T, V] logits.

    selected[0, p, :] holds log-probs of [token_{p+1}, cand_0..cand_{K-1}] under the logits at position p.
    """

    selected: torch.Tensor
    entropy: torch.Tensor | None = None

    @property
    def device(self) -> torch.device:
        return self.selected.device

    def sum(self, dtype: torch.dtype | None = None) -> torch.Tensor:
        total = self.selected.sum(dtype=dtype)
        return total if self.entropy is None else total + self.entropy.sum(dtype=dtype)

    def response_slices(
        self,
        *,
        args: Namespace,
        total_lengths: list[int],
        response_lengths: list[int],
        with_entropy: bool,
        entropy_requires_grad: bool,
        candidate_ids: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        assert (
            args.qkv_format == "thd" and get_parallel_state().cp.size == 1 and not args.true_on_policy_mode
        ), "SelectedTokenLogProbs supports thd packing without context parallelism only"
        need_stored_entropy = with_entropy and not args.use_sampling_support_replay
        assert (
            not need_stored_entropy or self.entropy is not None
        ), "entropy was requested but the backend did not compute it"
        selected_parts, entropy_parts, end = [], [], 0
        for total_length, response_length in zip(total_lengths, response_lengths, strict=True):
            end += total_length
            start = end - response_length
            selected_parts.append(self.selected[0, start - 1 : end - 1])
            if need_stored_entropy:
                chunk = self.entropy[0, start - 1 : end - 1]
                entropy_parts.append(chunk if entropy_requires_grad else chunk.detach())
        selected = torch.cat(selected_parts, dim=0)
        result: dict[str, torch.Tensor] = {}
        if args.use_kl_loss:
            result["kl_log_probs"] = selected[:, 0]
        entropy = torch.cat(entropy_parts, dim=0) if need_stored_entropy else None
        if args.use_sampling_support_replay:
            assert candidate_ids is not None, "sampling-support replay requires candidate_ids"
            selected, entropy = _renormalize_over_support(selected, candidate_ids >= 0, with_entropy=with_entropy)
            if with_entropy and not entropy_requires_grad and entropy is not None:
                entropy = entropy.detach()
        result["selected"] = selected
        if with_entropy:
            result["entropy"] = entropy
        return result


def _renormalize_over_support(
    selected: torch.Tensor, in_support: torch.Tensor, *, with_entropy: bool
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """``[N, 1 + K]`` log-probs renormalized over each row's sampling support, and the entropy over it.

    ``in_support`` ``[N, K]`` marks the candidates in the support. A row without one keeps its log-probs.
    """
    head = selected[:, 1:].masked_fill(~in_support, -torch.inf)
    normalizer = torch.logsumexp(head, dim=-1, keepdim=True)
    selected = selected - torch.where(in_support.any(-1, keepdim=True), normalizer, 0.0)
    if not with_entropy:
        return selected, None
    head = selected[:, 1:].masked_fill(~in_support, -torch.inf)
    return selected, -(head.exp() * torch.where(torch.isfinite(head), head, 0.0)).sum(-1)


def _flatten_logits(logits: torch.Tensor, qkv_format: str, max_seq_lens: list[int] | None) -> torch.Tensor:
    """``[1, T, V]`` (thd) or ``[B, S, V]`` (bshd) model logits as ``[rows, V]``, a view."""
    assert len(logits.shape) == 3, f"{logits.shape}"
    if qkv_format == "thd":
        assert logits.size(0) == 1, f"{logits.shape}"
        return logits.squeeze(0)
    assert max_seq_lens is not None
    return logits.view(-1, logits.size(-1))


def _local_response_layout(
    logits: torch.Tensor,
    *,
    args: Namespace,
    unconcat_tokens: list[torch.Tensor],
    total_lengths: list[int],
    response_lengths: list[int],
    max_seq_lens: list[int] | None,
    response_only_logits: bool,
    include_response_indices: bool,
) -> tuple[torch.Tensor, Iterator[LocalResponseRows]]:
    """This rank's logits as ``[rows, V]``, and per sample the rows of them that score its response."""
    flat_logits = _flatten_logits(logits, args.qkv_format, max_seq_lens)
    if response_only_logits:
        return flat_logits, _back_to_back_response_rows(
            flat_logits.size(0),
            unconcat_tokens=unconcat_tokens,
            response_lengths=response_lengths,
            include_response_indices=include_response_indices,
        )
    layout = iter_local_response_rows(
        flat_logits.size(0),
        qkv_format=args.qkv_format,
        allgather_cp=args.allgather_cp,
        unconcat_tokens=unconcat_tokens,
        total_lengths=total_lengths,
        response_lengths=response_lengths,
        max_seq_lens=max_seq_lens,
        include_response_indices=include_response_indices,
    )
    return flat_logits, layout


def _back_to_back_response_rows(
    num_rows: int,
    *,
    unconcat_tokens: list[torch.Tensor],
    response_lengths: list[int],
    include_response_indices: bool,
) -> Iterator[LocalResponseRows]:
    """Response-only logits: each sample's whole response rows, back to back, in sample order, all on this rank (no
    context-parallel split)."""
    assert sum(response_lengths) == num_rows, f"{num_rows} logit rows for {sum(response_lengths)} response tokens"
    start = 0
    for tokens, response_length in zip(unconcat_tokens, response_lengths, strict=True):
        yield LocalResponseRows(
            ((start, start + response_length),),
            tokens[-response_length:] if response_length else tokens[0:0],
            range(response_length) if include_response_indices else (),
        )
        start += response_length


def _iter_response_chunks(
    logits: torch.Tensor,
    *,
    args: Namespace,
    unconcat_tokens: list[torch.Tensor],
    total_lengths: list[int],
    response_lengths: list[int],
    max_seq_lens: list[int] | None = None,
    response_only_logits: bool = False,
    include_response_indices: bool,
) -> Iterator[tuple[torch.Tensor, torch.Tensor, Sequence[int]]]:
    """Yield response logits, tokens, and original response indices per sample.

    After squeezing batch dimension and applying temperature scaling, this
    function extracts the logits and tokens corresponding to response segments
    for each sample (``context_parallel.iter_local_response_rows`` owns the row layout).

    Args:
        logits: Model outputs with shape `[1, T, V]` (policy) or `[1, T, 1]`
            (value). Must be float32.
        args: Configuration containing `rollout_temperature` for scaling.
        unconcat_tokens: List of token tensors (prompt+response) per sample.
        total_lengths: Total sequence lengths (prompt+response) per sample.
        response_lengths: Response segment lengths per sample.

    Yields:
        Tuple of `(logits_chunk, tokens_chunk, response_indices)`, where
        `logits_chunk` is shape `[R, V]` (policy) or `[R, 1]` (value), and
        `tokens_chunk` is shape `[R]` (1D int64). `response_indices` maps every
        local row back to the full response. The mapping is empty when
        `include_response_indices` is false.
    """
    if not args.true_on_policy_mode:
        # Model-precision callers hand native bf16/fp16 logits; chunks are upcast to fp32 downstream
        assert logits.dtype in (torch.float32, torch.bfloat16, torch.float16), f"{logits.dtype}"
    logits, layout = _local_response_layout(
        logits,
        args=args,
        unconcat_tokens=unconcat_tokens,
        total_lengths=total_lengths,
        response_lengths=response_lengths,
        max_seq_lens=max_seq_lens,
        response_only_logits=response_only_logits,
        include_response_indices=include_response_indices,
    )

    if args.true_on_policy_mode:
        if logits.size(-1) > 1 and args.rollout_temperature > 0 and args.rollout_temperature != 1.0:
            logits = logits.div(args.rollout_temperature)
        if args.backend.bf16:
            logits = logits.to(torch.bfloat16)
        elif args.backend.fp16:
            logits = logits.to(torch.float16)

    if get_parallel_state().cp.size == 1 and args.qkv_format == "thd":
        layout = list(layout)
        split_sizes = []
        previous_end = 0
        for row_ranges, _, _ in layout:
            [(start, end)] = row_ranges
            split_sizes.extend((start - previous_end, end - start))
            previous_end = end
        split_sizes.append(logits.size(0) - previous_end)
        response_logits = logits.split(split_sizes)[1::2]
        for logits_chunk, (_, tokens_chunk, response_indices) in zip(response_logits, layout, strict=True):
            yield logits_chunk, tokens_chunk, response_indices
        return

    for row_ranges, tokens_chunk, response_indices in layout:
        pieces = [logits[row_start:row_end] for row_start, row_end in row_ranges]
        logits_chunk = pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=0)
        yield logits_chunk, tokens_chunk, response_indices


def get_responses(
    logits: torch.Tensor,
    *,
    args: Namespace,
    unconcat_tokens: list[torch.Tensor],
    total_lengths: list[int],
    response_lengths: list[int],
    max_seq_lens: list[int] | None = None,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Yield response-aligned `(logits_chunk, tokens_chunk)` pairs per sample."""
    for logits_chunk, tokens_chunk, _ in _iter_response_chunks(
        logits,
        args=args,
        unconcat_tokens=unconcat_tokens,
        total_lengths=total_lengths,
        response_lengths=response_lengths,
        max_seq_lens=max_seq_lens,
        include_response_indices=False,
    ):
        yield logits_chunk, tokens_chunk


def get_log_probs_and_entropy(
    logits: torch.Tensor,
    *,
    args: Namespace,
    unconcat_tokens: list[torch.Tensor],
    total_lengths: list[int],
    response_lengths: list[int],
    with_entropy: bool = False,
    entropy_requires_grad: bool = True,
    non_loss_data: bool = True,
    max_seq_lens: list[int] | None = None,
    response_only_logits: bool = False,
    rollout_sampling_mask: Sequence[RolloutSamplingMask] | None = None,
    lm_head: LMHead | None = None,
) -> dict[str, list[torch.Tensor]]:
    """Compute per-token log-probabilities (and optionally entropy) on responses.

    For each sample, extracts response-aligned logits and tokens, then computes
    log-probabilities via softmax across the tensor-parallel group. Log-probs
    are squeezed from `[R, 1]` to `[R]`. Entropy is computed and returned only
    when requested. With `--log-probs-backend fused` all samples go through one
    fused op, normalized over the true vocabulary (`args.vocab_size`), whose
    backward writes the gradient into `logits` unless `--recompute-loss-function`:
    after it, `logits` holds the gradient, not the logits.

    Args:
        logits: Policy logits with shape `[1, T, V]`.
        args: Configuration (temperature applied in `calculate_log_probs_and_entropy`).
        unconcat_tokens: List of token tensors per sample.
        total_lengths: Total sequence lengths per sample.
        response_lengths: Response segment lengths per sample.
        with_entropy: If True, include "entropy" key in result.
        entropy_requires_grad: If False, compute entropy as an observed metric
            without attaching it to the autograd graph.
        non_loss_data: Unused; kept for API compatibility.
        response_only_logits: `logits` holds only the rows that predict a response, each sample's whole response
            back to back in sample order, instead of a row per token of the packed sequence.
        rollout_sampling_mask: One ``RolloutSamplingMask`` per sample,
            covering every response token.
        lm_head: With `--log-probs-backend fused_lm_head`, the output layer, and
            `logits` is its input: the `[1, T, H]` hidden states.

    Returns:
        Dict with key "log_probs" mapping to a list of `[R]` tensors per
        sample. If `with_entropy` is True, also includes "entropy" key with
        a list of `[R]` tensors.
    """
    assert non_loss_data
    if isinstance(logits, TokenLogProbs):
        if rollout_sampling_mask is not None or args.loss_type == "score_centering":
            raise ValueError("TokenLogProbs supports neither sampling-mask replay nor score centering")
        return logits.response_slices(
            args=args,
            total_lengths=total_lengths,
            response_lengths=response_lengths,
            with_entropy=with_entropy,
            entropy_requires_grad=entropy_requires_grad,
        )
    if isinstance(logits, SelectedTokenLogProbs):
        if rollout_sampling_mask is None:
            return TokenLogProbs(logits.selected[..., 0], logits.entropy).response_slices(
                args=args,
                total_lengths=total_lengths,
                response_lengths=response_lengths,
                with_entropy=with_entropy,
                entropy_requires_grad=entropy_requires_grad,
            )
        assert (
            args.qkv_format == "thd" and get_parallel_state().cp.size == 1 and not args.true_on_policy_mode
        ), "SelectedTokenLogProbs supports thd packing without context parallelism only"
        log_probs_list, entropy_list, end = [], [], 0
        for total_length, response_length, mask in zip(
            total_lengths, response_lengths, rollout_sampling_mask, strict=True
        ):
            end += total_length
            start = end - response_length
            sel = logits.selected[0, start - 1 : end - 1]
            _, mask_offsets = mask._as_tensors()
            lengths = mask_offsets.diff().to(sel.device)
            k = sel.size(-1) - 1
            assert (lengths <= k).all(), f"sampling support size {int(lengths.max())} exceeds candidate width {k}"
            in_support = torch.arange(k, device=sel.device) < lengths[:, None]
            sel, ent = _renormalize_over_support(sel, in_support, with_entropy=with_entropy)
            log_probs_list.append(sel[:, 0])
            if with_entropy:
                entropy_list.append(ent if entropy_requires_grad else ent.detach())
        return {"log_probs": log_probs_list, **({"entropy": entropy_list} if with_entropy else {})}
    if rollout_sampling_mask is not None:
        for sample_index, (sampling_mask, response_length) in enumerate(
            zip(rollout_sampling_mask, response_lengths, strict=True)
        ):
            if len(sampling_mask) != response_length:
                raise ValueError(
                    f"sampling-mask length {len(sampling_mask)} != response length "
                    f"{response_length} for sample {sample_index}"
                )
    if args.log_probs_backend in ("fused", "fused_lm_head"):
        assert (
            rollout_sampling_mask is None
        ), f"--log-probs-backend {args.log_probs_backend} does not take a sampling mask"
        assert (lm_head is not None) == (args.log_probs_backend == "fused_lm_head"), "fused_lm_head needs the lm_head"
        res = _fused_log_probs_and_entropy(
            logits,
            args=args,
            unconcat_tokens=unconcat_tokens,
            total_lengths=total_lengths,
            response_lengths=response_lengths,
            with_entropy=with_entropy,
            entropy_requires_grad=entropy_requires_grad,
            max_seq_lens=max_seq_lens,
            response_only_logits=response_only_logits,
            lm_head=lm_head,
        )
    else:
        res = _torch_log_probs_and_entropy(
            logits,
            args=args,
            unconcat_tokens=unconcat_tokens,
            total_lengths=total_lengths,
            response_lengths=response_lengths,
            with_entropy=with_entropy,
            entropy_requires_grad=entropy_requires_grad,
            max_seq_lens=max_seq_lens,
            response_only_logits=response_only_logits,
            rollout_sampling_mask=rollout_sampling_mask,
        )

    # we need to turn the all gather kv into zigzag ring attn kv
    if args.allgather_cp:
        allgather_cp_redistribute(
            res,
            logits=logits,
            args=args,
            total_lengths=total_lengths,
            response_lengths=response_lengths,
            max_seq_lens=max_seq_lens,
        )

    return res


def get_rollout_topk_mismatch(
    logits: torch.Tensor, *, args: Namespace, batch: RolloutBatch
) -> dict[str, list[torch.Tensor]]:
    """Compare the rollout's recorded top-k candidates with the trainer's distribution, per response row.

    The trainer side is the true-on-policy scoring (full-vocabulary ``log_softmax`` of the same logits,
    with the replayed sampling support applied), so on-policy candidates match it bitwise:

    - ``topk_logprob_abs_diff``: max over recorded candidates of ``|trainer - rollout|`` log-prob.
    - ``topk_set_mismatch``: 1 when the recorded candidate log-probs, sorted descending, differ from the
      trainer's top-k values. Comparing values rather than ids keeps tie order out of it.

    Rows outside the loss mask (multi-turn observations, which carry no candidates) are 0.
    """
    assert args.true_on_policy_mode, "the rollout top-k candidate check scores with the true-on-policy math"
    parallel_state = get_parallel_state()
    sampling_masks = get_rollout_sampling_masks(batch) if args.use_sampling_support_replay else None
    result = {"topk_logprob_abs_diff": [], "topk_set_mismatch": []}
    chunks = _iter_response_chunks(
        logits,
        args=args,
        unconcat_tokens=batch["unconcat_tokens"],
        total_lengths=batch["total_lengths"],
        response_lengths=batch["response_lengths"],
        max_seq_lens=batch.get("max_seq_lens"),
        response_only_logits=batch.get("response_only_logits", False),
        include_response_indices=True,
    )
    for i, (chunk, _, indices) in enumerate(chunks):
        indices = torch.as_tensor(list(indices), dtype=torch.long)
        sampling_mask = None
        if sampling_masks is not None:
            sampling_mask = build_local_sampling_mask(
                chunk, sampling_masks[i], indices, tp_rank=parallel_state.tp.rank
            )
        ids = rollout_topk_candidate_ids(batch, i, indices).to(chunk.device)
        rollout = torch.as_tensor(batch["rollout_topk_log_probs"][i])[indices].to(chunk.device)
        active = torch.as_tensor(batch["loss_masks"][i])[indices].to(chunk.device).bool()
        # Row chunks bound the [rows, V] log-softmax, split like the true-on-policy scoring splits its rows.
        rows = args.log_probs_chunk_size if args.log_probs_chunk_size > 0 else max(len(indices), 1)
        abs_diffs, set_mismatches = [], []
        # At least one call: a rank with no local rows still joins the TP vocab gather.
        for start in range(0, max(len(indices), 1), rows):
            part = slice(start, start + rows)
            abs_diff, set_mismatch = _rollout_topk_mismatch_rows(
                chunk[part],
                ids[part],
                rollout[part],
                tp_group=parallel_state.tp.group,
                vocab_size=args.backend.vocab_size if args.train_backend == "megatron" else None,
                sampling_mask=None if sampling_mask is None else sampling_mask[part],
            )
            abs_diffs.append(abs_diff)
            set_mismatches.append(set_mismatch)
        abs_diff, set_mismatch = torch.cat(abs_diffs), torch.cat(set_mismatches)
        result["topk_logprob_abs_diff"].append(torch.where(active, abs_diff, 0.0))
        result["topk_set_mismatch"].append(torch.where(active, set_mismatch, 0.0))

    if args.allgather_cp:
        allgather_cp_redistribute(
            result,
            logits=logits,
            args=args,
            total_lengths=batch["total_lengths"],
            response_lengths=batch["response_lengths"],
            max_seq_lens=batch.get("max_seq_lens"),
        )
    return result


def _rollout_topk_mismatch_rows(
    logits: torch.Tensor,
    ids: torch.Tensor,
    rollout: torch.Tensor,
    *,
    tp_group: dist.ProcessGroup | None,
    vocab_size: int | None,
    sampling_mask: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row ``(abs_diff, set_mismatch)`` of rollout candidates against the trainer; see get_rollout_topk_mismatch."""
    trainer = true_on_policy_full_log_probs(logits, tp_group, vocab_size=vocab_size, sampling_mask=sampling_mask)
    candidates = trainer.gather(-1, ids.clamp_min(0)).float()
    # equal infinities (a candidate outside the support) are a match, not a NaN
    diff = torch.where(candidates == rollout, 0.0, (candidates - rollout).abs())
    abs_diff = torch.where(ids >= 0, diff, 0.0).amax(dim=-1)
    expected = trainer.topk(ids.size(-1), dim=-1).values.float()
    set_mismatch = (rollout.sort(dim=-1, descending=True).values != expected).any(dim=-1).float()
    return abs_diff, set_mismatch


def _torch_log_probs_and_entropy(
    logits: torch.Tensor,
    *,
    args: Namespace,
    unconcat_tokens: list[torch.Tensor],
    total_lengths: list[int],
    response_lengths: list[int],
    with_entropy: bool,
    entropy_requires_grad: bool,
    max_seq_lens: list[int] | None,
    response_only_logits: bool,
    rollout_sampling_mask: Sequence[RolloutSamplingMask] | None,
) -> dict[str, list[torch.Tensor]]:
    """Each sample's response chunk through ``calculate_log_probs_and_entropy``."""
    parallel_state = get_parallel_state()
    log_probs_list = []
    entropy_list = []
    response_chunks = _iter_response_chunks(
        logits,
        args=args,
        unconcat_tokens=unconcat_tokens,
        total_lengths=total_lengths,
        response_lengths=response_lengths,
        max_seq_lens=max_seq_lens,
        response_only_logits=response_only_logits,
        include_response_indices=rollout_sampling_mask is not None,
    )
    for sample_index, (logits_chunk, tokens_chunk, response_indices) in enumerate(response_chunks):
        sampling_mask = None
        if rollout_sampling_mask is not None:
            sampling_mask = build_local_sampling_mask(
                logits_chunk,
                rollout_sampling_mask[sample_index],
                response_indices,
                tp_rank=parallel_state.tp.rank,
            )
        if args.loss_type == "score_centering" and sampling_mask is None:
            # Reference KL compares these with the score-centering actor score, which
            # normalizes over the true vocabulary instead of Megatron's padded one.
            log_prob, entropy = selected_log_probs_and_entropy(
                logits_chunk,
                tokens_chunk.unsqueeze(-1),
                group=parallel_state.tp.group if parallel_state.tp.size > 1 else None,
                vocab_size=args.backend.vocab_size if args.train_backend == "megatron" else None,
                temperature=args.rollout_temperature,
                chunk_size=args.log_probs_chunk_size,
                with_entropy=with_entropy,
            )
            if not entropy_requires_grad:
                entropy = entropy.detach()
        else:
            log_prob, entropy = calculate_log_probs_and_entropy(
                logits_chunk,
                tokens_chunk,
                parallel_state.tp.group,
                with_entropy=with_entropy,
                entropy_requires_grad=entropy_requires_grad,
                chunk_size=args.log_probs_chunk_size,
                true_on_policy=args.true_on_policy_mode,
                vocab_size=args.backend.vocab_size if args.train_backend == "megatron" else None,
                sampling_mask=sampling_mask,
                temperature=1.0 if args.true_on_policy_mode else args.rollout_temperature,
                debug_unified_grad_fused_logprob=args.debug_unified_grad_fused_logprob,
            )

        log_probs_list.append(log_prob.squeeze(-1) if log_prob.dim() > 1 else log_prob)
        if with_entropy:
            entropy_list.append(entropy)

    res = {
        "log_probs": log_probs_list,
    }
    if with_entropy:
        res["entropy"] = entropy_list
    return res


def _fused_log_probs_and_entropy(
    logits: torch.Tensor,
    *,
    args: Namespace,
    unconcat_tokens: list[torch.Tensor],
    total_lengths: list[int],
    response_lengths: list[int],
    with_entropy: bool,
    entropy_requires_grad: bool,
    max_seq_lens: list[int] | None,
    response_only_logits: bool,
    lm_head: LMHead | None,
) -> dict[str, list[torch.Tensor]]:
    """All samples' response rows through one ``fused_log_probs_and_entropy`` call. With ``lm_head``,
    ``logits`` is the output layer's input and ``fused_lm_head_log_probs_and_entropy`` projects the scored
    rows a tile at a time."""
    # imported here: the op needs triton, which not every host that imports the losses has
    from miles.backends.training_utils.loss.hub.fused_log_probs import (
        fused_lm_head_log_probs_and_entropy,
        fused_log_probs_and_entropy,
    )

    flat_output, layout = _local_response_layout(
        logits,
        args=args,
        unconcat_tokens=unconcat_tokens,
        total_lengths=total_lengths,
        response_lengths=response_lengths,
        max_seq_lens=max_seq_lens,
        response_only_logits=response_only_logits,
        include_response_indices=False,
    )
    row_ranges, targets, lengths = [], [], []
    for sample_ranges, tokens_chunk, _ in layout:
        row_ranges.extend(sample_ranges)
        targets.append(tokens_chunk)
        lengths.append(tokens_chunk.size(0))
    device = flat_output.device
    # built on the CPU and copied once: one arange kernel per run would be hundreds of tiny launches;
    # from pinned memory the copy queues behind the model forward instead of waiting for it to finish
    rows = torch.cat([torch.arange(row_start, row_end) for row_start, row_end in row_ranges])
    rows = rows.pin_memory().to(device, non_blocking=True)
    all_targets = torch.cat(targets).to(device)
    common = dict(
        tp_group=get_parallel_state().tp.group,
        vocab_size=(
            args.backend.vocab_size if args.train_backend == "megatron" else None
        ),  # a Megatron flag; other backends' logits are unpadded
        temperature=args.rollout_temperature,
        with_entropy=with_entropy,
        entropy_requires_grad=entropy_requires_grad,
    )
    if lm_head is not None:
        log_probs, entropy = fused_lm_head_log_probs_and_entropy(
            flat_output,
            lm_head.project,
            rows,
            all_targets,
            tile_rows=lm_head_tile_rows(args.log_probs_chunk_size),
            **common,
        )
    else:
        log_probs, entropy = fused_log_probs_and_entropy(
            flat_output,
            rows,
            all_targets,
            # the checkpointed loss replays its forward on these logits during backward
            inplace_backward=not args.recompute_loss_function,
            **common,
        )
    res = {"log_probs": list(log_probs.split(lengths))}
    if with_entropy:
        res["entropy"] = list(entropy.split(lengths))
    return res


def get_values(
    logits: torch.Tensor,
    *,
    args: Namespace,
    unconcat_tokens: list[torch.Tensor],
    total_lengths: list[int],
    response_lengths: list[int],
    with_entropy: bool = False,
    non_loss_data: bool = True,
    max_seq_lens: list[int] | None = None,
) -> dict[str, list[torch.Tensor]]:
    """Extract per-token value predictions over response tokens.

    For each sample, extracts response-aligned chunks from the value head
    output and squeezes the final dimension from `[R, 1]` to `[R]`.

    Args:
        logits: Value head output with shape `[1, T, 1]`.
        args: Configuration (passed to `get_responses` which uses
            `rollout_temperature` even though values don't need temperature).
        unconcat_tokens: List of token tensors per sample.
        total_lengths: Total sequence lengths per sample.
        response_lengths: Response segment lengths per sample.
        with_entropy: Unused; kept for signature compatibility.
        non_loss_data: Unused; kept for signature compatibility.

    Returns:
        Dict with key "values" mapping to a list of `[R]` value tensors
        per sample.
    """
    value_list = []
    for logits_chunk, _ in get_responses(
        logits,
        args=args,
        unconcat_tokens=unconcat_tokens,
        total_lengths=total_lengths,
        response_lengths=response_lengths,
        max_seq_lens=max_seq_lens,
    ):
        assert logits_chunk.size(-1) == 1, f"{logits_chunk.shape}"
        # upcast (no-op for fp32) so value-head outputs stay fp32 even when logits arrive bf16
        value_list.append(logits_chunk.squeeze(-1).float())

    res = {
        "values": value_list,
    }

    if args.allgather_cp:
        allgather_cp_redistribute(
            res,
            logits=logits,
            args=args,
            total_lengths=total_lengths,
            response_lengths=response_lengths,
            max_seq_lens=max_seq_lens,
        )

    return res
