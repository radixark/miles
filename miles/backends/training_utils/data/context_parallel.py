import logging
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import torch
import torch.distributed as dist
import torch.nn.functional as F

from miles.backends.training_utils.parallel import get_parallel_state

logger = logging.getLogger(__name__)


def get_logits_and_tokens_offset_with_cp(
    total_length: int,
    response_length: int,
    qkv_format: str = "thd",
    max_seq_len: int | None = None,
    cp_rank: int | None = None,
    cp_size: int | None = None,
):
    """
    All offsets start from the begining of the prompt.

    ``cp_rank`` / ``cp_size`` default to this process's parallel state; pass them
    explicitly to compute another rank's offsets outside the process group.
    """
    if cp_rank is None or cp_size is None:
        parallel_state = get_parallel_state()
        cp_rank = parallel_state.cp.rank
        cp_size = parallel_state.cp.size
    assert cp_size > 1

    prompt_length = total_length - response_length
    if qkv_format == "thd":
        chunk_size = (total_length + 2 * cp_size - 1) // (2 * cp_size)
    else:
        assert max_seq_len is not None, "max_seq_len must be provided for qkv_format=bshd"
        chunk_size = (max_seq_len + 2 * cp_size - 1) // (2 * cp_size)

    # the offset of 2 chunks
    chunk_0 = (cp_rank * chunk_size, (cp_rank + 1) * chunk_size)
    chunk_1 = ((2 * cp_size - cp_rank - 1) * chunk_size, (2 * cp_size - cp_rank) * chunk_size)

    # the offset of 2 logits, note that the logits need a "-1".
    logits_0 = (max(chunk_0[0], prompt_length - 1), min(chunk_0[1], total_length - 1))
    logits_1 = (max(chunk_1[0], prompt_length - 1), min(chunk_1[1], total_length - 1))

    # when the sequence is empty, make an empty slice to continue the gradient flow.
    if logits_0[0] < logits_0[1]:
        token_0 = (logits_0[0] + 1, logits_0[1] + 1)
    else:
        logits_0 = (0, 0)
        token_0 = (0, 0)

    if logits_1[0] < logits_1[1]:
        token_1 = (logits_1[0] + 1, logits_1[1] + 1)
    else:
        logits_1 = (0, 0)
        token_1 = (0, 0)

    return chunk_size, (chunk_0, chunk_1), (logits_0, logits_1), (token_0, token_1)


@dataclass(frozen=True)
class SampleSpan:
    """One sample's lengths: its whole sequence, the response that ends it, and its bshd slot."""

    total_length: int
    response_length: int
    max_seq_len: int | None = None  # its padded slot under bshd; None under thd

    @property
    def prompt_length(self) -> int:
        return self.total_length - self.response_length


def sample_spans(
    total_lengths: Sequence[int], response_lengths: Sequence[int], max_seq_lens: Sequence[int] | None = None
) -> list[SampleSpan]:
    """A micro-batch's per-sample lengths as spans."""
    max_seq_lens = max_seq_lens if max_seq_lens is not None else [None] * len(total_lengths)
    return [
        SampleSpan(total_length, response_length, max_seq_len)
        for total_length, response_length, max_seq_len in zip(
            total_lengths, response_lengths, max_seq_lens, strict=True
        )
    ]


@dataclass(frozen=True)
class ResponseCPLayout:
    """How a micro-batch's sequences sit on one context-parallel rank."""

    qkv_format: str  # "thd" packs the samples back to back, "bshd" pads each to its own slot
    cp_rank: int
    cp_size: int
    allgather_cp: bool = False  # one contiguous piece of the sequence per rank instead of two zigzag chunks

    @classmethod
    def current(cls, qkv_format: str, *, allgather_cp: bool = False) -> "ResponseCPLayout":
        """This rank's layout, from the parallel state."""
        cp = get_parallel_state().cp
        return cls(qkv_format, cp.rank, cp.size, allgather_cp)


class LocalResponseRows(NamedTuple):
    """Where one sample's response sits in this rank's flattened logits.

    ``row_ranges[i]`` are half-open local logit rows that score response positions
    ``response_ranges[i]``, one to one; logit row ``t`` scores token ``t + 1``.
    """

    row_ranges: tuple[tuple[int, int], ...]
    response_ranges: tuple[tuple[int, int], ...]

    def tokens(self, sample_tokens: torch.Tensor, prompt_length: int) -> torch.Tensor:
        """The tokens these rows score."""
        pieces = [sample_tokens[prompt_length + start : prompt_length + end] for start, end in self.response_ranges]
        return pieces[0] if len(pieces) == 1 else torch.cat(pieces)

    def response_indices(self) -> list[int]:
        """The response position each row scores."""
        return [index for start, end in self.response_ranges for index in range(start, end)]


def zigzag_response_ranges(span: SampleSpan, layout: ResponseCPLayout) -> tuple[tuple[int, int], tuple[int, int]]:
    """The response positions a zigzag CP rank holds, one range per zigzag half; an empty half is ``(0, 0)``."""
    assert not layout.allgather_cp, "zigzag ranges of an all-gather layout"
    _, _, _, tokens_offset = _zigzag_offsets(span, layout)
    return _response_ranges(tokens_offset, span.prompt_length)


def _zigzag_offsets(span: SampleSpan, layout: ResponseCPLayout):
    return get_logits_and_tokens_offset_with_cp(
        span.total_length,
        span.response_length,
        layout.qkv_format,
        span.max_seq_len,
        cp_rank=layout.cp_rank,
        cp_size=layout.cp_size,
    )


def _response_ranges(
    tokens_offset: tuple[tuple[int, int], tuple[int, int]], prompt_length: int
) -> tuple[tuple[int, int], tuple[int, int]]:
    """Token offsets of the two zigzag halves as response positions; an empty half becomes ``(0, 0)``."""
    first, second = (
        (start - prompt_length, end - prompt_length) if start < end else (0, 0) for start, end in tokens_offset
    )
    return first, second


def iter_local_response_rows(
    num_rows: int, spans: Sequence[SampleSpan], layout: ResponseCPLayout
) -> Iterator[LocalResponseRows]:
    """Per sample, the rows of this rank's ``[num_rows, V]`` logits that score its response.

    Without context parallelism a response is one run of rows. Under all-gather CP this rank holds
    at most one run of it; under zigzag CP it holds two, one per zigzag half, and either may be empty.
    """
    slot_start = 0  # first local row of the sample's slot, without CP or under zigzag CP
    seq_start = 0  # first global token of the sample, under all-gather CP
    for i, span in enumerate(spans):
        if layout.cp_size == 1:
            # bshd gives each sample its own padded slot; thd packs the samples back to back
            sample_start = span.max_seq_len * i if layout.qkv_format == "bshd" else slot_start
            end = sample_start + span.total_length - 1
            sample_rows = LocalResponseRows(((end - span.response_length, end),), ((0, span.response_length),))
            if layout.qkv_format == "thd":
                slot_start += span.total_length
        elif layout.allgather_cp:
            # thd splits the concatenated samples into one contiguous piece per rank; bshd splits
            # each padded sample on its own, so every sample has a piece of max_seq_len // cp rows
            piece_rows = span.max_seq_len // layout.cp_size if layout.qkv_format == "bshd" else num_rows
            sample_rows = _response_rows_allgather_cp(
                span,
                local_start=piece_rows * i if layout.qkv_format == "bshd" else 0,
                global_start=layout.cp_rank * piece_rows,
                piece_rows=piece_rows,
                seq_start=0 if layout.qkv_format == "bshd" else seq_start,
            )
        else:
            chunk_size, chunks_offset, _, tokens_offset = _zigzag_offsets(span, layout)
            response_ranges = _response_ranges(tokens_offset, span.prompt_length)
            row_ranges = tuple(
                _zigzag_half_rows(
                    slot_start + half * chunk_size, response_ranges[half], chunk_start - span.prompt_length + 1
                )
                for half, (chunk_start, _) in enumerate(chunks_offset)
            )
            sample_rows = LocalResponseRows(row_ranges, response_ranges)
            slot_start += 2 * chunk_size
        seq_start += span.total_length

        assert all(
            0 <= start <= end <= num_rows for start, end in sample_rows.row_ranges
        ), f"{sample_rows.row_ranges} vs {num_rows} rows"
        assert all(
            row_end - row_start == response_end - response_start
            for (row_start, row_end), (response_start, response_end) in zip(
                sample_rows.row_ranges, sample_rows.response_ranges, strict=True
            )
        ), f"{sample_rows}"
        yield sample_rows


def _response_rows_allgather_cp(
    span: SampleSpan, *, local_start: int, global_start: int, piece_rows: int, seq_start: int
) -> LocalResponseRows:
    """At most one run: the response's rows within this rank's contiguous piece of the sequence.

    The piece is global rows ``[global_start, global_start + piece_rows)``, held from local row
    ``local_start``; the sample starts at global row ``seq_start``.
    """
    logit_start = seq_start + span.prompt_length - 1
    logit_end = seq_start + span.total_length - 1
    start, end = max(logit_start, global_start), min(logit_end, global_start + piece_rows)
    if end <= start:
        return LocalResponseRows(((local_start, local_start),), ((0, 0),))
    offset = local_start - global_start
    return LocalResponseRows(((start + offset, end + offset),), ((start - logit_start, end - logit_start),))


def _zigzag_half_rows(half_start: int, response_range: tuple[int, int], first_position: int) -> tuple[int, int]:
    """Local rows of one zigzag half whose first row scores response position ``first_position``.

    A half holding none of the response stays empty at its own start.
    """
    start, end = response_range
    if start >= end:
        return half_start, half_start
    return half_start + start - first_position, half_start + end - first_position


def slice_loss_masks_for_local_cp(
    loss_masks: list[torch.Tensor],
    total_lengths: list[int],
    response_lengths: list[int],
    qkv_format: str = "thd",
    max_seq_lens: list[int] | None = None,
) -> list[torch.Tensor]:
    """Backward-compatible wrapper for local CP response mask slicing."""
    return get_local_response_loss_masks(total_lengths, response_lengths, loss_masks, qkv_format, max_seq_lens)


def get_sum_of_sample_mean(
    total_lengths: list[int],
    response_lengths: list[int],
    loss_masks: list[torch.Tensor],
    calculate_per_token_loss: bool = False,
    qkv_format: str = "thd",
    max_seq_lens: list[int] | None = None,
    *,
    denominators: list[torch.Tensor] | torch.Tensor | None = None,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Calculate correct sample mean for CP; ``denominators`` overrides each
    sample's own ``loss_mask.sum()`` (e.g. pass ``rollout_mask_sums`` for
    per-rollout means)."""
    if denominators is None:
        denominators = [m.sum() for m in loss_masks]

    parallel_state = get_parallel_state()
    cp_size = parallel_state.cp.size
    if cp_size == 1:

        def sum_of_sample_mean(x: torch.Tensor) -> torch.Tensor:
            return sum(
                [
                    (x_i * loss_mask_i).sum() / torch.clamp_min(denominator, 1)
                    for x_i, loss_mask_i, denominator in zip(
                        x.split(response_lengths, dim=0), loss_masks, denominators, strict=True
                    )
                ]
            )

        def sum_of_token(x: torch.Tensor) -> torch.Tensor:
            return sum(
                [
                    (x_i * loss_mask_i).sum()
                    for x_i, loss_mask_i in zip(x.split(response_lengths, dim=0), loss_masks, strict=True)
                ]
            )

    else:
        cp_chunk_lengths = []
        chunked_loss_masks = []
        for i, (total_length, response_length, loss_mask) in enumerate(
            zip(total_lengths, response_lengths, loss_masks, strict=True)
        ):
            max_seq_len = max_seq_lens[i] if max_seq_lens is not None else None
            chunked_loss_masks.append(
                slice_log_prob_with_cp(loss_mask, total_length, response_length, qkv_format, max_seq_len)
            )
            cp_chunk_lengths.append(chunked_loss_masks[i].size(0))

        def sum_of_sample_mean(x: torch.Tensor) -> torch.Tensor:
            return sum(
                [
                    (x_i * chunked_loss_mask).sum() / torch.clamp_min(denominator, 1)
                    for x_i, chunked_loss_mask, denominator in zip(
                        x.split(cp_chunk_lengths, dim=0), chunked_loss_masks, denominators, strict=True
                    )
                ]
            )

        def sum_of_token(x: torch.Tensor) -> torch.Tensor:
            return sum(
                [
                    (x_i * chunked_loss_mask).sum()
                    for x_i, chunked_loss_mask in zip(
                        x.split(cp_chunk_lengths, dim=0), chunked_loss_masks, strict=True
                    )
                ]
            )

    return sum_of_sample_mean if not calculate_per_token_loss else sum_of_token


def get_local_response_loss_masks(
    total_lengths: list[int],
    response_lengths: list[int],
    loss_masks: list[torch.Tensor],
    qkv_format: str = "thd",
    max_seq_lens: list[int] | None = None,
) -> list[torch.Tensor]:
    """Return response loss masks aligned with this rank's local log-probs."""
    parallel_state = get_parallel_state()
    if parallel_state.cp.size == 1:
        return loss_masks

    local_masks = []
    for i, (total_length, response_length, loss_mask) in enumerate(
        zip(total_lengths, response_lengths, loss_masks, strict=True)
    ):
        max_seq_len = max_seq_lens[i] if max_seq_lens is not None else None
        local_masks.append(slice_log_prob_with_cp(loss_mask, total_length, response_length, qkv_format, max_seq_len))

    return local_masks


def all_gather_with_cp(
    tensor: torch.Tensor,
    total_length: int,
    response_length: int,
    qkv_format: str = "thd",
    max_seq_len: int | None = None,
) -> torch.Tensor:
    """This rank's zigzag share of a per-response tensor, gathered over the CP group to the full response.

    A share of log-probs comes from the logits on every rank, an empty one too, so every rank runs
    the backward all-reduce; a share of rollout data needs no gradient anywhere.
    """
    parallel_state = get_parallel_state()
    if parallel_state.cp.size == 1:
        return tensor
    ranges = zigzag_response_ranges(
        SampleSpan(total_length, response_length, max_seq_len), ResponseCPLayout.current(qkv_format)
    )
    positions = torch.cat([torch.arange(start, end, device=tensor.device) for start, end in ranges])
    assert positions.numel() == tensor.size(0), f"{positions.numel()} positions vs {tensor.size(0)} values"
    zeros = tensor.new_zeros((response_length, *tensor.shape[1:]))
    return dist.nn.all_reduce(zeros.index_copy(0, positions, tensor), group=parallel_state.cp.group)


@dataclass(frozen=True)
class CPLayout:
    """Which token positions of each sequence in a micro batch this context-parallel rank holds."""

    cp_rank: int
    cp_size: int
    zigzag: bool
    max_seq_len: int | None  # bshd: every sequence is padded to this length before the split
    pack_multiple: int | None  # thd all-gather CP: the concatenation is padded to a multiple of this

    @classmethod
    def build(
        cls,
        *,
        qkv_format: str,
        allgather_cp: bool,
        cp_rank: int,
        cp_size: int,
        max_seq_len: int | None = None,
        pad_size: int | None = None,
    ) -> "CPLayout":
        if qkv_format == "bshd":
            assert max_seq_len is not None
            if allgather_cp:
                assert max_seq_len % cp_size == 0, f"max_seq_len {max_seq_len} not divisible by cp_size {cp_size}"
        per_pack = qkv_format == "thd" and allgather_cp and cp_size > 1
        if per_pack:
            assert pad_size is not None, "thd all-gather CP pads the concatenation to a multiple of cp_size * pad_size"
        return cls(
            cp_rank=cp_rank,
            cp_size=cp_size,
            zigzag=cp_size > 1 and not allgather_cp,
            max_seq_len=max_seq_len if qkv_format == "bshd" else None,
            pack_multiple=cp_size * pad_size if per_pack else None,
        )

    @property
    def per_pack(self) -> bool:
        """Whether the micro batch's sequences are concatenated and split once (thd all-gather CP)."""
        return self.pack_multiple is not None

    def local_ranges(self, lengths: Sequence[int]) -> list[tuple[tuple[int, int], ...]]:
        """Per sequence, the half-open position ranges this rank holds, in local order.

        Positions at or past a sequence's length are padding.
        """
        # thd all-gather CP
        if self.per_pack:
            return self._pack_ranges(lengths)
        # bshd
        if self.max_seq_len is not None:
            return [self._split(self.max_seq_len) for _ in lengths]
        # thd zigzag, or no CP
        return [self._split(length) for length in lengths]

    def _pack_ranges(self, lengths: Sequence[int]) -> list[tuple[tuple[int, int], ...]]:
        """Cut this rank's piece of the padded concatenation back into per-sequence ranges."""
        total = sum(lengths)
        padded = (total + self.pack_multiple - 1) // self.pack_multiple * self.pack_multiple
        ((rank_start, rank_end),) = self._split(padded)
        ranges = []
        seq_start = 0
        for i, length in enumerate(lengths):
            # The pack padding has no sequence of its own, so it counts as the end of the last one.
            seq_end = padded if i == len(lengths) - 1 else seq_start + length
            overlap_start, overlap_end = max(rank_start, seq_start), min(rank_end, seq_end)
            if overlap_start < overlap_end:
                ranges.append(((overlap_start - seq_start, overlap_end - seq_start),))
            else:
                ranges.append(((0, 0),))
            seq_start += length
        return ranges

    def _split(self, length: int) -> tuple[tuple[int, int], ...]:
        rank = self.cp_rank
        if self.zigzag:
            chunk = (length + 2 * self.cp_size - 1) // (2 * self.cp_size)
            back = 2 * self.cp_size - 1 - rank
            return ((chunk * rank, chunk * (rank + 1)), (chunk * back, chunk * (back + 1)))
        piece = length // self.cp_size
        return ((piece * rank, piece * (rank + 1)),)


def take_ranges(
    tensor: torch.Tensor, ranges: Sequence[tuple[int, int]], pad_value: int | float | Callable
) -> torch.Tensor:
    """Concatenate the rows of ``tensor`` in ``ranges`` along dim 0; rows past its end are padding.

    ``pad_value`` is a fill value, or a function ``(tensor, num_rows) -> tensor`` that appends
    ``num_rows`` rows of padding.
    """
    end = max(stop for _, stop in ranges)
    if end > tensor.size(0):
        pad = end - tensor.size(0)
        if callable(pad_value):
            tensor = pad_value(tensor, pad)
        else:
            tensor = F.pad(tensor, (0, 0) * (tensor.dim() - 1) + (0, pad), value=pad_value)
    pieces = [tensor[start:stop] for start, stop in ranges]
    return pieces[0] if len(pieces) == 1 else torch.cat(pieces)


def slice_with_cp(
    tokens: torch.Tensor,
    pad_value: tuple[int, float, Callable],
    qkv_format: str = "thd",
    max_seq_len: int | None = None,
    parallel_state: object | None = None,
) -> torch.Tensor:
    """
    Slice tokens into the local zigzag CP layout.
    """
    if parallel_state is None:
        parallel_state = get_parallel_state()
    layout = CPLayout.build(
        qkv_format=qkv_format,
        allgather_cp=False,
        cp_rank=parallel_state.cp.rank,
        cp_size=parallel_state.cp.size,
        max_seq_len=max_seq_len,
    )
    (ranges,) = layout.local_ranges([tokens.size(0)])
    return take_ranges(tokens, ranges, pad_value)


def natural_to_local_cp_rows(
    positions: torch.Tensor, *, sample_start: int, sample_end: int, cp_size: int, cp_rank: int
) -> torch.Tensor:
    """Map a sample's token indices to this CP rank's packed rows, -1 where another rank holds the token.

    The sample spans the natural rows ``[sample_start, sample_end)``, padded to ``2 * cp_size`` chunks by
    :func:`slice_with_cp`; this rank holds chunks ``cp_rank`` and ``2 * cp_size - 1 - cp_rank``, packed from
    row ``sample_start // cp_size``.
    """
    if cp_size == 1:
        return positions + sample_start
    chunk_size = (sample_end - sample_start) // (2 * cp_size)
    chunk, within = positions // chunk_size, positions % chunk_size
    local = sample_start // cp_size + torch.where(chunk == cp_rank, within, chunk_size + within)
    on_rank = (chunk == cp_rank) | (chunk == 2 * cp_size - 1 - cp_rank)
    return torch.where(on_rank, local, -1)


def allgather_cp_rows(positions: torch.Tensor, *, sample_offset: int, cp_rank: int, local_len: int) -> torch.Tensor:
    """Map a sample's packed-stream row indices to this allgather-CP rank's local rows.

    allgather CP gives each rank one contiguous chunk of the padded global stream, ``local_len`` rows long. A row
    another rank holds lands outside ``[0, local_len)``, which :func:`scatter_cp_rows` drops.
    """
    return positions + sample_offset - cp_rank * local_len


def scatter_cp_rows(decoder_input: torch.Tensor, rows: torch.Tensor, positions: torch.Tensor, *, sp_rank: int):
    """Write ``rows`` at the packed ``positions`` that fall in this rank's ``[s_local, 1, h]`` window.

    ``positions`` are this CP rank's packed rows from :func:`natural_to_local_cp_rows`: -1 marks a row whose token
    another context-parallel rank holds, and the window check drops it as it drops the rows of the other
    sequence-parallel ranks. The input is cloned, so the embedding's autograd graph stays intact.
    """
    s_local = decoder_input.shape[0]
    local = positions - sp_rank * s_local
    keep = (local >= 0) & (local < s_local)
    decoder_input = decoder_input.clone()
    if keep.any():
        decoder_input[local[keep], 0] = rows[keep].to(decoder_input.dtype)
    return decoder_input


def natural_to_zigzag_slice(tensor: torch.Tensor, dim: int, cp_size: int, cp_rank: int) -> torch.Tensor:
    """Slice a full-length tensor into the zigzag ring-attention CP layout.

    Rank ``cp_rank`` owns chunks ``[cp_rank, 2*cp_size - 1 - cp_rank]`` from the
    ``2*cp_size`` equal-sized partitions along ``dim``. This is the inverse of
    an all-gather over the zigzag CP layout (hence "natural → zigzag").

    Unlike :func:`slice_with_cp`, this helper does not pad — it expects the
    input to already be divisible by ``2 * cp_size`` along ``dim``. If not, it
    prints a warning and returns the tensor unchanged.
    """
    total = tensor.shape[dim]
    num_chunks = 2 * cp_size
    if total % num_chunks != 0:
        print(f"Warning: dim {dim} size {total} not divisible by 2*cp_size={num_chunks}")
        return tensor

    chunk_size = total // num_chunks
    chunk_indices = [cp_rank, 2 * cp_size - 1 - cp_rank]

    slices = [tensor.narrow(dim, idx * chunk_size, chunk_size) for idx in chunk_indices]
    return torch.cat(slices, dim=dim)


def allgather_cp_redistribute(
    res: dict[str, list[torch.Tensor]],
    *,
    logits: torch.Tensor,
    args,
    total_lengths: list[int],
    response_lengths: list[int],
    max_seq_lens: list[int] | None = None,
) -> None:
    """Redistribute response tensors from allgather-CP layout to zigzag ring-attn layout.

    After allgather context parallelism, each rank holds a contiguous chunk of
    the global sequence.  This helper reconstructs per-sample full response
    tensors via a differentiable all-reduce and re-slices them into the zigzag
    CP pattern expected by downstream code.

    The *res* dict is modified **in-place**.

    Args:
        res: Dict mapping metric names to lists of per-sample tensors.
        logits: Model output, used only for its local row count. For ``bshd``,
            each batch row has its own sequence window.
        args: Configuration (needs ``qkv_format``).
        total_lengths: Total sequence lengths (prompt + response) per sample.
        response_lengths: Response segment lengths per sample.
        max_seq_lens: Optional padded max sequence lengths per sample.
    """
    cp_group = get_parallel_state().cp.group

    # thd logits are [1, T_local, V] and bshd [B, S_local, V]; either way flattened rows
    num_rows = logits.size(0) * logits.size(1)
    spans = sample_spans(total_lengths, response_lengths, max_seq_lens)
    layout = list(
        iter_local_response_rows(num_rows, spans, ResponseCPLayout.current(args.qkv_format, allgather_cp=True))
    )

    for key, values in res.items():
        # each rank pads its contiguous share to the full response; the shares do not overlap
        full_resps = []
        for value, sample_rows, span in zip(values, layout, spans, strict=True):
            ((start, end),) = sample_rows.response_ranges
            full_resp = F.pad(value, (0, 0) * (value.ndim - 1) + (start, span.response_length - end))
            assert (
                full_resp.size(0) == span.response_length
            ), f"Expected {span.response_length}, got {full_resp.size(0)}"
            full_resps.append(full_resp)

        # Single differentiable all-reduce to gather full response from all CP ranks
        all_cat = torch.cat(full_resps, dim=0)
        all_cat = dist.nn.all_reduce(all_cat, group=cp_group)

        # Re-slice each sample into zigzag CP pattern
        new_values = [
            slice_log_prob_with_cp(
                full_resp, span.total_length, span.response_length, args.qkv_format, span.max_seq_len
            )
            for full_resp, span in zip(all_cat.split(response_lengths, dim=0), spans, strict=True)
        ]

        res[key] = new_values


def slice_log_prob_with_cp(
    log_prob: list[float] | torch.Tensor,
    total_length: int,
    response_length: int,
    qkv_format: str = "thd",
    max_token_len: int | None = None,
) -> list[float] | torch.Tensor:
    """This rank's zigzag share of any per-response-token list or tensor (log-probs, masks, values)."""
    assert len(log_prob) == response_length
    if get_parallel_state().cp.size == 1:
        return log_prob
    (start_0, end_0), (start_1, end_1) = zigzag_response_ranges(
        SampleSpan(total_length, response_length, max_token_len), ResponseCPLayout.current(qkv_format)
    )
    if isinstance(log_prob, list):
        return log_prob[start_0:end_0] + log_prob[start_1:end_1]
    return torch.cat([log_prob[start_0:end_0], log_prob[start_1:end_1]], dim=0)


def assemble_log_prob_from_cp(
    chunks: dict[int, torch.Tensor],
    total_length: int,
    response_length: int,
    cp_size: int,
    qkv_format: str = "thd",
    max_seq_len: int | None = None,
) -> torch.Tensor:
    """Inverse of `slice_log_prob_with_cp`: per-rank slices back to one response.

    `chunks` maps cp_rank to that rank's slice; every rank must be present.
    Offsets come from the same helper the forward split uses.
    """
    assert cp_size > 1, "no reassembly needed at cp_size=1"
    missing = sorted(set(range(cp_size)) - set(chunks))
    assert not missing, f"cp ranks {missing} missing; cannot reassemble a partial group"

    span = SampleSpan(total_length, response_length, max_seq_len)
    out = torch.zeros(response_length, dtype=next(iter(chunks.values())).dtype)
    for cp_rank, chunk in chunks.items():
        ranges = zigzag_response_ranges(span, ResponseCPLayout(qkv_format, cp_rank, cp_size))
        taken = 0
        for start, end in ranges:
            out[start:end] = chunk[taken : taken + end - start]
            taken += end - start
        assert taken == len(chunk), f"cp rank {cp_rank}: consumed {taken} of {len(chunk)} values"
    return out
