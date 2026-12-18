"""O(T) chunked replay accumulators and bounded CPU offloading for multi-turn rollouts.

Multi-turn rollouts running on ``RolloutExecutor``'s single-threaded asyncio event loop used to
concatenate per-token replay arrays (routed experts, top-k logprobs, sampling masks) on every turn,
turning a ``T``-turn episode into ``O(T^2)`` array copies and saturating the event loop with
synchronous base64 decoding and tokenization.

``ChunkedReplayBuffers`` stores per-turn chunks in ``O(1)`` and materializes each replay array once
at episode end, while ``run_in_rollout_cpu_executor`` runs GIL-releasing CPU work (base64 decoding,
numpy/torch concatenation, tokenization) on a bounded worker pool off the asyncio event loop.
"""

from __future__ import annotations

import asyncio
import functools
import os
import threading
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any, TypeVar

import numpy as np

from miles.utils.routed_experts import num_forwarded_rows
from miles.utils.sampling_mask import RolloutSamplingMask
from miles.utils.types import Sample

_T = TypeVar("_T")

_CPU_EXECUTOR_LOCK = threading.Lock()
_CPU_EXECUTOR: ThreadPoolExecutor | None = None


def _default_cpu_workers() -> int:
    try:
        avail = len(os.sched_getaffinity(0))
    except AttributeError:
        avail = os.cpu_count() or 16
    return max(4, min(12, avail // 2))


def get_rollout_cpu_executor() -> ThreadPoolExecutor:
    """Return the shared bounded CPU executor for rollout decoding, concatenation, and tokenization."""
    global _CPU_EXECUTOR
    if _CPU_EXECUTOR is None:
        with _CPU_EXECUTOR_LOCK:
            if _CPU_EXECUTOR is None:
                _CPU_EXECUTOR = ThreadPoolExecutor(
                    max_workers=_default_cpu_workers(),
                    thread_name_prefix="miles-rollout-cpu",
                )
    return _CPU_EXECUTOR


async def run_in_rollout_cpu_executor(fn: Callable[..., _T], *args: Any, **kwargs: Any) -> _T:
    """Run CPU-bound rollout work off the asyncio event loop on the bounded worker pool."""
    call = functools.partial(fn, *args, **kwargs) if (args or kwargs) else fn
    return await asyncio.get_running_loop().run_in_executor(get_rollout_cpu_executor(), call)


def _concat_prefix_np(
    chunks: Sequence[np.ndarray],
    target_rows: int,
    *,
    dtype: np.dtype | None = None,
) -> np.ndarray:
    """Concatenate only the prefix of numpy chunks needed to reach ``target_rows`` along axis 0."""
    out_dtype = dtype if dtype is not None else chunks[0].dtype
    if target_rows <= 0:
        return np.empty((0, *chunks[0].shape[1:]), dtype=out_dtype)

    selected: list[np.ndarray] = []
    remaining = target_rows
    for chunk in chunks:
        n = len(chunk)
        if n == 0:
            continue
        piece = chunk[:remaining] if n >= remaining else chunk
        if piece.dtype != out_dtype:
            piece = piece.astype(out_dtype, copy=False)
        selected.append(piece)
        remaining -= len(piece)
        if remaining == 0:
            break

    if not selected:
        return np.empty((0, *chunks[0].shape[1:]), dtype=out_dtype)
    if len(selected) == 1:
        only = selected[0]
        return only.copy() if only.base is not None else only
    return np.concatenate(selected, axis=0)


def _trim_np_chunks(chunks: list[np.ndarray], target_rows: int) -> int:
    """Trim a list of numpy chunks in place to at most ``target_rows`` total rows. Returns new row count."""
    if target_rows <= 0:
        del chunks[1:]
        if chunks:
            chunks[0] = chunks[0][:0]
        return 0
    kept = 0
    for idx, chunk in enumerate(chunks):
        n = len(chunk)
        if kept + n >= target_rows:
            keep_here = target_rows - kept
            if keep_here < n:
                chunks[idx] = chunk[:keep_here]
            del chunks[idx + 1 :]
            return target_rows
        kept += n
    return kept


class ChunkedReplayBuffers:
    """O(T) episode-local accumulator for per-token rollout replay arrays.

    Accumulates routed experts, rollout top-k log-probs, sampling masks, and indexer top-k in O(1)
    per turn and materializes them onto a ``Sample`` with a single concatenation at episode end.
    """

    __slots__ = (
        "_re_initialized",
        "_re_chunks",
        "_re_forwarded_rows",
        "_re_pending_pad",
        "_re_dtype",
        "_re_tail_shape",
        "_topk_initialized",
        "_topk_k",
        "_topk_id_chunks",
        "_topk_lp_chunks",
        "_topk_rows",
        "_mask_initialized",
        "_mask_chunks",
        "_mask_rows",
        "_indexer_initialized",
        "_indexer_rows",
        "_indexer_pending_pad",
    )

    def __init__(self) -> None:
        self._re_initialized: bool = False
        self._re_chunks: list[np.ndarray] = []
        self._re_forwarded_rows: int = 0
        self._re_pending_pad: int = 0
        self._re_dtype: np.dtype | None = None
        self._re_tail_shape: tuple[int, ...] = ()

        self._topk_initialized: bool = False
        self._topk_k: int = 0
        self._topk_id_chunks: list[np.ndarray] = []
        self._topk_lp_chunks: list[np.ndarray] = []
        self._topk_rows: int = 0

        self._mask_initialized: bool = False
        self._mask_chunks: list[RolloutSamplingMask] = []
        self._mask_rows: int = 0

        self._indexer_initialized: bool = False
        self._indexer_rows: np.ndarray | None = None
        self._indexer_pending_pad: int = 0

    @classmethod
    def from_sample(cls, sample: Sample) -> ChunkedReplayBuffers:
        """Adopt any existing replay arrays on ``sample`` and detach them until ``materialize``."""
        bufs = cls()
        if sample.rollout_routed_experts is not None:
            arr = sample.rollout_routed_experts
            bufs._re_initialized = True
            bufs._re_dtype = arr.dtype
            bufs._re_tail_shape = arr.shape[1:]
            fwd = num_forwarded_rows(arr)
            if fwd > 0:
                bufs._re_chunks.append(arr[:fwd])
                bufs._re_forwarded_rows = fwd
            if len(arr) > fwd:
                bufs._re_pending_pad = len(arr) - fwd
            sample.rollout_routed_experts = None

        if sample.rollout_topk_token_ids is not None and sample.rollout_topk_log_probs is not None:
            bufs.append_topk(
                sample.rollout_topk_token_ids,
                sample.rollout_topk_log_probs,
                sample.rollout_topk_token_ids.shape[1],
            )
            sample.rollout_topk_token_ids = None
            sample.rollout_topk_log_probs = None

        if sample.rollout_sampling_mask is not None:
            bufs.append_mask(sample.rollout_sampling_mask)
            sample.rollout_sampling_mask = None

        if sample.rollout_indexer_topk is not None:
            bufs.set_indexer_topk(sample.rollout_indexer_topk)
            sample.rollout_indexer_topk = None

        return bufs

    @property
    def routed_experts_forwarded_rows(self) -> int:
        """Number of forwarded routed-expert rows held (excluding trailing observation -1 padding)."""
        return self._re_forwarded_rows

    @property
    def routed_experts_rows(self) -> int:
        """Total routed-expert rows held (forwarded rows plus any pending observation -1 padding)."""
        return self._re_forwarded_rows + self._re_pending_pad

    @property
    def topk_initialized(self) -> bool:
        return self._topk_initialized

    @property
    def topk_rows(self) -> int:
        return self._topk_rows

    @property
    def mask_initialized(self) -> bool:
        return self._mask_initialized

    @property
    def mask_rows(self) -> int:
        return self._mask_rows

    def append_routed_experts(self, patch: np.ndarray, *, start: int | None = None) -> None:
        """Record a turn's forwarded routed-expert rows, replacing any trailing observation padding."""
        if start == 0:
            self._re_chunks.clear()
            self._re_forwarded_rows = 0
            self._re_pending_pad = 0
        elif start is not None:
            assert self._re_initialized and self._re_forwarded_rows == start, (
                f"additional R3 asked for rows from {start} " f"but the sample retains {self._re_forwarded_rows}"
            )
            # Forwarded rows replace any unforwarded -1 padding left by tool observations.
            self._re_pending_pad = 0
        else:
            self._re_pending_pad = 0

        self._re_initialized = True
        self._re_dtype = patch.dtype
        self._re_tail_shape = patch.shape[1:]
        if len(patch) > 0 or not self._re_chunks:
            self._re_chunks.append(patch)
            self._re_forwarded_rows += len(patch)

    def pad_routed_experts(self, count: int) -> None:
        """Defer ``count`` unforwarded -1 rows for an observation (discarded if a later turn forwards them)."""
        if not self._re_initialized or count <= 0:
            return
        self._re_pending_pad += count

    def set_indexer_topk(self, rows: np.ndarray | None) -> None:
        """Replace indexer top-k with the full array returned by the latest forward."""
        if rows is None:
            self._indexer_initialized = False
            self._indexer_rows = None
            self._indexer_pending_pad = 0
            return
        self._indexer_initialized = True
        self._indexer_rows = rows
        self._indexer_pending_pad = 0

    def pad_indexer_topk(self, count: int) -> None:
        """Defer ``count`` unforwarded -1 rows for indexer top-k."""
        if not self._indexer_initialized or count <= 0:
            return
        self._indexer_pending_pad += count

    def append_topk(self, ids: np.ndarray, logps: np.ndarray, k: int | None = None) -> None:
        """Append one turn's ``[n, k]`` candidate token IDs and log-probs in O(1)."""
        self._topk_initialized = True
        self._topk_k = ids.shape[1] if k is None else k
        self._topk_id_chunks.append(ids)
        self._topk_lp_chunks.append(logps)
        self._topk_rows += len(ids)

    def pad_topk(self, count: int) -> None:
        """Append ``count`` masked-out observation rows (ID -1, logp -inf) in O(1)."""
        if not self._topk_initialized or count <= 0:
            return
        self._topk_id_chunks.append(np.full((count, self._topk_k), -1, dtype=np.int32))
        self._topk_lp_chunks.append(np.full((count, self._topk_k), -np.inf, dtype=np.float32))
        self._topk_rows += count

    def append_mask(self, mask: RolloutSamplingMask, *, expected_response_length: int | None = None) -> None:
        """Append one turn's sampling mask in O(1), enforcing the same alignment invariants as eager append."""
        if not self._mask_initialized:
            if expected_response_length is not None and expected_response_length != 0:
                raise ValueError("cannot initialize a sampling mask after response tokens have already been appended")
            self._mask_initialized = True
        elif expected_response_length is not None and self._mask_rows != expected_response_length:
            raise ValueError(
                f"sampling mask length {self._mask_rows} is not aligned with "
                f"response_length {expected_response_length} before appending"
            )
        self._mask_chunks.append(mask)
        self._mask_rows += len(mask)

    def pad_mask(self, token_ids: Sequence[int], *, expected_response_length: int | None = None) -> None:
        """Append singleton supports for non-sampled observation tokens in O(1)."""
        if not self._mask_initialized:
            return
        if not token_ids:
            if expected_response_length is not None and self._mask_rows != expected_response_length:
                raise ValueError(
                    f"sampling mask length {self._mask_rows} is not aligned with "
                    f"response_length {expected_response_length} before appending"
                )
            return
        self.append_mask(
            RolloutSamplingMask.from_forced_tokens(token_ids),
            expected_response_length=expected_response_length,
        )

    def sync_observation_rows(self, sample: Sample) -> None:
        """Pad top-k and sampling-mask rows up to ``sample.response_length`` for unrecorded observation tokens."""
        tracked = [
            n
            for n in (
                self._topk_rows if self._topk_initialized else None,
                self._mask_rows if self._mask_initialized else None,
            )
            if n is not None
        ]
        if not tracked:
            return
        have = tracked[0]
        missing = sample.response_length - have
        if missing <= 0:
            return
        if self._topk_initialized:
            self.pad_topk(missing)
        if self._mask_initialized:
            obs_start = len(sample.tokens) - sample.response_length + have
            self.pad_mask(sample.tokens[obs_start:])

    def truncate(
        self,
        *,
        max_routed_experts_rows: int | None = None,
        max_response_rows: int | None = None,
    ) -> None:
        """Clip buffered chunks to the given maximum row counts (for mid-episode truncation/rollback)."""
        if max_routed_experts_rows is not None:
            target_re = max(0, max_routed_experts_rows)
            if self._re_initialized:
                if target_re <= self._re_forwarded_rows:
                    self._re_pending_pad = 0
                    self._re_forwarded_rows = _trim_np_chunks(self._re_chunks, target_re)
                else:
                    self._re_pending_pad = min(self._re_pending_pad, target_re - self._re_forwarded_rows)
            if self._indexer_initialized and self._indexer_rows is not None:
                base_len = len(self._indexer_rows)
                if target_re <= base_len:
                    self._indexer_rows = self._indexer_rows[:target_re]
                    self._indexer_pending_pad = 0
                else:
                    self._indexer_pending_pad = min(self._indexer_pending_pad, target_re - base_len)

        if max_response_rows is not None:
            target_resp = max(0, max_response_rows)
            if self._topk_initialized and self._topk_rows > target_resp:
                self._topk_rows = _trim_np_chunks(self._topk_id_chunks, target_resp)
                _trim_np_chunks(self._topk_lp_chunks, target_resp)
            if self._mask_initialized and self._mask_rows > target_resp:
                if target_resp == 0:
                    self._mask_chunks = [RolloutSamplingMask.from_mask_list([])]
                    self._mask_rows = 0
                else:
                    kept = 0
                    for idx, chunk in enumerate(self._mask_chunks):
                        n = len(chunk)
                        if kept + n >= target_resp:
                            keep_here = target_resp - kept
                            if keep_here < n:
                                self._mask_chunks[idx] = chunk.prefix(keep_here)
                            del self._mask_chunks[idx + 1 :]
                            break
                        kept += n
                    self._mask_rows = target_resp

    def materialize(self, sample: Sample) -> None:
        """Concatenate accumulated chunks once onto ``sample`` and clip to its final lengths."""
        target_re = max(0, len(sample.tokens) - 1)
        if self._re_initialized:
            assert self._re_dtype is not None
            out_dtype = np.result_type(self._re_dtype, np.int8) if self._re_pending_pad > 0 else self._re_dtype
            pieces = list(self._re_chunks)
            if self._re_pending_pad > 0:
                pieces.append(np.full((self._re_pending_pad, *self._re_tail_shape), -1, dtype=out_dtype))
            if pieces:
                sample.rollout_routed_experts = _concat_prefix_np(pieces, target_re, dtype=out_dtype)
            else:
                sample.rollout_routed_experts = np.empty((0, *self._re_tail_shape), dtype=out_dtype)
            self._re_chunks.clear()
            self._re_forwarded_rows = 0
            self._re_pending_pad = 0
            self._re_initialized = False

        if self._indexer_initialized and self._indexer_rows is not None:
            rows = self._indexer_rows
            if self._indexer_pending_pad > 0:
                out_dtype = np.result_type(rows.dtype, np.int8)
                padding = np.full((self._indexer_pending_pad, *rows.shape[1:]), -1, dtype=out_dtype)
                sample.rollout_indexer_topk = _concat_prefix_np((rows, padding), target_re, dtype=out_dtype)
            else:
                sample.rollout_indexer_topk = rows[:target_re] if len(rows) > target_re else rows
            self._indexer_rows = None
            self._indexer_pending_pad = 0
            self._indexer_initialized = False

        target_resp = max(0, sample.response_length)
        if self._topk_initialized:
            if self._topk_rows < target_resp:
                self.pad_topk(target_resp - self._topk_rows)
            if target_resp == 0:
                sample.rollout_topk_token_ids = np.empty((0, self._topk_k), dtype=np.int32)
                sample.rollout_topk_log_probs = np.empty((0, self._topk_k), dtype=np.float32)
            else:
                sample.rollout_topk_token_ids = _concat_prefix_np(self._topk_id_chunks, target_resp)
                sample.rollout_topk_log_probs = _concat_prefix_np(self._topk_lp_chunks, target_resp)
            self._topk_id_chunks.clear()
            self._topk_lp_chunks.clear()
            self._topk_rows = 0
            self._topk_initialized = False

        if self._mask_initialized:
            if self._mask_rows < target_resp:
                obs_start = len(sample.tokens) - target_resp + self._mask_rows
                self.pad_mask(sample.tokens[obs_start:])
            if target_resp == 0:
                sample.rollout_sampling_mask = RolloutSamplingMask.from_mask_list([])
            else:
                selected_masks: list[RolloutSamplingMask] = []
                remaining = target_resp
                for chunk in self._mask_chunks:
                    n = len(chunk)
                    if n == 0:
                        continue
                    if n >= remaining:
                        selected_masks.append(chunk.prefix(remaining))
                        remaining = 0
                        break
                    selected_masks.append(chunk)
                    remaining -= n
                sample.rollout_sampling_mask = RolloutSamplingMask.concatenate(selected_masks)
            self._mask_chunks.clear()
            self._mask_rows = 0
            self._mask_initialized = False
