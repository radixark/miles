"""CUDA-only, caller-owned nvCOMP decoding for direct weight deltas.

Preparation allocates small metadata and workspace; decoded output slots are bound
only after generation pauses.
The hot path calls the public C API directly: no nvCOMP Python array finalizers,
implicit size discovery, host scalar reads or wrapper-added synchronization.
The nvCOMP DE backend and Bitcomp batched decoder may wait for earlier work on
the calling stream before submitting decompression, despite the Async API name.
CUDA decoding uses two compressed device slots so H2D can overlap decode/apply,
and one decoded output slot since decode and apply share the compute stream.
"""

from __future__ import annotations

import ctypes
import os
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache

import numpy as np
import torch

from miles.utils.gpu_delta import profiling
from miles.utils.gpu_delta.nvcomp import _load_library, _NvcompApi
from miles.utils.gpu_delta.publication import FRAME_BYTES, MAX_FRAME_BYTES
from miles.utils.gpu_delta.transfer import (
    BATCH_MEMCPY_MAX_SPANS,
    BATCH_MEMCPY_MIN_MEAN_SPAN_BYTES,
    GATHER_MAX_CTAS,
    batch_memcpy_h2d_async,
    batch_memcpy_h2d_available,
    compiled_gather_h2d,
    split_copy_spans,
    stage_span_table,
)


class _DecompressOptions(ctypes.Structure):
    # nvCOMP 6 Snappy, LZ4 and Bitcomp decompression options are 64 bytes that
    # start with the backend enum. Snappy and LZ4 follow it with the DE sorting
    # flag, which Bitcomp reserves. Zero later bytes keep LZ4 at NVCOMP_TYPE_CHAR
    # without bitshuffle.
    _fields_ = [
        ("backend", ctypes.c_int),
        ("sort_before_hw_decompress", ctypes.c_int),
        ("reserved", ctypes.c_char * 56),
    ]


_ALGORITHMS = {"snappy": "Snappy", "lz4": "LZ4", "bitcomp": "Bitcomp"}
_INT64_MAX = np.iinfo(np.int64).max
# Beyond this many disjoint H2D spans per batch, gather via one Triton kernel instead of per-span copy_.
_GATHER_MIN_RANGES = 4


def _require_hardware_device(device: torch.device, algorithm: str) -> int:
    from miles.utils.gpu_delta.memory import _check, _driver

    driver = _driver()
    attributes = driver.CUdevice_attribute
    mask = _check(
        driver.cuDeviceGetAttribute(attributes.CU_DEVICE_ATTRIBUTE_MEM_DECOMPRESS_ALGORITHM_MASK, device.index),
        "MEM_DECOMPRESS_ALGORITHM_MASK",
    )
    maximum = _check(
        driver.cuDeviceGetAttribute(attributes.CU_DEVICE_ATTRIBUTE_MEM_DECOMPRESS_MAXIMUM_LENGTH, device.index),
        "MEM_DECOMPRESS_MAXIMUM_LENGTH",
    )
    algorithms = driver.CUmemDecompressAlgorithm
    required = {
        "Snappy": algorithms.CU_MEM_DECOMPRESS_ALGORITHM_SNAPPY,
        "LZ4": algorithms.CU_MEM_DECOMPRESS_ALGORITHM_LZ4,
    }[algorithm]
    if not mask & required:
        raise RuntimeError(f"Device has no hardware {algorithm} decompressor")
    if maximum <= 0:
        raise RuntimeError("Device has no positive hardware decompression limit")
    return maximum


@dataclass
class DecodeWorkspace:
    temporary: torch.Tensor
    actual_sizes: torch.Tensor
    statuses: torch.Tensor


@cache
def decoder_backend(device, inner_codec):
    """Hardware DE for Snappy/LZ4 on SM100/SM103; CUDA decoding for Bitcomp and on other devices."""
    if inner_codec in {"snappy", "lz4"}:
        return "hardware" if torch.cuda.get_device_capability(device) in {(10, 0), (10, 3)} else "cuda"
    elif inner_codec == "bitcomp":
        return "cuda"
    else:
        raise ValueError(f"unsupported GPU delta inner codec: {inner_codec}")


class NvcompDecoder(_NvcompApi):
    """DE for Snappy/LZ4 on SM100/103; CUDA decoding for other combinations."""

    supports_direct_apply = False
    _gather_kernel = None

    def __init__(self, device: torch.device, inner_codec: str):
        self.device = torch.device(device)
        if self.device.type != "cuda" or self.device.index is None:
            raise ValueError("Delta decoder requires an explicit CUDA device")
        if inner_codec not in _ALGORITHMS:
            raise ValueError("GPU delta inner codec must be snappy, lz4 or bitcomp")
        self.inner_codec, algorithm = inner_codec, _ALGORITHMS[inner_codec]
        sorting = os.environ.get("GPU_DELTA_SORT_BEFORE_HW_DECOMPRESS", "0")
        if sorting not in {"0", "1"}:
            raise ValueError("GPU_DELTA_SORT_BEFORE_HW_DECOMPRESS must be 0 or 1")
        self._library, _ = _load_library()
        self.backend = decoder_backend(self.device, inner_codec)
        if self.backend == "hardware":
            self.hardware = True
        elif self.backend == "cuda":
            self.hardware = False
        else:
            raise ValueError(f"unsupported nvCOMP decoder backend: {self.backend}")
        self._prefix, self._label = f"nvcompBatched{algorithm}Decompress", f"{inner_codec}/{self.backend}"
        # Only the hardware (Snappy/LZ4 DE) backend reads the sorting flag.
        self._options = _DecompressOptions(
            backend=1 if self.hardware else 2, sort_before_hw_decompress=int(sorting) if self.hardware else 0
        )
        self.maximum_chunk_bytes = _require_hardware_device(self.device, algorithm) if self.hardware else _INT64_MAX
        pointer, size = ctypes.c_void_p, ctypes.c_size_t
        self._decode = self._bind(
            "Async",
            [pointer, pointer, pointer, pointer, size, pointer, size, pointer, _DecompressOptions, pointer, pointer],
        )
        self._bind_queries()

    @property
    def decoded_slot_count(self) -> int:
        # DE overlaps decoding slot (i+1)%2 with SM apply on slot i%2; CUDA decode/apply share one stream.
        return 2 if self.hardware else 1

    def empty(self, shape, dtype):
        if self.hardware:
            from miles.utils.gpu_delta.memory import device_empty

            return device_empty(shape, dtype=dtype, device=self.device)
        return torch.empty(shape, dtype=dtype, device=self.device)

    def _record_stream(self, tensor, stream):
        if self.hardware:
            from miles.utils.gpu_delta.memory import record_device_stream

            record_device_stream(tensor, stream)
        else:
            tensor.record_stream(stream)

    def _allocate_workspace(self, geometry, cuda_stream) -> DecodeWorkspace:
        """One decode stream shares scratch; statuses/sizes match the decoded slot ring."""
        maximum_count = max((batch[0] for batch in geometry), default=0)
        temporary = max((self.temporary_bytes(batch, cuda_stream) for batch in geometry), default=0)
        slots = self.decoded_slot_count
        workspace = DecodeWorkspace(
            self.empty((temporary,), torch.uint8),
            self.empty((slots, maximum_count), torch.int64),
            self.empty((slots, maximum_count), torch.int32),
        )
        if temporary and workspace.temporary.data_ptr() % self.alignments.temp:
            raise ValueError("Misaligned decoder workspace")
        return workspace

    def _frame_geometry(self, table, counts, input_base, input_bytes, direct_counts=None):
        """Validate numeric rows and derive workspace/output bounds in one vectorized pass."""
        if table.dtype != np.int64 or table.shape != (4, sum(counts)) or not table.flags.c_contiguous:
            raise ValueError("Expected contiguous int64(4,N) frame metadata")
        if not 0 <= input_base <= _INT64_MAX - input_bytes:
            raise ValueError("Input pointer arithmetic exceeds signed metadata")
        if direct_counts is not None:
            if len(direct_counts) != len(counts) or any(
                not 0 <= direct <= count for direct, count in zip(direct_counts, counts, strict=True)
            ):
                raise ValueError("Direct frame counts must match batch counts")
            if not self.supports_direct_apply and any(direct_counts):
                raise ValueError(f"Direct frame apply is not supported by {type(self).__name__}")
        slots = self.decoded_slot_count
        bounds, remainders = [0] * slots, [None] * slots
        n_batches = len(counts)
        total_frames = table.shape[1]
        if total_frames == 0:
            return [(0, 0, 0)] * n_batches, bounds, remainders
        inputs, encoded, decoded, outputs = table
        maximum = self.maximum_chunk_bytes
        decoded_limit = min(MAX_FRAME_BYTES, maximum)
        in_align = self.alignments.input
        out_align = self.alignments.output

        # HARDWARE does not check oversized buffers. Check actual lengths,
        # not the compressor's worst-case allocation: compressible 4 MiB
        # frames can fit the device limit.
        d_min, d_max = int(decoded.min()), int(decoded.max())
        e_min, e_max = int(encoded.min()), int(encoded.max())
        if d_min <= 0 or d_max > decoded_limit or e_min <= 0 or e_max > maximum:
            raise ValueError(
                "GPU-delta frames require positive lengths, <=4 MiB "
                f"output and both lengths <= device limit {maximum}"
            )
        if int(inputs.min()) < 0:
            raise ValueError("Encoded frame outside input allocation")
        if input_bytes <= _INT64_MAX - e_max and int(inputs.max()) <= input_bytes:
            if int((inputs + encoded).max()) > input_bytes:
                raise ValueError("Encoded frame outside input allocation")
        elif np.any(inputs > input_bytes - encoded):
            raise ValueError("Encoded frame outside input allocation")
        if in_align > 1 and np.any((inputs + input_base) % in_align):
            raise ValueError("Misaligned encoded frame")

        counts_arr = np.asarray(counts, dtype=np.int64)
        ends = np.cumsum(counts_arr)
        starts = ends - counts_arr
        nonempty = np.flatnonzero(counts_arr > 0)
        ne_starts = starts[nonempty]
        ne_ends = ends[nonempty]
        ne_counts = counts_arr[nonempty]

        has_direct = direct_counts is not None and any(direct_counts)
        if not has_direct:
            if int(outputs.min()) < 0:
                raise ValueError("Output arithmetic exceeds signed metadata")
            if int(outputs.max()) > _INT64_MAX - d_max and np.any(outputs > _INT64_MAX - decoded):
                raise ValueError("Output arithmetic exceeds signed metadata")
            if total_frames > 1:
                bad = outputs[1:] < outputs[:-1] + decoded[:-1]
                if len(nonempty) > 1:
                    bad[ne_ends[:-1] - 1] = False
                if np.any(bad):
                    raise ValueError("Overlapping or unordered decoded frames")
            if out_align > 1:
                rem = outputs % out_align
                if slots == 1:
                    first = int(rem[0])
                    if np.any(rem != first):
                        raise ValueError("Misaligned decoded frame")
                    remainders[0] = first
                else:
                    batch_firsts = rem[ne_starts]
                    if np.any(rem != np.repeat(batch_firsts, ne_counts)):
                        raise ValueError("Misaligned decoded frame")
                    for idx, first in zip(nonempty.tolist(), batch_firsts.tolist(), strict=True):
                        slot = idx % slots
                        if remainders[slot] not in (None, first):
                            raise ValueError("Misaligned decoded frame")
                        remainders[slot] = first
            else:
                for idx in nonempty.tolist():
                    remainders[idx % slots] = 0
            last_idx = ne_ends - 1
            batch_bounds = outputs[last_idx] + decoded[last_idx]
            for idx, bound in zip(nonempty.tolist(), batch_bounds.tolist(), strict=True):
                slot = idx % slots
                if bound > bounds[slot]:
                    bounds[slot] = bound
        else:
            for idx, start, count in zip(nonempty.tolist(), ne_starts.tolist(), ne_counts.tolist(), strict=True):
                dense = count - direct_counts[idx]
                if not dense:
                    continue
                dense_decoded = decoded[start : start + dense]
                dense_outputs = outputs[start : start + dense]
                if int(dense_outputs.min()) < 0 or np.any(dense_outputs > _INT64_MAX - dense_decoded):
                    raise ValueError("Output arithmetic exceeds signed metadata")
                if dense > 1 and np.any(dense_outputs[1:] < dense_outputs[:-1] + dense_decoded[:-1]):
                    raise ValueError("Overlapping or unordered decoded frames")
                slot = idx % slots
                if out_align > 1:
                    rem = dense_outputs % out_align
                    first = int(rem[0])
                    if np.any(rem != first) or remainders[slot] not in (None, first):
                        raise ValueError("Misaligned decoded frame")
                    remainders[slot] = first
                else:
                    remainders[slot] = 0
                bound = int(dense_outputs[-1] + dense_decoded[-1])
                if bound > bounds[slot]:
                    bounds[slot] = bound

        sums = np.add.reduceat(decoded, ne_starts)
        maxs = np.maximum.reduceat(decoded, ne_starts)
        if int(ne_counts.max()) > _INT64_MAX // d_max:
            for count, decoded_max in zip(ne_counts.tolist(), maxs.tolist(), strict=True):
                if count > _INT64_MAX // decoded_max:
                    raise ValueError("Decoded geometry sum exceeds signed metadata")
        geometry = [(0, 0, 0)] * n_batches
        for idx, count, decoded_max, decoded_sum in zip(
            nonempty.tolist(),
            ne_counts.tolist(),
            maxs.tolist(),
            sums.tolist(),
            strict=True,
        ):
            geometry[idx] = (count, decoded_max, decoded_sum)
        return geometry, bounds, remainders

    @profiling.annotate("gpu_delta.prepare.decoder_metadata")
    def prepare_batches(
        self,
        table: np.ndarray,
        counts: Sequence[int],
        host_input: torch.Tensor,
        stream: torch.cuda.Stream,
        direct_counts: Sequence[int] | None = None,
        alloc_pinned=None,
        alloc_gather_pinned=None,
    ) -> PreparedDecodePlan:
        """Prepare numeric metadata and small workspace without decoded output.

        Rows contain relative input offsets, encoded sizes, decoded sizes and
        relative output offsets. The admitted host arena must stay immutable
        until decoding completes. Size rows and DE input pointers are uploaded now;
        ``bind_outputs`` fills output pointers and CUDA input pointers while paused.
        """
        if host_input.device.type != "cpu" or host_input.dtype != torch.uint8 or not host_input.is_contiguous():
            raise ValueError("nvCOMP input must be a contiguous host arena byte view")
        if stream.device != self.device:
            raise ValueError("Decoder stream/device mismatch")
        input_base = host_input.data_ptr()
        geometry, bounds, remainders = self._frame_geometry(
            table, counts, input_base, host_input.numel(), direct_counts=direct_counts
        )
        pin = self.device.type == "cuda"
        with torch.cuda.device(self.device), torch.cuda.stream(stream):
            workspace = self._allocate_workspace(geometry, stream.cuda_stream)
            host = (
                alloc_pinned(table.shape)
                if pin and alloc_pinned is not None
                else torch.empty(table.shape, dtype=torch.int64, device="cpu", pin_memory=pin)
            )
            host_rows = host.numpy()
            if self.hardware:
                np.add(table[0], input_base, out=host_rows[0])
            host_rows[1:3] = table[1:3]
            metadata = self.empty(host.shape, torch.int64)
            if metadata.numel():
                first = 0 if self.hardware else 1
                metadata[first:3].copy_(host[first:3], non_blocking=pin)
        return PreparedDecodePlan(
            self,
            counts=counts,
            host_input=host_input,
            workspace=workspace,
            host_metadata=host,
            metadata=metadata,
            stream=stream,
            output_offsets=table[3].copy(),
            output_bounds=bounds,
            output_remainders=remainders,
            input_frames=table[:2],
            direct_counts=direct_counts,
            alloc_gather_pinned=alloc_gather_pinned,
        )


def decoder_cache_key(inner_codec: str, frame_bytes: int = FRAME_BYTES):
    """Cache key for a receiver decoder instance."""
    del frame_bytes
    return inner_codec


def create_decoder(device, inner_codec: str, frame_bytes: int = FRAME_BYTES):
    """Instantiate the receiver's decoder for ``inner_codec``."""
    del frame_bytes
    return NvcompDecoder(device, inner_codec)


_EMPTY_I64 = np.empty(0, dtype=np.int64)
_EMPTY_SPANS = (_EMPTY_I64, _EMPTY_I64, _EMPTY_I64)


def _pack_inputs_arrays(inputs, sizes, alignment):
    """Merge adjacent frames into bounded H2D spans, returning NumPy span arrays without Python tuples."""
    n = len(inputs)
    if not n:
        return _EMPTY_I64, _EMPTY_SPANS, 0
    alignment = max(16, alignment)  # Publication frames carry 16-byte padding.
    if n > 1 and np.any(inputs[1:] < inputs[:-1]):
        order = np.argsort(inputs)
        starts = inputs[order]
        ends = np.maximum.accumulate(starts + sizes[order])
    else:
        order = None
        starts = inputs
        ends = np.maximum.accumulate(starts + sizes)
    boundaries = np.r_[True, starts[1:] > ends[:-1] + alignment - 1]
    first = np.flatnonzero(boundaries)
    last = np.r_[first[1:] - 1, n - 1]
    span_srcs = starts[first]
    lengths = ends[last] - span_srcs
    padded = (lengths + alignment - 1) // alignment * alignment
    destinations = np.r_[0, np.cumsum(padded[:-1])]
    groups = np.cumsum(boundaries) - 1
    packed = starts - span_srcs[groups] + destinations[groups]
    if order is None:
        offsets = packed
    else:
        offsets = np.empty_like(inputs)
        offsets[order] = packed
    return offsets, (span_srcs, destinations, lengths), int(destinations[-1] + lengths[-1])


def _pack_inputs(inputs, sizes, alignment):
    """Merge adjacent frames into bounded H2D spans, retaining frame alignment."""
    offsets, (span_srcs, destinations, lengths), capacity = _pack_inputs_arrays(inputs, sizes, alignment)
    if not len(lengths):
        return offsets, (), 0
    ranges = tuple(
        (int(source), int(destination), int(length))
        for source, destination, length in zip(
            span_srcs.tolist(), destinations.tolist(), lengths.tolist(), strict=True
        )
    )
    return offsets, ranges, capacity


def _pack_inputs_batches(inputs, sizes, counts, alignment):
    """Vectorized fast path over all batches, returning NumPy ``(srcs, dsts, lens)`` tuples per batch."""
    n = len(inputs)
    n_batches = len(counts)
    all_offsets = np.empty(n, dtype=np.int64)
    spans_per_batch = [_EMPTY_SPANS] * n_batches
    capacities = [0] * n_batches
    if not n:
        return all_offsets, spans_per_batch, capacities
    align = max(16, alignment)
    counts_arr = np.asarray(counts, dtype=np.int64)
    ends = np.cumsum(counts_arr)
    starts = ends - counts_arr
    nonempty = np.flatnonzero(counts_arr > 0)
    ne_starts = starts[nonempty]
    ne_ends = ends[nonempty]
    ne_counts = counts_arr[nonempty]

    # Identify batches that are either unsorted or have >1 coalesced H2D span.
    fallback = set()
    if n > 1:
        prev_end = inputs[:-1] + sizes[:-1]
        bad = (inputs[1:] < prev_end) | (inputs[1:] > prev_end + (align - 1))
        if len(nonempty) > 1:
            bad[ne_ends[:-1] - 1] = False
        bad_pos = np.flatnonzero(bad)
        if bad_pos.size:
            bad_batch_idx = np.searchsorted(ne_ends, bad_pos, side="right")
            fallback.update(nonempty[bad_batch_idx].tolist())

    zero_one = np.zeros(1, dtype=np.int64)
    if not fallback:
        batch_starts = np.repeat(inputs[ne_starts], ne_counts)
        np.subtract(inputs, batch_starts, out=all_offsets)
        last_idx = ne_ends - 1
        span_starts = inputs[ne_starts]
        span_lengths = inputs[last_idx] + sizes[last_idx] - span_starts
        for pos, idx in enumerate(nonempty.tolist()):
            length = int(span_lengths[pos])
            spans_per_batch[idx] = (span_starts[pos : pos + 1], zero_one, span_lengths[pos : pos + 1])
            capacities[idx] = length
        return all_offsets, spans_per_batch, capacities

    for idx, start, end in zip(nonempty.tolist(), ne_starts.tolist(), ne_ends.tolist(), strict=True):
        if idx in fallback:
            in_off, spans, cap = _pack_inputs_arrays(inputs[start:end], sizes[start:end], align)
            all_offsets[start:end] = in_off
            spans_per_batch[idx] = spans
            capacities[idx] = cap
        else:
            s0 = int(inputs[start])
            np.subtract(inputs[start:end], s0, out=all_offsets[start:end])
            length = int(inputs[end - 1] + sizes[end - 1]) - s0
            spans_per_batch[idx] = (
                np.array([s0], dtype=np.int64),
                zero_one,
                np.array([length], dtype=np.int64),
            )
            capacities[idx] = length
    return all_offsets, spans_per_batch, capacities


class PreparedDecodePlan:
    """Publication metadata and output leases, bound only while paused."""

    def __init__(
        self,
        decoder,
        counts,
        host_input,
        workspace,
        host_metadata,
        metadata,
        stream,
        output_offsets,
        output_bounds,
        output_remainders,
        input_frames=None,
        direct_counts=None,
        alloc_gather_pinned=None,
    ):
        self.decoder, self.stream = decoder, stream
        self.workspace = workspace
        self.host_metadata, self.metadata = host_metadata, metadata
        self.output_bounds, self.output_remainders = output_bounds, output_remainders
        # Every batch retains this same list. Binding fills it only after all
        # output checks pass; dropping the plan alone cannot free in-flight slots.
        self.decoded_slots = []
        self.input_slots = []
        self.input_bytes = self.input_capacity_bytes = 0
        self.input_bounds = [0, 0]
        self.gather_metadata_bytes = 0
        self._gather_spans_host = self._gather_spans_gpu = None
        self.batches = []
        self._all_output_offsets = output_offsets
        self._batch_slices = []
        temporary = workspace.temporary
        temp_ptr, temp_bytes = temporary.data_ptr(), temporary.numel()
        decoded_slot_count = decoder.decoded_slot_count
        meta_ptrs = (
            metadata[0].data_ptr(),
            metadata[1].data_ptr(),
            metadata[2].data_ptr(),
            metadata[3].data_ptr(),
        )
        stat_ptrs = tuple(workspace.statuses[s].data_ptr() for s in range(decoded_slot_count))
        actual_ptrs = tuple(workspace.actual_sizes[s].data_ptr() for s in range(decoded_slot_count))
        cuda_stream = stream.cuda_stream
        options = decoder._options
        host_row3_np = host_metadata[3].numpy()

        if not decoder.hardware:
            all_input_offsets, spans_per_batch, capacities = _pack_inputs_batches(
                input_frames[0], input_frames[1], counts, decoder.alignments.input
            )
            self._all_input_offsets = all_input_offsets
        else:
            self._all_input_offsets = None
            spans_per_batch = None
            capacities = None

        can_gather = (
            not decoder.hardware
            and decoder.device.type == "cuda"
            and decoder.device.index is not None
            and host_input.numel() > 0
            and host_input.is_pinned()
        )
        can_batch_dma = can_gather and batch_memcpy_h2d_available()
        host_base = host_input.data_ptr()
        gather_srcs, gather_dsts, gather_lens = [], [], []
        gather_batch_spans = []
        gather_cursor = 0
        offset = 0
        for index, count in enumerate(counts):
            input_slot = index % 2
            decoded_slot = index % decoded_slot_count
            end = offset + count
            direct = direct_counts[index] if direct_counts is not None else 0
            fallback = count - direct
            self._batch_slices.append((offset, end))
            statuses = workspace.statuses[decoded_slot, :count]
            actual_sizes = workspace.actual_sizes[decoded_slot, :count]
            expected_sizes = metadata[2, offset:end]
            byte_off = offset * 8
            arguments = (
                meta_ptrs[0] + byte_off if fallback else metadata[0, offset:offset].data_ptr(),
                meta_ptrs[1] + byte_off if fallback else metadata[1, offset:offset].data_ptr(),
                meta_ptrs[2] + byte_off if fallback else expected_sizes[:0].data_ptr(),
                actual_ptrs[decoded_slot] if fallback else actual_sizes[:0].data_ptr(),
                fallback,
                temp_ptr,
                temp_bytes,
                meta_ptrs[3] + byte_off if fallback else metadata[3, offset:offset].data_ptr(),
                options,
                stat_ptrs[decoded_slot] if fallback else statuses[:0].data_ptr(),
                cuda_stream,
            )
            if direct:
                direct_byte_off = (offset + fallback) * 8
                validate_arguments = (
                    meta_ptrs[0] + direct_byte_off,
                    meta_ptrs[1] + direct_byte_off,
                    meta_ptrs[2] + direct_byte_off,
                    actual_ptrs[decoded_slot] + fallback * 8,
                    direct,
                    stat_ptrs[decoded_slot] + fallback * 4,
                    cuda_stream,
                )
                direct_inputs = (
                    meta_ptrs[0] + direct_byte_off,
                    meta_ptrs[1] + direct_byte_off,
                )
            else:
                validate_arguments = direct_inputs = None
            gather_span = None
            batch_src_ptrs = batch_dst_offs = batch_dst_ptrs = batch_sizes = None
            if not decoder.hardware:
                input_offsets = self._all_input_offsets[offset:end]
                copy_spans = spans_per_batch[index]
                s_arr, d_arr, l_arr = copy_spans
                cap = capacities[index]
                if cap > self.input_bounds[input_slot]:
                    self.input_bounds[input_slot] = cap
                n_spans = len(l_arr)
                span_bytes = int(l_arr.sum()) if n_spans else 0
                self.input_bytes += span_bytes
                if can_gather and n_spans > _GATHER_MIN_RANGES:
                    if (
                        can_batch_dma
                        and n_spans <= BATCH_MEMCPY_MAX_SPANS
                        and span_bytes >= BATCH_MEMCPY_MIN_MEAN_SPAN_BYTES * n_spans
                    ):
                        # Hardware Copy Engine BatchDMA for large, bounded-count spans (0 SM usage).
                        batch_src_ptrs = np.ascontiguousarray(s_arr + host_base, dtype=np.uint64)
                        batch_dst_offs = np.ascontiguousarray(d_arr, dtype=np.uint64)
                        batch_dst_ptrs = np.empty(n_spans, dtype=np.uint64)
                        batch_sizes = np.ascontiguousarray(l_arr, dtype=np.uint64)
                    else:
                        s_sp, d_sp, l_sp = split_copy_spans(s_arr, d_arr, l_arr)
                        gather_srcs.append(s_sp)
                        gather_dsts.append(d_sp)
                        gather_lens.append(l_sp)
                        gather_span = (gather_cursor, len(l_sp))
                        gather_cursor += len(l_sp)
                    host_copy_slices = ()
                else:
                    host_copy_slices = tuple(
                        (destination, length, host_input[source : source + length])
                        for source, destination, length in zip(
                            s_arr.tolist(), d_arr.tolist(), l_arr.tolist(), strict=True
                        )
                    )
            else:
                input_offsets, copy_spans, host_copy_slices = None, _EMPTY_SPANS, ()
            gather_batch_spans.append(gather_span)
            self.batches.append(
                PreparedDecode(
                    decoder=decoder,
                    host_input=host_input,
                    decoded_slots=self.decoded_slots,
                    workspace=workspace,
                    host_metadata=host_metadata[:, offset:end],
                    metadata=metadata[:, offset:end],
                    stream=stream,
                    statuses=statuses,
                    actual_sizes=actual_sizes,
                    expected_sizes=expected_sizes,
                    _arguments=arguments,
                    output_offsets=output_offsets[offset:end],
                    output_pointers=host_row3_np[offset:end],
                    input_slots=self.input_slots,
                    input_offsets=input_offsets,
                    _copy_spans=copy_spans,
                    input_copies=[],
                    _host_copy_slices=host_copy_slices,
                    fallback_count=fallback,
                    direct_count=direct,
                    _validate_arguments=validate_arguments,
                    _direct_inputs=direct_inputs,
                    _gather_host_ptr=host_base,
                    _batch_src_ptrs=batch_src_ptrs,
                    _batch_dst_offs=batch_dst_offs,
                    _batch_dst_ptrs=batch_dst_ptrs,
                    _batch_sizes=batch_sizes,
                )
            )
            offset = end
        # Always prewarm the gather kernel on the first nonempty compressed step whenever pinned
        # host gather is possible, preventing a late Triton JIT spike on a subsequent warm step.
        if can_gather and decoder._gather_kernel is None:
            decoder._gather_kernel = compiled_gather_h2d(decoder.device.index)
        if gather_cursor:
            self._prepare_gather_spans(
                decoder, stream, gather_srcs, gather_dsts, gather_lens, gather_batch_spans, alloc_gather_pinned
            )
        self.record_stream(stream)

    def _prepare_gather_spans(self, decoder, stream, srcs, dsts, lens, batch_spans, alloc_pinned=None):
        """Upload one packed (src, dst, len) span table for batched Triton H2D gather."""
        with torch.cuda.device(decoder.device), torch.cuda.stream(stream):
            staged, device_spans = stage_span_table(
                np.concatenate(srcs),
                np.concatenate(dsts),
                np.concatenate(lens),
                decoder.device,
                alloc_pinned=alloc_pinned,
            )
        self._gather_spans_host = staged
        self._gather_spans_gpu = device_spans
        self.gather_metadata_bytes = device_spans.nbytes
        span_ptrs = (
            device_spans[0].data_ptr(),
            device_spans[1].data_ptr(),
            device_spans[2].data_ptr(),
        )
        for batch, span in zip(self.batches, batch_spans, strict=True):
            if span is not None:
                start, span_count = span
                byte_off = start * 8
                batch._gather_ptrs = (
                    span_ptrs[0] + byte_off,
                    span_ptrs[1] + byte_off,
                    span_ptrs[2] + byte_off,
                )
                batch._gather_count = span_count

    def record_stream(self, stream):
        """Register every consumer before it can enqueue storage readers."""
        if stream.device != self.decoder.device:
            raise ValueError("Decoder consumer stream/device mismatch")
        for tensor in (
            self.metadata,
            self.workspace.temporary,
            self.workspace.actual_sizes,
            self.workspace.statuses,
            *self.decoded_slots,
            *self.input_slots,
        ):
            self.decoder._record_stream(tensor, stream)
        if self._gather_spans_gpu is not None:
            self.decoder._record_stream(self._gather_spans_gpu, stream)

    @profiling.annotate("gpu_delta.pause.bind_decoder_outputs")
    def bind_outputs(self, decoded_slots: Sequence[torch.Tensor]) -> list[PreparedDecode]:
        """Bind paused allocations: output row 3 and CUDA input row 0.

        Slot bounds and relative pointer alignment were computed during prepare.
        The caller waits for prior apply readers before reusing each output and
        its status/actual-size row. Scratch is reused on the selected decode stream.
        """
        expected_slots = self.decoder.decoded_slot_count
        if len(decoded_slots) != expected_slots:
            raise ValueError("Decoded output count differs from prepared slots")
        for tensor in decoded_slots:
            if tensor.device != self.decoder.device or tensor.dtype != torch.uint8 or not tensor.is_contiguous():
                raise ValueError("nvCOMP outputs must be contiguous bytes on the decoder device")
        bases = [tensor.data_ptr() for tensor in decoded_slots]
        capacities = [tensor.numel() for tensor in decoded_slots]
        if (
            expected_slots == 2
            and capacities[0]
            and capacities[1]
            and bases[0] < bases[1] + capacities[1]
            and bases[1] < bases[0] + capacities[0]
        ):
            raise ValueError("Decoded output slots must not overlap")
        for base, capacity, bound, remainder in zip(
            bases, capacities, self.output_bounds, self.output_remainders, strict=False
        ):
            if capacity < bound:
                raise ValueError("Out-of-bounds decoded frame")
            if remainder is not None and (base + remainder) % self.decoder.alignments.output:
                raise ValueError("Misaligned decoded frame")
        for tensor in decoded_slots:
            self.decoder._record_stream(tensor, self.stream)
        with torch.cuda.device(self.decoder.device), torch.cuda.stream(self.stream):
            has_frames = bool(self.metadata.numel())
            if not self.decoder.hardware:
                self.input_slots[:] = [self.decoder.empty(size, torch.uint8) for size in self.input_bounds]
                self.input_capacity_bytes = sum(self.input_bounds)
                in_bases = (self.input_slots[0].data_ptr(), self.input_slots[1].data_ptr())
                if has_frames:
                    host_row0 = self.host_metadata[0].numpy()
                    in_off = self._all_input_offsets
                    for index, (start, end) in enumerate(self._batch_slices):
                        if start != end:
                            np.add(in_off[start:end], in_bases[index & 1], out=host_row0[start:end])
                    self.metadata[0].copy_(self.host_metadata[0], non_blocking=True)
                for index, batch in enumerate(self.batches):
                    slot = self.input_slots[index & 1]
                    slot_ptr = in_bases[index & 1]
                    if batch._batch_sizes is not None:
                        batch._batch_dst_slot = slot
                        np.add(batch._batch_dst_offs, np.uint64(slot_ptr), out=batch._batch_dst_ptrs)
                        batch.input_copies.clear()
                    elif batch._gather_count:
                        batch._gather_dst_slot = slot
                        batch._gather_dst_ptr = slot_ptr
                        batch.input_copies.clear()
                    else:
                        batch._gather_dst_slot = None
                        batch._gather_dst_ptr = 0
                        batch._batch_dst_slot = None
                        batch.input_copies[:] = [
                            (slot[destination : destination + length], host_slice)
                            for destination, length, host_slice in batch._host_copy_slices
                        ]
            if has_frames and any(self.output_bounds):
                host_row3 = self.host_metadata[3].numpy()
                if expected_slots == 1:
                    np.add(self._all_output_offsets, bases[0], out=host_row3)
                else:
                    out_off = self._all_output_offsets
                    for index, (start, end) in enumerate(self._batch_slices):
                        if start != end:
                            np.add(out_off[start:end], bases[index & 1], out=host_row3[start:end])
                self.metadata[3].copy_(self.host_metadata[3], non_blocking=True)
        self.decoded_slots[:] = decoded_slots
        return self.batches


@dataclass(kw_only=True)
class PreparedDecode:
    decoder: NvcompDecoder
    host_input: torch.Tensor
    decoded_slots: list[torch.Tensor]
    workspace: DecodeWorkspace
    host_metadata: torch.Tensor
    metadata: torch.Tensor
    stream: torch.cuda.Stream
    statuses: torch.Tensor
    actual_sizes: torch.Tensor
    expected_sizes: torch.Tensor
    _arguments: tuple
    output_offsets: np.ndarray
    output_pointers: np.ndarray
    input_slots: list[torch.Tensor]
    input_offsets: np.ndarray | None
    _copy_spans: tuple[np.ndarray, np.ndarray, np.ndarray]
    input_copies: list
    _host_copy_slices: tuple = ()
    fallback_count: int = 0
    direct_count: int = 0
    _validate_arguments: tuple | None = None
    _direct_inputs: tuple | None = None
    _gather_host_ptr: int = 0
    _gather_dst_ptr: int = 0
    _gather_dst_slot: torch.Tensor | None = None
    _gather_ptrs: tuple[int, int, int] | None = None
    _gather_count: int = 0
    _batch_src_ptrs: np.ndarray | None = None
    _batch_dst_offs: np.ndarray | None = None
    _batch_dst_ptrs: np.ndarray | None = None
    _batch_sizes: np.ndarray | None = None
    _batch_dst_slot: torch.Tensor | None = None

    @property
    def copy_ranges(self) -> tuple:
        s_arr, d_arr, l_arr = self._copy_spans
        if not len(l_arr):
            return ()
        return tuple(
            (int(s), int(d), int(length))
            for s, d, length in zip(s_arr.tolist(), d_arr.tolist(), l_arr.tolist(), strict=True)
        )

    @profiling.annotate("gpu_delta.pause.h2d_input")
    def copy_input(self, stream) -> None:
        if self._batch_sizes is not None:
            self.decoder._record_stream(self._batch_dst_slot, stream)
            batch_memcpy_h2d_async(
                self._batch_dst_ptrs,
                self._batch_src_ptrs,
                self._batch_sizes,
                self.decoder.device.index,
                stream,
            )
            return
        if self._gather_count:
            self.decoder._record_stream(self._gather_dst_slot, stream)
            grid_ctas = min(self._gather_count, GATHER_MAX_CTAS)
            self.decoder._gather_kernel[(grid_ctas, 1, 1)](
                self._gather_host_ptr,
                self._gather_dst_ptr,
                *self._gather_ptrs,
                self._gather_count,
                stream=stream.cuda_stream,
            )
            return
        if not self.input_copies:
            return
        self.decoder._record_stream(self.input_copies[0][0], stream)
        with torch.cuda.stream(stream):
            for destination, source in self.input_copies:
                destination.copy_(source, non_blocking=True)

    @profiling.annotate("gpu_delta.pause.nvcomp_enqueue")
    def enqueue(self) -> None:
        """Launch only; caller checks statuses/sizes on device before applying weights.

        This object and all storage must outlive the submitted work. There is no
        explicit synchronization here; nvCOMP Bitcomp may synchronize internally
        to inspect headers. The receiver queues the next H2D transfer first.
        The session owns the final fence and calling-stream context. Foreign
        allocation finalizers also fence their recorded consumers before freeing.
        """
        if self.fallback_count:
            self.decoder._check(self.decoder._decode(*self._arguments))
        if self.direct_count:
            self.decoder._validate(*self._validate_arguments)

    @profiling.annotate("gpu_delta.pause.direct_apply")
    def direct_apply(self, direct_jobs: torch.Tensor, descriptors: torch.Tensor, error: torch.Tensor) -> None:
        """Apply validated direct-mode frames into live weights behind the sticky error gate."""
        njobs = direct_jobs.shape[1]
        if not njobs:
            return
        self.decoder._scatter(
            *self._direct_inputs,
            direct_jobs[0].data_ptr(),
            direct_jobs[1].data_ptr(),
            direct_jobs[2].data_ptr(),
            direct_jobs[3].data_ptr(),
            descriptors.data_ptr(),
            error.data_ptr(),
            njobs,
            self.stream.cuda_stream,
        )
