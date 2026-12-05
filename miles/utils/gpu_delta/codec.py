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
from miles.utils.gpu_delta.publication import MAX_FRAME_BYTES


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

    def _frame_geometry(self, table, counts, input_base, input_bytes):
        """Validate numeric rows and derive workspace/output bounds in one pass."""
        if table.dtype != np.int64 or table.shape != (4, sum(counts)) or not table.flags.c_contiguous:
            raise ValueError("Expected contiguous int64(4,N) frame metadata")
        if not 0 <= input_base <= _INT64_MAX - input_bytes:
            raise ValueError("Input pointer arithmetic exceeds signed metadata")
        slots = self.decoded_slot_count
        bounds, remainders, geometry = [0] * slots, [None] * slots, []
        maximum = self.maximum_chunk_bytes
        decoded_limit = min(MAX_FRAME_BYTES, maximum)
        in_align = self.alignments.input
        out_align = self.alignments.output
        offset = 0
        for index, count in enumerate(counts):
            inputs, encoded, decoded, outputs = table[:, offset : offset + count]
            offset += count
            slot = index % slots
            if not count:
                geometry.append((0, 0, 0))
                continue
            # HARDWARE does not check oversized buffers. Check actual lengths,
            # not the compressor's worst-case allocation: compressible 4 MiB
            # frames can fit the device limit.
            decoded_max = int(decoded.max())
            if (
                int(decoded.min()) <= 0
                or decoded_max > decoded_limit
                or int(encoded.min()) <= 0
                or int(encoded.max()) > maximum
            ):
                raise ValueError(
                    "GPU-delta frames require positive lengths, <=4 MiB "
                    f"output and both lengths <= device limit {maximum}"
                )
            if int(inputs.min()) < 0 or np.any(inputs > input_bytes - encoded):
                raise ValueError("Encoded frame outside input allocation")
            if int(outputs.min()) < 0 or np.any(outputs > _INT64_MAX - decoded):
                raise ValueError("Output arithmetic exceeds signed metadata")
            if count > 1 and np.any(outputs[1:] < outputs[:-1] + decoded[:-1]):
                raise ValueError("Overlapping or unordered decoded frames")
            if in_align > 1 and np.any((inputs + input_base) % in_align):
                raise ValueError("Misaligned encoded frame")
            if out_align > 1:
                remainder = outputs % out_align
                first = int(remainder[0])
                if np.any(remainder != first) or remainders[slot] not in (None, first):
                    raise ValueError("Misaligned decoded frame")
            else:
                first = 0
            remainders[slot] = first
            bounds[slot] = max(bounds[slot], int(outputs[-1] + decoded[-1]))
            if count > _INT64_MAX // decoded_max:
                raise ValueError("Decoded geometry sum exceeds signed metadata")
            geometry.append((count, decoded_max, int(decoded.sum())))
        return geometry, bounds, remainders

    @profiling.annotate("gpu_delta.prepare.decoder_metadata")
    def prepare_batches(
        self,
        table: np.ndarray,
        counts: Sequence[int],
        host_input: torch.Tensor,
        stream: torch.cuda.Stream,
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
        geometry, bounds, remainders = self._frame_geometry(table, counts, input_base, host_input.numel())
        with torch.cuda.device(self.device), torch.cuda.stream(stream):
            workspace = self._allocate_workspace(geometry, stream.cuda_stream)
            host = torch.empty(table.shape, dtype=torch.int64, device="cpu", pin_memory=True)
            host_rows = host.numpy()
            if self.hardware:
                np.add(table[0], input_base, out=host_rows[0])
            host_rows[1:3] = table[1:3]
            metadata = self.empty(host.shape, torch.int64)
            if metadata.numel():
                first = 0 if self.hardware else 1
                metadata[first:3].copy_(host[first:3], non_blocking=True)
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
        )


def _pack_inputs(inputs, sizes, alignment):
    """Merge adjacent frames into bounded H2D spans, retaining frame alignment."""
    n = len(inputs)
    if not n:
        return np.empty(0, dtype=np.int64), (), 0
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
    lengths = ends[last] - starts[first]
    padded = (lengths + alignment - 1) // alignment * alignment
    destinations = np.r_[0, np.cumsum(padded[:-1])]
    groups = np.cumsum(boundaries) - 1
    packed = starts - starts[first][groups] + destinations[groups]
    if order is None:
        offsets = packed
    else:
        offsets = np.empty_like(inputs)
        offsets[order] = packed
    ranges = tuple(
        (int(source), int(destination), int(length))
        for source, destination, length in zip(
            starts[first].tolist(), destinations.tolist(), lengths.tolist(), strict=False
        )
    )
    return offsets, ranges, int(destinations[-1] + lengths[-1])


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
        self.batches = []
        self._all_output_offsets = output_offsets
        self._all_input_offsets = None if decoder.hardware else np.empty(len(output_offsets), dtype=np.int64)
        self._odd_frame_mask = np.zeros(len(output_offsets), dtype=bool)
        temporary = workspace.temporary
        decoded_slot_count = decoder.decoded_slot_count
        offset = 0
        for index, count in enumerate(counts):
            input_slot = index % 2
            decoded_slot = index % decoded_slot_count
            end = offset + count
            if input_slot:
                self._odd_frame_mask[offset:end] = True
            rows = metadata[:, offset:end]
            host_rows = host_metadata[:, offset:end]
            statuses = workspace.statuses[decoded_slot, :count]
            actual_sizes = workspace.actual_sizes[decoded_slot, :count]
            expected_sizes = rows[2]
            arguments = (
                rows[0].data_ptr(),
                rows[1].data_ptr(),
                expected_sizes.data_ptr(),
                actual_sizes.data_ptr(),
                count,
                temporary.data_ptr(),
                temporary.numel(),
                rows[3].data_ptr(),
                decoder._options,
                statuses.data_ptr(),
                stream.cuda_stream,
            )
            if not decoder.hardware:
                inputs, sizes = input_frames[:, offset:end]
                input_offsets, copy_ranges, capacity = _pack_inputs(inputs, sizes, decoder.alignments.input)
                self._all_input_offsets[offset:end] = input_offsets
                self.input_bounds[input_slot] = max(self.input_bounds[input_slot], capacity)
                self.input_bytes += sum(length for _, _, length in copy_ranges)
            else:
                input_offsets, copy_ranges = None, ()
            self.batches.append(
                PreparedDecode(
                    decoder=decoder,
                    host_input=host_input,
                    decoded_slots=self.decoded_slots,
                    workspace=workspace,
                    host_metadata=host_rows,
                    metadata=rows,
                    stream=stream,
                    statuses=statuses,
                    actual_sizes=actual_sizes,
                    expected_sizes=expected_sizes,
                    _arguments=arguments,
                    output_offsets=output_offsets[offset:end],
                    output_pointers=host_rows[3].numpy(),
                    input_slots=self.input_slots,
                    input_offsets=input_offsets,
                    copy_ranges=copy_ranges,
                    input_copies=[],
                )
            )
            offset = end
        self.record_stream(stream)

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
                    input_base_vec = np.where(self._odd_frame_mask, in_bases[1], in_bases[0])
                    np.add(self._all_input_offsets, input_base_vec, out=self.host_metadata[0].numpy())
                    self.metadata[0].copy_(self.host_metadata[0], non_blocking=True)
                for index, batch in enumerate(self.batches):
                    slot = self.input_slots[index % 2]
                    host_input = batch.host_input
                    batch.input_copies[:] = [
                        (
                            slot[destination : destination + length],
                            host_input[source : source + length],
                        )
                        for source, destination, length in batch.copy_ranges
                    ]
            if has_frames:
                if expected_slots == 1:
                    np.add(self._all_output_offsets, bases[0], out=self.host_metadata[3].numpy())
                else:
                    output_base_vec = np.where(self._odd_frame_mask, bases[1], bases[0])
                    np.add(self._all_output_offsets, output_base_vec, out=self.host_metadata[3].numpy())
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
    copy_ranges: tuple
    input_copies: list

    @profiling.annotate("gpu_delta.pause.h2d_input")
    def copy_input(self, stream) -> None:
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
        if not self.statuses.numel():
            return
        self.decoder._check(self.decoder._decode(*self._arguments))
