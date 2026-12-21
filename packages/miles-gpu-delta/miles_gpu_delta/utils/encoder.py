"""CUDA-only cross-tensor XOR/compression from immutable canonical byte snapshots.

One owner uploads pinned baselines and reuses current GPU tensors when available.
Owner-wide finalization optionally adds Zstd and returns one pinned wire slab.
The encoder does not hash or copy canonical weights back to the CPU.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
import triton
import triton.language as tl

from miles_gpu_delta.utils.gap import GapCompressor
from miles_gpu_delta.utils.memory import PinnedHostSlab
from miles_gpu_delta.utils.nvcomp import NvcompCompressor
from miles_gpu_delta.utils.publication import (
    CODECS,
    FRAME_BYTES,
    PublicationWriter,
    validate_frame_bytes,
    write_encoded_batch,
)
from miles_gpu_delta.utils.transfer import (
    GATHER_MAX_CTAS,
    PinnedByteBuffer,
    PinnedInt64Buffer,
    batch_memcpy_h2d_async,
    compiled_gather_h2d,
    compiled_pack_gpu,
    split_copy_spans,
    stage_span_table,
    use_batch_memcpy_h2d,
)

_PACK_KERNEL_MIN_SLICES = 16
_H2D_GATHER_MIN_SPANS = 8
_XOR_TILE_BYTES = 1 << 16
_XOR_BLOCK = 4096


def _create_inner_compressor(inner_codec: str, device: torch.device, frame_bytes: int):
    """Instantiate the inner-frame compressor for ``inner_codec``."""
    if inner_codec == "gap":
        return GapCompressor(device, frame_bytes=frame_bytes)
    return NvcompCompressor(inner_codec, device)


# Batch cardinality is runtime data, not a new compilation per batch shape.
@triton.jit(do_not_specialize=["nframes"])
def _xor_count_kernel(
    parameters, counts, last_positions, nframes, RECORD_LAST: tl.constexpr, TILE: tl.constexpr, BLOCK: tl.constexpr
):
    frame = tl.program_id(0)
    tile = tl.program_id(1)
    previous = tl.load(parameters + frame).to(tl.pointer_type(tl.uint8))
    current = tl.load(parameters + nframes + frame).to(tl.pointer_type(tl.uint8))
    length = tl.load(parameters + 2 * nframes + frame)
    lanes = tl.arange(0, BLOCK)
    changed = tl.zeros((BLOCK,), dtype=tl.int32)
    last = tl.full((), -1, tl.int32)
    for base in range(tile * TILE, tl.minimum((tile + 1) * TILE, length), BLOCK):
        offset = base + lanes
        valid = offset < length
        delta = tl.load(previous + offset, valid, other=0) ^ tl.load(current + offset, valid, other=0)
        tl.store(previous + offset, delta, valid)
        # Invalid lanes load 0 ^ 0 == 0, so (delta != 0) already excludes out-of-bounds lanes.
        is_nz = delta != 0
        changed += is_nz.to(tl.int32)
        if RECORD_LAST:
            last = tl.maximum(last, tl.max(tl.where(is_nz, offset.to(tl.int32), -1), axis=0))
    slot = frame * tl.num_programs(1) + tile
    tl.store(counts + slot, tl.sum(changed, axis=0))
    if RECORD_LAST:
        tl.store(last_positions + slot, last)


@lru_cache(maxsize=None, typed=True)
def _compiled_xor_count(device_index: int, record_last: bool = False):
    """Precompile the XOR+count kernel once per (device, record_last) outside timed sync."""
    with torch.cuda.device(device_index):
        kernel = _xor_count_kernel.warmup(
            torch.int64,
            torch.int32,
            torch.int32,
            1,
            RECORD_LAST=record_last,
            TILE=_XOR_TILE_BYTES,
            BLOCK=_XOR_BLOCK,
            grid=(1, 1, 1),
            num_warps=4,
        )
        _ = kernel.run
        return kernel


def _validate_snapshots(tensors, device):
    for previous, current in tensors:
        for index, value in enumerate((previous, current)):
            if (
                value.dtype != torch.uint8
                or value.ndim != 1
                or not value.is_contiguous()
                or not (
                    (value.device.type == "cpu" and (not value.numel() or value.is_pinned()))
                    or (index == 1 and value.device == device)
                )
            ):
                raise ValueError("GPU batch encoding requires pinned CPU baselines and pinned CPU or device targets")
        if previous.numel() != current.numel():
            raise ValueError("GPU batch snapshots must have equal byte counts")


def _upload_snapshots(items, device, stream, keepalive_list, alloc_pinned=None):
    """Upload pinned spans together, keeping every device view 16-byte aligned."""
    result = [None] * len(items)
    spans = []
    for idx, tensor in enumerate(items):
        if tensor.device.type == "cuda":
            tensor.record_stream(stream)
            result[idx] = tensor
            continue
        nbytes = tensor.numel()
        if not nbytes:
            result[idx] = torch.empty(0, dtype=torch.uint8, device=device)
            continue
        # Coalesce adjacent (or 16-byte padded) views of one pinned storage when
        # the next member starts at a 16-byte-aligned offset in the uploaded slab.
        ptr = tensor.data_ptr()
        storage = tensor.untyped_storage().data_ptr()
        if spans:
            last_storage, base, length, members = spans[-1]
            gap = ptr - (base + length)
            if storage == last_storage and 0 <= gap < 16 and (length + gap) % 16 == 0:
                offset = length + gap
                members.append((idx, offset, nbytes))
                spans[-1] = (storage, base, offset + nbytes, members)
                continue
        spans.append((storage, ptr, nbytes, [(idx, 0, nbytes)]))

    if len(spans) <= _H2D_GATHER_MIN_SPANS:
        for _, _, total_len, members in spans:
            first = members[0][0]
            if len(members) == 1:
                result[first] = items[first].to(device, non_blocking=True)
            else:
                slab = items[first].as_strided((total_len,), (1,))
                keepalive_list.append(slab)
                uploaded = slab.to(device, non_blocking=True)
                for idx, offset, nbytes in members:
                    result[idx] = uploaded[offset : offset + nbytes]
        return result

    # Gather disjoint spans in one batch copy or Triton launch.
    raw_srcs, raw_dsts, raw_lens = [], [], []
    total = 0
    for _, base_ptr, total_len, _ in spans:
        dst_start = (total + 15) // 16 * 16
        raw_srcs.append(base_ptr)
        raw_dsts.append(dst_start)
        raw_lens.append(total_len)
        total = dst_start + total_len

    gpu_buf = torch.empty(total, dtype=torch.uint8, device=device)
    if use_batch_memcpy_h2d(len(raw_lens), total):
        dst_ptrs = np.asarray(raw_dsts, dtype=np.uint64) + np.uint64(gpu_buf.data_ptr())
        src_ptrs = np.asarray(raw_srcs, dtype=np.uint64)
        sizes_arr = np.asarray(raw_lens, dtype=np.uint64)
        batch_memcpy_h2d_async(dst_ptrs, src_ptrs, sizes_arr, device.index, stream)
    else:
        s_arr, d_arr, l_arr = split_copy_spans(raw_srcs, raw_dsts, raw_lens)
        staged, dev_spans = stage_span_table(s_arr, d_arr, l_arr, device, alloc_pinned=alloc_pinned)
        keepalive_list.extend((staged, dev_spans))
        kernel = compiled_gather_h2d(device.index)
        grid_ctas = min(len(l_arr), GATHER_MAX_CTAS)
        kernel[(grid_ctas, 1, 1)](
            0,
            gpu_buf.data_ptr(),
            dev_spans[0].data_ptr(),
            dev_spans[1].data_ptr(),
            dev_spans[2].data_ptr(),
            len(l_arr),
            stream=stream.cuda_stream,
        )
    for dst, (_, _, _, members) in zip(raw_dsts, spans, strict=True):
        for idx, offset, nbytes in members:
            start = dst + offset
            result[idx] = gpu_buf[start : start + nbytes]
    return result


def _xor_frames_arrays(previous_gpu, current_gpu, frame_bytes, keepalive, alloc_pinned=None):
    """XOR and count frames directly from tensor pointers/lengths without ``.split()`` views."""
    old_ptrs, new_ptrs, lengths, owners = [], [], [], []
    max_len = 0
    for index, (previous, current) in enumerate(zip(previous_gpu, current_gpu, strict=True)):
        nbytes = previous.numel()
        if not nbytes:
            continue
        old_ptr = previous.data_ptr()
        new_ptr = current.data_ptr()
        if nbytes <= frame_bytes:
            old_ptrs.append(old_ptr)
            new_ptrs.append(new_ptr)
            lengths.append(nbytes)
            owners.append((index, 0))
            if nbytes > max_len:
                max_len = nbytes
        else:
            max_len = frame_bytes
            for offset in range(0, nbytes, frame_bytes):
                fl = frame_bytes if nbytes - offset >= frame_bytes else nbytes - offset
                old_ptrs.append(old_ptr + offset)
                new_ptrs.append(new_ptr + offset)
                lengths.append(fl)
                owners.append((index, offset))
    nframes = len(lengths)
    parameters = (
        alloc_pinned((3, nframes))
        if alloc_pinned is not None
        else torch.empty((3, nframes), dtype=torch.int64, device="cpu", pin_memory=True)
    )
    pnp = parameters.numpy()
    pnp[0] = old_ptrs
    pnp[1] = new_ptrs
    pnp[2] = lengths
    device = previous_gpu[0].device
    device_params = parameters.to(device, non_blocking=True)
    keepalive["host"] = parameters
    keepalive["device"] = device_params
    tiles = (max_len + _XOR_TILE_BYTES - 1) // _XOR_TILE_BYTES
    tile_counts = torch.empty((nframes, tiles), dtype=torch.int32, device=device)
    last_positions = torch.empty_like(tile_counts)
    kernel = _compiled_xor_count(device.index, True)
    kernel[(nframes, tiles, 1)](device_params, tile_counts, last_positions, nframes)
    counts = tile_counts.sum(dim=1, dtype=torch.int64)
    return owners, pnp[0].copy(), pnp[2].copy(), counts, tile_counts, last_positions


def _xor_frames(previous_gpu, current_gpu, frame_bytes, keepalive, alloc_pinned=None, record_last=False):
    frames, owners, current_ptrs = [], [], []
    for index, (previous, current) in enumerate(zip(previous_gpu, current_gpu, strict=True)):
        if not previous.numel():
            continue
        # Only the old scratch needs frame views for the compressor. The XOR
        # kernel reads the contiguous target directly from its byte addresses.
        ptr = current.data_ptr()
        if previous.numel() <= frame_bytes:
            frames.append(previous)
            owners.append((index, 0))
            current_ptrs.append(ptr)
        else:
            frames.extend(previous.split(frame_bytes))
            for offset in range(0, previous.numel(), frame_bytes):
                owners.append((index, offset))
                current_ptrs.append(ptr + offset)
    lengths = [frame.numel() for frame in frames]
    parameters = (
        alloc_pinned((3, len(frames)))
        if alloc_pinned is not None
        else torch.empty((3, len(frames)), dtype=torch.int64, device="cpu", pin_memory=True)
    )
    parameters.numpy()[:] = [
        [frame.data_ptr() for frame in frames],
        current_ptrs,
        lengths,
    ]
    keepalive["host"] = parameters
    device = previous_gpu[0].device
    keepalive["device"] = parameters.to(device, non_blocking=True)
    tiles = (max(lengths) + _XOR_TILE_BYTES - 1) // _XOR_TILE_BYTES
    tile_counts = torch.empty((len(frames), tiles), dtype=torch.int32, device=device)
    last_positions = torch.empty_like(tile_counts) if record_last else tile_counts
    # Mutate only uploaded old scratch. Parallel 64 KiB tiles reduce counts in
    # registers, avoiding a model-sized count buffer or another host fence.
    kernel = _compiled_xor_count(device.index, True) if record_last else _compiled_xor_count(device.index)
    kernel[(len(frames), tiles, 1)](keepalive["device"], tile_counts, last_positions, len(frames))
    counts = tile_counts.sum(dim=1, dtype=torch.int64)
    if record_last:
        return frames, owners, counts, tile_counts, last_positions
    return frames, owners, counts


def _select_payloads(tensors, frames, owners, batch, sizes, counts):
    descriptions, groups = [[] for _ in tensors], [[] for _ in tensors]
    changed = [0] * len(tensors)
    for (owner, offset), frame, output, size, count in zip(owners, frames, batch.outputs, sizes, counts, strict=True):
        # An unchanged frame is dropped whatever its inner output size (including 0-byte sparse outputs).
        if not 0 <= count <= frame.numel() or (count and not 0 < size <= output.numel()):
            raise RuntimeError("Inner codec output size or changed-byte count is outside the frame")
        changed[owner] += count
        if count == 0:
            continue
        groups[owner].append(output)
        descriptions[owner].append(
            {
                "decoded_offset": offset,
                "decoded_bytes": frame.numel(),
                "encoded_bytes": size,
            }
        )
    return descriptions, groups, changed


def _copy_payload_slab(packed, transfer, alloc_host=None):
    # Retain both slabs through the completion fence, including partial failure.
    transfer["device"] = packed
    if alloc_host is not None:
        transfer["host"] = alloc_host(packed.numel())
    else:
        slab = PinnedHostSlab(packed.numel(), device_index=packed.device.index, pin=True)
        transfer["slab"] = slab
        transfer["host"] = slab.tensor
    transfer["host"].copy_(packed, non_blocking=True)


def _tensor_metrics(tensors, batch_metrics):
    metrics = [
        dict(
            encode_wall_s=0.0,
            baseline_h2d_bytes=current.numel(),
            current_h2d_bytes=current.numel() if current.device.type == "cpu" else 0,
            baseline_d2h_bytes=0,
            encoded_d2h_bytes=0,
            metadata_wait_s=0.0,
            timing_scope="none",
        )
        for _, current in tensors
    ]
    if metrics:
        # Batch spans appear once, rather than being attributed to every tensor.
        metrics[0].update(
            batch_metrics,
            timing_scope="batch",
            batch_tensors=len(tensors),
            batch_canonical_bytes=sum(current.numel() for _, current in tensors),
        )
    return metrics


@dataclass(frozen=True)
class DeviceEncodedTensor:
    frames: list[dict]
    payload: torch.Tensor | None
    changed: int
    metrics: dict


def _pack_spans_gpu(src_ptrs, dst_offs, lens, total, stream, keepalive, alloc_pinned):
    """Pack disjoint GPU spans directly from NumPy pointer/offset/length arrays into one aligned arena."""
    device = stream.device
    arena = torch.empty(total, dtype=torch.uint8, device=device)
    s_arr, d_arr, l_arr = split_copy_spans(src_ptrs, dst_offs, lens)
    staged, dev_spans = stage_span_table(s_arr, d_arr, l_arr, device, alloc_pinned=alloc_pinned)
    keepalive.extend((staged, dev_spans))
    kernel = compiled_pack_gpu(device.index)
    kernel[(len(l_arr), 1, 1)](
        arena.data_ptr(),
        total,
        dev_spans[0].data_ptr(),
        dev_spans[1].data_ptr(),
        dev_spans[2].data_ptr(),
        len(l_arr),
        stream=stream.cuda_stream,
    )
    return arena


def _device_results(tensors, descriptions, groups, changed, padding, metrics, stream, keepalive, alloc_pinned):
    """Pack changed frames into one aligned arena and record offsets relative to each tensor."""
    sources, offsets, sizes = [], [], []
    locations = []
    total = 0
    for entries, outputs in zip(descriptions, groups, strict=True):
        start = (total + 15) // 16 * 16
        for entry, output in zip(entries, outputs, strict=True):
            offset = (total + 15) // 16 * 16
            size = entry["encoded_bytes"]
            entry["encoded_offset"] = offset - start
            sources.append(output)
            offsets.append(offset)
            sizes.append(size)
            total = offset + size
        locations.append((start, total) if entries else (0, 0))

    if not sources:
        arenas = [None] * len(groups)
    else:
        keepalive.append(sources)
        if len(sources) == 1:
            arena = sources[0][: sizes[0]].clone()
        elif len(sources) <= _PACK_KERNEL_MIN_SLICES:
            pieces, pos = [], 0
            for source, offset, size in zip(sources, offsets, sizes, strict=True):
                if offset > pos:
                    pieces.append(padding[: offset - pos])
                pieces.append(source[:size])
                pos = offset + size
            arena = torch.cat(pieces)
        else:
            # The pointer packer consumes sizes directly. Avoid a tensor slice per frame.
            arena = _pack_spans_gpu(
                [source.data_ptr() for source in sources], offsets, sizes, total, stream, keepalive, alloc_pinned
            )
        arenas = [arena[start:end] if end else None for start, end in locations]

    result = _tensor_metrics(tensors, metrics)
    return [
        DeviceEncodedTensor(frames, arena, count, item_metrics)
        for frames, arena, count, item_metrics in zip(descriptions, arenas, changed, result, strict=True)
    ]


class GpuBatchEncoder:
    """One private stream for bounded batches of immutable canonical snapshots.

    ``encode_device`` takes ``[(old_pinned_u8, new_pinned_or_device_u8), ...]``.
    Callers order this stream after input preparation and must not modify either
    input concurrently. Device targets avoid an H2D copy; their allocations are
    retained through the encoder's reads. Compact inner-codec HBM survives batches
    until ``finish_device`` returns the final pinned wire bytes. Inner frames
    are configurable; outer Zstd chunks stay at 1 MiB. The receiver checks
    actual encoded and decoded sizes against its codec/backend limit.
    """

    def __init__(self, device: torch.device, codec: str, frame_bytes: int = FRAME_BYTES):
        validate_frame_bytes(frame_bytes)
        self.device, self.codec, self.frame_bytes = torch.device(device), codec, frame_bytes
        self.stream = torch.cuda.Stream(device=self.device)
        self._event = torch.cuda.Event()
        dev_idx = self.device.index
        self._host_meta = PinnedInt64Buffer(dev_idx)
        self._xor_host_meta = PinnedInt64Buffer(dev_idx)
        self._upload_host_meta = (PinnedInt64Buffer(dev_idx), PinnedInt64Buffer(dev_idx))
        self._pack_host_meta = (PinnedInt64Buffer(dev_idx), PinnedInt64Buffer(dev_idx))
        self._inner_params = PinnedInt64Buffer(dev_idx)
        self._outer_params = PinnedInt64Buffer(dev_idx)
        self._host_slab = PinnedByteBuffer(dev_idx)
        self._pack_slot = 0
        self._last_slab = None
        self._pending_keepalive = []
        inner_codec, outer_codec = CODECS[codec]
        self.compressor = _create_inner_compressor(inner_codec, self.device, frame_bytes)
        self.outer_compressor = NvcompCompressor(outer_codec, self.device) if outer_codec else None
        self.finalization_metrics = {}
        with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
            self._alignment_padding = torch.zeros(15, dtype=torch.uint8, device=self.device)
        if inner_codec == "gap":
            _compiled_xor_count(self.device.index, True)
        else:
            _compiled_xor_count(self.device.index)
        compiled_gather_h2d(self.device.index)
        compiled_pack_gpu(self.device.index)
        if frame_bytes % self.compressor.alignments.input:
            raise ValueError("GPU delta frame_bytes must preserve the inner codec's input alignment")
        if self.outer_compressor is not None and 16 % self.outer_compressor.alignments.input:
            raise RuntimeError("GPU outer Zstd input alignment exceeds the wire contract")

    def _next_pack_metadata_buffer(self, shape: tuple[int, ...]) -> torch.Tensor:
        slot = self._pack_slot
        self._pack_slot ^= 1
        return self._pack_host_meta[slot].view(shape)

    def take_last_slab(self):
        """Consume the pre-aligned wire slab from the most recent ``finish_device`` call, if any."""
        slab, self._last_slab = self._last_slab, None
        return slab

    def clear_host_slab(self) -> None:
        """Drain encoder stream DMA and release the reusable pinned D2H wire slab back to the OS."""
        self.stream.synchronize()
        self._last_slab = None
        self._pending_keepalive.clear()
        self._host_slab.clear()

    def encode_device(self, tensors):
        _validate_snapshots(tensors, self.device)
        if not tensors:
            return []
        started = time.monotonic()
        xor_metadata = {}
        if not any(current.numel() for _, current in tensors):
            metrics = _tensor_metrics(tensors, {"encode_wall_s": time.monotonic() - started})
            return [DeviceEncodedTensor([], None, 0, item) for item in metrics]
        try:
            upload_keepalive = []
            pack_keepalive = []
            with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
                previous_gpu = _upload_snapshots(
                    [previous for previous, _ in tensors],
                    self.device,
                    self.stream,
                    upload_keepalive,
                    alloc_pinned=self._upload_host_meta[0].view,
                )
                current_gpu = _upload_snapshots(
                    [current for _, current in tensors],
                    self.device,
                    self.stream,
                    upload_keepalive,
                    alloc_pinned=self._upload_host_meta[1].view,
                )
                # Skip the fused shortcut if a test monkeypatched ``compressor.compress`` on the instance.
                use_precounted = (
                    isinstance(self.compressor, GapCompressor) and "compress" not in self.compressor.__dict__
                )
                if use_precounted:
                    owners, src_ptrs_np, lengths_np, counts, tile_counts, last_positions = _xor_frames_arrays(
                        previous_gpu,
                        current_gpu,
                        self.frame_bytes,
                        xor_metadata,
                        self._xor_host_meta.view,
                    )
                    host_counts_tensor = self._host_meta.view(counts.shape)
                    host_counts_tensor.copy_(counts, non_blocking=True)
                    self._event.record(self.stream)
                else:
                    frames, owners, counts = _xor_frames(
                        previous_gpu, current_gpu, self.frame_bytes, xor_metadata, self._xor_host_meta.view
                    )
                    # Compact output bounds avoid reserving max-frame HBM for small tensors in mixed batches.
                    if isinstance(self.compressor, NvcompCompressor):
                        batch = self.compressor.compress(
                            frames, self.stream, compact_outputs=True, alloc_pinned=self._inner_params.view
                        )
                    else:
                        batch = self.compressor.compress(frames, self.stream, compact_outputs=True)
                    metadata = torch.stack((counts, batch.sizes, batch.statuses.to(torch.int64)))
                    host_metadata = self._host_meta.view(metadata.shape)
                    host_metadata.copy_(metadata, non_blocking=True)
                    self._event.record(self.stream)
            wait_started = time.monotonic()
            self._event.synchronize()
            self._pending_keepalive.clear()
            metadata_wait_s = time.monotonic() - wait_started
            if use_precounted:
                host_counts_np = host_counts_tensor.numpy().copy()
                with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
                    descriptions, arenas, changed, gap_keepalive = self.compressor.encode_precounted_arrays(
                        src_ptrs_np,
                        lengths_np,
                        owners,
                        len(tensors),
                        host_counts_np,
                        tile_counts,
                        last_positions,
                        self.stream,
                    )
                item_metrics = _tensor_metrics(
                    tensors,
                    {
                        "encode_wall_s": time.monotonic() - started,
                        "metadata_wait_s": metadata_wait_s,
                        "nvcomp_frames": len(lengths_np),
                        "frame_bytes": self.frame_bytes,
                    },
                )
                results = [
                    DeviceEncodedTensor(item_frames, arena, count, metric)
                    for item_frames, arena, count, metric in zip(
                        descriptions, arenas, changed, item_metrics, strict=True
                    )
                ]
                self._pending_keepalive.append((previous_gpu, gap_keepalive))
                return results
            host_counts, sizes, statuses = host_metadata.tolist()
            if any(status != 0 for status in statuses):
                raise RuntimeError(f"nvCOMP {self.compressor.codec} compression failed: statuses={statuses}")
            descriptions, groups, changed = _select_payloads(tensors, frames, owners, batch, sizes, host_counts)
            with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
                # Compaction and owner-wide outer compression share this stream;
                # no payload fence or inner-payload D2H is needed between input batches.
                results = _device_results(
                    tensors,
                    descriptions,
                    groups,
                    changed,
                    self._alignment_padding,
                    {
                        "encode_wall_s": time.monotonic() - started,
                        "metadata_wait_s": metadata_wait_s,
                        "nvcomp_frames": len(frames),
                        "frame_bytes": self.frame_bytes,
                    },
                    stream=self.stream,
                    keepalive=pack_keepalive,
                    alloc_pinned=self._next_pack_metadata_buffer,
                )
            # The metadata fence completed XOR and compression. Only the pack
            # sources and pointer tables must survive until the next stream fence.
            self._pending_keepalive = pack_keepalive
            return results
        except Exception:
            # All pinned inputs, metadata, slab owners and nvCOMP pointer tables
            # remain referenced until even partially enqueued work is drained.
            self.stream.synchronize()
            self._pending_keepalive.clear()
            raise

    def _compress_outer(self, ptrs, lengths):
        """Return the array of Zstd frame addresses and sizes after the metadata fence."""
        try:
            with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
                out_arena, out_offsets, out_bounds, sizes_dev, statuses_dev, _keepalive = (
                    self.outer_compressor.compress_spans(
                        ptrs, lengths, self.stream, alloc_pinned=self._outer_params.view
                    )
                )
                metadata = torch.stack((sizes_dev, statuses_dev.to(torch.int64)))
                host = self._host_meta.view(metadata.shape)
                host.copy_(metadata, non_blocking=True)
                self._event.record(self.stream)
            waiting = time.monotonic()
            self._event.synchronize()
            self._pending_keepalive.clear()
            metadata_wait = time.monotonic() - waiting
            host_np = host.numpy()
            sizes_np = host_np[0].copy()
            statuses_np = host_np[1]
            if np.any(statuses_np != 0):
                raise RuntimeError(f"nvCOMP outer Zstd compression failed: statuses={statuses_np.tolist()}")
            if np.any((sizes_np <= 0) | (sizes_np > out_bounds)):
                raise RuntimeError("nvCOMP outer Zstd output size is outside the allocation")
            return out_offsets + out_arena.data_ptr(), sizes_np, metadata_wait, out_arena
        except Exception:
            # Hold the source pointer tables and scratch through partial submissions.
            self.stream.synchronize()
            self._pending_keepalive.clear()
            raise

    def finish_device(self, tensors: list[DeviceEncodedTensor], reuse_host_slab: bool = False):
        """Optionally Zstd-wrap, then pack all owner tensors into one pinned slab.

        Set ``reuse_host_slab=True`` only when the caller writes and discards the returned slab
        before the next ``finish_device`` call on this encoder (e.g., learned updates). Keep the
        default ``False`` when the returned slab must stay immutable across steps (e.g.,
        ``RecoveryPayload``).
        """
        self._last_slab = None
        started = time.monotonic()
        wrapped = self.outer_compressor is not None
        in_ptrs = []
        in_lens = []
        tensor_frame_counts = []
        tensor_inner_bytes = []
        resident = {}
        for item in tensors:
            payload = item.payload
            if payload is None:
                tensor_frame_counts.append(0)
                tensor_inner_bytes.append(0)
                continue
            storage = payload.untyped_storage()
            resident[storage.data_ptr()] = storage.nbytes()
            nbytes = payload.numel()
            ptr = payload.data_ptr()
            tensor_inner_bytes.append(nbytes)
            # Keep unwrapped inner arenas intact. Outer chunks never span tensors.
            if not wrapped or nbytes <= FRAME_BYTES:
                in_ptrs.append(ptr)
                in_lens.append(nbytes)
                tensor_frame_counts.append(1)
            else:
                for off in range(0, nbytes, FRAME_BYTES):
                    in_ptrs.append(ptr + off)
                    in_lens.append(min(FRAME_BYTES, nbytes - off))
                tensor_frame_counts.append((nbytes + FRAME_BYTES - 1) // FRAME_BYTES)
        n_frames = len(in_lens)
        if not n_frames:
            self.finalization_metrics = {
                "finalize_wall_s": time.monotonic() - started,
                "outer_zstd_frames": 0,
                "resident_inner_hbm_bytes": 0,
                "final_payload_d2h_bytes": 0,
                "outer_zstd_wall_s": 0.0,
                "pack_d2h_wall_s": 0.0,
            }
            return [(item.frames, memoryview(b""), None, item.changed, item.metrics) for item in tensors]

        ptrs = np.asarray(in_ptrs, dtype=np.int64)
        sizes = np.asarray(in_lens, dtype=np.int64)
        transfer = {}
        pack_keepalive = []
        compression_wall = metadata_wait = 0.0
        if wrapped:
            compression_started = time.monotonic()
            ptrs, sizes, metadata_wait, outer_arena = self._compress_outer(ptrs, sizes)
            pack_keepalive.append(outer_arena)
            compression_wall = time.monotonic() - compression_started

        try:
            pack_started = time.monotonic()
            aligned_sizes = (sizes + 15) // 16 * 16
            frame_dst_offs = np.cumsum(aligned_sizes) - aligned_sizes
            total_packed = int(frame_dst_offs[-1] + sizes[-1])
            with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
                packed = _pack_spans_gpu(
                    ptrs,
                    frame_dst_offs,
                    sizes,
                    total_packed,
                    self.stream,
                    keepalive=pack_keepalive,
                    alloc_pinned=self._next_pack_metadata_buffer,
                )
                _copy_payload_slab(packed, transfer, self._host_slab.view if reuse_host_slab else None)
                self._event.record(self.stream)
            waiting = time.monotonic()
            self._event.synchronize()
            if "slab" in transfer:
                # Dedicated wire slabs (e.g. RecoveryPayload) are CPU-read only after D2H completes.
                transfer["slab"].unpin()
            self._pending_keepalive.clear()
            payload_wait = time.monotonic() - waiting
            pack_wall = time.monotonic() - pack_started
        except Exception:
            self.stream.synchronize()
            self._pending_keepalive.clear()
            if "slab" in transfer:
                transfer["slab"].close()
            raise

        self.finalization_metrics = {
            "finalize_wall_s": time.monotonic() - started,
            "outer_zstd_frames": n_frames if wrapped else 0,
            "outer_zstd_wall_s": compression_wall,
            "pack_d2h_wall_s": pack_wall,
            "resident_inner_hbm_bytes": sum(resident.values()),
            "final_payload_d2h_bytes": transfer["host"].numel(),
            "outer_zstd_metadata_wait_s": metadata_wait,
            "payload_d2h_wait_s": payload_wait,
        }
        results, slab, slab_offsets = _finished_results_from_spans(
            tensors,
            tensor_frame_counts,
            tensor_inner_bytes,
            in_lens,
            sizes.tolist() if wrapped else in_lens,
            frame_dst_offs.tolist(),
            transfer,
            wrapped,
        )
        self._last_slab = (slab, slab_offsets)
        return results


def _finished_results_from_spans(
    tensors,
    tensor_frame_counts,
    tensor_inner_bytes,
    in_lens,
    out_sizes,
    frame_dst_offs,
    transfer,
    wrapped,
):
    storage = memoryview(transfer["host"].numpy())
    cursor = 0
    f_cursor = 0
    results = []
    slab_offsets = []
    for item, f_count, inner_nbytes in zip(tensors, tensor_frame_counts, tensor_inner_bytes, strict=True):
        if f_count == 0:
            start = cursor
            size = 0
            payload = storage[start:start]
            outer = None
        elif f_count == 1:
            start = frame_dst_offs[f_cursor]
            size = out_sizes[f_cursor]
            payload = storage[start : start + size]
            outer = {
                "encoded_bytes": size,
                "decoded_bytes": inner_nbytes,
                "frames": (
                    [
                        {
                            "encoded_offset": 0,
                            "encoded_bytes": size,
                            "decoded_offset": 0,
                            "decoded_bytes": in_lens[f_cursor],
                        }
                    ]
                    if wrapped
                    else []
                ),
            }
            f_cursor += 1
        else:
            start = frame_dst_offs[f_cursor]
            last_idx = f_cursor + f_count - 1
            size = frame_dst_offs[last_idx] + out_sizes[last_idx] - start
            payload = storage[start : start + size]
            outer = {
                "encoded_bytes": size,
                "decoded_bytes": inner_nbytes,
                "frames": [
                    {
                        "encoded_offset": frame_dst_offs[f_cursor + idx] - start,
                        "encoded_bytes": out_sizes[f_cursor + idx],
                        "decoded_offset": idx * FRAME_BYTES,
                        "decoded_bytes": in_lens[f_cursor + idx],
                    }
                    for idx in range(f_count)
                ],
            }
            f_cursor += f_count
        transfer_bytes = start + size - cursor
        cursor = start + size
        slab_offsets.append(start)
        metrics = dict(item.metrics, encoded_d2h_bytes=transfer_bytes)
        results.append((item.frames, payload, outer, item.changed, metrics))
    return results, storage, slab_offsets


@dataclass
class RecoveryPayload:
    """Compressed matrices own pinned wire buffers; small XOR masks own bytes.

    No tensor export, payload gathering, hashing or filesystem work is needed
    until an engine recovery or checkpoint save requests a publication.
    """

    matrices: list
    raw: dict[str, bytes]
    codec: str
    frame_bytes: int
    slab: tuple | None = None

    @classmethod
    def encode(cls, encoder, batches, raw_names, base, target):
        names, encoded = [], []
        device_index = encoder.device.index if encoder.device is not None else None
        # Reuse one bounded temporary pinned staging slab for pageable base entries
        # instead of per-tensor ``pin_memory()`` (which leaks into CachingHostAllocator).
        staging = PinnedByteBuffer(device_index, align_bytes=16 << 20, shrink_after=0)
        sources = pairs = None
        try:
            for batch in batches:
                names.extend(batch)
                sources = [base[name] for name in batch]
                unpinned = []
                total = 0
                for idx, source in enumerate(sources):
                    nbytes = source.numel()
                    if nbytes and not source.is_pinned():
                        offset = (total + 15) // 16 * 16
                        unpinned.append((idx, offset, nbytes))
                        total = offset + nbytes
                if total:
                    staged = staging.view(total)
                    staged_np = staged.numpy()
                    for idx, offset, nbytes in unpinned:
                        np.copyto(staged_np[offset : offset + nbytes], sources[idx].numpy())
                        sources[idx] = staged[offset : offset + nbytes]
                pairs = [(source, target[name]) for name, source in zip(batch, sources, strict=True)]
                encoded.extend(encoder.encode_device(pairs))
                sources = pairs = None
        finally:
            sources = pairs = None
            staging.clear()
        finalized = encoder.finish_device(encoded)
        return cls(
            list(zip(names, finalized, strict=True)),
            {name: np.bitwise_xor(base[name].numpy(), target[name].numpy()).tobytes() for name in raw_names},
            encoder.codec,
            encoder.frame_bytes,
            slab=encoder.take_last_slab(),
        )

    def write(self, directory, metadata, owner, plan, include_tensors=True):
        writer = PublicationWriter(directory, owner=owner, codec=self.codec, frame_bytes=self.frame_bytes, **metadata)
        try:
            write_encoded_batch(writer, ((name, result, plan[name]) for name, result in self.matrices), self.slab)
            for name, value in self.raw.items():
                writer.add_raw_xor_tensor(name, value, plan[name])
            return writer.finish_shard(include_tensors=include_tensors)
        finally:
            writer.close()
