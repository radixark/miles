"""CUDA-only cross-tensor XOR/compression from immutable canonical byte snapshots.

One owner uploads pinned baselines and reuses current GPU tensors when available.
Owner-wide finalization optionally adds Zstd and returns one pinned wire slab.
The encoder does not hash or copy canonical weights back to the CPU.
"""

from __future__ import annotations

import os

import contextlib
import queue
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
import triton
import triton.language as tl

from miles_gpu_delta.utils.gap import GapCompressor, _highest_nz_byte_in_u64, _word_nz_info
from miles_gpu_delta.utils.memory import PinnedHostSlab
from miles_gpu_delta.utils.nvcomp import NvcompCompressor
from miles_gpu_delta.utils.publication import (
    CODECS,
    FRAME_BYTES,
    FrameTable,
    PublicationWriter,
    validate_frame_bytes,
    write_encoded_batch,
)
from miles_gpu_delta.utils.transfer import (
    GATHER_MAX_CTAS,
    PinnedByteBuffer,
    PinnedInt64Buffer,
    batch_memcpy_h2d_async,
    bind_thread_to_device_numa,
    compiled_gather_h2d,
    compiled_pack_gpu,
    split_copy_spans,
    stage_span_table,
    use_batch_memcpy_h2d,
)

_PACK_KERNEL_MIN_SLICES = 16
_H2D_GATHER_MIN_SPANS = 8
_XOR_TILE_BYTES = 1 << 16
_XOR_BLOCK_W = 256  # 256 uint64 words = 2 KiB per iteration (4 warps -> 128-bit v2.b64 loads)
# Streaming outer-Zstd/D2H/publish chunk threshold: sits at B300 nvCOMP Zstd's throughput knee while
# capping resident inner GPU HBM (~256 MiB) and overlapping SHA-256 + storage writes with encoding.
STREAM_CHUNK_INNER_BYTES = 256 << 20


def _create_inner_compressor(inner_codec: str, device: torch.device, frame_bytes: int):
    """Instantiate the inner-frame compressor for ``inner_codec``."""
    if inner_codec == "gap":
        return GapCompressor(device, frame_bytes=frame_bytes)
    return NvcompCompressor(inner_codec, device)


# Batch cardinality is runtime data, not a new compilation per batch shape.
@triton.jit(do_not_specialize=["nframes"])
def _xor_count_kernel(
    parameters, counts, last_positions, nframes, RECORD_LAST: tl.constexpr, TILE: tl.constexpr, BLOCK_W: tl.constexpr
):
    frame = tl.program_id(0)
    tile = tl.program_id(1)
    prev_addr = tl.load(parameters + frame)
    curr_addr = tl.load(parameters + nframes + frame)
    length = tl.load(parameters + 2 * nframes + frame).to(tl.int32)
    tile_start = tile * TILE
    tile_end = tl.minimum(tile_start + TILE, length)
    slot = frame * tl.num_programs(1) + tile
    if tile_start >= tile_end:
        tl.store(counts + slot, 0)
        if RECORD_LAST:
            tl.store(last_positions + slot, -1)
        return
    prev_u8 = prev_addr.to(tl.pointer_type(tl.uint8))
    curr_u8 = curr_addr.to(tl.pointer_type(tl.uint8))
    if ((prev_addr | curr_addr) & 7) == 0:
        prev_u64 = tl.multiple_of(prev_addr, 8).to(tl.pointer_type(tl.uint64))
        curr_u64 = tl.multiple_of(curr_addr, 8).to(tl.pointer_type(tl.uint64))
        w_start = tile_start // 8
        w_end = tile_end // 8
        w_lanes = tl.arange(0, BLOCK_W)
        acc = tl.zeros((BLOCK_W,), dtype=tl.int32)
        last_word = tl.full((), -1, tl.int32)
        for base in range(w_start, w_end, BLOCK_W):
            w_idx = base + w_lanes
            valid = w_idx < w_end
            dw = tl.load(prev_u64 + w_idx, valid, other=0) ^ tl.load(curr_u64 + w_idx, valid, other=0)
            tl.store(prev_u64 + w_idx, dw, valid)
            w_cnt, _ = _word_nz_info(dw)
            acc += w_cnt
            if RECORD_LAST:
                last_word = tl.maximum(last_word, tl.max(tl.where(dw != 0, w_idx, -1), axis=0))
        total_cnt = tl.sum(acc, axis=0)
        last_pos = tl.full((), -1, tl.int32)
        if RECORD_LAST:
            if last_word >= 0:
                lw = tl.load(prev_u64 + last_word)
                _, lw_msb = _word_nz_info(lw)
                last_pos = (last_word << 3) + _highest_nz_byte_in_u64(lw_msb)
        tail_start = w_end * 8
        if tail_start < tile_end:
            t_lanes = tl.arange(0, 8)
            t_off = tail_start + t_lanes
            t_valid = t_off < tile_end
            td = tl.load(prev_u8 + t_off, t_valid, other=0) ^ tl.load(curr_u8 + t_off, t_valid, other=0)
            tl.store(prev_u8 + t_off, td, t_valid)
            t_nz = td != 0
            total_cnt += tl.sum(t_nz.to(tl.int32), axis=0)
            if RECORD_LAST:
                last_pos = tl.maximum(last_pos, tl.max(tl.where(t_nz, t_off, -1), axis=0))
        tl.store(counts + slot, total_cnt)
        if RECORD_LAST:
            tl.store(last_positions + slot, last_pos)
    else:
        b_lanes = tl.arange(0, BLOCK_W * 4)
        changed = tl.zeros((BLOCK_W * 4,), dtype=tl.int32)
        last = tl.full((), -1, tl.int32)
        for base in range(tile_start, tile_end, BLOCK_W * 4):
            offset = base + b_lanes
            valid = offset < tile_end
            delta = tl.load(prev_u8 + offset, valid, other=0) ^ tl.load(curr_u8 + offset, valid, other=0)
            tl.store(prev_u8 + offset, delta, valid)
            is_nz = delta != 0
            changed += is_nz.to(tl.int32)
            if RECORD_LAST:
                last = tl.maximum(last, tl.max(tl.where(is_nz, offset, -1), axis=0))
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
            BLOCK_W=_XOR_BLOCK_W,
            grid=(1, 1, 1),
            num_warps=4,
        )
        _ = kernel.run
        return kernel


def _validate_snapshots(tensors, device):
    # Deduplicate cudaPointerGetAttributes (is_pinned) per backing host storage within this batch.
    pinned_storages: set[int] = set()
    for previous, current in tensors:
        for index, value in enumerate((previous, current)):
            if value.dtype != torch.uint8 or value.ndim != 1 or not value.is_contiguous():
                raise ValueError("GPU batch encoding requires pinned CPU baselines and pinned CPU or device targets")
            if value.device.type == "cpu":
                if value.numel():
                    storage_ptr = value.untyped_storage().data_ptr()
                    if storage_ptr not in pinned_storages:
                        if not value.is_pinned():
                            raise ValueError(
                                "GPU batch encoding requires pinned CPU baselines and pinned CPU or device targets"
                            )
                        pinned_storages.add(storage_ptr)
            elif index != 1 or value.device != device:
                raise ValueError("GPU batch encoding requires pinned CPU baselines and pinned CPU or device targets")
        if previous.numel() != current.numel():
            raise ValueError("GPU batch snapshots must have equal byte counts")


def _coalesce_cpu_spans(items, stream):
    """Group adjacent 16B-aligned views of one pinned host storage into coalesced spans."""
    direct = []
    spans = []
    for idx, tensor in enumerate(items):
        if tensor.device.type == "cuda":
            tensor.record_stream(stream)
            direct.append((idx, tensor))
            continue
        nbytes = tensor.numel()
        if not nbytes:
            direct.append((idx, None))
            continue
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
    return direct, spans


def _upload_spans_to_gpu(items, spans, device, stream, keepalive_list, alloc_pinned=None, gpu_keepalive=None):
    """Execute H2D upload for coalesced host spans and return ``(gpu_buf, base_ptr, members)`` entries."""
    dev_keep = keepalive_list if gpu_keepalive is None else gpu_keepalive
    if len(spans) <= _H2D_GATHER_MIN_SPANS:
        uploaded_groups = []
        for _, _, total_len, members in spans:
            first = members[0][0]
            if len(members) == 1:
                uploaded = items[first].to(device, non_blocking=True)
            else:
                slab = items[first].as_strided((total_len,), (1,))
                keepalive_list.append(slab)
                uploaded = slab.to(device, non_blocking=True)
            dev_keep.append(uploaded)
            uploaded_groups.append((uploaded, 0, members))
        return uploaded_groups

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
    dev_keep.append(gpu_buf)
    # cuMemcpyBatchAsync rejects the legacy NULL stream selected by GPU_DELTA_ENCODER_USE_DEFAULT_STREAM=1.
    if stream.cuda_stream != 0 and use_batch_memcpy_h2d(len(raw_lens), total):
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
    return [(gpu_buf, dst, members) for dst, (_, _, _, members) in zip(raw_dsts, spans, strict=True)]


def _upload_snapshots(items, device, stream, keepalive_list, alloc_pinned=None):
    """Upload pinned spans together, keeping every device view 16-byte aligned."""
    result = [None] * len(items)
    direct, spans = _coalesce_cpu_spans(items, stream)
    for idx, tensor in direct:
        result[idx] = torch.empty(0, dtype=torch.uint8, device=device) if tensor is None else tensor
    for gpu_buf, dst, members in _upload_spans_to_gpu(items, spans, device, stream, keepalive_list, alloc_pinned):
        if len(members) == 1 and dst == 0 and members[0][1] == 0 and members[0][2] == gpu_buf.numel():
            result[members[0][0]] = gpu_buf
        else:
            for idx, offset, nbytes in members:
                start = dst + offset
                result[idx] = gpu_buf[start : start + nbytes]
    return result


def _upload_snapshot_spans(items, device, stream, keepalive_list, alloc_pinned=None, gpu_keepalive=None):
    """Upload pinned spans and return ``(gpu_ptrs, lengths)`` without per-tensor slice views."""
    n = len(items)
    ptrs = [0] * n
    lengths = [0] * n
    direct, spans = _coalesce_cpu_spans(items, stream)
    for idx, tensor in direct:
        if tensor is not None:
            ptrs[idx] = tensor.data_ptr()
            lengths[idx] = tensor.numel()
    for gpu_buf, dst, members in _upload_spans_to_gpu(
        items, spans, device, stream, keepalive_list, alloc_pinned, gpu_keepalive=gpu_keepalive
    ):
        base = gpu_buf.data_ptr() + dst
        for idx, offset, nbytes in members:
            ptrs[idx] = base + offset
            lengths[idx] = nbytes
    return ptrs, lengths


def _xor_frames_arrays(prev_ptrs, curr_ptrs, tensor_lens, device, frame_bytes, keepalive, alloc_pinned=None):
    """XOR and count frames directly from tensor pointers/lengths without ``.split()`` views."""
    old_ptrs, new_ptrs, lengths, owner_ids, dec_offs = [], [], [], [], []
    max_len = 0
    for index, (old_ptr, new_ptr, nbytes) in enumerate(zip(prev_ptrs, curr_ptrs, tensor_lens, strict=True)):
        if not nbytes:
            continue
        if nbytes <= frame_bytes:
            old_ptrs.append(old_ptr)
            new_ptrs.append(new_ptr)
            lengths.append(nbytes)
            owner_ids.append(index)
            dec_offs.append(0)
            if nbytes > max_len:
                max_len = nbytes
        else:
            max_len = frame_bytes
            for offset in range(0, nbytes, frame_bytes):
                fl = frame_bytes if nbytes - offset >= frame_bytes else nbytes - offset
                old_ptrs.append(old_ptr + offset)
                new_ptrs.append(new_ptr + offset)
                lengths.append(fl)
                owner_ids.append(index)
                dec_offs.append(offset)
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
    device_params = parameters.to(device, non_blocking=True)
    keepalive["host"] = parameters
    keepalive["device"] = device_params
    tiles = (max_len + _XOR_TILE_BYTES - 1) // _XOR_TILE_BYTES
    tile_counts = torch.empty((nframes, tiles), dtype=torch.int32, device=device)
    last_positions = torch.empty_like(tile_counts)
    kernel = _compiled_xor_count(device.index, True)
    kernel[(nframes, tiles, 1)](device_params, tile_counts, last_positions, nframes)
    counts = tile_counts.sum(dim=1, dtype=torch.int64)
    owners = (np.asarray(owner_ids, dtype="<i8"), np.asarray(dec_offs, dtype="<i8"))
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
        if os.environ.get("GPU_DELTA_ENCODER_USE_DEFAULT_STREAM") == "1":
            self.stream = torch.cuda.default_stream(self.device)
        else:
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
        # Dedicated Stage-2 streaming finalization resources (lazily initialized on first streaming session).
        self._finalize_stream: torch.cuda.Stream | None = None
        self._finalize_event: torch.cuda.Event | None = None
        self._stream_outer_meta: PinnedInt64Buffer | None = None
        self._stream_outer_params: PinnedInt64Buffer | None = None
        self._stream_pack_meta: tuple[PinnedInt64Buffer, PinnedInt64Buffer] | None = None
        self._stream_pack_slot = 0
        self._stream_slabs: tuple[PinnedByteBuffer, PinnedByteBuffer] | None = None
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

    def _ensure_stream_resources(self) -> None:
        if self._finalize_stream is None:
            dev_idx = self.device.index
            self._finalize_stream = torch.cuda.Stream(device=self.device)
            self._finalize_event = torch.cuda.Event()
            self._stream_outer_meta = PinnedInt64Buffer(dev_idx)
            self._stream_outer_params = PinnedInt64Buffer(dev_idx)
            self._stream_pack_meta = (PinnedInt64Buffer(dev_idx), PinnedInt64Buffer(dev_idx))
            self._stream_slabs = (PinnedByteBuffer(dev_idx), PinnedByteBuffer(dev_idx))

    def _next_stream_pack_metadata_buffer(self, shape: tuple[int, ...]) -> torch.Tensor:
        slot = self._stream_pack_slot
        self._stream_pack_slot ^= 1
        return self._stream_pack_meta[slot].view(shape)

    def open_streaming_publisher(
        self,
        writer: PublicationWriter,
        plan: Mapping[str, Mapping],
        chunk_inner_bytes: int = STREAM_CHUNK_INNER_BYTES,
    ) -> StreamingPublisher:
        """Open a 3-stage streaming publisher overlapping outer-Zstd/D2H and SHA-256/storage write with encoding."""
        return StreamingPublisher(self, writer, plan, chunk_inner_bytes=chunk_inner_bytes)

    def take_last_slab(self):
        """Consume the pre-aligned wire slab from the most recent ``finish_device`` call, if any."""
        slab, self._last_slab = self._last_slab, None
        return slab

    def clear_host_slab(self) -> None:
        """Drain encoder stream DMA and release reusable pinned D2H wire slabs back to the OS."""
        self.stream.synchronize()
        if self._finalize_stream is not None:
            self._finalize_stream.synchronize()
        self._last_slab = None
        self._pending_keepalive.clear()
        self._host_slab.clear()
        if self._stream_slabs is not None:
            for slab in self._stream_slabs:
                slab.clear()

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
            prev_gpu_keepalive = []
            pack_keepalive = []
            with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
                # Skip the fused shortcut if a test monkeypatched ``compressor.compress`` on the instance.
                use_precounted = (
                    isinstance(self.compressor, GapCompressor) and "compress" not in self.compressor.__dict__
                )
                if use_precounted:
                    prev_ptrs, prev_lens = _upload_snapshot_spans(
                        [previous for previous, _ in tensors],
                        self.device,
                        self.stream,
                        upload_keepalive,
                        alloc_pinned=self._upload_host_meta[0].view,
                        gpu_keepalive=prev_gpu_keepalive,
                    )
                    curr_ptrs, _ = _upload_snapshot_spans(
                        [current for _, current in tensors],
                        self.device,
                        self.stream,
                        upload_keepalive,
                        alloc_pinned=self._upload_host_meta[1].view,
                    )
                    owners, src_ptrs_np, lengths_np, counts, tile_counts, last_positions = _xor_frames_arrays(
                        prev_ptrs,
                        curr_ptrs,
                        prev_lens,
                        self.device,
                        self.frame_bytes,
                        xor_metadata,
                        self._xor_host_meta.view,
                    )
                    host_counts_tensor = self._host_meta.view(counts.shape)
                    host_counts_tensor.copy_(counts, non_blocking=True)
                    self._event.record(self.stream)
                else:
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
                # H2D and XOR+count are complete after _event.synchronize(); release host staging views immediately
                # and retain only the mutated previous GPU buffers for the async gap-encode kernel.
                upload_keepalive.clear()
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
                self._pending_keepalive.append((prev_gpu_keepalive, gap_keepalive))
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

    def _compress_outer_on_stream(self, ptrs, lengths, stream, event, params_buf, meta_buf):
        """Return the array of Zstd frame addresses and sizes after the metadata fence on ``stream``."""
        try:
            with torch.cuda.device(self.device), torch.cuda.stream(stream):
                out_arena, out_offsets, out_bounds, sizes_dev, statuses_dev, _keepalive = (
                    self.outer_compressor.compress_spans(ptrs, lengths, stream, alloc_pinned=params_buf.view)
                )
                metadata = torch.stack((sizes_dev, statuses_dev.to(torch.int64)))
                host = meta_buf.view(metadata.shape)
                host.copy_(metadata, non_blocking=True)
                event.record(stream)
            waiting = time.monotonic()
            event.synchronize()
            if stream is self.stream:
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
            stream.synchronize()
            if stream is self.stream:
                self._pending_keepalive.clear()
            raise

    def _compress_outer(self, ptrs, lengths):
        """Return the array of Zstd frame addresses and sizes after the metadata fence."""
        return self._compress_outer_on_stream(
            ptrs, lengths, self.stream, self._event, self._outer_params, self._host_meta
        )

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
        in_ptrs, in_lens, tensor_frame_counts, tensor_inner_bytes, resident_hbm_bytes = _collect_finalize_spans(
            tensors, wrapped
        )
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
            "resident_inner_hbm_bytes": resident_hbm_bytes,
            "final_payload_d2h_bytes": transfer["host"].numel(),
            "outer_zstd_metadata_wait_s": metadata_wait,
            "payload_d2h_wait_s": payload_wait,
        }
        results, slab, slab_offsets = _finished_results_from_spans(
            tensors,
            tensor_frame_counts,
            tensor_inner_bytes,
            np.asarray(in_lens, dtype="<i8"),
            sizes.astype("<i8", copy=False) if wrapped else np.asarray(in_lens, dtype="<i8"),
            frame_dst_offs.astype("<i8", copy=False),
            transfer,
            wrapped,
        )
        self._last_slab = (slab, slab_offsets)
        return results


def _collect_finalize_spans(tensors: list[DeviceEncodedTensor], wrapped: bool):
    """Collect input span addresses, lengths, per-tensor frame counts, and resident HBM size."""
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
    return in_ptrs, in_lens, tensor_frame_counts, tensor_inner_bytes, sum(resident.values())


def _build_outer_descriptors(
    tensor_frame_counts,
    tensor_inner_bytes,
    in_lens_np: np.ndarray,
    out_sizes_np: np.ndarray,
    frame_dst_offs_np: np.ndarray,
    wrapped: bool,
):
    """Build per-tensor ``(start_offset, size, outer_dict_or_None)`` tuples using columnar ``FrameTable``s."""
    if wrapped and len(in_lens_np):
        fc_np = np.asarray(tensor_frame_counts, dtype="<i8")
        nz_fc = fc_np[fc_np > 0]
        tensor_frame_starts = np.cumsum(nz_fc) - nz_fc
        tensor_start_offs = np.repeat(frame_dst_offs_np[tensor_frame_starts], nz_fc)
        outer_rel_offs = frame_dst_offs_np - tensor_start_offs
        outer_dec_offs = (
            np.arange(len(in_lens_np), dtype="<i8") - np.repeat(tensor_frame_starts, nz_fc)
        ) * FRAME_BYTES
    else:
        outer_rel_offs = outer_dec_offs = None
    frame_dst_offs = frame_dst_offs_np.tolist()
    out_sizes = out_sizes_np.tolist()
    cursor = 0
    f_cursor = 0
    descriptors = []
    for f_count, inner_nbytes in zip(tensor_frame_counts, tensor_inner_bytes, strict=True):
        if f_count == 0:
            start = cursor
            size = 0
            outer = None
        elif f_count == 1:
            start = frame_dst_offs[f_cursor]
            size = out_sizes[f_cursor]
            f_end = f_cursor + 1
            outer = {
                "encoded_bytes": size,
                "decoded_bytes": inner_nbytes,
                "frames": (
                    FrameTable(
                        outer_rel_offs[f_cursor:f_end],
                        out_sizes_np[f_cursor:f_end],
                        outer_dec_offs[f_cursor:f_end],
                        in_lens_np[f_cursor:f_end],
                    )
                    if wrapped
                    else []
                ),
            }
            f_cursor = f_end
        else:
            start = frame_dst_offs[f_cursor]
            f_end = f_cursor + f_count
            last_idx = f_end - 1
            size = frame_dst_offs[last_idx] + out_sizes[last_idx] - start
            outer = {
                "encoded_bytes": size,
                "decoded_bytes": inner_nbytes,
                "frames": FrameTable(
                    outer_rel_offs[f_cursor:f_end],
                    out_sizes_np[f_cursor:f_end],
                    outer_dec_offs[f_cursor:f_end],
                    in_lens_np[f_cursor:f_end],
                ),
            }
            f_cursor = f_end
        transfer_bytes = start + size - cursor
        cursor = start + size
        descriptors.append((start, size, outer, transfer_bytes))
    return descriptors


def _finished_results_from_spans(
    tensors,
    tensor_frame_counts,
    tensor_inner_bytes,
    in_lens_np: np.ndarray,
    out_sizes_np: np.ndarray,
    frame_dst_offs_np: np.ndarray,
    transfer,
    wrapped: bool,
):
    storage = memoryview(transfer["host"].numpy())
    descriptors = _build_outer_descriptors(
        tensor_frame_counts, tensor_inner_bytes, in_lens_np, out_sizes_np, frame_dst_offs_np, wrapped
    )
    results = []
    slab_offsets = []
    for item, (start, size, outer, transfer_bytes) in zip(tensors, descriptors, strict=True):
        payload = storage[start : start + size] if size else storage[start:start]
        slab_offsets.append(start)
        metrics = dict(item.metrics, encoded_d2h_bytes=transfer_bytes)
        results.append((item.frames, payload, outer, item.changed, metrics))
    return results, storage, slab_offsets


@dataclass(frozen=True)
class StreamingPublishSummary:
    """Aggregated timing, changed-byte, and transfer-byte counters from one streaming publication."""

    encode_wall_s: float
    submit_wait_s: float
    finalize_tail_s: float
    publish_tail_s: float
    changed_bytes: int
    transfer_bytes: dict[str, int]


class StreamingPublisher:
    """Three-stage overlapped producer: encode (Stage 1) -> outer-Zstd/pack/D2H (Stage 2) -> SHA-256/write (Stage 3).

    Inner GPU arenas flush asynchronously once accumulated inner bytes reach ``chunk_inner_bytes``,
    bounding resident inner GPU HBM (~256 MiB) and reusing two ping-pong pinned D2H slabs while
    overlapping full-duplex D2H, CPU SHA-256, and storage writes with subsequent GPU encoding batches.
    """

    def __init__(
        self,
        encoder: GpuBatchEncoder,
        writer: PublicationWriter,
        plan: Mapping[str, Mapping],
        chunk_inner_bytes: int = STREAM_CHUNK_INNER_BYTES,
    ):
        if chunk_inner_bytes <= 0:
            raise ValueError("chunk_inner_bytes must be positive")
        encoder._ensure_stream_resources()
        self._encoder = encoder
        self._writer = writer
        self._plan = plan
        self._chunk_inner_bytes = chunk_inner_bytes
        self._finalize_queue: queue.Queue = queue.Queue(maxsize=1)
        self._publish_queue: queue.Queue = queue.Queue(maxsize=2)
        self._free_slots: queue.Queue = queue.Queue(maxsize=2)
        self._free_slots.put(0)
        self._free_slots.put(1)
        self._err_lock = threading.Lock()
        self._error: BaseException | None = None
        self._failed = threading.Event()
        self._closed = False

        self._pending_names: list[str] = []
        self._pending_items: list[DeviceEncodedTensor] = []
        self._pending_inner_bytes = 0

        # Stage-1 accumulated metrics (updated only by caller thread).
        self._encode_wall_s = 0.0
        self._submit_wait_s = 0.0
        self._changed_bytes = 0
        self._transfer_bytes = {
            "baseline_h2d_bytes": 0,
            "current_h2d_bytes": 0,
            "baseline_d2h_bytes": 0,
            "encoded_d2h_bytes": 0,
        }

        # Stage-2 accumulated finalization metrics (updated only by Stage-2 thread, read after join).
        self._outer_zstd_frames = 0
        self._outer_zstd_wall_s = 0.0
        self._pack_d2h_wall_s = 0.0
        self._peak_resident_inner_hbm_bytes = 0
        self._final_payload_d2h_bytes = 0
        self._outer_zstd_metadata_wait_s = 0.0
        self._payload_d2h_wait_s = 0.0
        self._chunk_count = 0

        self._finalize_thread = threading.Thread(
            target=self._finalize_loop, name="gpu-delta-stream-finalize", daemon=True
        )
        self._publish_thread = threading.Thread(
            target=self._publish_loop, name="gpu-delta-stream-publish", daemon=True
        )
        self._finalize_thread.start()
        self._publish_thread.start()

    def _record_error(self, error: BaseException) -> None:
        with self._err_lock:
            if self._error is None:
                self._error = error
        self._failed.set()

    def _check_error(self) -> None:
        with self._err_lock:
            error = self._error
        if error is not None:
            raise error

    def _q_put(self, q: queue.Queue, item) -> bool:
        while not self._failed.is_set():
            try:
                q.put(item, timeout=0.05)
                return True
            except queue.Full:
                continue
        return False

    def _q_get(self, q: queue.Queue):
        while not self._failed.is_set():
            try:
                return True, q.get(timeout=0.05)
            except queue.Empty:
                continue
        return False, None

    def _flush_pending(self, is_final: bool) -> None:
        if not self._pending_items:
            return
        names = self._pending_names
        items = self._pending_items
        self._pending_names = []
        self._pending_items = []
        self._pending_inner_bytes = 0

        encoder = self._encoder
        ready_event = torch.cuda.Event()
        with torch.cuda.device(encoder.device):
            ready_event.record(encoder.stream)
            seen_storages: set[int] = set()
            for item in items:
                payload = item.payload
                if payload is not None:
                    sptr = payload.untyped_storage().data_ptr()
                    if sptr not in seen_storages:
                        payload.record_stream(encoder._finalize_stream)
                        seen_storages.add(sptr)
        if not self._q_put(self._finalize_queue, (names, items, ready_event, is_final)):
            # A downstream worker already failed; surface its error immediately.
            del items
            self._check_error()

    def submit(self, names, encoded: list[DeviceEncodedTensor]) -> None:
        """Queue one batch of ``encode_device`` outputs, triggering an async chunk flush at threshold."""
        if self._closed:
            raise RuntimeError("StreamingPublisher is already closed")
        self._check_error()
        started = time.monotonic()
        self._pending_names.extend(names)
        self._pending_items.extend(encoded)
        for item in encoded:
            self._changed_bytes += item.changed
            metrics = item.metrics
            self._encode_wall_s += metrics["encode_wall_s"]
            self._transfer_bytes["baseline_h2d_bytes"] += metrics["baseline_h2d_bytes"]
            self._transfer_bytes["current_h2d_bytes"] += metrics["current_h2d_bytes"]
            self._transfer_bytes["baseline_d2h_bytes"] += metrics["baseline_d2h_bytes"]
            payload = item.payload
            if payload is not None:
                self._pending_inner_bytes += payload.numel()
        if self._pending_inner_bytes >= self._chunk_inner_bytes:
            self._flush_pending(is_final=False)
        self._submit_wait_s += time.monotonic() - started

    def _finalize_loop(self) -> None:
        encoder = self._encoder
        device = encoder.device
        stream = encoder._finalize_stream
        event = encoder._finalize_event
        wrapped = encoder.outer_compressor is not None
        try:
            torch.cuda.set_device(device)
            while True:
                ok, work = self._q_get(self._finalize_queue)
                if not ok or work is None:
                    break
                names, items, ready_event, is_final = work
                self._chunk_count += 1
                with torch.cuda.device(device):
                    stream.wait_event(ready_event)
                in_ptrs, in_lens, tensor_frame_counts, tensor_inner_bytes, resident_hbm_bytes = (
                    _collect_finalize_spans(items, wrapped)
                )
                if resident_hbm_bytes > self._peak_resident_inner_hbm_bytes:
                    self._peak_resident_inner_hbm_bytes = resident_hbm_bytes
                n_frames = len(in_lens)
                if not n_frames:
                    entries = [
                        (name, item.frames, 0, None, item.changed, self._plan[name])
                        for name, item in zip(names, items, strict=True)
                    ]
                    del items
                    if not self._q_put(self._publish_queue, (entries, memoryview(b""), None, None, is_final)):
                        break
                    continue

                ptrs = np.asarray(in_ptrs, dtype=np.int64)
                sizes = np.asarray(in_lens, dtype=np.int64)
                pack_keepalive = []
                if wrapped:
                    compression_started = time.monotonic()
                    ptrs, sizes, metadata_wait, outer_arena = encoder._compress_outer_on_stream(
                        ptrs, sizes, stream, event, encoder._stream_outer_params, encoder._stream_outer_meta
                    )
                    pack_keepalive.append(outer_arena)
                    self._outer_zstd_wall_s += time.monotonic() - compression_started
                    self._outer_zstd_metadata_wait_s += metadata_wait
                    self._outer_zstd_frames += n_frames

                ok_slot, slot = self._q_get(self._free_slots)
                if not ok_slot:
                    del items, pack_keepalive
                    break

                try:
                    pack_started = time.monotonic()
                    aligned_sizes = (sizes + 15) // 16 * 16
                    frame_dst_offs = np.cumsum(aligned_sizes) - aligned_sizes
                    total_packed = int(frame_dst_offs[-1] + sizes[-1])
                    with torch.cuda.device(device), torch.cuda.stream(stream):
                        packed = _pack_spans_gpu(
                            ptrs,
                            frame_dst_offs,
                            sizes,
                            total_packed,
                            stream,
                            keepalive=pack_keepalive,
                            alloc_pinned=encoder._next_stream_pack_metadata_buffer,
                        )
                        host_tensor = encoder._stream_slabs[slot].view(total_packed)
                        host_tensor.copy_(packed, non_blocking=True)
                        event.record(stream)
                    waiting = time.monotonic()
                    event.synchronize()
                    self._payload_d2h_wait_s += time.monotonic() - waiting
                    self._pack_d2h_wall_s += time.monotonic() - pack_started
                    self._final_payload_d2h_bytes += total_packed
                except BaseException:
                    with contextlib.suppress(Exception):
                        stream.synchronize()
                    self._free_slots.put(slot)
                    raise

                # D2H has completed; build CPU descriptors and release GPU inner arenas immediately.
                descriptors = _build_outer_descriptors(
                    tensor_frame_counts,
                    tensor_inner_bytes,
                    np.asarray(in_lens, dtype="<i8"),
                    sizes.astype("<i8", copy=False) if wrapped else np.asarray(in_lens, dtype="<i8"),
                    frame_dst_offs.astype("<i8", copy=False),
                    wrapped,
                )
                entries = [
                    (name, item.frames, start, outer, item.changed, self._plan[name])
                    for name, item, (start, _, outer, _) in zip(names, items, descriptors, strict=True)
                ]
                del packed, pack_keepalive, items
                storage = memoryview(host_tensor.numpy())
                if not self._q_put(self._publish_queue, (entries, storage, host_tensor, slot, is_final)):
                    storage.release()
                    del host_tensor
                    self._free_slots.put(slot)
                    break
        except BaseException as error:
            self._record_error(error)
            try:
                stream.synchronize()
            except Exception:
                pass

    def _publish_loop(self) -> None:
        dev_idx = self._encoder.device.index
        bind_thread_to_device_numa(dev_idx)
        try:
            while True:
                ok, work = self._q_get(self._publish_queue)
                if not ok or work is None:
                    break
                entries, storage, host_tensor, slot, is_final = work
                try:
                    self._writer.add_encoded_slab(entries, storage, sync=is_final, device_index=dev_idx)
                finally:
                    storage.release()
                    del storage, host_tensor
                    if slot is not None:
                        self._free_slots.put(slot)
        except BaseException as error:
            self._record_error(error)

    def _drain_queues(self) -> None:
        """Release any queued GPU items and pinned slab memoryviews after threads exit on failure/abort."""
        while True:
            try:
                self._finalize_queue.get_nowait()
            except queue.Empty:
                break
        while True:
            try:
                work = self._publish_queue.get_nowait()
            except queue.Empty:
                break
            if work is not None:
                _, storage, _, slot, _ = work
                with contextlib.suppress(BufferError, ValueError):
                    storage.release()
                if slot is not None:
                    with contextlib.suppress(queue.Full):
                        self._free_slots.put_nowait(slot)

    def finish(self) -> StreamingPublishSummary:
        """Flush any remaining tensors, drain Stage 2 & Stage 3, and record encoder finalization metrics."""
        if self._closed:
            raise RuntimeError("StreamingPublisher is already closed")
        self._closed = True
        try:
            self._check_error()
            tail_started = time.monotonic()
            if self._pending_items:
                self._flush_pending(is_final=True)
            self._q_put(self._finalize_queue, None)
            self._finalize_thread.join()
            self._encoder._pending_keepalive.clear()
            after_finalize = time.monotonic()
            finalize_tail_s = after_finalize - tail_started
            self._q_put(self._publish_queue, None)
            self._publish_thread.join()
            publish_tail_s = time.monotonic() - after_finalize
            self._check_error()
        except BaseException:
            self._failed.set()
            self._finalize_thread.join()
            self._publish_thread.join()
            self._drain_queues()
            self._pending_items.clear()
            self._pending_names.clear()
            if self._encoder._finalize_stream is not None:
                with contextlib.suppress(Exception):
                    self._encoder._finalize_stream.synchronize()
            with contextlib.suppress(Exception):
                self._encoder.stream.synchronize()
            self._encoder._pending_keepalive.clear()
            raise

        self._transfer_bytes["encoded_d2h_bytes"] = self._final_payload_d2h_bytes
        self._encoder.finalization_metrics = {
            "finalize_wall_s": finalize_tail_s,
            "outer_zstd_frames": self._outer_zstd_frames,
            "outer_zstd_wall_s": self._outer_zstd_wall_s,
            "pack_d2h_wall_s": self._pack_d2h_wall_s,
            "resident_inner_hbm_bytes": self._peak_resident_inner_hbm_bytes,
            "final_payload_d2h_bytes": self._final_payload_d2h_bytes,
            "outer_zstd_metadata_wait_s": self._outer_zstd_metadata_wait_s,
            "payload_d2h_wait_s": self._payload_d2h_wait_s,
            "stream_chunks": self._chunk_count,
        }
        return StreamingPublishSummary(
            encode_wall_s=self._encode_wall_s,
            submit_wait_s=self._submit_wait_s,
            finalize_tail_s=finalize_tail_s,
            publish_tail_s=publish_tail_s,
            changed_bytes=self._changed_bytes,
            transfer_bytes=dict(self._transfer_bytes),
        )

    def abort(self) -> None:
        """Stop all background stages and drain GPU streams cleanly after an upstream failure."""
        if self._closed:
            return
        self._closed = True
        self._failed.set()
        self._finalize_thread.join()
        self._publish_thread.join()
        self._drain_queues()
        self._pending_items.clear()
        self._pending_names.clear()
        if self._encoder._finalize_stream is not None:
            with contextlib.suppress(Exception):
                self._encoder._finalize_stream.synchronize()
        with contextlib.suppress(Exception):
            self._encoder.stream.synchronize()
        self._encoder._pending_keepalive.clear()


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
