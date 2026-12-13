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

from miles.utils.gpu_delta.nvcomp import NvcompCompressor
from miles.utils.gpu_delta.publication import CODECS, FRAME_BYTES, PublicationWriter, validate_frame_bytes
from miles.utils.gpu_delta.transfer import (
    BATCH_MEMCPY_MAX_SPANS,
    BATCH_MEMCPY_MIN_MEAN_SPAN_BYTES,
    GATHER_MAX_CTAS,
    PinnedByteBuffer,
    PinnedInt64Buffer,
    batch_memcpy_h2d_async,
    batch_memcpy_h2d_available,
    compiled_gather_h2d,
    compiled_pack_gpu,
    preferred_device_numa,
    split_copy_spans,
    stage_span_table,
)

_PACK_KERNEL_MIN_SLICES = 16
_H2D_GATHER_MIN_SPANS = 8
_XOR_TILE_BYTES = 1 << 16
_XOR_BLOCK = 4096


def _create_inner_compressor(inner_codec: str, device: torch.device, frame_bytes: int):
    """Instantiate the inner-frame compressor for ``inner_codec``."""
    del frame_bytes
    return NvcompCompressor(inner_codec, device)


# Batch cardinality is runtime data, not a new compilation per batch shape.
@triton.jit(do_not_specialize=["nframes"])
def _xor_count_kernel(parameters, counts, nframes, TILE: tl.constexpr, BLOCK: tl.constexpr):
    frame = tl.program_id(0)
    tile = tl.program_id(1)
    previous = tl.load(parameters + frame).to(tl.pointer_type(tl.uint8))
    current = tl.load(parameters + nframes + frame).to(tl.pointer_type(tl.uint8))
    length = tl.load(parameters + 2 * nframes + frame)
    lanes = tl.arange(0, BLOCK)
    changed = tl.zeros((BLOCK,), dtype=tl.int32)
    for base in range(tile * TILE, tl.minimum((tile + 1) * TILE, length), BLOCK):
        offset = base + lanes
        valid = offset < length
        delta = tl.load(previous + offset, valid, other=0) ^ tl.load(current + offset, valid, other=0)
        tl.store(previous + offset, delta, valid)
        # Invalid lanes load 0 ^ 0 == 0, so (delta != 0) already excludes out-of-bounds lanes.
        changed += (delta != 0).to(tl.int32)
    tl.store(counts + frame * tl.num_programs(1) + tile, tl.sum(changed, axis=0))


@lru_cache(maxsize=None, typed=True)
def _compiled_xor_count(device_index: int):
    """Precompile the XOR+count kernel once per device outside timed sync."""
    with torch.cuda.device(device_index):
        kernel = _xor_count_kernel.warmup(
            torch.int64,
            torch.int32,
            1,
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
    """Upload pinned CPU snapshots with contiguous-span coalescing and 1-launch Triton gather fallback.

    Already-CUDA tensors pass through untouched (recording ``stream``). Adjacent CPU tensors that
    share one contiguous pinned slab coalesce into a single ``cudaMemcpyAsync``; when many disjoint
    pinned CPU tensors remain (> ``_H2D_GATHER_MIN_SPANS``), one Triton kernel gathers all of them
    into a single 16-byte-aligned device buffer at full PCIe line rate.
    """
    result = [None] * len(items)
    cpu_indices = []
    for idx, tensor in enumerate(items):
        if tensor.device.type == "cuda":
            tensor.record_stream(stream)
            result[idx] = tensor
        elif tensor.numel() == 0:
            result[idx] = torch.empty(0, dtype=torch.uint8, device=device)
        else:
            cpu_indices.append(idx)
    if not cpu_indices:
        return result

    # Coalesce adjacent CPU tensors that sit back-to-back in the same pinned storage.
    spans = []  # (storage_key, base_ptr, total_len, [(result_idx, rel_off, length, tensor), ...])
    for idx in cpu_indices:
        t = items[idx]
        ptr = t.data_ptr()
        nbytes = t.numel()
        skey = t.untyped_storage().data_ptr()
        if spans and spans[-1][0] == skey and spans[-1][1] + spans[-1][2] == ptr:
            prev_skey, prev_ptr, prev_len, members = spans[-1]
            members.append((idx, prev_len, nbytes, t))
            spans[-1] = (prev_skey, prev_ptr, prev_len + nbytes, members)
        else:
            spans.append((skey, ptr, nbytes, [(idx, 0, nbytes, t)]))

    if len(spans) <= _H2D_GATHER_MIN_SPANS:
        for _, base_ptr, total_len, members in spans:
            if len(members) == 1:
                idx, _, _, t = members[0]
                result[idx] = t.to(device, non_blocking=True)
            else:
                first_t = members[0][3]
                storage = first_t.untyped_storage()
                rel_start = base_ptr - storage.data_ptr()
                slab_view = torch.empty(0, dtype=torch.uint8, device="cpu").set_(
                    storage, rel_start, (total_len,), (1,)
                )
                keepalive_list.append(slab_view)
                # Ensure 16-byte alignment for every member view if any member starts unaligned.
                if all(rel_off % 16 == 0 for _, rel_off, _, _ in members):
                    gpu_slab = slab_view.to(device, non_blocking=True)
                    for idx, rel_off, nbytes, _ in members:
                        result[idx] = gpu_slab[rel_off : rel_off + nbytes]
                else:
                    for idx, _, _, t in members:
                        result[idx] = t.to(device, non_blocking=True)
        return result

    # Many disjoint pinned CPU tensors: gather into one 16-byte-aligned device buffer via 1 Triton launch.
    raw_srcs, raw_dsts, raw_lens = [], [], []
    locations = []
    total = 0
    for _, base_ptr, total_len, members in spans:
        if all(rel_off % 16 == 0 for _, rel_off, _, _ in members):
            dst_start = (total + 15) // 16 * 16
            raw_srcs.append(base_ptr)
            raw_dsts.append(dst_start)
            raw_lens.append(total_len)
            for idx, rel_off, nbytes, _ in members:
                locations.append((idx, dst_start + rel_off, nbytes))
            total = dst_start + total_len
        else:
            for idx, _, nbytes, t in members:
                dst_start = (total + 15) // 16 * 16
                raw_srcs.append(t.data_ptr())
                raw_dsts.append(dst_start)
                raw_lens.append(nbytes)
                locations.append((idx, dst_start, nbytes))
                total = dst_start + nbytes

    gpu_buf = torch.empty(total, dtype=torch.uint8, device=device)
    if (
        batch_memcpy_h2d_available()
        and len(raw_lens) <= BATCH_MEMCPY_MAX_SPANS
        and total >= BATCH_MEMCPY_MIN_MEAN_SPAN_BYTES * len(raw_lens)
    ):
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
    for idx, dst_off, nbytes in locations:
        result[idx] = gpu_buf[dst_off : dst_off + nbytes]
    return result


def _xor_frames(previous_gpu, current_gpu, frame_bytes, keepalive, alloc_pinned=None):
    frames, owners, new_frames = [], [], []
    for index, (previous, current) in enumerate(zip(previous_gpu, current_gpu, strict=True)):
        old_parts = list(previous.split(frame_bytes)) if previous.numel() else []
        new_parts = list(current.split(frame_bytes)) if current.numel() else []
        new_frames.extend(new_parts)
        frames.extend(old_parts)
        owners.extend((index, offset * frame_bytes) for offset in range(len(old_parts)))
    lengths = [frame.numel() for frame in frames]
    parameters = (
        alloc_pinned((3, len(frames)))
        if alloc_pinned is not None
        else torch.empty((3, len(frames)), dtype=torch.int64, device="cpu", pin_memory=True)
    )
    parameters.numpy()[:] = [
        [frame.data_ptr() for frame in frames],
        [frame.data_ptr() for frame in new_frames],
        lengths,
    ]
    keepalive["host"] = parameters
    keepalive["device"] = parameters.to(previous_gpu[0].device, non_blocking=True)
    tiles = (max(lengths) + _XOR_TILE_BYTES - 1) // _XOR_TILE_BYTES
    counts = torch.empty((len(frames), tiles), dtype=torch.int32, device=previous_gpu[0].device)
    # Mutate only uploaded old scratch. Parallel 64 KiB tiles reduce counts in
    # registers, avoiding a model-sized count buffer or another host fence.
    kernel = _compiled_xor_count(previous_gpu[0].device.index)
    kernel[(len(frames), tiles, 1)](keepalive["device"], counts, len(frames))
    return frames, owners, counts.sum(dim=1, dtype=torch.int64)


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
        payload = output[:size]
        groups[owner].append(payload)
        descriptions[owner].append(
            {
                "decoded_offset": offset,
                "decoded_bytes": frame.numel(),
                "encoded_bytes": payload.numel(),
            }
        )
    return descriptions, groups, changed


def _copy_payload_slab(packed, transfer, alloc_host=None):
    # Retain both slabs through the completion fence, including partial failure.
    transfer["device"] = packed
    if alloc_host is not None:
        transfer["host"] = alloc_host(packed.numel())
    else:
        with preferred_device_numa(packed.device.index):
            transfer["host"] = torch.empty(packed.numel(), dtype=torch.uint8, device="cpu", pin_memory=True)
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


def _pack_spans_gpu(src_ptrs, dst_offs, lens, total, device, stream, keepalive=None, alloc_pinned=None):
    """Pack disjoint GPU spans directly from NumPy pointer/offset/length arrays into one aligned arena."""
    arena = torch.empty(total, dtype=torch.uint8, device=device)
    if not len(lens):
        return arena
    s_arr, d_arr, l_arr = split_copy_spans(src_ptrs, dst_offs, lens)
    staged, dev_spans = stage_span_table(s_arr, d_arr, l_arr, device, alloc_pinned=alloc_pinned)
    if keepalive is not None:
        keepalive.extend((staged, dev_spans))
    active_stream = stream if stream is not None else torch.cuda.current_stream(device)
    kernel = compiled_pack_gpu(device.index)
    kernel[(len(l_arr), 1, 1)](
        arena.data_ptr(),
        total,
        dev_spans[0].data_ptr(),
        dev_spans[1].data_ptr(),
        dev_spans[2].data_ptr(),
        len(l_arr),
        stream=active_stream.cuda_stream,
    )
    return arena


def _pack_device_arenas(groups, zero, stream=None, keepalive=None, alloc_pinned=None):
    """Compact aligned tensor arenas in one GPU copy, with no trailing padding.

    Returned views retain only the selected bytes, so large canonical scratch and
    worst-case compression outputs can be released before the next input batch.
    """
    payloads, src_ptrs, dst_offs, lens = [], [], [], []
    locations, frame_offsets, total = [], [], 0
    for group in groups:
        offsets = []
        if not group:
            locations.append((total, 0))
            frame_offsets.append(offsets)
            continue
        start = (total + 15) // 16 * 16
        total = start
        for payload in group:
            offset = (total + 15) // 16 * 16
            nbytes = payload.numel()
            if nbytes:
                payloads.append(payload)
                src_ptrs.append(payload.data_ptr())
                dst_offs.append(offset)
                lens.append(nbytes)
            offsets.append(offset - start)
            total = offset + nbytes
        locations.append((start, total - start))
        frame_offsets.append(offsets)
    if not payloads:
        return [None] * len(groups), frame_offsets, None
    if len(payloads) == 1:
        arena = payloads[0].clone()
        return [arena[start : start + size] if size else None for start, size in locations], frame_offsets, arena
    if len(payloads) <= _PACK_KERNEL_MIN_SLICES:
        pieces, pos = [], 0
        for payload, offset in zip(payloads, dst_offs, strict=True):
            if offset > pos:
                pieces.append(zero[: offset - pos])
            pieces.append(payload)
            pos = offset + payload.numel()
        arena = torch.cat(pieces)
        return [arena[start : start + size] if size else None for start, size in locations], frame_offsets, arena

    device = zero.device
    arena = torch.empty(total, dtype=torch.uint8, device=device)
    s_arr, d_arr, l_arr = split_copy_spans(src_ptrs, dst_offs, lens)
    staged, dev_spans = stage_span_table(s_arr, d_arr, l_arr, device, alloc_pinned=alloc_pinned)
    if keepalive is not None:
        keepalive.extend((staged, dev_spans, payloads))
    active_stream = stream if stream is not None else torch.cuda.current_stream(device)
    kernel = compiled_pack_gpu(device.index)
    kernel[(len(l_arr), 1, 1)](
        arena.data_ptr(),
        total,
        dev_spans[0].data_ptr(),
        dev_spans[1].data_ptr(),
        dev_spans[2].data_ptr(),
        len(l_arr),
        stream=active_stream.cuda_stream,
    )
    return [arena[start : start + size] if size else None for start, size in locations], frame_offsets, arena


def _device_results(
    tensors, descriptions, groups, changed, padding, metrics, stream=None, keepalive=None, alloc_pinned=None
):
    arenas, offsets, _ = _pack_device_arenas(
        groups, padding, stream=stream, keepalive=keepalive, alloc_pinned=alloc_pinned
    )
    result = _tensor_metrics(tensors, metrics)
    for entries, locations in zip(descriptions, offsets, strict=True):
        for entry, offset in zip(entries, locations, strict=True):
            entry["encoded_offset"] = offset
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
                frames, owners, counts = _xor_frames(
                    previous_gpu, current_gpu, self.frame_bytes, xor_metadata, self._xor_host_meta.view
                )
                # Compact output bounds avoid reserving max-frame HBM for small tensors in mixed batches.
                batch = self.compressor.compress(frames, self.stream, compact_outputs=True)
                metadata = torch.stack((counts, batch.sizes, batch.statuses.to(torch.int64)))
                host_metadata = self._host_meta.view(metadata.shape)
                host_metadata.copy_(metadata, non_blocking=True)
                self._event.record(self.stream)
            wait_started = time.monotonic()
            self._event.synchronize()
            self._pending_keepalive.clear()
            metadata_wait_s = time.monotonic() - wait_started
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
            # Keep pinned metadata and source payloads referenced until the next sync on self.stream.
            self._pending_keepalive.append((previous_gpu, batch.keepalive, pack_keepalive))
            return results
        except Exception:
            # All pinned inputs, metadata, slab owners and nvCOMP pointer tables
            # remain referenced until even partially enqueued work is drained.
            self.stream.synchronize()
            self._pending_keepalive.clear()
            raise

    def _compress_outer(self, groups, frames):
        try:
            with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
                batch = self.outer_compressor.compress(frames, self.stream, compact_outputs=True)
                metadata = torch.stack((batch.sizes, batch.statuses.to(torch.int64)))
                host = self._host_meta.view(metadata.shape)
                host.copy_(metadata, non_blocking=True)
                self._event.record(self.stream)
            waiting = time.monotonic()
            self._event.synchronize()
            self._pending_keepalive.clear()
            metadata_wait = time.monotonic() - waiting
            sizes, statuses = host.tolist()
            if any(status != 0 for status in statuses):
                raise RuntimeError(f"nvCOMP outer Zstd compression failed: statuses={statuses}")
            if any(not 0 < size <= output.numel() for size, output in zip(sizes, batch.outputs, strict=True)):
                raise RuntimeError("nvCOMP outer Zstd output size is outside the allocation")
            cursor, encoded_groups = 0, []
            for group in groups:
                encoded_groups.append(
                    [
                        output[:size]
                        for output, size in zip(
                            batch.outputs[cursor : cursor + len(group)],
                            sizes[cursor : cursor + len(group)],
                            strict=True,
                        )
                    ]
                )
                cursor += len(group)
            return encoded_groups, metadata_wait
        except Exception:
            # Keep metadata, outputs and temporary work alive until drained.
            self.stream.synchronize()
            raise

    def _finish_wrapped_spans(self, tensors, started, reuse_host_slab):
        """Fast array-based outer Zstd + GPU pack path avoiding per-frame Python Tensor views."""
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
            if nbytes <= FRAME_BYTES:
                in_ptrs.append(ptr)
                in_lens.append(nbytes)
                tensor_frame_counts.append(1)
            else:
                count = 0
                for off in range(0, nbytes, FRAME_BYTES):
                    in_ptrs.append(ptr + off)
                    in_lens.append(min(FRAME_BYTES, nbytes - off))
                    count += 1
                tensor_frame_counts.append(count)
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

        in_ptrs_np = np.asarray(in_ptrs, dtype=np.int64)
        in_lens_np = np.asarray(in_lens, dtype=np.int64)
        transfer = {}
        try:
            compression_started = time.monotonic()
            with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
                out_arena, out_offsets, out_bounds, sizes_dev, statuses_dev, outer_keepalive = (
                    self.outer_compressor.compress_spans(
                        in_ptrs_np, in_lens_np, self.stream, alloc_pinned=self._outer_params.view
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
            compression_wall = time.monotonic() - compression_started

            pack_started = time.monotonic()
            aligned_sizes = (sizes_np + 15) // 16 * 16
            frame_dst_offs = np.cumsum(aligned_sizes) - aligned_sizes
            total_packed = int(frame_dst_offs[-1] + sizes_np[-1])
            src_frame_ptrs = out_offsets + out_arena.data_ptr()
            pack_keepalive = [outer_keepalive]
            with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
                packed = _pack_spans_gpu(
                    src_frame_ptrs,
                    frame_dst_offs,
                    sizes_np,
                    total_packed,
                    self.device,
                    self.stream,
                    keepalive=pack_keepalive,
                    alloc_pinned=self._next_pack_metadata_buffer,
                )
                if reuse_host_slab:
                    _copy_payload_slab(packed, transfer, self._host_slab.view)
                else:
                    _copy_payload_slab(packed, transfer)
                self._event.record(self.stream)
            waiting = time.monotonic()
            self._event.synchronize()
            payload_wait = time.monotonic() - waiting
            pack_wall = time.monotonic() - pack_started
        except Exception:
            self.stream.synchronize()
            self._pending_keepalive.clear()
            raise

        self.finalization_metrics = {
            "finalize_wall_s": time.monotonic() - started,
            "outer_zstd_frames": n_frames,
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
            sizes_np.tolist(),
            frame_dst_offs.tolist(),
            transfer,
        )
        self._last_slab = (slab, slab_offsets)
        return results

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
        use_fast_outer = (
            wrapped
            and type(self.outer_compressor) is NvcompCompressor
            and "compress" not in self.outer_compressor.__dict__
        )
        if use_fast_outer:
            return self._finish_wrapped_spans(tensors, started, reuse_host_slab)
        transfer = {}
        # Unwrapped codecs already have aligned inner arenas; preserve them intact.
        # Wrapped codecs split only within natural tensor boundaries.
        groups = [
            (list(item.payload.split(FRAME_BYTES)) if wrapped else [item.payload]) if item.payload is not None else []
            for item in tensors
        ]
        frames = [frame for group in groups for frame in group]
        resident = {
            item.payload.untyped_storage().data_ptr(): item.payload.untyped_storage().nbytes()
            for item in tensors
            if item.payload is not None
        }
        if not frames:
            self.finalization_metrics = {
                "finalize_wall_s": time.monotonic() - started,
                "outer_zstd_frames": 0,
                "resident_inner_hbm_bytes": 0,
                "final_payload_d2h_bytes": 0,
                "outer_zstd_wall_s": 0.0,
                "pack_d2h_wall_s": 0.0,
            }
            return [(item.frames, memoryview(b""), None, item.changed, item.metrics) for item in tensors]
        try:
            compression_started = time.monotonic()
            encoded_groups, metadata_wait = self._compress_outer(groups, frames) if wrapped else (groups, 0.0)
            compression_wall = time.monotonic() - compression_started if wrapped else 0.0
            pack_started = time.monotonic()
            pack_keepalive = []
            with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
                arenas, offsets, packed = _pack_device_arenas(
                    encoded_groups,
                    self._alignment_padding,
                    stream=self.stream,
                    keepalive=pack_keepalive,
                    alloc_pinned=self._next_pack_metadata_buffer,
                )
                # Retain alignment and perform only one owner-wide D2H.
                if reuse_host_slab:
                    _copy_payload_slab(packed, transfer, self._host_slab.view)
                else:
                    _copy_payload_slab(packed, transfer)
                self._event.record(self.stream)
            waiting = time.monotonic()
            self._event.synchronize()
            self._pending_keepalive.clear()
            payload_wait = time.monotonic() - waiting
            pack_wall = time.monotonic() - pack_started
        except Exception:
            self.stream.synchronize()
            self._pending_keepalive.clear()
            raise
        self.finalization_metrics = {
            "finalize_wall_s": time.monotonic() - started,
            "outer_zstd_frames": len(frames) if wrapped else 0,
            "outer_zstd_wall_s": compression_wall,
            "pack_d2h_wall_s": pack_wall,
            "resident_inner_hbm_bytes": sum(resident.values()),
            "final_payload_d2h_bytes": transfer["host"].numel(),
            "outer_zstd_metadata_wait_s": metadata_wait,
            "payload_d2h_wait_s": payload_wait,
        }
        results, slab, slab_offsets = _finished_results(
            tensors, groups, encoded_groups, arenas, offsets, transfer, wrapped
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
                "frames": [
                    {
                        "encoded_offset": 0,
                        "encoded_bytes": size,
                        "decoded_offset": 0,
                        "decoded_bytes": in_lens[f_cursor],
                    }
                ],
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


def _finished_results(tensors, groups, encoded_groups, arenas, offsets, transfer, wrapped):
    storage, cursor, results, slab_offsets = memoryview(transfer["host"].numpy()), 0, [], []
    device_base = transfer["device"].data_ptr()
    for item, inputs, outputs, arena, starts in zip(tensors, groups, encoded_groups, arenas, offsets, strict=True):
        size = arena.numel() if arena is not None else 0
        start = arena.data_ptr() - device_base if arena is not None else cursor
        payload, outer = storage[start : start + size], None
        transfer_bytes = start + size - cursor
        cursor = start + size
        slab_offsets.append(start)
        if arena is not None:
            outer = dict(
                encoded_bytes=size,
                decoded_bytes=item.payload.numel(),
                frames=(
                    [
                        dict(
                            encoded_offset=frame_start,
                            encoded_bytes=output.numel(),
                            decoded_offset=index * FRAME_BYTES,
                            decoded_bytes=original.numel(),
                        )
                        for index, (original, output, frame_start) in enumerate(
                            zip(inputs, outputs, starts, strict=True)
                        )
                    ]
                    if wrapped
                    else []
                ),
            )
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
        for batch in batches:
            names.extend(batch)
            # Re-pin pageable _hf_snapshot entries one bounded batch at a time when needed.
            pairs = [
                (
                    base[name].pin_memory() if base[name].numel() and not base[name].is_pinned() else base[name],
                    target[name],
                )
                for name in batch
            ]
            encoded.extend(encoder.encode_device(pairs))
        finalized = encoder.finish_device(encoded)
        slab = (
            encoder.take_last_slab()
            if isinstance(GpuBatchEncoder, type) and isinstance(encoder, GpuBatchEncoder)
            else None
        )
        return cls(
            list(zip(names, finalized, strict=True)),
            {name: np.bitwise_xor(base[name].numpy(), target[name].numpy()).tobytes() for name in raw_names},
            encoder.codec,
            encoder.frame_bytes,
            slab=slab,
        )

    def write(self, directory, metadata, owner, plan):
        writer = PublicationWriter(directory, owner=owner, codec=self.codec, frame_bytes=self.frame_bytes, **metadata)
        try:
            if self.slab is not None:
                slab_view, slab_offsets = self.slab
                writer.add_encoded_slab(
                    (
                        (name, result[0], slab_offset, result[2], result[3], plan[name])
                        for (name, result), slab_offset in zip(self.matrices, slab_offsets, strict=True)
                    ),
                    slab_view,
                )
            else:
                for name, result in self.matrices:
                    writer.add_encoded_tensor(name, *result[:4], plan[name])
            for name, value in self.raw.items():
                writer.add_raw_xor_tensor(name, value, plan[name])
            return writer.finish_shard()
        finally:
            writer.close()
