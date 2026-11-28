"""CUDA-only cross-tensor XOR/compression from immutable canonical byte snapshots.

One owner uploads pinned baselines and reuses current GPU tensors when available.
Owner-wide finalization optionally adds Zstd and returns one pinned wire slab.
The encoder does not hash or copy canonical weights back to the CPU.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch
import triton
import triton.language as tl

from miles.utils.gpu_delta.nvcomp import NvcompCompressor
from miles.utils.gpu_delta.publication import CODECS, FRAME_BYTES, PublicationWriter, validate_frame_bytes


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


def _xor_frames(previous_gpu, current_gpu, frame_bytes, keepalive):
    frames, owners, new_frames = [], [], []
    for index, (previous, current) in enumerate(zip(previous_gpu, current_gpu, strict=True)):
        old_parts = list(previous.split(frame_bytes)) if previous.numel() else []
        new_parts = list(current.split(frame_bytes)) if current.numel() else []
        new_frames.extend(new_parts)
        frames.extend(old_parts)
        owners.extend((index, offset * frame_bytes) for offset in range(len(old_parts)))
    lengths = [frame.numel() for frame in frames]
    parameters = torch.empty((3, len(frames)), dtype=torch.int64, device="cpu", pin_memory=True)
    parameters.numpy()[:] = [
        [frame.data_ptr() for frame in frames],
        [frame.data_ptr() for frame in new_frames],
        lengths,
    ]
    keepalive["host"] = parameters
    keepalive["device"] = parameters.to(previous_gpu[0].device, non_blocking=True)
    tile_bytes = 1 << 16
    tiles = (max(lengths) + tile_bytes - 1) // tile_bytes
    counts = torch.empty((len(frames), tiles), dtype=torch.int32, device=previous_gpu[0].device)
    # Mutate only uploaded old scratch. Parallel 64 KiB tiles reduce counts in
    # registers, avoiding a model-sized count buffer or another host fence.
    _xor_count_kernel[(len(frames), tiles)](
        keepalive["device"], counts, len(frames), TILE=tile_bytes, BLOCK=4096, num_warps=4
    )
    return frames, owners, counts.sum(dim=1, dtype=torch.int64)


def _select_payloads(tensors, frames, owners, batch, sizes, counts):
    descriptions, groups = [[] for _ in tensors], [[] for _ in tensors]
    changed = [0] * len(tensors)
    for (owner, offset), frame, output, size, count in zip(owners, frames, batch.outputs, sizes, counts, strict=True):
        if not 0 < size <= output.numel() or not 0 <= count <= frame.numel():
            raise RuntimeError("nvCOMP output size or changed-byte count is outside the frame")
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


def _copy_payload_slab(packed, transfer):
    # Retain both slabs through the completion fence, including partial failure.
    transfer["device"] = packed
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


def _pack_device_arenas(groups, zero):
    """Compact aligned tensor arenas in one GPU copy, with no trailing padding.

    Returned views retain only the selected bytes, so large canonical scratch and
    worst-case compression outputs can be released before the next input batch.
    """
    pieces, locations, frame_offsets, total = [], [], [], 0
    for group in groups:
        offsets = []
        if not group:
            locations.append((total, 0))
            frame_offsets.append(offsets)
            continue
        start = (total + 15) // 16 * 16
        if start > total:
            pieces.append(zero[: start - total])
        total = start
        for payload in group:
            offset = (total + 15) // 16 * 16
            if offset > total:
                pieces.append(zero[: offset - total])
            pieces.append(payload)
            offsets.append(offset - start)
            total = offset + payload.numel()
        locations.append((start, total - start))
        frame_offsets.append(offsets)
    if not pieces:
        return [None] * len(groups), frame_offsets, None
    arena = torch.cat(pieces) if len(pieces) > 1 else pieces[0].clone()
    return [arena[start : start + size] if size else None for start, size in locations], frame_offsets, arena


def _device_results(tensors, descriptions, groups, changed, padding, metrics):
    arenas, offsets, _ = _pack_device_arenas(groups, padding)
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
        self._host_meta = None
        self._last_slab = None
        inner_codec, outer_codec = CODECS[codec]
        self.compressor = NvcompCompressor(inner_codec, self.device)
        self.outer_compressor = NvcompCompressor(outer_codec, self.device) if outer_codec else None
        self.finalization_metrics = {}
        with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
            self._alignment_padding = torch.zeros(15, dtype=torch.uint8, device=self.device)
        if frame_bytes % self.compressor.alignments.input:
            raise ValueError("GPU delta frame_bytes must preserve nvCOMP input alignment")
        if self.outer_compressor is not None and 16 % self.outer_compressor.alignments.input:
            raise RuntimeError("GPU outer Zstd input alignment exceeds the wire contract")

    def _host_metadata_buffer(self, rows: int, cols: int) -> torch.Tensor:
        needed = rows * cols
        if self._host_meta is None or self._host_meta.numel() < needed:
            capacity = max(needed, self._host_meta.numel() * 2 if self._host_meta is not None else needed)
            self._host_meta = torch.empty(capacity, dtype=torch.int64, device="cpu", pin_memory=True)
        return self._host_meta[:needed].view(rows, cols)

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
            with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
                previous_gpu = [previous.to(self.device, non_blocking=True) for previous, _ in tensors]
                current_gpu = [current.to(self.device, non_blocking=True) for _, current in tensors]
                for _, current in tensors:
                    if current.device.type == "cuda":
                        current.record_stream(self.stream)
                frames, owners, counts = _xor_frames(previous_gpu, current_gpu, self.frame_bytes, xor_metadata)
                # Compact output bounds avoid reserving max-frame HBM for small tensors in mixed batches.
                batch = self.compressor.compress(frames, self.stream, compact_outputs=True)
                metadata = torch.stack((counts, batch.sizes, batch.statuses.to(torch.int64)))
                host_metadata = self._host_metadata_buffer(metadata.shape[0], metadata.shape[1])
                host_metadata.copy_(metadata, non_blocking=True)
                self._event.record(self.stream)
            wait_started = time.monotonic()
            self._event.synchronize()
            metadata_wait_s = time.monotonic() - wait_started
            host_counts, sizes, statuses = host_metadata.tolist()
            if any(status != 0 for status in statuses):
                raise RuntimeError(f"nvCOMP {self.compressor.codec} compression failed: statuses={statuses}")
            descriptions, groups, changed = _select_payloads(tensors, frames, owners, batch, sizes, host_counts)
            with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
                # Compaction and owner-wide outer compression share this stream;
                # no payload fence or inner-payload D2H is needed between input batches.
                return _device_results(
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
                )
        except Exception:
            # All pinned inputs, metadata, slab owners and nvCOMP pointer tables
            # remain referenced until even partially enqueued work is drained.
            self.stream.synchronize()
            raise

    def _compress_outer(self, groups, frames):
        try:
            with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
                batch = self.outer_compressor.compress(frames, self.stream, compact_outputs=True)
                metadata = torch.stack((batch.sizes, batch.statuses.to(torch.int64)))
                host = self._host_metadata_buffer(metadata.shape[0], metadata.shape[1])
                host.copy_(metadata, non_blocking=True)
                self._event.record(self.stream)
            waiting = time.monotonic()
            self._event.synchronize()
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

    def finish_device(self, tensors: list[DeviceEncodedTensor]):
        """Optionally Zstd-wrap, then pack all owner tensors into one pinned slab."""
        self._last_slab = None
        started, transfer = time.monotonic(), {}
        wrapped = self.outer_compressor is not None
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
            with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
                arenas, offsets, packed = _pack_device_arenas(encoded_groups, self._alignment_padding)
                # Retain alignment and perform only one owner-wide D2H.
                _copy_payload_slab(packed, transfer)
                self._event.record(self.stream)
            waiting = time.monotonic()
            self._event.synchronize()
            payload_wait = time.monotonic() - waiting
            pack_wall = time.monotonic() - pack_started
        except Exception:
            self.stream.synchronize()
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
