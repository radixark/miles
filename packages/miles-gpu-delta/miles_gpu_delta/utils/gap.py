"""Gap frames: sparse changed-byte codec with fused XOR encoding and descriptor-aware direct scatter.

A frame with ``n`` changed bytes encodes to ``(gap_bytes + 1) * n`` bytes: the changes' gaps as
``gap_bytes`` little-endian byte planes (1 for ``<= 256 B``, 2 for ``<= 64 KiB``, 3 for ``<= 16 MiB``,
with the first change's gap equal to its position), then the ``n`` changed values. An unchanged frame
encodes to nothing.

Sender:
  - ``GapCompressor`` implements both standalone ``compress()`` and a fused
    ``encode_precounted_arrays()`` path used by ``GpuBatchEncoder`` where
    ``_xor_count_kernel(..., RECORD_LAST=True)`` computes per-tile ``(counts, last_positions)`` in
    the XOR pass without per-frame ``.split()`` tensor views. Because a gap frame's encoded length is
    deterministically ``(gap_bytes + 1) * count``, one host readback of ``counts`` sizes the exact
    compact zero-padded output slab, skips unchanged frames completely, and launches
    ``_encode_active_frames`` directly into it with zero extra syncs or compaction.

Receiver:
  - ``codec.GapDecoder`` runs Triton kernels on CUDA SMs (no DE path).
  - All CUDA bindings with invertible canonical slices (1D contiguous, 2D row-strided, arbitrary ND
    strictly nested strided sources mapped to 1D/2D/ND affine destinations, including FlashInfer MoE
    shuffles, NVFP4 ``blocked_2d`` scales, and multi-destination targets) bypass dense decoded scratch
    via two-pass direct apply:
      1. ``_validate_gap_frames`` validates overlapping gap frames in place inside the compressed
         input slot.
      2. Behind the sticky error gate, ``_scatter_xor_gap_frames`` scatter-XORs changed bytes directly
         into live weights using compact per-contract affine descriptors with specialized fast paths
         for 1D->1D, 1D->2D inner-contiguous, and 2D-strided->1D layouts.
  - CPU targets (or any non-invertible binding) fall back per tensor to dense ``_decode_frames`` with
    vectorized ``uint64`` zeroing, shrinking paused HBM scratch to fallback tensors only (0 bytes when
    all active tensors are CUDA).
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch
import triton
import triton.language as tl

from miles_gpu_delta.utils.nvcomp import CompressionBatch, _Alignments
from miles_gpu_delta.utils.publication import FRAME_BYTES
from miles_gpu_delta.utils.transfer import PinnedInt64Buffer

# Maximum frame length representable in 3-byte gaps; publications currently cap frame_bytes at 4 MiB.
MAX_FRAME_BYTES = 1 << 24
# Frames start 16-byte aligned on sender outputs and dense fallback decoded slots.
ALIGNMENT = 16
_TILE = 1 << 16
_BLOCK = 1 << 12
_ZERO_U64_BLOCK = 1 << 10  # 1024 uint64s = 8 KiB per loop iteration
_DECODE_BLOCK = 1 << 10
_UINT32_MAX = tl.constexpr(0xFFFFFFFF)

# Descriptor modes for _scatter_xor_gap_frames (all keyed solely by contract, no source_offset):
#   DESC_MODE_AFFINE: general nested strided src (ss, st) and affine dst (ts, tt)
#   DESC_MODE_CONTIGUOUS: contiguous src (ss=(N,), st=(1,)) and contiguous dst (ts=(N,), tt=(1,))
#   DESC_MODE_CONTIG_TO_2D_INNER: contiguous src and 2D inner-contiguous dst (len(ts)==2, tt[1]==1)
#   DESC_MODE_2D_STRIDED_TO_CONTIG: 2D row-strided src (len(ss)==2, st[1]==1) and contiguous dst
#   DESC_MODE_CONTIGUOUS_SRC: contiguous src and general ND affine dst (ts, tt)
DESC_MODE_AFFINE = 0
DESC_MODE_CONTIGUOUS = 1
DESC_MODE_CONTIG_TO_2D_INNER = 2
DESC_MODE_2D_STRIDED_TO_CONTIG = 3
DESC_MODE_CONTIGUOUS_SRC = 4
_DESC_HEADER_LEN = tl.constexpr(5)


def gap_bytes_for_frame(frame_bytes: int) -> int:
    """Number of little-endian gap byte planes needed for frames up to ``frame_bytes`` bytes."""
    if type(frame_bytes) is not int or not 0 < frame_bytes <= MAX_FRAME_BYTES:
        raise ValueError(f"Gap frame_bytes must be an integer in (0, {MAX_FRAME_BYTES}]")
    return max(1, ((frame_bytes - 1).bit_length() + 7) // 8)


@triton.jit
def _maximum(a, b):
    return tl.maximum(a, b)


@triton.jit
def _fast_div(num, den, small_u32):
    if small_u32:
        return (num.to(tl.uint32) // den.to(tl.uint32)).to(tl.int64)
    else:
        return num // den


@triton.jit(do_not_specialize=["nframes"])
def _count_changes(frames, nframes, counts, last_positions, TILE: tl.constexpr, BLOCK: tl.constexpr):
    """Standalone count pass: each tile's changed bytes and last changed position (-1 if unchanged)."""
    frame = tl.program_id(0)
    tile = tl.program_id(1)
    source = tl.load(frames + frame).to(tl.pointer_type(tl.uint8))
    length = tl.load(frames + nframes + frame).to(tl.int32)
    lanes = tl.arange(0, BLOCK)
    count = tl.zeros((BLOCK,), dtype=tl.int32)
    last = tl.full((), -1, tl.int32)
    for start in range(tile * TILE, tl.minimum((tile + 1) * TILE, length), BLOCK):
        offsets = start + lanes
        changed = tl.load(source + offsets, offsets < length, other=0) != 0
        count += changed.to(tl.int32)
        last = tl.maximum(last, tl.max(tl.where(changed, offsets, -1), axis=0))
    idx = frame * tl.num_programs(1) + tile
    tl.store(counts + idx, tl.sum(count, axis=0))
    tl.store(last_positions + idx, last)


@triton.jit(do_not_specialize=["nactive", "tiles"])
def _encode_active_frames(
    active_meta,
    nactive,
    counts,
    last_positions,
    tiles,
    GAP_BYTES: tl.constexpr,
    TILES: tl.constexpr,
    TILE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Encode active (changed) frames directly into the compact output slab.

    ``active_meta`` is a packed ``(4, nactive)`` int64 table:
      row 0: source frame GPU pointer
      row 1: frame length (bytes)
      row 2: output GPU pointer in the compact slab
      row 3: original frame index into ``counts`` / ``last_positions``
    """
    slot = tl.program_id(0)
    tile = tl.program_id(1)
    orig_frame = tl.load(active_meta + 3 * nactive + slot)
    if TILES == 1:
        changes = tl.load(counts + orig_frame)
        tile_has_changes = changes > 0
        rank = tl.zeros((), tl.int32)
        last = tl.zeros((), tl.int32)
    else:
        indices = tl.arange(0, TILES)
        present = indices < tiles
        tile_counts = tl.load(counts + orig_frame * tiles + indices, present, other=0)
        tile_has_changes = tl.sum(tl.where(indices == tile, tile_counts, 0), axis=0) > 0
        changes = tl.sum(tile_counts, axis=0)
        rank = tl.sum(tl.where(indices < tile, tile_counts, 0), axis=0)
        earlier = tl.load(last_positions + orig_frame * tiles + indices, present, other=-1)
        # Position 0 when no earlier change: the first change's gap is its position.
        last = tl.max(tl.where(indices < tile, earlier, 0), axis=0)
    if tile_has_changes:
        source = tl.load(active_meta + slot).to(tl.pointer_type(tl.uint8))
        length = tl.load(active_meta + nactive + slot).to(tl.int32)
        output = tl.load(active_meta + 2 * nactive + slot).to(tl.pointer_type(tl.uint8))
        lanes = tl.arange(0, BLOCK)
        for start in range(tile * TILE, tl.minimum((tile + 1) * TILE, length), BLOCK):
            offsets = start + lanes
            valid = offsets < length
            values = tl.load(source + offsets, valid, other=0)
            changed = values != 0
            block_count = tl.sum(changed.to(tl.int32), axis=0)
            if block_count > 0:
                changed_before = tl.load(source + offsets - 1, valid & (lanes > 0), other=0) != 0
                previous = tl.maximum(
                    tl.associative_scan(tl.where(changed_before, offsets - 1, -1), 0, _maximum), last
                )
                gaps = offsets - previous
                ranks = rank + tl.cumsum(changed.to(tl.int32), 0) - 1
                tl.store(output + ranks, (gaps & 0xFF).to(tl.uint8), changed)
                if GAP_BYTES >= 2:
                    tl.store(output + changes + ranks, ((gaps >> 8) & 0xFF).to(tl.uint8), changed)
                if GAP_BYTES >= 3:
                    tl.store(output + 2 * changes + ranks, ((gaps >> 16) & 0xFF).to(tl.uint8), changed)
                tl.store(output + GAP_BYTES * changes + ranks, values, changed)
                rank += block_count
                last = tl.maximum(last, tl.max(tl.where(changed, offsets, -1), axis=0))


@lru_cache(maxsize=None, typed=True)
def compiled_count_changes(device_index: int):
    """Precompile the standalone gap count kernel once per CUDA device."""
    with torch.cuda.device(device_index):
        kernel = _count_changes.warmup(
            torch.int64,
            1,
            torch.int32,
            torch.int32,
            TILE=_TILE,
            BLOCK=_BLOCK,
            grid=(1, 1, 1),
            num_warps=4,
        )
        _ = kernel.run
        return kernel


@lru_cache(maxsize=None, typed=True)
def compiled_encode_active(device_index: int, gap_bytes: int, tiles_pow2: int):
    """Precompile the active-frame gap encode kernel once per (device, gap_bytes, TILES)."""
    with torch.cuda.device(device_index):
        kernel = _encode_active_frames.warmup(
            torch.int64,
            1,
            torch.int32,
            torch.int32,
            1,
            GAP_BYTES=gap_bytes,
            TILES=tiles_pow2,
            TILE=_TILE,
            BLOCK=_BLOCK,
            grid=(1, 1, 1),
            num_warps=4,
        )
        _ = kernel.run
        return kernel


class GapCompressor:
    """``NvcompCompressor``-compatible sparse gap compressor with fused precounted XOR path."""

    codec = "gap"
    supports_precounted_xor = True

    def __init__(self, device: torch.device, frame_bytes: int = FRAME_BYTES):
        self.device = torch.device(device)
        if self.device.type != "cuda" or self.device.index is None:
            raise ValueError("GPU delta compressor requires an explicit CUDA device")
        self.frame_bytes = frame_bytes
        self.gap_bytes = gap_bytes_for_frame(frame_bytes)
        self.change_bytes = self.gap_bytes + 1
        self.alignments = _Alignments(input=ALIGNMENT, output=ALIGNMENT, temp=1)
        dev_idx = self.device.index
        self._table_buf = PinnedInt64Buffer(dev_idx)
        self._sizes_buf = PinnedInt64Buffer(dev_idx)
        self._active_meta_buf = (PinnedInt64Buffer(dev_idx), PinnedInt64Buffer(dev_idx))
        self._active_slot = 0
        self._event = torch.cuda.Event()
        # Prewarm standalone count and active encode kernels (1-tile and configured max-tile)
        # so smaller batches never trigger mid-sync Triton JIT recompilation.
        self._max_tiles_pow2 = triton.next_power_of_2(max(1, triton.cdiv(frame_bytes, _TILE)))
        compiled_count_changes(dev_idx)
        compiled_encode_active(dev_idx, self.gap_bytes, 1)
        if self._max_tiles_pow2 > 1:
            compiled_encode_active(dev_idx, self.gap_bytes, self._max_tiles_pow2)

    def compress(
        self, frames: list[torch.Tensor], stream: torch.cuda.Stream, compact_outputs: bool = False
    ) -> CompressionBatch:
        del compact_outputs
        if stream.device != self.device:
            raise ValueError("Compression stream/device mismatch")
        for frame in frames:
            if (
                frame.device != self.device
                or frame.dtype != torch.uint8
                or not frame.is_contiguous()
                or not 0 < frame.numel() <= self.frame_bytes
                or frame.data_ptr() % ALIGNMENT
            ):
                raise ValueError(
                    f"Gap frames must be 16-byte aligned contiguous CUDA uint8, with 1..{self.frame_bytes} bytes"
                )
        with torch.cuda.device(self.device), torch.cuda.stream(stream):
            return self._encode(frames, stream)

    def _encode(self, frames, stream):
        count = len(frames)
        statuses = torch.zeros(count, dtype=torch.int32, device=self.device)
        if not count:
            return CompressionBatch([], torch.empty(0, dtype=torch.int64, device=self.device), statuses, ())
        frame_bytes = [frame.numel() for frame in frames]
        tiles = triton.cdiv(max(frame_bytes), _TILE)
        dev_idx = self.device.index
        frame_ptrs = [frame.data_ptr() for frame in frames]
        table = self._table_buf.view((2, count))
        table.numpy()[:] = [frame_ptrs, frame_bytes]
        device_table = table.to(self.device, non_blocking=True)
        tile_counts = torch.empty((count, tiles), dtype=torch.int32, device=self.device)
        last_positions = torch.empty_like(tile_counts)
        count_kernel = compiled_count_changes(dev_idx)
        count_kernel[(count, tiles, 1)](device_table, count, tile_counts, last_positions)
        sizes = tile_counts.sum(dim=1, dtype=torch.int64).mul_(self.change_bytes)
        host_sizes = self._sizes_buf.view((count,))
        host_sizes.copy_(sizes, non_blocking=True)
        self._event.record(stream)
        self._event.synchronize()
        encoded = host_sizes.numpy().copy()
        aligned = (encoded + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT
        starts = np.cumsum(aligned) - aligned
        output = torch.zeros(int(aligned.sum()), dtype=torch.uint8, device=self.device)
        outputs = [output[start : start + size] for start, size in zip(starts.tolist(), encoded.tolist(), strict=True)]
        active = np.flatnonzero(encoded > 0)
        dev_meta = host_meta = None
        if active.size:
            nactive = int(active.size)
            slot = self._active_slot
            self._active_slot ^= 1
            host_meta = self._active_meta_buf[slot].view((4, nactive))
            meta_np = host_meta.numpy()
            meta_np[0] = np.asarray(frame_ptrs, dtype=np.int64)[active]
            meta_np[1] = np.asarray(frame_bytes, dtype=np.int64)[active]
            meta_np[2] = starts[active] + output.data_ptr()
            meta_np[3] = active
            dev_meta = host_meta.to(self.device, non_blocking=True)
            active_tiles = triton.cdiv(int(meta_np[1].max()), _TILE)
            tiles_pow2 = 1 if tiles == 1 else max(self._max_tiles_pow2, triton.next_power_of_2(tiles))
            encode_kernel = compiled_encode_active(dev_idx, self.gap_bytes, tiles_pow2)
            encode_kernel[(nactive, active_tiles, 1)](dev_meta, nactive, tile_counts, last_positions, tiles)
        keepalive = (
            frames,
            device_table,
            tile_counts,
            last_positions,
            dev_meta,
            host_meta,
            output,
        )
        return CompressionBatch(outputs, sizes, statuses, keepalive)

    def encode_precounted_arrays(
        self,
        src_ptrs_np: np.ndarray,
        lengths_np: np.ndarray,
        owners: list[tuple[int, int]],
        num_tensors: int,
        host_counts: np.ndarray,
        tile_counts: torch.Tensor,
        last_positions: torch.Tensor,
        stream: torch.cuda.Stream,
    ) -> tuple[list[list[dict]], list[torch.Tensor | None], list[int], tuple]:
        """Encode only changed frames directly from pre-computed pointer/length arrays into one compact GPU slab.

        Must be called on ``stream`` after ``host_counts`` has been synchronized once from
        ``_xor_count_kernel(..., RECORD_LAST=True)``. Avoids per-frame ``.split()`` tensor views,
        performs zero extra host syncs, and skips unchanged frames at launch.
        """
        if stream.device != self.device:
            raise ValueError("Compression stream/device mismatch")
        if np.any((host_counts < 0) | (host_counts > lengths_np)):
            raise RuntimeError("Inner codec changed-byte count is outside the frame")
        descriptions: list[list[dict]] = [[] for _ in range(num_tensors)]
        changed = [0] * num_tensors
        active_indices = np.flatnonzero(host_counts > 0)
        if not active_indices.size:
            return descriptions, [None] * num_tensors, changed, ()

        act_lengths = lengths_np[active_indices]
        if int(act_lengths.max()) > self.frame_bytes:
            raise ValueError(
                f"Gap frames must be 16-byte aligned contiguous CUDA uint8, with 1..{self.frame_bytes} bytes"
            )
        act_counts = host_counts[active_indices]
        act_enc = act_counts * self.change_bytes
        act_aligned = (act_enc + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT
        act_offs = np.cumsum(act_aligned) - act_aligned
        total = int(act_offs[-1] + act_enc[-1])

        # Every active frame starts 16B-aligned, so each tensor span is simply [first_off, last_end).
        t_start = [-1] * num_tensors
        t_end = [0] * num_tensors
        for idx, fl, cnt, enc_bytes, frame_off in zip(
            active_indices.tolist(),
            act_lengths.tolist(),
            act_counts.tolist(),
            act_enc.tolist(),
            act_offs.tolist(),
            strict=True,
        ):
            owner, decoded_offset = owners[idx]
            if t_start[owner] == -1:
                t_start[owner] = frame_off
            changed[owner] += cnt
            descriptions[owner].append(
                {
                    "decoded_offset": decoded_offset,
                    "decoded_bytes": fl,
                    "encoded_bytes": enc_bytes,
                    "encoded_offset": frame_off - t_start[owner],
                }
            )
            t_end[owner] = frame_off + enc_bytes

        nactive = int(active_indices.size)
        # Zero-initialize so 1-15 byte inter-frame alignment gaps are deterministic zeros for outer Zstd and SHA-256.
        output = torch.zeros(total, dtype=torch.uint8, device=self.device)
        out_base = output.data_ptr()
        slot = self._active_slot
        self._active_slot ^= 1
        host_meta = self._active_meta_buf[slot].view((4, nactive))
        meta_np = host_meta.numpy()
        meta_np[0] = src_ptrs_np[active_indices]
        meta_np[1] = act_lengths
        np.add(act_offs, out_base, out=meta_np[2])
        meta_np[3] = active_indices
        dev_meta = host_meta.to(self.device, non_blocking=True)

        tiles = tile_counts.shape[1]
        active_tiles = triton.cdiv(int(act_lengths.max()), _TILE)
        tiles_pow2 = 1 if tiles == 1 else max(self._max_tiles_pow2, triton.next_power_of_2(tiles))
        kernel = compiled_encode_active(self.device.index, self.gap_bytes, tiles_pow2)
        kernel[(nactive, active_tiles, 1)](dev_meta, nactive, tile_counts, last_positions, tiles)

        arenas = [output[t_start[i] : t_end[i]] if t_start[i] != -1 else None for i in range(num_tensors)]
        keepalive = (tile_counts, last_positions, dev_meta, host_meta, output)
        return descriptions, arenas, changed, keepalive


# ---------------------------------------------------------------------------
# Receiver kernels: dense fallback decode, in-place validate, descriptor scatter
# ---------------------------------------------------------------------------


@triton.jit
def _vec_affine_offset(index, desc, shape_off, stride_off, axes, small_idx):
    """Compute affine target byte offsets for a 1D vector of logical coordinates."""
    offset = tl.zeros(index.shape, dtype=tl.int64)
    if small_idx:
        rest32 = index.to(tl.uint32)
        axis32 = axes - 1
        while axis32 > 0:
            len32 = tl.load(desc + shape_off + axis32).to(tl.uint32)
            step32 = tl.load(desc + stride_off + axis32)
            q32 = rest32 // len32
            offset += (rest32 - q32 * len32).to(tl.int64) * step32
            rest32 = q32
            axis32 -= 1
        offset += rest32.to(tl.int64) * tl.load(desc + stride_off)
    else:
        rest64 = index
        axis64 = axes - 1
        while axis64 > 0:
            len64 = tl.load(desc + shape_off + axis64)
            step64 = tl.load(desc + stride_off + axis64)
            q64 = rest64 // len64
            offset += (rest64 - q64 * len64) * step64
            rest64 = q64
            axis64 -= 1
        offset += rest64 * tl.load(desc + stride_off)
    return offset


@triton.jit
def _load_gap_block(source, changes, index, live, GAP_BYTES: tl.constexpr):
    """Unpack one block of split ``GAP_BYTES``-byte delta gaps and 1-byte XOR values."""
    gaps = tl.load(source + index, live, other=0).to(tl.int64)
    if GAP_BYTES >= 2:
        gaps |= tl.load(source + changes + index, live, other=0).to(tl.int64) << 8
    if GAP_BYTES >= 3:
        gaps |= tl.load(source + 2 * changes + index, live, other=0).to(tl.int64) << 16
    values = tl.load(source + GAP_BYTES * changes + index, live, other=0)
    return gaps, values


# Every argument is a device address, as in nvCOMP's batched decompression call.
@triton.jit(do_not_specialize=["inputs", "encoded_sizes", "decoded_sizes", "actual_sizes", "outputs", "statuses"])
def _decode_frames(
    inputs,
    encoded_sizes,
    decoded_sizes,
    actual_sizes,
    outputs,
    statuses,
    GAP_BYTES: tl.constexpr,
    ZERO_U64_BLOCK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """One program per frame zeroes output in vectorized uint64 stores, then scatters changed values.

    A truncated change (encoded_size % (GAP_BYTES + 1) != 0), out-of-bounds position, repeated position,
    or zero value sets the frame's status; no store leaves the frame.
    """
    frame = tl.program_id(0)
    source = tl.load(inputs.to(tl.pointer_type(tl.int64)) + frame).to(tl.pointer_type(tl.uint8))
    enc_bytes = tl.load(encoded_sizes.to(tl.pointer_type(tl.int64)) + frame)
    length = tl.load(decoded_sizes.to(tl.pointer_type(tl.int64)) + frame)
    target_addr = tl.load(outputs.to(tl.pointer_type(tl.int64)) + frame)
    target = target_addr.to(tl.pointer_type(tl.uint8))

    # Vectorized uint64 zeroing on 16-byte-aligned output frame + byte tail.
    words = length // 8
    target_u64 = target_addr.to(tl.pointer_type(tl.uint64))
    zlanes = tl.arange(0, ZERO_U64_BLOCK)
    zvals = tl.zeros((ZERO_U64_BLOCK,), dtype=tl.uint64)
    for start in range(0, words, ZERO_U64_BLOCK):
        offsets = start + zlanes
        tl.store(target_u64 + offsets, zvals, offsets < words)
    tail_start = words * 8
    if tail_start < length:
        tlanes = tl.arange(0, 8)
        tl.store(target + tail_start + tlanes, tl.zeros((8,), dtype=tl.uint8), tail_start + tlanes < length)
    tl.debug_barrier()

    change_bytes: tl.constexpr = GAP_BYTES + 1
    bad_len = (enc_bytes < 0) | ((enc_bytes % change_bytes) != 0)
    changes = tl.where(bad_len, 0, enc_bytes // change_bytes)
    corrupt = bad_len.to(tl.int32)
    lanes = tl.arange(0, BLOCK)
    base = tl.zeros((), tl.int64)
    for first in range(0, changes, BLOCK):
        index = first + lanes
        live = index < changes
        gaps, values = _load_gap_block(source, changes, index, live, GAP_BYTES)
        positions = base + tl.cumsum(gaps, 0)
        inside = positions < length
        wrong = ~inside | ((index > 0) & (gaps == 0)) | (values == 0)
        corrupt |= tl.max((live & wrong).to(tl.int32), axis=0)
        tl.store(target + positions, values, live & inside)
        base += tl.sum(gaps, axis=0)
    tl.store(statuses.to(tl.pointer_type(tl.int32)) + frame, corrupt)
    tl.store(actual_sizes.to(tl.pointer_type(tl.int64)) + frame, length)


@triton.jit(do_not_specialize=["inputs", "encoded_sizes", "decoded_sizes", "actual_sizes", "statuses"])
def _validate_gap_frames(
    inputs,
    encoded_sizes,
    decoded_sizes,
    actual_sizes,
    statuses,
    GAP_BYTES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Validate gap frames in place inside the compressed input slot without a dense mask."""
    frame = tl.program_id(0)
    source = tl.load(inputs.to(tl.pointer_type(tl.int64)) + frame).to(tl.pointer_type(tl.uint8))
    enc_bytes = tl.load(encoded_sizes.to(tl.pointer_type(tl.int64)) + frame)
    length = tl.load(decoded_sizes.to(tl.pointer_type(tl.int64)) + frame)
    change_bytes: tl.constexpr = GAP_BYTES + 1
    bad_len = (enc_bytes < 0) | ((enc_bytes % change_bytes) != 0)
    changes = tl.where(bad_len, 0, enc_bytes // change_bytes)
    corrupt = bad_len.to(tl.int32)
    lanes = tl.arange(0, BLOCK)
    base = tl.zeros((), tl.int64)
    for first in range(0, changes, BLOCK):
        index = first + lanes
        live = index < changes
        gaps, values = _load_gap_block(source, changes, index, live, GAP_BYTES)
        positions = base + tl.cumsum(gaps, 0)
        inside = positions < length
        wrong = ~inside | ((index > 0) & (gaps == 0)) | (values == 0)
        corrupt |= tl.max((live & wrong).to(tl.int32), axis=0)
        base += tl.sum(gaps, axis=0)
    tl.store(statuses.to(tl.pointer_type(tl.int32)) + frame, corrupt)
    tl.store(actual_sizes.to(tl.pointer_type(tl.int64)) + frame, length)


@triton.jit(
    do_not_specialize=[
        "inputs",
        "encoded_sizes",
        "job_frames",
        "job_rel_bases",
        "job_desc_offs",
        "job_targets",
        "descriptors",
        "error",
    ]
)
def _scatter_xor_gap_frames(
    inputs,
    encoded_sizes,
    job_frames,
    job_rel_bases,
    job_desc_offs,
    job_targets,
    descriptors,
    error,
    GAP_BYTES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Scatter-XOR validated gap frames directly into live CUDA weights via affine descriptors."""
    if tl.load(error.to(tl.pointer_type(tl.int32))) == 0:
        job = tl.program_id(0)
        frame = tl.load(job_frames.to(tl.pointer_type(tl.int64)) + job)
        rel_base = tl.load(job_rel_bases.to(tl.pointer_type(tl.int64)) + job)
        desc_off = tl.load(job_desc_offs.to(tl.pointer_type(tl.int64)) + job)
        target = tl.load(job_targets.to(tl.pointer_type(tl.int64)) + job).to(tl.pointer_type(tl.uint8))

        change_bytes: tl.constexpr = GAP_BYTES + 1
        source = tl.load(inputs.to(tl.pointer_type(tl.int64)) + frame).to(tl.pointer_type(tl.uint8))
        changes = tl.load(encoded_sizes.to(tl.pointer_type(tl.int64)) + frame) // change_bytes

        desc = descriptors.to(tl.pointer_type(tl.int64)) + desc_off
        mode = tl.load(desc + 0)
        size = tl.load(desc + 1)
        src_span = tl.load(desc + 2)
        src_axes = tl.load(desc + 3)
        dst_axes = tl.load(desc + 4)

        lanes = tl.arange(0, BLOCK)
        base = tl.zeros((), tl.int64)

        if mode == 1:
            # 1D contiguous source -> 1D contiguous destination.
            for first in range(0, changes, BLOCK):
                if rel_base + base < size:
                    index = first + lanes
                    live = index < changes
                    gaps, values = _load_gap_block(source, changes, index, live, GAP_BYTES)
                    positions = base + tl.cumsum(gaps, 0)
                    rel = rel_base + positions
                    in_slice = live & (rel >= 0) & (rel < size)
                    if tl.sum(in_slice.to(tl.int32), axis=0) > 0:
                        dst = target + tl.where(in_slice, rel, 0)
                        previous = tl.load(dst, in_slice, other=0)
                        tl.store(dst, previous ^ values, in_slice)
                    base += tl.sum(gaps, axis=0)
        elif mode == 2:
            # 1D contiguous source -> 2D inner-contiguous destination (e.g. FlashInfer MoE swap-AB).
            dst_shape_off = _DESC_HEADER_LEN + 2 * src_axes
            dst_stride_off = dst_shape_off + dst_axes
            inner_len = tl.load(desc + dst_shape_off + 1)
            outer_stride = tl.load(desc + dst_stride_off)
            small_idx = size <= _UINT32_MAX
            for first in range(0, changes, BLOCK):
                if rel_base + base < size:
                    index = first + lanes
                    live = index < changes
                    gaps, values = _load_gap_block(source, changes, index, live, GAP_BYTES)
                    positions = base + tl.cumsum(gaps, 0)
                    rel = rel_base + positions
                    in_slice = live & (rel >= 0) & (rel < size)
                    if tl.sum(in_slice.to(tl.int32), axis=0) > 0:
                        k = tl.where(in_slice, rel, 0)
                        q = _fast_div(k, inner_len, small_idx)
                        dst = target + q * outer_stride + (k - q * inner_len)
                        previous = tl.load(dst, in_slice, other=0)
                        tl.store(dst, previous ^ values, in_slice)
                    base += tl.sum(gaps, axis=0)
        elif mode == 3:
            # 2D row-strided source -> 1D contiguous destination (e.g. TP/ETP column-sharded weights).
            src_rows = tl.load(desc + _DESC_HEADER_LEN)
            src_cols = tl.load(desc + _DESC_HEADER_LEN + 1)
            src_stride = tl.load(desc + _DESC_HEADER_LEN + 2)
            small_span = src_span <= _UINT32_MAX
            for first in range(0, changes, BLOCK):
                if rel_base + base < src_span:
                    index = first + lanes
                    live = index < changes
                    gaps, values = _load_gap_block(source, changes, index, live, GAP_BYTES)
                    positions = base + tl.cumsum(gaps, 0)
                    rel = rel_base + positions
                    in_span = live & (rel >= 0) & (rel < src_span)
                    if tl.sum(in_span.to(tl.int32), axis=0) > 0:
                        safe_rel = tl.where(in_span, rel, 0)
                        row = _fast_div(safe_rel, src_stride, small_span)
                        col = safe_rel - row * src_stride
                        in_slice = in_span & (row < src_rows) & (col < src_cols)
                        if tl.sum(in_slice.to(tl.int32), axis=0) > 0:
                            dst = target + tl.where(in_slice, row * src_cols + col, 0)
                            previous = tl.load(dst, in_slice, other=0)
                            tl.store(dst, previous ^ values, in_slice)
                    base += tl.sum(gaps, axis=0)
        elif mode == 4:
            # 1D contiguous source -> general ND affine destination (e.g. NVFP4 blocked_2d scales).
            dst_shape_off = _DESC_HEADER_LEN + 2 * src_axes
            dst_stride_off = dst_shape_off + dst_axes
            small_idx = size <= _UINT32_MAX
            for first in range(0, changes, BLOCK):
                if rel_base + base < size:
                    index = first + lanes
                    live = index < changes
                    gaps, values = _load_gap_block(source, changes, index, live, GAP_BYTES)
                    positions = base + tl.cumsum(gaps, 0)
                    rel = rel_base + positions
                    in_slice = live & (rel >= 0) & (rel < size)
                    if tl.sum(in_slice.to(tl.int32), axis=0) > 0:
                        k = tl.where(in_slice, rel, 0)
                        dst_off = _vec_affine_offset(k, desc, dst_shape_off, dst_stride_off, dst_axes, small_idx)
                        dst = target + tl.where(in_slice, dst_off, 0)
                        previous = tl.load(dst, in_slice, other=0)
                        tl.store(dst, previous ^ values, in_slice)
                    base += tl.sum(gaps, axis=0)
        else:
            # General nested strided source (2D..ND) -> 1D contiguous or general ND affine destination.
            src_shape_off = _DESC_HEADER_LEN
            src_stride_off = src_shape_off + src_axes
            dst_shape_off = src_stride_off + src_axes
            dst_stride_off = dst_shape_off + dst_axes
            small_span = src_span <= _UINT32_MAX
            small_idx = size <= _UINT32_MAX
            dst_contig = (dst_axes == 1) & (tl.load(desc + dst_stride_off) == 1)
            for first in range(0, changes, BLOCK):
                if rel_base + base < src_span:
                    index = first + lanes
                    live = index < changes
                    gaps, values = _load_gap_block(source, changes, index, live, GAP_BYTES)
                    positions = base + tl.cumsum(gaps, 0)
                    rel = rel_base + positions
                    in_span = live & (rel >= 0) & (rel < src_span)
                    if tl.sum(in_span.to(tl.int32), axis=0) > 0:
                        in_slice = in_span
                        k = tl.zeros((BLOCK,), dtype=tl.int64)
                        if small_span:
                            rem32 = tl.where(in_span, rel, 0).to(tl.uint32)
                            axis32 = 0
                            while axis32 < src_axes:
                                s_len32 = tl.load(desc + src_shape_off + axis32).to(tl.uint32)
                                s_step32 = tl.load(desc + src_stride_off + axis32).to(tl.uint32)
                                coord32 = rem32 // s_step32
                                rem32 = rem32 - coord32 * s_step32
                                in_slice = in_slice & (coord32 < s_len32)
                                k = k * s_len32.to(tl.int64) + coord32.to(tl.int64)
                                axis32 += 1
                            in_slice = in_slice & (rem32 == 0)
                        else:
                            rem64 = tl.where(in_span, rel, 0)
                            axis64 = 0
                            while axis64 < src_axes:
                                s_len64 = tl.load(desc + src_shape_off + axis64)
                                s_step64 = tl.load(desc + src_stride_off + axis64)
                                coord64 = rem64 // s_step64
                                rem64 = rem64 - coord64 * s_step64
                                in_slice = in_slice & (coord64 < s_len64)
                                k = k * s_len64 + coord64
                                axis64 += 1
                            in_slice = in_slice & (rem64 == 0)
                        if tl.sum(in_slice.to(tl.int32), axis=0) > 0:
                            k = tl.where(in_slice, k, 0)
                            if dst_contig:
                                dst_off = k
                            else:
                                dst_off = _vec_affine_offset(
                                    k, desc, dst_shape_off, dst_stride_off, dst_axes, small_idx
                                )
                            dst = target + tl.where(in_slice, dst_off, 0)
                            previous = tl.load(dst, in_slice, other=0)
                            tl.store(dst, previous ^ values, in_slice)
                    base += tl.sum(gaps, axis=0)


@lru_cache(maxsize=None, typed=True)
def compiled_decode(device_index: int, gap_bytes: int = 3):
    """Compile and load the dense fallback decode kernel once per (device, gap_bytes), before pause."""
    address = 1 << 40
    with torch.cuda.device(device_index):
        kernel = _decode_frames.warmup(
            *[address] * 6,
            GAP_BYTES=gap_bytes,
            ZERO_U64_BLOCK=_ZERO_U64_BLOCK,
            BLOCK=_DECODE_BLOCK,
            grid=(1, 1, 1),
            num_warps=4,
        )
        _ = kernel.run
        return kernel


@lru_cache(maxsize=None, typed=True)
def compiled_validate(device_index: int, gap_bytes: int = 3):
    """Compile and load the direct-gap validation kernel once per (device, gap_bytes), before pause."""
    address = 1 << 40
    with torch.cuda.device(device_index):
        kernel = _validate_gap_frames.warmup(
            *[address] * 5,
            GAP_BYTES=gap_bytes,
            BLOCK=_DECODE_BLOCK,
            grid=(1, 1, 1),
            num_warps=4,
        )
        _ = kernel.run
        return kernel


@lru_cache(maxsize=None, typed=True)
def compiled_scatter(device_index: int, gap_bytes: int = 3):
    """Compile and load the descriptor-aware scatter-XOR kernel once per (device, gap_bytes), before pause."""
    address = 1 << 40
    with torch.cuda.device(device_index):
        kernel = _scatter_xor_gap_frames.warmup(
            *[address] * 8,
            GAP_BYTES=gap_bytes,
            BLOCK=_DECODE_BLOCK,
            grid=(1, 1, 1),
            num_warps=4,
        )
        _ = kernel.run
        return kernel


def is_direct_piece_eligible(piece) -> bool:
    """Return True if an apply_geometry piece can be direct-scattered without dense decode."""
    contract, _, pointer, cpu = piece
    if cpu is not None or pointer <= 0:
        return False
    size, ss, st, ts, tt = contract
    if (
        size <= 0
        or not (1 <= len(ss) <= 64)
        or not (1 <= len(ts) <= 64)
        or len(ss) != len(st)
        or len(ts) != len(tt)
        or any(s <= 0 for s in ss)
        or any(t <= 0 for t in ts)
    ):
        return False
    # Canonical source slice must have unit innermost byte stride and strictly nested outer strides
    # so greedy division from axis 0..len(ss)-1 is an exact bijection onto canonical byte offsets.
    if st[-1] != 1:
        return False
    for i in range(len(ss) - 1):
        if st[i] <= 0 or st[i] < ss[i + 1] * st[i + 1]:
            return False
    return True


def _squeeze_unit_axes(shape, strides):
    """Drop size-1 axes (keeping a single (1,)/(1,) axis for 1-byte pieces) so remaining axes satisfy len >= 2."""
    kept_shape = []
    kept_strides = []
    for length, step in zip(shape, strides, strict=True):
        if length > 1:
            kept_shape.append(length)
            kept_strides.append(step)
    if not kept_shape:
        return (1,), (1,)
    return tuple(kept_shape), tuple(kept_strides)


def pack_direct_descriptors(apply_pieces):
    """Build deduplicated affine descriptor slab and per-binding piece tables for direct scatter.

    Returns ``(eligible_mask, descriptors_np, binding_pieces)`` where:
      - ``eligible_mask``: bool ndarray of length ``len(apply_pieces)``
      - ``descriptors_np``: packed 1D int64 descriptor array (uploaded once per backend)
      - ``binding_pieces``: list indexed by binding row; each eligible entry is a tuple of
        ``(source_offset, src_span, desc_offset, target_ptr)`` tuples, and ineligible entries are ``()``.
    """
    n = len(apply_pieces)
    eligible = np.zeros(n, dtype=bool)
    desc_rows: list[int] = []
    desc_cache: dict[tuple, int] = {}
    binding_pieces: list[tuple[tuple[int, int, int, int], ...]] = [()] * n

    for row, pieces in enumerate(apply_pieces):
        if not pieces or not all(is_direct_piece_eligible(piece) for piece in pieces):
            continue
        eligible[row] = True
        entries = []
        for contract, source_offset, pointer, _ in pieces:
            size, raw_ss, raw_st, raw_ts, raw_tt = contract
            ss, st = _squeeze_unit_axes(raw_ss, raw_st)
            ts, tt = _squeeze_unit_axes(raw_ts, raw_tt)
            norm_contract = (size, ss, st, ts, tt)
            src_span = 1 + sum((length - 1) * step for length, step in zip(ss, st, strict=True))
            desc_offset = desc_cache.get(norm_contract)
            if desc_offset is None:
                desc_offset = len(desc_rows)
                src_1d = len(ss) == 1 and st == (1,)
                src_2d = len(ss) == 2 and st[1] == 1
                dst_1d = len(ts) == 1 and tt == (1,)
                dst_2d_inner = len(ts) == 2 and tt[1] == 1
                if src_1d and dst_1d:
                    mode = DESC_MODE_CONTIGUOUS
                elif src_1d and dst_2d_inner:
                    mode = DESC_MODE_CONTIG_TO_2D_INNER
                elif src_2d and dst_1d:
                    mode = DESC_MODE_2D_STRIDED_TO_CONTIG
                elif src_1d:
                    mode = DESC_MODE_CONTIGUOUS_SRC
                else:
                    mode = DESC_MODE_AFFINE
                desc_rows.extend((mode, size, src_span, len(ss), len(ts)))
                desc_rows.extend(ss)
                desc_rows.extend(st)
                desc_rows.extend(ts)
                desc_rows.extend(tt)
                desc_cache[norm_contract] = desc_offset
            entries.append((source_offset, src_span, desc_offset, pointer))
        binding_pieces[row] = tuple(entries)

    descriptors_np = np.asarray(desc_rows, dtype=np.int64) if desc_rows else np.empty(0, dtype=np.int64)
    return eligible, descriptors_np, binding_pieces
