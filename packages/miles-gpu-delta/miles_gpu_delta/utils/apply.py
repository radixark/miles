"""CUDA-only byte-affine XOR kernels; imported only at receiver admission."""

import math
from dataclasses import dataclass, field
from functools import lru_cache, partial

import numpy as np
import torch
import triton
import triton.language as tl

from miles_gpu_delta.utils.transfer import resident_ctas as _resident_ctas

BLOCK = 2048
PACKED_BLOCK = 4096
WARPS = 4
RESIDENT_WAVES = 4
BLOCKED_2D_P = 4
BLOCKED_2D_Q = 16
BLOCKED_2D_C = 32
BLOCKED_2D_WARPS = 2
BLOCKED_2D_WAVES = 8
TRANSPOSE_TILE = 32
TRANSPOSE_WARPS = 4
MAX_AXES = 64
_INT64_MAX = (1 << 63) - 1
_MAX_TILES = (1 << 31) - 1
_FAMILIES = ("packed", "word_affine", "general", "blocked_2d")


def _upload_i64_rows(rows, device):
    """Stage a sequence of equal-length int64 row tuples into pinned memory and upload asynchronously."""
    host = torch.empty((len(rows), len(rows[0])), dtype=torch.int64, pin_memory=True)
    host.numpy()[:] = rows
    return host.to(device, non_blocking=True), host


@triton.jit(
    do_not_specialize=["count"],
    do_not_specialize_on_alignment=[
        "statuses",
        "actual_sizes",
        "expected_sizes",
        "count",
    ],
)
def _check_decode(statuses, actual_sizes, expected_sizes, error, count, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    active = index < count
    status = tl.load(statuses + index, active, other=0)
    actual = tl.load(actual_sizes + index, active, other=0)
    expected = tl.load(expected_sizes + index, active, other=0)
    if tl.sum(((status != 0) | (actual != expected)).to(tl.int32), 0) != 0:
        tl.atomic_or(error, 1)


@lru_cache(maxsize=None, typed=True)
def _compiled_status(device_index):
    """Load one status kernel per device; frame counts remain runtime values."""
    with torch.cuda.device(device_index):
        kernel = _check_decode.warmup(
            torch.int32,
            torch.int64,
            torch.int64,
            torch.int32,
            0,
            1024,
            grid=(1, 1, 1),
            num_warps=4,
        )
        _ = kernel.run
        return kernel


def prepare_status_check(decoder, error):
    """Prepare metadata-only validation; the returned call enqueues on apply."""
    count = decoder.statuses.numel()
    arguments = (
        decoder.statuses,
        decoder.actual_sizes,
        decoder.expected_sizes,
        error,
        count,
    )
    grid = (triton.cdiv(count, 1024), 1, 1)
    kernel = _compiled_status(decoder.statuses.device.index)
    return partial(kernel[grid], *arguments)


@triton.jit
def _scalar_quotient(numerator, denominator):
    # Runtime scalar row/base division: never narrow a large coordinate or axis.
    if numerator <= 0xFFFFFFFF:
        if denominator > 0xFFFFFFFF:
            quotient = tl.full((), 0, tl.int64)
        else:
            quotient = (numerator.to(tl.uint32) // denominator.to(tl.uint32)).to(tl.int64)
    else:
        quotient = numerator // denominator
    return quotient


@triton.jit
def _affine_offset(index, metadata, shape, stride, axes):
    offset = tl.full(index.shape, 0, tl.int64)
    rest = index
    axis = axes - 1
    while axis > 0:
        length = tl.load(metadata + shape + axis)
        step = tl.load(metadata + stride + axis)
        quotient = _scalar_quotient(rest, length)
        offset += (rest - quotient * length) * step
        rest = quotient
        axis -= 1
    return offset + rest * tl.load(metadata + stride)


@triton.jit
def _affine_lanes(base, delta, metadata, shape, stride, axes, MAX_DELTA: tl.constexpr):
    offset = tl.full(delta.shape, 0, tl.int64)
    axis = axes - 1
    while axis > 0:
        length = tl.load(metadata + shape + axis)
        step = tl.load(metadata + stride + axis)
        quotient = _scalar_quotient(base, length)
        remainder = base - quotient * length
        if length > MAX_DELTA:
            lane_quotient = tl.full(delta.shape, 0, tl.uint32)
            lane_remainder = delta
        else:
            lane_quotient = delta // length.to(tl.uint32)
            lane_remainder = delta - lane_quotient * length.to(tl.uint32)
        # b=qL+r, d=aL+t => coordinate=r+t-cL, next flat=q+a+c.
        # 0<=t<L gives a single carry; the new delta a+c never exceeds d.
        # Group subtraction before addition to avoid an overflowing r+t when
        # a valid axis approaches INT64_MAX. Only bounded deltas use uint32.
        carry = (lane_remainder.to(tl.int64) >= length - remainder).to(tl.uint32)
        coordinate = remainder + (lane_remainder.to(tl.int64) - carry.to(tl.int64) * length)
        offset += coordinate * step
        base = quotient
        delta = lane_quotient + carry
        axis -= 1
    return offset + (base + delta.to(tl.int64)) * tl.load(metadata + stride)


@triton.jit
def _load_source(
    source,
    metadata,
    shape,
    axes,
    mode,
    base,
    size,
    WORD: tl.constexpr,
    ELEMENTS: tl.constexpr,
    ALIGNMENT: tl.constexpr,
    PACKED: tl.constexpr,
):
    lanes = tl.arange(0, ELEMENTS)
    index = base + lanes * WORD
    mask = index < size
    # Keep the actual memory operations in the uniform access-mode branches.
    # Merging an arbitrary affine offset before a common load loses the
    # contiguous branch's vector-address proof. Only base has a fixed multiple;
    # arbitrary outer strides in row/affine mappings keep their true alignment.
    if mode == 1:
        offset = tl.multiple_of(base // WORD, ELEMENTS) + lanes
        value = tl.load(source + offset, mask, other=0)
    elif PACKED or mode == 2:
        if PACKED:
            start = _packed_row_start(base, metadata, shape, ELEMENTS * WORD)
        else:
            start = _affine_offset(base, metadata, shape, shape + axes, axes)
        start = tl.multiple_of(start // WORD, ALIGNMENT // WORD)
        value = tl.load(source + start + lanes, mask, other=0)
    else:
        offset = _affine_lanes(
            base,
            (lanes * WORD).to(tl.uint32),
            metadata,
            shape,
            shape + axes,
            axes,
            (ELEMENTS - 1) * WORD,
        )
        value = tl.load(source + offset // WORD, mask, other=0)
    return value


@triton.jit
def _xor_target(
    target,
    value,
    metadata,
    shape,
    axes,
    mode,
    base,
    size,
    WORD: tl.constexpr,
    ELEMENTS: tl.constexpr,
    ALIGNMENT: tl.constexpr,
    PACKED: tl.constexpr,
):
    lanes = tl.arange(0, ELEMENTS)
    index = base + lanes * WORD
    mask = index < size
    if mode == 1:
        offset = tl.multiple_of(base // WORD, ELEMENTS) + lanes
        previous = tl.load(target + offset, mask, other=0)
        tl.store(target + offset, value ^ previous, mask)
    elif PACKED or mode == 2:
        if PACKED:
            start = _packed_row_start(base, metadata, shape, ELEMENTS * WORD)
        else:
            start = _affine_offset(base, metadata, shape, shape + axes, axes)
        start = tl.multiple_of(start // WORD, ALIGNMENT // WORD)
        offset = start + lanes
        previous = tl.load(target + offset, mask, other=0)
        tl.store(target + offset, value ^ previous, mask)
    else:
        offset = (
            _affine_lanes(
                base,
                (lanes * WORD).to(tl.uint32),
                metadata,
                shape,
                shape + axes,
                axes,
                (ELEMENTS - 1) * WORD,
            )
            // WORD
        )
        previous = tl.load(target + offset, mask, other=0)
        tl.store(target + offset, value ^ previous, mask)


@triton.jit
def _packed_row_start(base, metadata, shape, BLOCK: tl.constexpr):
    # Packed row contracts are exactly two axes; contiguous sides bypass this.
    # Active total tiles <= INT32_MAX and the inner row is BLOCK-divisible.
    # Keep only tile division uint32; byte coordinates/strides remain int64.
    inner = tl.load(metadata + shape + 1)
    outer_stride = tl.load(metadata + shape + 2)
    tile = (base // BLOCK).to(tl.uint32)
    row_tiles = (inner // BLOCK).to(tl.uint32)
    row = (tile // row_tiles).to(tl.int64)
    return row * outer_stride + (base - row * inner)


@triton.jit
def _apply_record(
    pointers,
    metadata,
    record,
    tile,
    tile_stride,
    WORD: tl.constexpr,
    ALIGNMENT: tl.constexpr,
    BLOCK: tl.constexpr,
    FAMILY: tl.constexpr,
):
    size = tl.load(metadata + record)
    source_mode = tl.load(metadata + record + 1)
    target_mode = tl.load(metadata + record + 2)
    count = tl.load(metadata + record + 6)
    position = tl.load(metadata + record + 7)
    first = tl.load(metadata + record + 8)
    end = tl.load(metadata + record + 9)
    axes = tl.load(metadata + record + 10)
    # Active contracts have at most INT32_MAX tiles by admission. Only byte
    # offsets/affine coordinates need int64; variable tile division uses uint32.
    per_item = tl.cdiv(size, BLOCK).to(tl.uint32)
    DTYPE: tl.constexpr = tl.uint64 if WORD == 8 else (tl.uint32 if WORD == 4 else tl.uint8)
    ELEMENTS: tl.constexpr = 512
    # A CTA may visit several tiles of this group. Keep record selection and
    # scalar geometry outside that loop, then search again only across END.
    while tile < end:
        local = (tile - first).to(tl.uint32)
        item = local // per_item
        base = (local - item * per_item).to(tl.int64) * BLOCK
        source = tl.multiple_of(tl.load(pointers + position + item), ALIGNMENT).to(tl.pointer_type(DTYPE))
        target = tl.multiple_of(tl.load(pointers + position + count + item), ALIGNMENT).to(tl.pointer_type(DTYPE))
        shape = record + 11
        if FAMILY == 1:
            # This family's coordinate descriptors are uint32-word based.
            # CPU preparation validates/classifies the original byte contract;
            # size/tile accounting stays byte-based. The source is contiguous.
            lanes = tl.arange(0, ELEMENTS)
            index = tl.multiple_of(base // 4, ELEMENTS) + lanes
            target_shape = shape + 2 * axes
            offset = _affine_lanes(
                base // 4,
                lanes.to(tl.uint32),
                metadata,
                target_shape,
                target_shape + axes,
                axes,
                ELEMENTS - 1,
            )
            mask = base + lanes * 4 < size
            value = tl.load(source + index, mask, other=0)
            previous = tl.load(target + offset, mask, other=0)
            tl.store(target + offset, value ^ previous, mask)
        else:
            # Keep loads/stores inside their uniform access-mode branches:
            # merging row starts first loses the contiguous address proof.
            # Packed WORD8 and general WORD4 use one subtile; byte fallback uses four.
            parts: tl.constexpr = 1 if WORD >= 4 else 4
            part = 0
            while part < parts:
                subbase = base + part * ELEMENTS * WORD
                value = _load_source(
                    source,
                    metadata,
                    shape,
                    axes,
                    source_mode,
                    subbase,
                    size,
                    WORD,
                    ELEMENTS,
                    ALIGNMENT,
                    FAMILY == 0,
                )
                _xor_target(
                    target,
                    value,
                    metadata,
                    shape + 2 * axes,
                    axes,
                    target_mode,
                    subbase,
                    size,
                    WORD,
                    ELEMENTS,
                    ALIGNMENT,
                    FAMILY == 0,
                )
                part += 1
        tile += tile_stride
    return tile


@triton.jit
def _xor_batch(pointers, metadata, error, BLOCK: tl.constexpr, FAMILY: tl.constexpr):
    # No pointer or model access may precede the sticky decode-status gate.
    if tl.load(error) == 0:
        tile = tl.program_id(0).to(tl.int64)
        tile_stride = tl.num_programs(0).to(tl.int64)
        groups = tl.load(metadata)
        total = tl.load(metadata + groups)  # final END; metadata[0] is 0 if empty
        while tile < total:
            low = tl.full((), 0, tl.int64)
            high = groups
            # First cumulative END greater than tile. Empty groups are skipped.
            while low < high:
                middle = (low + high) // 2
                end = tl.load(metadata + 1 + middle)
                if tile < end:
                    high = middle
                else:
                    low = middle + 1
            record = tl.load(metadata + 1 + groups + low)
            if FAMILY == 0:
                tile = _apply_record(
                    pointers,
                    metadata,
                    record,
                    tile,
                    tile_stride,
                    8,
                    16,
                    BLOCK,
                    FAMILY,
                )
            else:
                word = tl.load(metadata + record + 5)
                if FAMILY != 2 or word == 4:
                    source_alignment = tl.load(metadata + record + 3)
                    target_alignment = tl.load(metadata + record + 4)
                    if (source_alignment >= 16) & (target_alignment >= 16):
                        tile = _apply_record(
                            pointers,
                            metadata,
                            record,
                            tile,
                            tile_stride,
                            4,
                            16,
                            BLOCK,
                            FAMILY,
                        )
                    else:
                        tile = _apply_record(
                            pointers,
                            metadata,
                            record,
                            tile,
                            tile_stride,
                            4,
                            4,
                            BLOCK,
                            FAMILY,
                        )
                else:
                    tile = _apply_record(pointers, metadata, record, tile, tile_stride, 1, 1, BLOCK, FAMILY)


@triton.jit
def _xor_blocked_2d(
    pointers,
    metadata,
    error,
    TILE_P: tl.constexpr,
    TILE_Q: tl.constexpr,
    TILE_C: tl.constexpr,
):
    # 2D-tiled coalesced transpose-XOR for word4 contracts of normalized word shape
    # (outer?, P, Q, C) with target strides (s_outer?, 1, P, s_c), coalescing both
    # source reads (along C) and target read-modify-writes (along Q*P).
    if tl.load(error) != 0:
        return
    tile = tl.program_id(0).to(tl.int64)
    tile_stride = tl.num_programs(0).to(tl.int64)
    groups = tl.load(metadata)
    total = tl.load(metadata + groups)

    r_flat = tl.arange(0, TILE_P * TILE_Q)
    r_p = (r_flat // TILE_Q).to(tl.int64)
    r_q = (r_flat % TILE_Q).to(tl.int64)
    c_idx = tl.arange(0, TILE_C).to(tl.int64)
    t_idx = tl.arange(0, TILE_Q * TILE_P).to(tl.int64)

    while tile < total:
        low = tl.full((), 0, tl.int64)
        high = groups
        while low < high:
            middle = (low + high) // 2
            end = tl.load(metadata + 1 + middle)
            if tile < end:
                high = middle
            else:
                low = middle + 1
        rec = tl.load(metadata + 1 + groups + low)
        # [0]=count, [1]=position, [2]=first, [3]=end, [4]=outer_len, [5]=Q_len,
        # [6]=C_len, [7]=s_outer, [8]=s_c, [9]=q_blocks, [10]=c_blocks, [11]=per_item
        count = tl.load(metadata + rec)
        position = tl.load(metadata + rec + 1)
        first = tl.load(metadata + rec + 2)
        end = tl.load(metadata + rec + 3)
        Q_len = tl.load(metadata + rec + 5)
        C_len = tl.load(metadata + rec + 6)
        s_outer = tl.load(metadata + rec + 7)
        s_c = tl.load(metadata + rec + 8)
        q_blocks = tl.load(metadata + rec + 9).to(tl.uint32)
        c_blocks = tl.load(metadata + rec + 10).to(tl.uint32)
        per_item = tl.load(metadata + rec + 11).to(tl.uint32)
        per_outer = q_blocks * c_blocks

        C_m = tl.multiple_of(C_len, 4)
        s_c_m = tl.multiple_of(s_c, 4)
        s_o_m = tl.multiple_of(s_outer, 4)
        c_contig = tl.max_contiguous(tl.multiple_of(c_idx, TILE_C), TILE_C)
        t_contig = tl.max_contiguous(tl.multiple_of(t_idx, TILE_Q * TILE_P), TILE_Q * TILE_P)
        src_row_offs = r_p * (Q_len * C_m) + r_q * C_m

        while tile < end:
            local = (tile - first).to(tl.uint32)
            item = local // per_item
            rem = local - item * per_item
            o = rem // per_outer
            rem2 = rem - o * per_outer
            qb = rem2 // c_blocks
            cb = rem2 - qb * c_blocks

            source = tl.multiple_of(tl.load(pointers + position + item), 16).to(tl.pointer_type(tl.uint32))
            target = tl.multiple_of(tl.load(pointers + position + count + item), 16).to(tl.pointer_type(tl.uint32))

            c0 = (cb * TILE_C).to(tl.int64)
            q0 = (qb * TILE_Q).to(tl.int64)
            c_mask = (c0 + c_idx) < C_len

            src_base = o.to(tl.int64) * (TILE_P * Q_len * C_m) + q0 * C_m + tl.multiple_of(c0, TILE_C)
            src_ptrs = source + src_base + src_row_offs[:, None] + c_contig[None, :]
            v = tl.load(src_ptrs, mask=c_mask[None, :], other=0)

            v = tl.reshape(v, (TILE_P, TILE_Q, TILE_C))
            v = tl.permute(v, (2, 1, 0))
            v = tl.reshape(v, (TILE_C, TILE_Q * TILE_P))

            dst_base = o.to(tl.int64) * s_o_m + tl.multiple_of(c0, TILE_C) * s_c_m + q0 * TILE_P
            dst_ptrs = target + dst_base + c_idx[:, None] * s_c_m + t_contig[None, :]
            prev = tl.load(dst_ptrs, mask=c_mask[:, None], other=0)
            tl.store(dst_ptrs, v ^ prev, mask=c_mask[:, None])
            tile += tile_stride


@triton.jit
def _batched_transpose_2d(pointers, metadata, error, TILE: tl.constexpr, ELEM_BYTES: tl.constexpr):
    """Batched 2D/3D bitwise 16-bit/32-bit transpose-copy for CUDA DerivedImages, gated on sticky error."""
    if tl.load(error) != 0:
        return
    tile = tl.program_id(0).to(tl.int64)
    tile_stride = tl.num_programs(0).to(tl.int64)
    groups = tl.load(metadata)
    total = tl.load(metadata + groups)
    offs = tl.arange(0, TILE).to(tl.int64)
    DTYPE: tl.constexpr = tl.uint16 if ELEM_BYTES == 2 else tl.uint32

    while tile < total:
        low = tl.full((), 0, tl.int64)
        high = groups
        while low < high:
            middle = (low + high) // 2
            end = tl.load(metadata + 1 + middle)
            if tile < end:
                high = middle
            else:
                low = middle + 1
        rec = tl.load(metadata + 1 + groups + low)
        # [0]=count, [1]=pos, [2]=first, [3]=end, [4]=H, [5]=R, [6]=C,
        # [7]=src_h, [8]=src_r, [9]=dst_h, [10]=dst_c, [11]=r_tiles, [12]=c_tiles
        count = tl.load(metadata + rec)
        pos = tl.load(metadata + rec + 1)
        first = tl.load(metadata + rec + 2)
        end = tl.load(metadata + rec + 3)
        H = tl.load(metadata + rec + 4).to(tl.uint32)
        R = tl.load(metadata + rec + 5)
        C = tl.load(metadata + rec + 6)
        src_h = tl.load(metadata + rec + 7)
        src_r = tl.load(metadata + rec + 8)
        dst_h = tl.load(metadata + rec + 9)
        dst_c = tl.load(metadata + rec + 10)
        r_tiles = tl.load(metadata + rec + 11).to(tl.uint32)
        c_tiles = tl.load(metadata + rec + 12).to(tl.uint32)
        per_head = r_tiles * c_tiles
        per_item = H * per_head

        while tile < end:
            local = (tile - first).to(tl.uint32)
            item = local // per_item
            rem = local - item * per_item
            h = rem // per_head
            rem2 = rem - h * per_head
            rt = rem2 // c_tiles
            ct = rem2 - rt * c_tiles

            src = tl.load(pointers + pos + item).to(tl.pointer_type(DTYPE))
            dst = tl.load(pointers + pos + count + item).to(tl.pointer_type(DTYPE))
            r0 = (rt * TILE).to(tl.int64)
            c0 = (ct * TILE).to(tl.int64)
            rr = r0 + offs
            cc = c0 + offs
            rm = rr < R
            cm = cc < C
            src_offs = h.to(tl.int64) * src_h + rr[:, None] * src_r + cc[None, :]
            val = tl.load(src + src_offs, mask=rm[:, None] & cm[None, :], other=0, eviction_policy="evict_first")
            val_t = tl.trans(val)
            dst_offs = h.to(tl.int64) * dst_h + cc[:, None] * dst_c + rr[None, :]
            tl.store(dst + dst_offs, val_t, mask=cm[:, None] & rm[None, :], eviction_policy="evict_first")
            tile += tile_stride


@lru_cache(maxsize=None, typed=True)
def _compiled_transpose(device_index, elem_bytes=2):
    """Load one batched 2D transpose-copy kernel per (CUDA device, element width)."""
    with torch.cuda.device(device_index):
        kernel = _batched_transpose_2d.warmup(
            torch.int64,
            torch.int64,
            torch.int32,
            TRANSPOSE_TILE,
            elem_bytes,
            grid=(1, 1, 1),
            num_warps=TRANSPOSE_WARPS,
        )
        _ = kernel.run
        return kernel


def _launch_group(calls):
    for call in calls:
        call()


def _transpose_key(src, dst, device=None):
    elem = src.element_size()
    if not (
        src.device.type == "cuda"
        and dst.device == src.device
        and elem in (2, 4)
        and dst.element_size() == elem
        and src.ndim in (2, 3)
        and dst.ndim == src.ndim
        and src.shape == dst.shape
        and src.numel() > 0
        and (device is None or src.device == device)
    ):
        return None
    if src.ndim == 2:
        s0, s1 = src.stride()
        d0, d1 = dst.stride()
        if s1 == 1 and d0 == 1:
            return elem, (1, src.shape[0], src.shape[1], 0, s0, 0, d1)
        if s0 == 1 and d1 == 1:
            # Dual transpose orientation (e.g. KDA conv1d stash copies: src=segment.t(), dst contiguous).
            return elem, (1, src.shape[1], src.shape[0], 0, s1, 0, d0)
        return None
    s0, s1, s2 = src.stride()
    d0, d1, d2 = dst.stride()
    if s2 == 1 and d1 == 1:
        return elem, (*src.shape, s0, s1, d0, d2)
    if s1 == 1 and d2 == 1:
        H, C, R = src.shape
        return elem, (H, R, C, s0, s2, d0, d1)
    return None


def prepare_derived_transpose(images, error, cache=None):
    """Partition 2D/3D transposed 16-bit and 32-bit CUDA DerivedImages into batched Triton launches.

    Returns ``(launch_callable_or_None, fallback_images, cache_entry_or_None)``.
    """
    grouped_by_width = {}
    fallback = []
    device = None
    for image in images:
        src = image.source
        dst = image.destination
        matched = _transpose_key(src, dst, device)
        if matched is not None:
            elem, key = matched
            device = src.device
            bucket = grouped_by_width.setdefault(elem, {})
            bucket.setdefault(key, ([], []))[0].append(src.data_ptr())
            bucket[key][1].append(dst.data_ptr())
        else:
            fallback.append(image)
    if not grouped_by_width:
        return None, fallback, cache

    cache_key = (
        device.index,
        error.data_ptr(),
        tuple(
            (elem, tuple((key, tuple(srcs), tuple(dsts)) for key, (srcs, dsts) in grouped.items()))
            for elem, grouped in sorted(grouped_by_width.items())
        ),
    )
    if cache is not None and cache[0] == cache_key:
        return cache[1], fallback, cache

    calls = []
    retained = []
    for elem, grouped in sorted(grouped_by_width.items()):
        pointers_list = []
        records = []
        pos = 0
        first = 0
        for (H, R, C, src_h, src_r, dst_h, dst_c), (srcs, dsts) in grouped.items():
            count = len(srcs)
            r_tiles = triton.cdiv(R, TRANSPOSE_TILE)
            c_tiles = triton.cdiv(C, TRANSPOSE_TILE)
            end = first + count * H * r_tiles * c_tiles
            if end > _MAX_TILES:
                return None, list(images), cache
            records.append((count, pos, first, end, H, R, C, src_h, src_r, dst_h, dst_c, r_tiles, c_tiles))
            pointers_list.extend(srcs)
            pointers_list.extend(dsts)
            pos += 2 * count
            first = end
        meta_values = [len(records)] + [0] * (2 * len(records))
        for i, rec in enumerate(records):
            meta_values[1 + i] = rec[3]
            meta_values[1 + len(records) + i] = len(meta_values)
            meta_values.extend(rec)
        host_ptrs = torch.tensor(pointers_list, dtype=torch.int64, pin_memory=True)
        host_meta = torch.tensor(meta_values, dtype=torch.int64, pin_memory=True)
        dev_ptrs = host_ptrs.to(device, non_blocking=True)
        dev_meta = host_meta.to(device, non_blocking=True)
        kernel = _compiled_transpose(device.index, elem)
        calls.append(partial(kernel[(first, 1, 1)], dev_ptrs, dev_meta, error))
        retained.extend((dev_ptrs, dev_meta, host_ptrs, host_meta))
    launch = calls[0] if len(calls) == 1 else partial(_launch_group, tuple(calls))
    return launch, fallback, (cache_key, launch, tuple(retained))


@triton.jit(do_not_specialize=["srcs", "dsts", "nbytes", "error", "count"])
def _batched_gated_copy(srcs, dsts, nbytes, error, count, BLOCK: tl.constexpr):
    """Copy contiguous CUDA PreparedCopy buffers in one launch behind the sticky error gate."""
    if tl.load(error) != 0:
        return
    pid = tl.program_id(0)
    if pid < count:
        src_addr = tl.load(srcs + pid)
        dst_addr = tl.load(dsts + pid)
        length = tl.load(nbytes + pid)
        src_u8 = src_addr.to(tl.pointer_type(tl.uint8))
        dst_u8 = dst_addr.to(tl.pointer_type(tl.uint8))
        if ((src_addr & 3) == 0) & ((dst_addr & 3) == 0) & ((length & 3) == 0):
            words = length // 4
            src_u32 = tl.multiple_of(src_addr.to(tl.pointer_type(tl.uint32)), 4)
            dst_u32 = tl.multiple_of(dst_addr.to(tl.pointer_type(tl.uint32)), 4)
            offs = tl.arange(0, BLOCK)
            for base in range(0, words, BLOCK):
                idx = base + offs
                mask = idx < words
                tl.store(dst_u32 + idx, tl.load(src_u32 + idx, mask, other=0), mask)
        else:
            offs = tl.arange(0, BLOCK)
            for base in range(0, length, BLOCK):
                idx = base + offs
                mask = idx < length
                tl.store(dst_u8 + idx, tl.load(src_u8 + idx, mask, other=0), mask)


@lru_cache(maxsize=None, typed=True)
def _compiled_gated_copy(device_index):
    with torch.cuda.device(device_index):
        kernel = _batched_gated_copy.warmup(
            torch.int64,
            torch.int64,
            torch.int64,
            torch.int32,
            1,
            BLOCK=512,
            grid=(1, 1, 1),
            num_warps=4,
        )
        _ = kernel.run
        return kernel


def _is_gated_copy_eligible(src, dst, device=None):
    return (
        src.device.type == "cuda"
        and dst.device == src.device
        and src.dtype == dst.dtype
        and src.shape == dst.shape
        and src.is_contiguous()
        and dst.is_contiguous()
        and src.numel() > 0
        and (device is None or src.device == device)
    )


def prepare_gated_copies(images, error):
    """Batch contiguous CUDA PreparedCopy / DerivedImage refreshes into one error-gated Triton launch."""
    srcs, dsts, lengths = [], [], []
    kept_sources = []
    fallback = []
    device = None
    for image in images:
        src = image.source
        dst = image.destination
        if _is_gated_copy_eligible(src, dst, device):
            device = src.device
            srcs.append(src.data_ptr())
            dsts.append(dst.data_ptr())
            lengths.append(src.numel() * src.element_size())
            kept_sources.append(src)
        else:
            fallback.append(image)
    if len(srcs) < 2:
        return None, list(images), None
    count = len(srcs)
    dev, host = _upload_i64_rows((srcs, dsts, lengths), device)
    kernel = _compiled_gated_copy(device.index)
    launch = partial(kernel[(count, 1, 1)], dev[0], dev[1], dev[2], error, count)
    return launch, fallback, (dev, host, tuple(kept_sources))


@triton.jit(do_not_specialize=["norms", "projs", "dst_bf16s", "dst_fp32s", "lengths", "error", "count"])
def _batched_score_mul(
    norms,
    projs,
    dst_bf16s,
    dst_fp32s,
    lengths,
    error,
    count,
    NORM_BF16: tl.constexpr,
    PROJ_BF16: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Batched Kimi-K3 attention-residual score refresh: (norm.float() * proj.float()) -> (bf16, fp32)."""
    if tl.load(error) != 0:
        return
    pid = tl.program_id(0)
    if pid < count:
        norm_dtype: tl.constexpr = tl.bfloat16 if NORM_BF16 else tl.float32
        proj_dtype: tl.constexpr = tl.bfloat16 if PROJ_BF16 else tl.float32
        n_ptr = tl.load(norms + pid).to(tl.pointer_type(norm_dtype))
        p_ptr = tl.load(projs + pid).to(tl.pointer_type(proj_dtype))
        b_ptr = tl.load(dst_bf16s + pid).to(tl.pointer_type(tl.bfloat16))
        f_ptr = tl.load(dst_fp32s + pid).to(tl.pointer_type(tl.float32))
        length = tl.load(lengths + pid)
        offs = tl.arange(0, BLOCK)
        for base in range(0, length, BLOCK):
            idx = base + offs
            mask = idx < length
            score = tl.load(n_ptr + idx, mask, other=0).to(tl.float32) * tl.load(p_ptr + idx, mask, other=0).to(
                tl.float32
            )
            tl.store(b_ptr + idx, score.to(tl.bfloat16), mask)
            tl.store(f_ptr + idx, score, mask)


@triton.jit(do_not_specialize=["srcs", "dst_bf16s", "dst_fp32s", "lengths", "error", "count"])
def _batched_cast_bf16_fp32(srcs, dst_bf16s, dst_fp32s, lengths, error, count, BLOCK: tl.constexpr):
    """Batched Kimi-K3 o_norm refresh: shadow.to(bf16) -> dst_bf16, and optional dst_fp32 = dst_bf16.float()."""
    if tl.load(error) != 0:
        return
    pid = tl.program_id(0)
    if pid < count:
        s_ptr = tl.load(srcs + pid).to(tl.pointer_type(tl.float32))
        b_ptr = tl.load(dst_bf16s + pid).to(tl.pointer_type(tl.bfloat16))
        f_addr = tl.load(dst_fp32s + pid)
        has_fp32 = f_addr != 0
        f_ptr = f_addr.to(tl.pointer_type(tl.float32))
        length = tl.load(lengths + pid)
        offs = tl.arange(0, BLOCK)
        for base in range(0, length, BLOCK):
            idx = base + offs
            mask = idx < length
            served = tl.load(s_ptr + idx, mask, other=0).to(tl.bfloat16)
            tl.store(b_ptr + idx, served, mask)
            if has_fp32:
                tl.store(f_ptr + idx, served.to(tl.float32), mask)


@lru_cache(maxsize=None, typed=True)
def _compiled_score_mul(device_index, norm_bf16, proj_bf16):
    with torch.cuda.device(device_index):
        kernel = _batched_score_mul.warmup(
            torch.int64,
            torch.int64,
            torch.int64,
            torch.int64,
            torch.int64,
            torch.int32,
            1,
            NORM_BF16=norm_bf16,
            PROJ_BF16=proj_bf16,
            BLOCK=1024,
            grid=(1, 1, 1),
            num_warps=4,
        )
        _ = kernel.run
        return kernel


@lru_cache(maxsize=None, typed=True)
def _compiled_cast_bf16_fp32(device_index):
    with torch.cuda.device(device_index):
        kernel = _batched_cast_bf16_fp32.warmup(
            torch.int64,
            torch.int64,
            torch.int64,
            torch.int64,
            torch.int32,
            1,
            BLOCK=256,
            grid=(1, 1, 1),
            num_warps=4,
        )
        _ = kernel.run
        return kernel


def _computed_image_kind(image, device=None):
    op = image.batch_op
    if op == "mul_bf16_fp32" and len(image.sources) == 2 and len(image.destinations) == 2:
        norm, proj = image.sources
        dst_bf16, dst_fp32 = image.destinations
        n = norm.numel()
        if (
            n > 0
            and norm.device.type == "cuda"
            and (device is None or norm.device == device)
            and norm.dtype in (torch.bfloat16, torch.float32)
            and proj.dtype in (torch.bfloat16, torch.float32)
            and dst_bf16.dtype == torch.bfloat16
            and dst_fp32.dtype == torch.float32
            and all(
                t.device == norm.device and t.is_contiguous() and t.numel() == n
                for t in (norm, proj, dst_bf16, dst_fp32)
            )
        ):
            return (
                "mul_bf16_fp32",
                norm.device,
                (norm.dtype == torch.bfloat16, proj.dtype == torch.bfloat16),
                (norm.data_ptr(), proj.data_ptr(), dst_bf16.data_ptr(), dst_fp32.data_ptr(), n),
            )
    elif op == "cast_bf16_fp32" and len(image.sources) == 1 and len(image.destinations) in (1, 2):
        (src,) = image.sources
        dst_bf16 = image.destinations[0]
        dst_fp32 = image.destinations[1] if len(image.destinations) == 2 else None
        n = src.numel()
        check_tensors = (src, dst_bf16) if dst_fp32 is None else (src, dst_bf16, dst_fp32)
        if (
            n > 0
            and src.device.type == "cuda"
            and (device is None or src.device == device)
            and src.dtype == torch.float32
            and dst_bf16.dtype == torch.bfloat16
            and (dst_fp32 is None or dst_fp32.dtype == torch.float32)
            and all(t.device == src.device and t.is_contiguous() and t.numel() == n for t in check_tensors)
        ):
            return (
                "cast_bf16_fp32",
                src.device,
                None,
                (src.data_ptr(), dst_bf16.data_ptr(), 0 if dst_fp32 is None else dst_fp32.data_ptr(), n),
            )
    return None


def prewarm_receiver_kernels(device_index, derived, derived_updates, computed):
    """Precompile decode-status and layout-eligible refresh Triton kernels on the first nonempty update.

    Prevents a cold-cache Triton JIT stall on a later warm step when a derived
    update, computed image, or compressed batch first becomes active (for
    example when a per-expert scale changes for the first time).
    """
    _compiled_status(device_index)
    device = torch.device("cuda", device_index)
    transpose_widths = set()
    gated_copy_count = 0
    for image in derived:
        matched = _transpose_key(image.source, image.destination, device)
        if matched is not None:
            transpose_widths.add(matched[0])
        elif _is_gated_copy_eligible(image.source, image.destination, device):
            gated_copy_count += 1
    for update, sources in derived_updates:
        if not sources or update.compute_device != device:
            continue
        for dst in update.destinations:
            if dst.device != device or dst.numel() <= 0:
                continue
            if dst.is_contiguous():
                gated_copy_count += 1
            elif dst.ndim in (2, 3) and dst.element_size() in (2, 4) and dst.stride()[-2] == 1:
                transpose_widths.add(dst.element_size())
    for elem in sorted(transpose_widths):
        _compiled_transpose(device_index, elem)
    if gated_copy_count >= 2:
        _compiled_gated_copy(device_index)
    score_mul_keys = set()
    need_cast = False
    for image in computed:
        matched = _computed_image_kind(image, device)
        if matched is None:
            continue
        if matched[0] == "mul_bf16_fp32":
            score_mul_keys.add(matched[2])
        elif matched[0] == "cast_bf16_fp32":
            need_cast = True
    for norm_bf16, proj_bf16 in sorted(score_mul_keys):
        _compiled_score_mul(device_index, norm_bf16, proj_bf16)
    if need_cast:
        _compiled_cast_bf16_fp32(device_index)


def prepare_computed_images(images, error, cache=None):
    """Batch eligible CUDA ComputedImages into error-gated Triton launches, cached across warm updates."""
    mul_groups = {}  # (norm_bf16, proj_bf16) -> [(n_ptr, p_ptr, b_ptr, f_ptr, length)]
    cast_rows = []  # (s_ptr, b_ptr, f_ptr_or_0, length)
    fallback = []
    device = None
    for image in images:
        matched = _computed_image_kind(image, device)
        if matched is not None:
            kind, img_device, key, row = matched
            device = img_device
            if kind == "mul_bf16_fp32":
                mul_groups.setdefault(key, []).append(row)
            else:
                cast_rows.append(row)
            continue
        fallback.append(image)

    if not mul_groups and not cast_rows:
        return None, fallback, cache

    cache_key = (
        device.index,
        error.data_ptr(),
        tuple((key, tuple(rows)) for key, rows in sorted(mul_groups.items())),
        tuple(cast_rows),
    )
    if cache is not None and cache[0] == cache_key:
        return cache[1], fallback, cache

    calls = []
    retained = []
    for (norm_bf16, proj_bf16), rows in sorted(mul_groups.items()):
        count = len(rows)
        dev, host = _upload_i64_rows(list(zip(*rows, strict=True)), device)
        kernel = _compiled_score_mul(device.index, norm_bf16, proj_bf16)
        calls.append(partial(kernel[(count, 1, 1)], dev[0], dev[1], dev[2], dev[3], dev[4], error, count))
        retained.extend((dev, host))
    if cast_rows:
        count = len(cast_rows)
        dev, host = _upload_i64_rows(list(zip(*cast_rows, strict=True)), device)
        kernel = _compiled_cast_bf16_fp32(device.index)
        calls.append(partial(kernel[(count, 1, 1)], dev[0], dev[1], dev[2], dev[3], error, count))
        retained.extend((dev, host))
    launch = calls[0] if len(calls) == 1 else partial(_launch_group, tuple(calls))
    return launch, fallback, (cache_key, launch, tuple(retained))


@lru_cache(maxsize=None, typed=True)
def _compiled(device_index, family):
    """Four fixed access families per device, all loaded before pause."""
    if type(device_index) is not int or not 0 <= device_index < torch.cuda.device_count():
        raise ValueError("invalid GPU delta apply device")
    if type(family) is not int or family not in (0, 1, 2, 3):
        raise ValueError("invalid GPU delta apply family")
    with torch.cuda.device(device_index):
        if family == 3:
            kernel = _xor_blocked_2d.warmup(
                torch.int64,
                torch.int64,
                torch.int32,
                BLOCKED_2D_P,
                BLOCKED_2D_Q,
                BLOCKED_2D_C,
                grid=(1, 1, 1),
                num_warps=BLOCKED_2D_WARPS,
            )
        else:
            kernel = _xor_batch.warmup(
                torch.int64,
                torch.int64,
                torch.int32,
                PACKED_BLOCK if family == 0 else BLOCK,
                family,
                grid=(1, 1, 1),
                num_warps=WARPS,
            )
        _ = kernel.run
        _resident_ctas(kernel, device_index)
        return kernel


def kernel_cache_info():
    """Hit and miss counts of the fixed apply-module cache, for receiver receipts."""
    return _compiled.cache_info()


def prewarm_apply_kernels(device_index):
    """Precompile the four fixed apply families on the first nonempty update."""
    for family in range(len(_FAMILIES)):
        _compiled(device_index, family)


def _normalize(shape, stride):
    """Keep the same flat element mapping with fewer affine axes."""
    axes = []
    for size, step in reversed(tuple(zip(shape, stride, strict=False))):
        if size == 1:
            continue
        if axes and step == axes[-1][0] * axes[-1][1]:
            axes[-1] = (size * axes[-1][0], axes[-1][1])
        else:
            axes.append((size, step))
    if not axes:
        return (1,), (1,)
    shape, stride = zip(*reversed(axes), strict=False)
    return shape, stride


def _access_mode(shape, stride, block):
    """Classify normalized byte geometry without model or format dimensions.

    0: arbitrary affine coordinates; each lane computes its runtime byte offset.
    1: contiguous bytes; flat logical and physical offsets are identical.
    2: contiguous innermost rows whose lengths are block-divisible, so a tile
       cannot cross a row boundary; only the tile's row start needs remapping.
    """
    if stride == (1,):
        return 1
    return 2 if stride[-1] == 1 and shape[-1] % block == 0 else 0


def _word_bytes(contract, alignment):
    size, ss, st, ts, tt = contract
    aligned_rows = all(
        stride[-1] == 1
        and shape[-1] % 4 == 0
        and all(n == 1 or step % 4 == 0 for n, step in zip(shape[:-1], stride[:-1], strict=False))
        for shape, stride in ((ss, st), (ts, tt))
    )
    return 4 if size % 4 == 0 and min(alignment) >= 4 and aligned_rows else 1


def _row_alignment(shape, stride, alignment, block=BLOCK):
    mode = _access_mode(shape, stride, block)
    if mode in (0, 1):
        return alignment
    elif mode == 2:
        # The inner row coordinate is block-aligned. Include every active outer
        # stride so a 16 B base pointer never overstates a 4 B-aligned row start.
        return math.gcd(alignment, *(step for n, step in zip(shape[:-1], stride[:-1], strict=False) if n > 1))
    else:
        raise ValueError(f"invalid GPU delta access mode: {mode}")


def _validate_contract(contract, count):
    size, ss, st, ts, tt = contract
    if type(count) is not int or not 0 <= count <= _INT64_MAX or type(size) is not int or not 0 < size <= _INT64_MAX:
        raise ValueError("invalid GPU delta apply size/count")
    for shape, stride in ((ss, st), (ts, tt)):
        if not 1 <= len(shape) <= MAX_AXES or len(shape) != len(stride):
            raise ValueError("unsupported GPU delta affine axis count")
        if any(type(n) is not int or not 0 < n <= _INT64_MAX for n in shape) or any(
            type(step) is not int or not 0 <= step <= _INT64_MAX for step in stride
        ):
            raise ValueError("invalid GPU delta affine geometry")
        if (
            math.prod(shape) != size
            or sum((n - 1) * step for n, step in zip(shape, stride, strict=False)) > _INT64_MAX
        ):
            raise ValueError("invalid GPU delta affine extent")
    if count * triton.cdiv(size, BLOCK) > _INT64_MAX:
        raise ValueError("GPU delta apply tile count overflow")


def _blocked_2d_record(ts, tt, count, alignment, position):
    """Return a compact 2D blocked-transpose record if the word4 target satisfies the coalesced tile contract."""
    if (
        min(alignment) < 16
        or len(ts) not in (3, 4)
        or ts[-3] != BLOCKED_2D_P
        or tt[-3] != 1
        or tt[-2] != BLOCKED_2D_P
        or ts[-2] % BLOCKED_2D_Q != 0
        or ts[-1] % 4 != 0
        or tt[-1] % 4 != 0
        or (len(ts) == 4 and tt[0] % 4 != 0)
    ):
        return None
    outer_len = ts[0] if len(ts) == 4 else 1
    s_outer = tt[0] if len(ts) == 4 else 0
    q_len, c_len, s_c = ts[-2], ts[-1], tt[-1]
    q_blocks = q_len // BLOCKED_2D_Q
    c_blocks = triton.cdiv(c_len, BLOCKED_2D_C)
    per_item = outer_len * q_blocks * c_blocks
    if per_item > _MAX_TILES or (count and count * per_item > _MAX_TILES):
        return None
    # [0]=count, [1]=position, [2]=first, [3]=end, [4]=outer_len, [5]=Q_len,
    # [6]=C_len, [7]=s_outer, [8]=s_c, [9]=q_blocks, [10]=c_blocks, [11]=per_item
    return (count, position, 0, 0, outer_len, q_len, c_len, s_outer, s_c, q_blocks, c_blocks, per_item)


def _record(contract, count, alignment, position):
    """Prepare one record from its validated byte contract and pointer position.

    Classify once in byte units. Only word-affine / blocked-2D coordinate
    descriptors are then normalized into uint32-word units.
    """
    if len(alignment) != 2 or any(a not in (1, 2, 4, 8, 16) for a in alignment):
        raise ValueError("invalid GPU delta apply pointer alignment")
    if type(position) is not int or not 0 <= position <= _INT64_MAX - 2 * count:
        raise ValueError("GPU delta apply pointer position overflow")
    size, ss, st, ts, tt = contract
    # Fast path (family 0): 4 KiB uint64 packed tiles when 16B-aligned and 8B-divisible.
    source_mode_4k = _access_mode(ss, st, PACKED_BLOCK)
    target_mode_4k = _access_mode(ts, tt, PACKED_BLOCK)
    align_4k = (
        _row_alignment(ss, st, alignment[0], PACKED_BLOCK),
        _row_alignment(ts, tt, alignment[1], PACKED_BLOCK),
    )
    if (
        size % 8 == 0
        and min(align_4k) >= 16
        and source_mode_4k in (1, 2)
        and target_mode_4k in (1, 2)
        and (source_mode_4k == 1 or len(ss) == 2)
        and (target_mode_4k == 1 or len(ts) == 2)
    ):
        family = 0
        source_mode, target_mode, alignment, word = source_mode_4k, target_mode_4k, align_4k, 8
    else:
        source_mode = _access_mode(ss, st, BLOCK)
        target_mode = _access_mode(ts, tt, BLOCK)
        alignment = (
            _row_alignment(ss, st, alignment[0], BLOCK),
            _row_alignment(ts, tt, alignment[1], BLOCK),
        )
        word = _word_bytes(contract, alignment)
        if word == 4 and source_mode == 1 and not (target_mode == 1 or (target_mode == 2 and len(ts) == 2)):
            # Discard inactive axes before dividing potentially arbitrary strides.
            # WORD4 admission proves divisibility of every active outer stride and
            # the contiguous inner length. A four-byte inner axis becomes unit.
            ts, tt = _normalize(ts, tt)
            ts, tt = _normalize(
                (*ts[:-1], ts[-1] // 4),
                (*(step // 4 for step in tt[:-1]), 1),
            )
            blocked = _blocked_2d_record(ts, tt, count, alignment, position)
            if blocked is not None:
                return 3, blocked, True
            family = 1
            ss, st = (size // 4,), (1,)
        else:
            family = 2
    axes = max(len(ss), len(ts))
    values = [
        size,
        source_mode,
        target_mode,
        *alignment,
        word,
        count,
        position,
        0,
        0,
        axes,
    ]
    for shape, stride in ((ss, st), (ts, tt)):
        values.extend((*shape, *((1,) * (axes - len(shape)))))
        values.extend((*stride, *((0,) * (axes - len(stride)))))
    return family, tuple(values), word >= 4


def _metadata(records, family=None):
    """Assemble one family's END/index header and records, padded to 16 bytes."""
    values = [len(records)] + [0] * (2 * len(records))
    first = 0
    block = PACKED_BLOCK if family == 0 else BLOCK
    for index, record in enumerate(records):
        if family == 3:
            end = first + record[0] * record[11]
            if end > _MAX_TILES:
                raise ValueError("GPU delta apply metadata overflow")
            values[1 + index] = end
            values[1 + len(records) + index] = len(values)
            values.extend((*record[:2], first, end, *record[4:]))
        else:
            end = first + record[6] * triton.cdiv(record[0], block)
            if end > _MAX_TILES:
                raise ValueError("GPU delta apply metadata overflow")
            values[1 + index] = end
            values[1 + len(records) + index] = len(values)
            values.extend((*record[:8], first, end, *record[10:]))
        first = end
    # Preserve the precompiled pointer signature for the next slab slice.
    if len(values) % 2:
        values.append(0)
    return values, first


@dataclass
class ApplyProgram:
    family: str
    kernel: object
    metadata_start: int
    metadata_stop: int
    tiles: int
    grid: tuple
    resident_ctas: int


def checked_source_pointer(scratch, limit, max_offset):
    """Validate one scratch slot against the combined bounds of its apply groups."""
    origin = scratch.data_ptr()
    if scratch.numel() < limit:
        raise ValueError("GPU delta apply source exceeds decoded scratch")
    if type(origin) is not int or not 0 <= origin <= _INT64_MAX - max_offset or (limit and not origin):
        raise ValueError("invalid GPU delta apply source pointer")
    if origin % 16:
        raise ValueError("GPU delta apply source must be 16-byte aligned")
    return origin


@dataclass
class ByteApplyGroup:
    """A runtime batch partitioned into four fixed, prewarmed access families."""

    sources: list[int]
    targets: list[int]
    contracts: tuple
    kernels: tuple = ()
    cpu_targets: tuple = ()
    cpu_storages: dict = field(default_factory=dict)
    _prepared_device: int | None = field(default=None, init=False, repr=False)

    def prepare_metadata(self, device_index):
        """Prepare immutable device metadata once; return whether it was cached."""
        if self.cpu_targets:
            self._cpu_bound = False
        if type(device_index) is int and device_index == self._prepared_device:
            return True
        self._prepared_device = None
        for contract, count in self.contracts:
            _validate_contract(contract, count)
        if sum(count for _, count in self.contracts) != len(self.sources) or len(self.sources) != len(self.targets):
            raise ValueError("GPU delta apply pointer count mismatch")
        if any(type(value) is not int or not 0 <= value <= _INT64_MAX for value in self.sources) or any(
            type(value) is not int or not 0 < value <= _INT64_MAX for value in self.targets
        ):
            raise ValueError("invalid GPU delta apply pointer/offset")
        if sum(count * triton.cdiv(c[0], BLOCK) for c, count in self.contracts) > _MAX_TILES:
            raise ValueError("GPU delta apply launch grid overflow")
        self.contracts = tuple(((c[0], *(tuple(part) for part in c[1:])), count) for c, count in self.contracts)
        self.kernels = tuple(_compiled(device_index, family) for family in range(len(_FAMILIES)))
        self.resident_ctas = tuple(_resident_ctas(kernel, device_index) for kernel in self.kernels)
        # Snapshot geometry: no caller-owned mutable pointer lists enter the
        # preplanned descriptor template. Actual scratch addresses remain unknown.
        self.sources, self.targets = tuple(self.sources), tuple(self.targets)
        self.source_limit = self.source_max_offset = 0
        alignments, indices, target_indices, position, pointer_position = [], [], [], 0, 0
        for contract, count in self.contracts:
            end = position + count
            offsets, targets = self.sources[position:end], self.targets[position:end]
            span = 1 + sum((n - 1) * step for n, step in zip(contract[1], contract[2], strict=False))
            if offsets:
                maximum = max(offsets)
                self.source_limit = max(self.source_limit, maximum + span)
                self.source_max_offset = max(self.source_max_offset, maximum)
            # bind() requires origin % 16 == 0, so capped gcd(origin + offsets) equals
            # gcd(16, offsets). Empty contracts keep the existing alignment-1 convention.
            alignments.append((math.gcd(16, *offsets), math.gcd(16, *targets)) if count else (1, 1))
            indices.extend(range(pointer_position, pointer_position + count))
            if self.cpu_targets:
                target_indices.extend(range(pointer_position + count, pointer_position + 2 * count))
            pointer_position += 2 * count
            position = end
        self.source_indices = tuple(indices)
        self.cpu_pointer_rows = tuple((target_indices[index], key, offset) for index, key, offset in self.cpu_targets)
        self._plan_binding(alignments)
        self._prepared_device = device_index
        return False

    def pointer_rows(self, origin, allow_unbound_cpu=False):
        if self.cpu_targets and not allow_unbound_cpu:
            raise ValueError("CPU delta destinations require paused CUDA mirror binding")
        position = 0
        for _, count in self.contracts:
            end = position + count
            yield from (origin + offset for offset in self.sources[position:end])
            # CPU entries are explicit placeholders, never host pointers.
            yield from self.targets[position:end]
            position = end

    def bind_cpu_targets(self, mirrors):
        """Resolve cached CPU byte views only after paused mirror allocation."""
        rows = []
        for index, key, offset in self.cpu_pointer_rows:
            mirror = mirrors[key]
            if (
                mirror.device != torch.device("cuda", self._prepared_device)
                or mirror.data_ptr() % 16
                or mirror.numel() != self.cpu_storages[key].numel()
            ):
                raise ValueError("invalid CPU delta CUDA mirror")
            rows.append((index, mirror.data_ptr() + offset))
        self._cpu_bound = True
        return rows

    def _launch_cpu_bound(self, calls):
        if not self._cpu_bound:
            raise RuntimeError("CPU delta destinations have not been bound to CUDA mirrors")
        _launch_group(calls)

    def bind(self, scratch):
        """Validate actual scratch against the prepared geometry.

        Allocation alignment is checked, never assumed: the prepared descriptors
        require a 16-byte aligned origin.
        """
        if self._prepared_device is None:
            raise RuntimeError("GPU delta apply kernel must be prepared before pause")
        return checked_source_pointer(scratch, self.source_limit, self.source_max_offset)

    def _plan_binding(self, alignments):
        """Build descriptors and launch programs once, before pause."""
        # Keep the single global pointer table in its original order. Only
        # descriptor records are partitioned, with original pointer positions.
        position, families, self.word32_contracts = 0, [[] for _ in _FAMILIES], 0
        for (contract, count), alignment in zip(self.contracts, alignments, strict=False):
            family, record, is_word32 = _record(contract, count, alignment, position)
            families[family].append(record)
            self.word32_contracts += is_word32
            position += 2 * count
        self.metadata_rows, self.programs, self.tiles = [], [], 0
        for family, records in enumerate(families):
            rows, tiles = _metadata(records, family)
            start = len(self.metadata_rows)
            self.metadata_rows.extend(rows)
            self.tiles += tiles
            if tiles:
                resident = self.resident_ctas[family]
                # Fixed per-family grid policies measured on Blackwell B300:
                # packed (4 KiB uint64) and word_affine use a full grid;
                # blocked_2d uses 8 residency waves (WARPS=2); general uses 4 waves.
                if family in (0, 1):
                    grid_ctas = tiles
                elif family == 2:
                    grid_ctas = min(tiles, RESIDENT_WAVES * resident)
                elif family == 3:
                    grid_ctas = min(tiles, BLOCKED_2D_WAVES * resident)
                else:
                    raise ValueError(f"invalid GPU delta apply family: {family}")
                self.programs.append(
                    ApplyProgram(
                        _FAMILIES[family],
                        self.kernels[family],
                        start,
                        len(self.metadata_rows),
                        tiles,
                        (grid_ctas, 1, 1),
                        resident,
                    )
                )
        # Every family slice has even length, so the next slab slice stays 16-byte aligned.
        self.metadata_size = len(self.metadata_rows)
        self.metadata_array = np.asarray(self.metadata_rows, dtype=np.int64)
        self.base_pointers_array = np.asarray(list(self.pointer_rows(0, allow_unbound_cpu=True)), dtype=np.int64)
        self.grid_ctas = sum(program.grid[0] for program in self.programs)

    def bind_launch(self, pointers, metadata, error):
        """Bind retained metadata views once, at each program's planned grid."""
        calls = tuple(
            partial(
                program.kernel[program.grid],
                pointers,
                metadata[program.metadata_start : program.metadata_stop],
                error,
            )
            for program in self.programs
        )
        if not calls:
            return None
        return partial(self._launch_cpu_bound if self.cpu_targets else _launch_group, calls)


def _piece(source, source_offset, target, cpu_storage_views):
    ts, tt = _normalize(target.shape, target.stride())
    contract = (*source, ts, tt)
    cpu = None
    if target.device.type == "cuda":
        pointer = target.data_ptr()
    elif target.device.type == "cpu":
        storage = target.untyped_storage()
        key = target.device, storage.data_ptr()
        byte_offset = target.data_ptr() - key[1]
        if key not in cpu_storage_views:
            cpu_storage_views[key] = torch.empty(0, dtype=torch.uint8, device="cpu").set_(
                storage, 0, (storage.nbytes(),), (1,)
            )
        cpu = key, byte_offset, cpu_storage_views[key]
        # Only the offset alignment is known until the paused CUDA mirror is bound.
        pointer = 16 + byte_offset
    else:
        raise ValueError(f"unsupported GPU delta destination device: {target.device}")
    return contract, source_offset, pointer, cpu


def _slice_byte_geometry(shape, slices, element_size, expected_nbytes):
    """Pure integer equivalent of ``_byte_view(canonical.view(dtype).reshape(shape)[slices])``."""
    ndim = len(shape)
    if ndim == 0:
        if element_size != expected_nbytes:
            raise ValueError("canonical scalar size mismatch")
        return (element_size, (element_size,), (1,)), 0
    elem_strides = [1] * ndim
    for i in range(ndim - 2, -1, -1):
        elem_strides[i] = elem_strides[i + 1] * shape[i + 1]
    if shape[0] * elem_strides[0] * element_size != expected_nbytes:
        raise ValueError("canonical tensor size mismatch")
    offset_elems = 0
    sliced_shape = []
    for (start, stop), stride in zip(slices, elem_strides, strict=True):
        offset_elems += start * stride
        sliced_shape.append(stop - start)
    byte_shape = (*sliced_shape[:-1], sliced_shape[-1] * element_size)
    byte_stride = (*(s * element_size for s in elem_strides[:-1]), 1)
    norm_shape, norm_stride = _normalize(byte_shape, byte_stride)
    return (math.prod(norm_shape), norm_shape, norm_stride), offset_elems * element_size


def apply_geometry(views, size, cpu_storage_views):
    """Resolve matrix destinations relative to one canonical decoded tensor, shared by all its segments."""
    canonical = None
    pieces = []
    for view in views:
        try:
            segments = view.segments
        except AttributeError:
            segments = ()
        if segments:
            element_size = view.torch_dtype.itemsize
            base_shape = view.shape
            for segment in segments:
                if not segment.destinations:
                    raise ValueError("GPU delta apply requires affine byte destinations")
                src_shape = base_shape if segment.source_shape is None else segment.source_shape
                source, offset = _slice_byte_geometry(src_shape, segment.slices, element_size, size)
                pieces.extend(_piece(source, offset, target, cpu_storage_views) for target in segment.destinations)
            continue
        if not view.destinations:
            raise ValueError("GPU delta apply requires affine byte destinations")
        try:
            torch_dtype = view.torch_dtype
            slices = view.slices
        except AttributeError:
            torch_dtype = slices = None
        if torch_dtype is not None and slices is not None:
            source, offset = _slice_byte_geometry(view.shape, slices, torch_dtype.itemsize, size)
        else:
            if canonical is None:
                canonical = torch.empty(size, dtype=torch.uint8, device="meta")
            selected = view.selected_bytes(canonical)
            shape, stride = _normalize(selected.shape, selected.stride())
            source = math.prod(shape), shape, stride
            offset = selected.storage_offset()
        pieces.extend(_piece(source, offset, target, cpu_storage_views) for target in view.destinations)
    return tuple(pieces)


def raw_geometry(byte_target, cpu_storage_views):
    """Raw masks have already been selected and widened to the served dtype when they reach apply."""
    size = byte_target.numel()
    return (_piece((size, (size,), (1,)), 0, byte_target, cpu_storage_views),)


def group_apply(placed):
    """Group cached pieces by kernel contract at this batch's decoded offsets."""
    groups, cpu_storages = {}, {}
    for pieces, offset in placed:
        for contract, source_offset, pointer, cpu in pieces:
            sources, targets, cpu_targets = groups.setdefault(contract, ([], [], []))
            if cpu is not None:
                key, byte_offset, storage = cpu
                cpu_storages[key] = storage
                cpu_targets.append((len(targets), key, byte_offset))
            sources.append(offset + source_offset)
            targets.append(pointer)
    if not groups:
        return None
    sources, targets, contracts, cpu_targets = [], [], [], []
    for contract, (group_sources, group_targets, group_cpu_targets) in groups.items():
        contracts.append((contract, len(group_sources)))
        cpu_targets.extend((len(targets) + index, key, offset) for index, key, offset in group_cpu_targets)
        sources.extend(group_sources)
        targets.extend(group_targets)
    return ByteApplyGroup(
        sources, targets, tuple(contracts), cpu_targets=tuple(cpu_targets), cpu_storages=cpu_storages
    )


def plan_apply(outputs):
    """Plan an uncached batch from individual binding views."""
    cpu_storage_views = {}
    return group_apply((apply_geometry((view,), size, cpu_storage_views), offset) for view, offset, size in outputs)
