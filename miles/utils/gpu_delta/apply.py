"""CUDA-only byte-affine XOR kernels; imported only at receiver admission."""

import math
from dataclasses import dataclass, field
from functools import lru_cache, partial

import numpy as np
import torch
import triton
import triton.language as tl

BLOCK = 2048
WARPS = 4
RESIDENT_WAVES = 4
MAX_AXES = 64
_INT64_MAX = (1 << 63) - 1
_MAX_TILES = (1 << 31) - 1


@lru_cache(maxsize=None, typed=True)
def _resident_ctas(kernel, device_index):
    """One resource-residency wave, cached per loaded kernel and CUDA device."""
    from cuda.bindings import driver

    with torch.cuda.device(device_index):
        status, blocks = driver.cuOccupancyMaxActiveBlocksPerMultiprocessor(
            driver.CUfunction(int(kernel.function)),
            kernel.metadata.num_warps * 32,
            kernel.metadata.shared,
        )
        if status != driver.CUresult.CUDA_SUCCESS or blocks <= 0:
            raise RuntimeError(f"CUDA occupancy query failed: status={status}, blocks={blocks}")
        return blocks * torch.cuda.get_device_properties(device_index).multi_processor_count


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
    DTYPE: tl.constexpr = tl.uint32 if WORD == 4 else tl.uint8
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
            # Packed WORD4 uses one subtile; general byte fallback uses four.
            part = 0
            while part < 4 // WORD:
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


@lru_cache(maxsize=None, typed=True)
def _compiled(device_index, family):
    """Three fixed access families per device, all loaded before pause."""
    if type(device_index) is not int or not 0 <= device_index < torch.cuda.device_count():
        raise ValueError("invalid GPU delta apply device")
    if type(family) is not int or family not in (0, 1, 2):
        raise ValueError("invalid GPU delta apply family")
    with torch.cuda.device(device_index):
        kernel = _xor_batch.warmup(
            torch.int64,
            torch.int64,
            torch.int32,
            BLOCK,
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


def _row_alignment(shape, stride, alignment):
    mode = _access_mode(shape, stride, BLOCK)
    if mode in (0, 1):
        return alignment
    elif mode == 2:
        # The inner row coordinate is BLOCK aligned. Include every active outer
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


def _record(contract, count, alignment, position):
    """Prepare one record from its validated byte contract and pointer position.

    Classify once in byte units. Only word-affine coordinate descriptors are then
    normalized into uint32-word units; size/count/tile fields remain byte-based.
    """
    if len(alignment) != 2 or any(a not in (1, 2, 4, 8, 16) for a in alignment):
        raise ValueError("invalid GPU delta apply pointer alignment")
    if type(position) is not int or not 0 <= position <= _INT64_MAX - 2 * count:
        raise ValueError("GPU delta apply pointer position overflow")
    size, ss, st, ts, tt = contract
    source_mode = _access_mode(ss, st, BLOCK)
    target_mode = _access_mode(ts, tt, BLOCK)
    alignment = (
        _row_alignment(ss, st, alignment[0]),
        _row_alignment(ts, tt, alignment[1]),
    )
    word = _word_bytes(contract, alignment)
    if (
        word == 4
        and source_mode in (1, 2)
        and target_mode in (1, 2)
        and (source_mode == 1 or len(ss) == 2)
        and (target_mode == 1 or len(ts) == 2)
    ):
        family = 0
    elif word == 4 and source_mode == 1:
        family = 1
        # Discard inactive axes before dividing potentially arbitrary strides.
        # WORD4 admission proves divisibility of every active outer stride and
        # the contiguous inner length. A four-byte inner axis becomes unit.
        ts, tt = _normalize(ts, tt)
        ts, tt = _normalize(
            (*ts[:-1], ts[-1] // 4),
            (*(step // 4 for step in tt[:-1]), 1),
        )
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
    return family, tuple(values)


def _metadata(records):
    """Assemble one family's END/index header and records, padded to 16 bytes."""
    values = [len(records)] + [0] * (2 * len(records))
    first = 0
    for index, record in enumerate(records):
        end = first + record[6] * triton.cdiv(record[0], BLOCK)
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


def _launch_prebound(calls):
    for call in calls:
        call()


@dataclass
class ByteApplyGroup:
    """A runtime batch partitioned into three fixed, prewarmed access families."""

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
        self.kernels = tuple(_compiled(device_index, family) for family in range(3))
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
        _launch_prebound(calls)

    def bind(self, scratch):
        """Validate actual scratch against the prepared geometry.

        Allocation alignment is checked, never assumed: the prepared descriptors
        require a 16-byte aligned origin.
        """
        if self._prepared_device is None:
            raise RuntimeError("GPU delta apply kernel must be prepared before pause")
        origin = scratch.data_ptr()
        if scratch.numel() < self.source_limit:
            raise ValueError("GPU delta apply source exceeds decoded scratch")
        if (
            type(origin) is not int
            or not 0 <= origin <= _INT64_MAX
            or (self.sources and (origin == 0 or origin + self.source_max_offset > _INT64_MAX))
        ):
            raise ValueError("invalid GPU delta apply source pointer")
        if origin % 16:
            raise ValueError("GPU delta apply source must be 16-byte aligned")

    def _plan_binding(self, alignments):
        """Build descriptors and launch programs once, before pause."""
        # Keep the single global pointer table in its original order. Only
        # descriptor records are partitioned, with original pointer positions.
        position, families, self.word32_contracts = 0, [[], [], []], 0
        for (contract, count), alignment in zip(self.contracts, alignments, strict=False):
            family, record = _record(contract, count, alignment, position)
            families[family].append(record)
            self.word32_contracts += record[5] == 4
            position += 2 * count
        self.metadata_rows, self.programs, self.tiles = [], [], 0
        for family, records in enumerate(families):
            rows, tiles = _metadata(records)
            start = len(self.metadata_rows)
            self.metadata_rows.extend(rows)
            self.tiles += tiles
            if tiles:
                resident = self.resident_ctas[family]
                # Keep the fixed family policy: word-affine uses a full grid;
                # packed/general reuse descriptors over four occupancy waves.
                # Broader word-affine admission requires fresh measurements.
                if family == 1:
                    grid_ctas = tiles
                elif family in (0, 2):
                    grid_ctas = min(tiles, RESIDENT_WAVES * resident)
                else:
                    raise ValueError(f"invalid GPU delta apply family: {family}")
                self.programs.append(
                    ApplyProgram(
                        ("packed", "word_affine", "general")[family],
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
        return partial(self._launch_cpu_bound if self.cpu_targets else _launch_prebound, calls)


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
