"""Native grouped XOR: full byte storage, metadata lifetime and runtime geometry.

Run on CUDA; the CPU suite covers validation and planning independently.
"""

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import triton
import triton.language as tl
from tests.fast.utils.gpu_delta.test_gpu_delta_apply import owner

from miles.backends.sglang_utils.gpu_delta.bindings import _direct_binding
from miles.utils.gpu_delta.apply import (
    BLOCK,
    BLOCKED_2D_WAVES,
    PACKED_BLOCK,
    RESIDENT_WAVES,
    ByteApplyGroup,
    _batched_cast_bf16_fp32,
    _batched_gated_copy,
    _batched_score_mul,
    _batched_transpose_2d,
    _compiled,
    _compiled_cast_bf16_fp32,
    _compiled_gated_copy,
    _compiled_score_mul,
    _compiled_status,
    _compiled_transpose,
    _packed_row_start,
    _xor_blocked_2d,
    plan_apply,
    prepare_computed_images,
    prepare_derived_transpose,
    prepare_gated_copies,
    prepare_status_check,
    prewarm_receiver_kernels,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _launch(group, source, error):
    pointers = torch.tensor(list(group.pointer_rows(source.data_ptr())), dtype=torch.int64, device="cuda")
    metadata = torch.tensor(group.metadata_rows, dtype=torch.int64, device="cuda")
    return group.bind_launch(pointers, metadata, error)


def test_runtime_status_counts_mask_tails_and_preserve_sticky_errors():
    kernel = _compiled_status(torch.cuda.current_device())
    misses = _compiled_status.cache_info().misses
    for count in (1, 1023, 1024, 1025, 2049):
        # Batch metadata rows and the second status slot need not be 16B aligned.
        statuses = torch.zeros(count + 2, dtype=torch.int32, device="cuda")[1:]
        expected = torch.full((count + 2,), 17, dtype=torch.int64, device="cuda")[1:]
        actual = torch.full((count + 2,), 17, dtype=torch.int64, device="cuda")[1:]
        # The extra invalid frame must remain outside the runtime count/tail.
        statuses[count] = 9
        actual[count] = 0
        error = torch.zeros(1, dtype=torch.int32, device="cuda")
        decoder = SimpleNamespace(
            statuses=statuses[:count],
            actual_sizes=actual[:count],
            expected_sizes=expected[:count],
        )
        launch = prepare_status_check(decoder, error)
        launch()
        assert error.item() == 0
        # A failed frame in the last CTA, and in the first of several, sets the sticky error.
        for frame in (count - 1, 0)[: 1 + (count > 1024)]:
            error.zero_()
            statuses[frame] = 3
            launch()
            assert error.item() == 1
            statuses[frame] = 0
        actual[count - 1] = 0
        error.fill_(4)
        launch()
        assert error.item() == 5
        actual[count - 1] = 17
        launch()
        assert error.item() == 5
        assert _compiled_status(torch.cuda.current_device()) is kernel
        assert _compiled_status.cache_info().misses == misses


def test_runtime_geometry_word_units_tails_and_byte_fallback():
    cases = []
    # Packed rows with runtime divisors, including non-power-of-two widths.
    for tiles in (1, 3, 7, 33):
        inner = tiles * BLOCK
        cases.append(((3, inner), (inner + 16, 1), (3 * tiles, BLOCK), (BLOCK + 4, 1), 0))
    # Generic word-coordinate records, inactive strides, and >2-axis fallback.
    for shape, stride in (
        ((3, 1028), (1040, 1)),
        ((3, 2052), (2068, 1)),
        ((3, 5, 7, 4), (140, 4, 20, 1)),
        ((2, 3, 2048), (16384, 2052, 1)),
        ((2, 3, 1, 5, 4), (60, 4, 123, 12, 1)),
        ((1, 1, 4), ((1 << 63) - 1, 17, 1)),
    ):
        size = math.prod(shape)
        cases.extend(
            [
                ((size,), (1,), shape, stride, 0),
                ((size,), (1,), shape, stride, 1),
                (shape, stride, (size,), (1,), 0),
            ]
        )
    cases.extend(
        [
            ((3, 7, 103), (1024, 128, 1), (3, 7, 103), (2048, 256, 2), 1),
            ((2, 4099), (8198, 2), (2, 4099), (12288, 2), 1),
            ((4100,), (1,), (4100,), (1,), 4),
        ]
    )
    cache = None
    for ss, st, ts, tt, shift in cases:
        size = math.prod(ss)
        spans = [1 + sum((n - 1) * s for n, s in zip(sh, steps, strict=False)) for sh, steps in ((ss, st), (ts, tt))]
        pitch = (max(spans) + 15) // 16 * 16 + 32
        source = torch.randint(256, (pitch * 2,), dtype=torch.uint8, device="cuda")
        target = torch.randint(256, (pitch * 2,), dtype=torch.uint8, device="cuda")
        before_source, before_target = source.clone(), target.clone()
        expected = target.clone()
        for item in range(2):
            expected.as_strided(ts, tt, shift + item * pitch).bitwise_xor_(
                source.as_strided(ss, st, shift + item * pitch).reshape(ts)
            )
        group = ByteApplyGroup(
            [shift, shift + pitch],
            [target.data_ptr() + shift, target.data_ptr() + shift + pitch],
            (((size, ss, st, ts, tt), 2),),
        )
        group.prepare_metadata(source.device.index)
        group.bind(source)
        current = _compiled.cache_info()
        if cache is not None:
            assert (current.misses, current.currsize) == (cache.misses, cache.currsize)
        cache = current
        error = torch.zeros(1, dtype=torch.int32, device="cuda")
        for grid in (1, group.tiles):
            target.copy_(before_target)
            for program in group.programs:
                program.grid = (grid, 1, 1)
            _launch(group, source, error)()
            torch.testing.assert_close(target, expected, rtol=0, atol=0)
            torch.testing.assert_close(source, before_source, rtol=0, atol=0)


def case(kind, index):
    if kind in ("permuted", "permuted2"):
        shape, stride = ((3, 5, 7, 4), (140, 4, 20, 1)) if kind == "permuted" else ((2, 3, 11, 4), (132, 4, 12, 1))
        size = math.prod(shape)
        canonical_shape, slices = (1, size), [[0, 1], [0, size]]
        extent = 1 + sum((n - 1) * step for n, step in zip(shape, stride, strict=False))
        storage = torch.full((extent + 32,), 0x5A, dtype=torch.uint8, device="cuda")
        target = storage.as_strided(shape, stride, 16)
    elif kind == "row":
        canonical_shape = (3, 8192)
        slices = [[0, 3], [2048, 6144]]
        storage = torch.full((3, 8192), 0x5A, dtype=torch.uint8, device="cuda")
        target = storage[:, 2048:6144]
    elif kind == "affine":
        canonical_shape = (3, 10, 16)
        slices = [[0, 3], [0, 5], [2, 9]]
        storage = torch.full((4, 7, 11), 0x5A, dtype=torch.uint8, device="cuda")
        target = storage[:3, 1:6, 1:8]
    elif isinstance(kind, tuple) and kind[0] == "tp":
        _, tp_size, rank, axis = kind
        canonical_shape = (32, 8192)
        slices = [[0, size] for size in canonical_shape]
        width = canonical_shape[axis] // tp_size
        slices[axis] = [rank * width, (rank + 1) * width]
        rows, columns = (stop - start for start, stop in slices)
        storage = torch.full((rows * columns + 32,), 0x5A, dtype=torch.uint8, device="cuda")
        # A full canonical mask feeds a rank-local interleaved destination.
        # Column TP must retain the global source row stride, including its
        # nonzero shard offset. Padding outside the target must remain intact.
        target = storage[16:-16].view(rows // 4, columns // 4, 4, 4).permute(0, 2, 1, 3)
    else:
        size, padding = kind
        canonical_shape = (1, size)
        slices = [[0, 1], [0, size]]
        storage = torch.full((size + 2 * padding,), 0x5A, dtype=torch.uint8, device="cuda")
        target = storage[padding:-padding].view(1, size)
    binding = _direct_binding(
        f"matrix{index}",
        {"dtype": "U8", "shape": list(canonical_shape), "encoding": "xor_bytes"},
        target,
        slices,
    )
    mask = torch.randint(256, (math.prod(canonical_shape),), dtype=torch.uint8, device="cuda")
    before = storage.clone()
    # Use normal Torch views as the independent complete-storage oracle.
    target.bitwise_xor_(binding.selected_bytes(mask).reshape(target.shape))
    expected = storage.clone()
    storage.copy_(before)
    return binding, mask, storage, before, expected


def test_changed_counts_layouts_and_alignment_reuse_three_fixed_modules_and_exact_bytes():
    kernels = tuple(_compiled(torch.cuda.current_device(), p) for p in range(4))
    misses = _compiled.cache_info().misses
    variants = [
        [(17, 1)],
        [(4100, 4)] * 3 + ["row", "permuted", "permuted2", "affine"],
        ["affine", (4097, 1), (8192, 16), "row", (1, 1)],
        [(17, 1)] * 5,
    ]
    variants.extend(
        [("tp", tp_size, rank, axis) for rank in range(tp_size) for axis in (0, 1)] for tp_size in (1, 2, 4, 8)
    )
    populated_families = set()
    for kinds in variants:
        items = [case(kind, index) for index, kind in enumerate(kinds)]
        outputs, length = [], 0
        for binding, mask, *_ in items:
            offset = (length + 15) // 16 * 16
            outputs.append((binding, offset, mask.numel()))
            length = offset + mask.numel()
        scratch = torch.zeros(length, dtype=torch.uint8, device="cuda")
        for (_, offset, size), (_, mask, *_) in zip(outputs, items, strict=False):
            scratch[offset : offset + size].copy_(mask)
        group = plan_apply(outputs)
        group.prepare_metadata(scratch.device.index)
        assert group.kernels == kernels
        group.bind(scratch)
        populated_families.update(p.family for p in group.programs)
        _launch(group, scratch, torch.zeros(1, dtype=torch.int32, device="cuda"))()
        for _, _, storage, _, expected in items:
            torch.testing.assert_close(storage, expected, rtol=0, atol=0)
        assert group.tiles == sum(p.tiles for p in group.programs)
        if (4100, 4) in kinds:
            assert group.word32_contracts > 0
        assert _compiled.cache_info().misses == misses
    assert populated_families == {"packed", "word_affine", "general"}


def test_grid_stride_covers_group_boundaries_empty_groups_and_partial_tiles():
    def linear(size):
        return size, (size,), (1,), (size,), (1,)

    source = torch.randint(256, (49152,), dtype=torch.uint8, device="cuda")
    targets = [torch.full((size,), 0x5A, dtype=torch.uint8, device="cuda") for size in (8193, 8193, 4100)]
    group = ByteApplyGroup(
        [0, 16384, 32768],
        [target.data_ptr() for target in targets],
        (
            (linear((1 << 63) - 1), 0),
            (linear(8193), 2),
            (linear(1), 0),
            (linear(4100), 1),
        ),
    )
    group.prepare_metadata(source.device.index)
    group.bind(source)
    misses = _compiled.cache_info().misses
    error = torch.zeros(1, dtype=torch.int32, device="cuda")
    assert group.grid_ctas == sum(
        (
            p.tiles
            if p.family in ("packed", "word_affine")
            else min(p.tiles, (BLOCKED_2D_WAVES if p.family == "blocked_2d" else RESIDENT_WAVES) * p.resident_ctas)
        )
        for p in group.programs
    )
    for grid in (1, 2, 4, group.tiles - 1, group.tiles, group.tiles + 1):
        for program in group.programs:
            program.grid = (grid, 1, 1)
        launch = _launch(group, source, error)
        for target in targets:
            target.fill_(0x5A)
        error.fill_(1)
        launch()
        for target in targets:
            assert bool(torch.all(target == 0x5A))
        error.zero_()
        launch()
        for offset, target in zip(group.sources, targets, strict=False):
            torch.testing.assert_close(target, source[offset : offset + target.numel()] ^ 0x5A, rtol=0, atol=0)
        assert _compiled.cache_info().misses == misses


def test_preplanned_slab_all_families_status_and_leases():
    geometries = [
        ((8192,), (1,)),
        ((3, 5, 7, 4), (140, 4, 20, 1)),
        ((2, 3, 11, 4), (132, 4, 12, 1)),
        ((3, 5, 7), (77, 11, 1)),
    ]
    contracts, target_rows, storage_rows = [], [], []
    for shape, stride in geometries:
        size = math.prod(shape)
        extent = 1 + sum((n - 1) * s for n, s in zip(shape, stride, strict=False))
        storage = torch.full((extent + 32,), 0x5A, dtype=torch.uint8, device="cuda")
        target = storage.as_strided(shape, stride, 16)
        contracts.append(((size, (size,), (1,), shape, stride), 1))
        target_rows.append(target)
        storage_rows.append(storage)
    offsets = [index * 131072 for index in range(len(contracts))]
    group = ByteApplyGroup(offsets, [t.data_ptr() for t in target_rows], tuple(contracts))
    group.prepare_metadata(torch.cuda.current_device())
    assert [p.family for p in group.programs] == ["packed", "word_affine", "general"]
    cache = _compiled.cache_info()
    prepared = owner([group], device="cuda")
    prebound = prepared.apply_bindings[0]
    prepared_descriptors = tuple(group.metadata_rows)
    buffers = [torch.randint(256, (524320,), dtype=torch.uint8, device="cuda") for _ in range(2)]
    buffer_before = [b.clone() for b in buffers]
    # The same prepared template and launch serve every 16-byte aligned origin.
    for skew in (0, 16):
        prepared.decoded = [b[skew : skew + 524288] for b in buffers]
        for storage in storage_rows:
            storage.fill_(0x5A)
        before = [storage.clone() for storage in storage_rows]
        expected = []
        for offset, target, storage, (contract, _) in zip(offsets, target_rows, storage_rows, contracts, strict=False):
            target.bitwise_xor_(prepared.decoded[0][offset : offset + contract[0]].reshape(target.shape))
            expected.append(storage.clone())
            storage.fill_(0x5A)
        calls = prepared._bind_apply_metadata()
        prepared.apply_metadata.copy_(prepared.apply_host_metadata, non_blocking=True)
        prepared.error.fill_(1)
        calls[0]()
        for storage, original in zip(storage_rows, before, strict=False):
            torch.testing.assert_close(storage, original, rtol=0, atol=0)
        prepared.error.zero_()
        calls[0]()
        for storage, wanted in zip(storage_rows, expected, strict=False):
            torch.testing.assert_close(storage, wanted, rtol=0, atol=0)
        for buffer, original in zip(buffers, buffer_before, strict=False):
            torch.testing.assert_close(buffer, original, rtol=0, atol=0)
        assert tuple(group.metadata_rows) == prepared_descriptors
        assert calls[0] is prebound
        assert _compiled.cache_info().misses == cache.misses
    torch.cuda.synchronize()
    del calls, prebound
    prepared._release_gpu()
    assert prepared.apply_host_view is None and prepared.apply_bindings == []


def test_prebound_launch_graph_replay_keeps_status_gate_and_prepared_leases():
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        source = torch.randint(256, (8192,), dtype=torch.uint8, device="cuda")
        target = torch.randint(256, (8192,), dtype=torch.uint8, device="cuda")
        before = target.clone()
        contract = (8192, (8192,), (1,), (8192,), (1,))
        group = ByteApplyGroup([0], [target.data_ptr()], ((contract, 1),))
        group.prepare_metadata(source.device.index)
        prepared = owner([group], device="cuda")
        prepared.decoded = [source, source]
        calls = prepared._bind_apply_metadata()
        prepared.apply_metadata.copy_(prepared.apply_host_metadata, non_blocking=True)
        prepared.error.zero_()
        calls[0]()
        target.copy_(before)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        calls[0]()
    with torch.cuda.stream(stream):
        graph.replay()
    stream.synchronize()
    torch.testing.assert_close(target, before ^ source, rtol=0, atol=0)
    with torch.cuda.stream(stream):
        prepared.error.fill_(1)
        graph.replay()
    stream.synchronize()
    torch.testing.assert_close(target, before ^ source, rtol=0, atol=0)
    del graph, calls
    prepared._release_gpu()


@triton.jit
def _row_probe(bases, metadata, result):
    index = tl.program_id(0)
    base = tl.load(bases + index)
    offset = _packed_row_start(base, metadata, index * 4, 2048)
    tl.store(result + index, offset)


def test_packed_row2d_actual_lowering_wide_tile_coordinates():
    limit = (1 << 31) - 1
    bases, descriptors, expected = [], [], []
    for row_tiles in (1, 3, 5, 7, 24, 33, 768, 1 << 20, limit):
        rows, inner = max(1, limit // row_tiles), row_tiles * 2048
        stride = inner + 4
        for tile in {0, min(row_tiles, rows * row_tiles - 1), rows * row_tiles - 1}:
            base = tile * 2048
            bases.append(base)
            descriptors.extend((rows, inner, stride, 1))
            expected.append(base // inner * stride + base % inner)
    source = torch.tensor(bases, dtype=torch.int64, device="cuda")
    metadata = torch.tensor(descriptors, dtype=torch.int64, device="cuda")
    result = torch.empty_like(source)
    _row_probe[(len(bases),)](source, metadata, result)
    torch.testing.assert_close(result, torch.tensor(expected, device="cuda"), rtol=0, atol=0)


def test_blocked_2d_family_exactness_tail_masking_and_error_gate():
    cases = [
        # 4D swap-AB w13 scale layout: (outer=2, P=4, Q=16, C=36, 4) -> non-multiple-of-32 C_len!
        ((2, 4, 16, 36, 4), (36 * 512, 4, 16, 512, 1)),
        # 4D w2 scale layout: (outer=3, P=4, Q=32, C=32, 4)
        ((3, 4, 32, 32, 4), (32 * 512, 4, 16, 512, 1)),
        # 3D (outer=1): (P=4, Q=16, C=20, 4) -> non-multiple-of-32 C_len!
        ((4, 16, 20, 4), (4, 16, 512, 1)),
    ]
    contracts, targets, storages, expected, offsets = [], [], [], [], []
    src_pos = 0
    for shape, stride in cases:
        size = math.prod(shape)
        extent = 1 + sum((n - 1) * s for n, s in zip(shape, stride, strict=True))
        storage = torch.full((extent + 64,), 0x5A, dtype=torch.uint8, device="cuda")
        target = storage.as_strided(shape, stride, 16)
        contracts.append(((size, (size,), (1,), shape, stride), 1))
        targets.append(target)
        storages.append(storage)
        offsets.append(src_pos)
        src_pos += (size + 15) // 16 * 16
    scratch = torch.randint(256, (src_pos,), dtype=torch.uint8, device="cuda")
    for offset, target, storage, (contract, _) in zip(offsets, targets, storages, contracts, strict=True):
        before = storage.clone()
        target.bitwise_xor_(scratch[offset : offset + contract[0]].reshape(target.shape))
        expected.append(storage.clone())
        storage.copy_(before)
    group = ByteApplyGroup(offsets, [t.data_ptr() for t in targets], tuple(contracts))
    group.prepare_metadata(scratch.device.index)
    assert [p.family for p in group.programs] == ["blocked_2d"]
    assert group.word32_contracts == len(cases)
    group.bind(scratch)
    error = torch.ones(1, dtype=torch.int32, device="cuda")
    launch = _launch(group, scratch, error)
    # Sticky error gate must prevent all writes.
    launch()
    for storage in storages:
        assert bool(torch.all(storage == 0x5A))
    error.zero_()
    launch()
    for storage, exp in zip(storages, expected, strict=True):
        torch.testing.assert_close(storage, exp, rtol=0, atol=0)
    # Varying active contract subsets (including 0-delta layers leaving 1 or 2 contracts) must not recompile.
    misses = _compiled.cache_info().misses
    dev = scratch.device.index
    jit_count = len(_xor_blocked_2d.device_caches[dev][0])
    for subset in ((0,), (1, 2), (0, 2)):
        sub_group = ByteApplyGroup(
            [offsets[i] for i in subset],
            [targets[i].data_ptr() for i in subset],
            tuple(contracts[i] for i in subset),
        )
        sub_group.prepare_metadata(dev)
        sub_group.bind(scratch)
        for i in subset:
            storages[i].fill_(0x5A)
        _launch(sub_group, scratch, error)()
        for i in subset:
            torch.testing.assert_close(storages[i], expected[i], rtol=0, atol=0)
    assert _compiled.cache_info().misses == misses
    assert len(_xor_blocked_2d.device_caches[dev][0]) == jit_count
    assert PACKED_BLOCK == 4096


def test_batched_derived_transpose_exactness_cache_and_error_gate():
    from miles.backends.sglang_utils.gpu_delta.bindings import DerivedImage

    device = torch.device("cuda")
    # Mix multiple-of-32 and non-multiple-of-32 3D strided BF16 views plus a non-3D fallback.
    kv1 = torch.randn((4 * (64 + 32), 64), dtype=torch.bfloat16, device=device)
    src1 = kv1.unflatten(0, (4, 96))[:, :64, :]
    dst1_phys = torch.full((4, 64, 64), -1.0, dtype=torch.bfloat16, device=device)
    dst1 = dst1_phys.transpose(1, 2)

    kv2 = torch.randn((3 * (37 + 19), 65), dtype=torch.bfloat16, device=device)
    src2 = kv2.unflatten(0, (3, 56))[:, :37, :]
    dst2_phys = torch.full((3, 65, 37), -2.0, dtype=torch.bfloat16, device=device)
    dst2 = dst2_phys.transpose(1, 2)

    fb_src = torch.randn((16,), dtype=torch.float32, device=device)
    fb_dst = torch.zeros((16,), dtype=torch.float32, device=device)

    images = [
        DerivedImage("a", dst1, src1),
        DerivedImage("b", dst2, src2),
        DerivedImage("fb", fb_dst, fb_src),
    ]
    error = torch.ones(1, dtype=torch.int32, device=device)
    launch, fallback, cache = prepare_derived_transpose(images, error)
    assert launch is not None and len(fallback) == 1 and fallback[0].name == "fb"
    # Sticky error gate keeps destinations unchanged.
    launch()
    assert bool(torch.all(dst1_phys == -1.0)) and bool(torch.all(dst2_phys == -2.0))
    # Cache reuse returns identical launch callable.
    launch2, fallback2, cache2 = prepare_derived_transpose(images, error, cache)
    assert launch2 is launch and cache2 is cache and len(fallback2) == 1
    error.zero_()
    launch()
    torch.testing.assert_close(dst1, src1, rtol=0, atol=0)
    torch.testing.assert_close(dst2, src2, rtol=0, atol=0)


def test_refresh_kernels_varying_active_subsets_odd_counts_and_zero_recompilation():
    """Simulates real RL updates where subsets of layers/experts receive 0 delta.

    Prewarming the full layout once must keep every refresh Triton kernel free of
    recompilation across empty steps, single-item fallbacks, odd counts (where
    int64 metadata rows have 8-byte alignment), and changing active subsets.
    """
    from miles.backends.sglang_utils.gpu_delta.bindings import ComputedImage, DerivedImage
    from miles.backends.sglang_utils.gpu_delta.derived import DerivedUpdate, PreparedCopy

    dev = torch.cuda.current_device()
    device = torch.device("cuda", dev)

    # 1. Transposed DerivedImages across both widths (elem=2 bf16, elem=4 fp32) and both orientations.
    kv16 = torch.randn((3 * 48, 37), dtype=torch.bfloat16, device=device)
    t16_src = kv16.unflatten(0, (3, 48))[:, :29, :]
    t16_dst_phys = torch.full((3, 37, 29), -1.0, dtype=torch.bfloat16, device=device)
    t16_dst = t16_dst_phys.transpose(1, 2)

    seg32 = torch.randn((19, 35), dtype=torch.float32, device=device)
    t32_src = seg32.t()
    t32_dst = torch.full((35, 19), -2.0, dtype=torch.float32, device=device)

    derived_all = [
        DerivedImage("t16", t16_dst, t16_src),
        DerivedImage("t32_dual", t32_dst, t32_src),
    ]

    # 2. Contiguous PreparedCopies matching NVFP4 DerivedUpdate (5 destinations per active MoE layer),
    # plus mixed odd/unaligned byte lengths (1, 3, 4, 7, 16, 4099) to exercise both u32 and u8 loops.
    copy_lengths = [1, 3, 4, 7, 16, 4099] + [64] * 11  # 17 total -> exercises counts 0, 1, 3, 5, 16, 17
    copy_srcs = [torch.randint(1, 250, (n,), dtype=torch.uint8, device=device) for n in copy_lengths]
    copy_dsts = [torch.zeros(n, dtype=torch.uint8, device=device) for n in copy_lengths]
    copy_images = [PreparedCopy(dst, src) for dst, src in zip(copy_dsts, copy_srcs, strict=True)]
    derived_update = DerivedUpdate(
        sources=(torch.ones(1, dtype=torch.float32, device=device),),
        destinations=tuple(copy_dsts[:5]),
        compute=lambda vals: tuple(vals[0].new_zeros(d.shape, dtype=d.dtype) for d in copy_dsts[:5]),
    )
    derived_updates = ((derived_update, ((derived_update.sources[0], derived_update.sources),)),)

    # 3. ComputedImages across both mul_bf16_fp32 dtype pairs and 1-/2-destination cast_bf16_fp32.
    mul_cases = []
    for idx, (n_dtype, p_dtype, length) in enumerate(
        (
            (torch.bfloat16, torch.bfloat16, 17),
            (torch.bfloat16, torch.bfloat16, 2049),
            (torch.float32, torch.bfloat16, 33),
            (torch.float32, torch.bfloat16, 1025),
            (torch.float32, torch.bfloat16, 513),
        )
    ):
        norm = torch.randn(length, dtype=n_dtype, device=device)
        proj = torch.randn(length, dtype=p_dtype, device=device)
        dst_b = torch.full((length,), -3.0, dtype=torch.bfloat16, device=device)
        dst_f = torch.full((length,), -3.0, dtype=torch.float32, device=device)
        img = ComputedImage(
            f"mul_{idx}",
            (norm, proj),
            (dst_b, dst_f),
            lambda n, p: ((n.float() * p.float()).to(torch.bfloat16), n.float() * p.float()),
            batch_op="mul_bf16_fp32",
        )
        mul_cases.append((img, norm, proj, dst_b, dst_f))

    cast_cases = []
    for idx, (two_dst, length) in enumerate(((False, 19), (True, 257), (True, 513))):
        src = torch.randn(length, dtype=torch.float32, device=device)
        dst_b = torch.full((length,), -4.0, dtype=torch.bfloat16, device=device)
        dst_f = torch.full((length,), -4.0, dtype=torch.float32, device=device) if two_dst else None
        dsts = (dst_b, dst_f) if two_dst else (dst_b,)
        img = ComputedImage(
            f"cast_{idx}",
            (src,),
            dsts,
            lambda s, two=two_dst: (
                (s.to(torch.bfloat16), s.to(torch.bfloat16).float()) if two else (s.to(torch.bfloat16),)
            ),
            batch_op="cast_bf16_fp32",
        )
        cast_cases.append((img, src, dst_b, dst_f))

    computed_all = [c[0] for c in mul_cases] + [c[0] for c in cast_cases]

    # Prewarm once for the full static layout, then snapshot every cache.
    prewarm_receiver_kernels(dev, derived_all, derived_updates, computed_all)
    lru_caches = (
        _compiled_transpose,
        _compiled_gated_copy,
        _compiled_score_mul,
        _compiled_cast_bf16_fp32,
    )
    jit_fns = (
        _batched_transpose_2d,
        _batched_gated_copy,
        _batched_score_mul,
        _batched_cast_bf16_fp32,
    )
    misses_before = [fn.cache_info().misses for fn in lru_caches]
    jit_before = [len(fn.device_caches[dev][0]) for fn in jit_fns]

    error = torch.zeros(1, dtype=torch.int32, device=device)
    t_cache = c_cache = None

    # Vary active transpose subsets: empty -> width-2 only -> width-4 only -> both.
    for subset in ([], [derived_all[0]], [derived_all[1]], derived_all):
        t16_dst_phys.fill_(-1.0)
        t32_dst.fill_(-2.0)
        launch, fallback, t_cache = prepare_derived_transpose(subset, error, t_cache)
        assert fallback == []
        if not subset:
            assert launch is None
            continue
        error.fill_(1)
        launch()
        assert bool(torch.all(t16_dst_phys == -1.0)) and bool(torch.all(t32_dst == -2.0))
        error.zero_()
        launch()
        if derived_all[0] in subset:
            torch.testing.assert_close(t16_dst, t16_src, rtol=0, atol=0)
        if derived_all[1] in subset:
            torch.testing.assert_close(t32_dst, t32_src, rtol=0, atol=0)

    # Vary active gated_copy counts: 0, 1 (<2 fallback), 2, 3 (odd -> 8B dev[1]), 5 (odd), 16, 17 (odd).
    for count in (0, 1, 2, 3, 5, 16, 17):
        subset = copy_images[:count]
        for dst in copy_dsts:
            dst.zero_()
        launch, fallback, _ = prepare_gated_copies(subset, error)
        if count < 2:
            assert launch is None and len(fallback) == count
            continue
        assert launch is not None and fallback == []
        error.fill_(1)
        launch()
        for i in range(count):
            assert bool(torch.all(copy_dsts[i] == 0))
        error.zero_()
        launch()
        for i in range(count):
            torch.testing.assert_close(copy_dsts[i], copy_srcs[i], rtol=0, atol=0)

    # Vary active computed subsets: empty -> odd mul only -> odd cast only -> mixed -> all.
    computed_subsets = [
        [],
        [mul_cases[0][0]],
        [cast_cases[0][0]],
        [mul_cases[2][0], mul_cases[3][0], mul_cases[4][0], cast_cases[0][0], cast_cases[1][0], cast_cases[2][0]],
        computed_all,
    ]
    for subset in computed_subsets:
        for _, _, _, dst_b, dst_f in mul_cases:
            dst_b.fill_(-3.0)
            dst_f.fill_(-3.0)
        for _, _, dst_b, dst_f in cast_cases:
            dst_b.fill_(-4.0)
            if dst_f is not None:
                dst_f.fill_(-4.0)
        launch, fallback, c_cache = prepare_computed_images(subset, error, c_cache)
        assert fallback == []
        if not subset:
            assert launch is None
            continue
        error.fill_(1)
        launch()
        for _, _, _, dst_b, dst_f in mul_cases:
            assert bool(torch.all(dst_b == -3.0)) and bool(torch.all(dst_f == -3.0))
        error.zero_()
        launch()
        for img, norm, proj, dst_b, dst_f in mul_cases:
            if img in subset:
                expected_f = norm.float() * proj.float()
                torch.testing.assert_close(dst_b, expected_f.to(torch.bfloat16), rtol=0, atol=0)
                torch.testing.assert_close(dst_f, expected_f, rtol=0, atol=0)
        for img, src, dst_b, dst_f in cast_cases:
            if img in subset:
                expected_b = src.to(torch.bfloat16)
                torch.testing.assert_close(dst_b, expected_b, rtol=0, atol=0)
                if dst_f is not None:
                    torch.testing.assert_close(dst_f, expected_b.float(), rtol=0, atol=0)

    torch.cuda.synchronize()
    assert [fn.cache_info().misses for fn in lru_caches] == misses_before
    assert [len(fn.device_caches[dev][0]) for fn in jit_fns] == jit_before


def test_transfer_and_encoder_kernels_varying_counts_and_zero_recompilation():
    """Verify H2D gather, GPU arena pack, and encoder XOR+count never recompile across varying counts."""
    from miles.utils.gpu_delta import encoder, transfer

    dev = torch.cuda.current_device()
    device = torch.device("cuda", dev)

    gather_kernel = transfer.compiled_gather_h2d(dev)
    pack_kernel = transfer.compiled_pack_gpu(dev)
    xor_kernel = encoder._compiled_xor_count(dev)

    # total_bytes in _pack_gpu_slices_kernel must lower as i64 so >=2 GiB arenas never truncate.
    pack_sig = [line for line in pack_kernel.asm["ttir"].splitlines() if "tt.func" in line][0]
    assert "%total_bytes: i64" in pack_sig
    # Persistent gather kernel must lower aligned 128-bit transfers to v2.b64.
    assert ".v2.b64" in gather_kernel.asm["ptx"]

    lru_caches = (transfer.compiled_gather_h2d, transfer.compiled_pack_gpu, encoder._compiled_xor_count)
    jit_fns = (transfer._gather_h2d_kernel, transfer._pack_gpu_slices_kernel, encoder._xor_count_kernel)
    misses_before = [fn.cache_info().misses for fn in lru_caches]
    jit_before = [len(fn.device_caches[dev][0]) for fn in jit_fns]

    # 1. compiled_gather_h2d across odd/even span counts (> GATHER_MAX_CTAS) and aligned/unaligned spans.
    host_arena = torch.randint(1, 250, (131072,), dtype=torch.uint8, pin_memory=True)
    # Include multi-tile 16B-aligned spans (hitting v2.b64 full-tile + remainder + tail) and unaligned spans.
    span_specs = [
        (0, 32768),
        (32768, 16403),
        (3, 7),
        (16, 16),
        (37, 13),
        (64, 4099),
    ] + [(49200 + i * 256, 128 + (i % 7)) for i in range(32)]
    for count in (1, 3, 5, 16, 17, 37):
        srcs = [s for s, _ in span_specs[:count]]
        lens = [length for _, length in span_specs[:count]]
        dsts, total = [], 0
        for idx, length in enumerate(lens):
            if idx < 2:
                total = (total + 15) // 16 * 16
            dsts.append(total)
            total += length + (1 if (idx >= 2 and length % 2) else 0)
        dev_buf = torch.zeros(total, dtype=torch.uint8, device=device)
        staged, dev_spans = transfer.stage_span_table(srcs, dsts, lens, device)
        grid_ctas = min(count, transfer.GATHER_MAX_CTAS)
        gather_kernel[(grid_ctas, 1, 1)](
            host_arena.data_ptr(),
            dev_buf.data_ptr(),
            dev_spans[0].data_ptr(),
            dev_spans[1].data_ptr(),
            dev_spans[2].data_ptr(),
            count,
        )
        torch.cuda.synchronize()
        del staged, dev_spans
        out_cpu = dev_buf.cpu()
        for src, dst, length in zip(srcs, dsts, lens, strict=True):
            torch.testing.assert_close(out_cpu[dst : dst + length], host_arena[src : src + length], rtol=0, atol=0)

    # 2. compiled_pack_gpu across odd/even slice counts, checking bytes and zeroed 16B alignment padding.
    slice_lengths = [1, 3, 15, 16, 17, 4099] + [33 + i for i in range(11)]
    gpu_slices = [torch.randint(1, 250, (n,), dtype=torch.uint8, device=device) for n in slice_lengths]
    for count in (1, 3, 5, 16, 17):
        active = gpu_slices[:count]
        src_ptrs, dst_offs, lens, total = [], [], [], 0
        for s in active:
            off = (total + 15) // 16 * 16
            src_ptrs.append(s.data_ptr())
            dst_offs.append(off)
            lens.append(s.numel())
            total = off + s.numel()
        arena = torch.full((total,), 0xEE, dtype=torch.uint8, device=device)
        staged, dev_spans = transfer.stage_span_table(src_ptrs, dst_offs, lens, device)
        pack_kernel[(count, 1, 1)](
            arena.data_ptr(),
            total,
            dev_spans[0].data_ptr(),
            dev_spans[1].data_ptr(),
            dev_spans[2].data_ptr(),
            count,
        )
        torch.cuda.synchronize()
        del staged, dev_spans
        for idx, (s, off, length) in enumerate(zip(active, dst_offs, lens, strict=True)):
            torch.testing.assert_close(arena[off : off + length], s, rtol=0, atol=0)
            if idx + 1 < count:
                pad_end = dst_offs[idx + 1]
                if pad_end > off + length:
                    assert bool(torch.all(arena[off + length : pad_end] == 0))

    # 3. encoder._xor_frames across varying frame counts (odd/even), empty tensors, and 0-delta / multi-tile frames.
    frame_bytes = 1 << 17  # 128 KiB -> 2 tiles of 64 KiB
    sizes = [17, 0, 4096, frame_bytes + 19, 2 * frame_bytes + 3]
    for n_tensors in (1, 2, 3, 4, 5):
        prev_list = [torch.randint(0, 256, (sz,), dtype=torch.uint8, device=device) for sz in sizes[:n_tensors]]
        curr_list = [t.clone() for t in prev_list]
        for idx, curr in enumerate(curr_list):
            if curr.numel() and idx % 2 == 0:
                curr[::7] ^= 0x5A
        expected_deltas = [p ^ c for p, c in zip(prev_list, curr_list, strict=True)]
        keepalive = {}
        frames, owners, counts = encoder._xor_frames(prev_list, curr_list, frame_bytes, keepalive)
        torch.cuda.synchronize()
        for (owner_idx, offset), frame, count in zip(owners, frames, counts.tolist(), strict=True):
            exp = expected_deltas[owner_idx][offset : offset + frame.numel()]
            torch.testing.assert_close(frame, exp, rtol=0, atol=0)
            assert count == int((exp != 0).sum().item())

    assert [fn.cache_info().misses for fn in lru_caches] == misses_before
    assert [len(fn.device_caches[dev][0]) for fn in jit_fns] == jit_before
    assert xor_kernel is encoder._compiled_xor_count(dev)


def test_batch_memcpy_h2d_and_pinned_buffers():
    """Verify CUDA 13 cuMemcpyBatchAsync_v2 (when present), PinnedByteBuffer reuse/growth, and NUMA helper."""
    from miles.utils.gpu_delta import transfer

    dev = torch.cuda.current_device()
    device = torch.device("cuda", dev)

    buf = transfer.PinnedByteBuffer(dev, align_bytes=4096)
    empty_view = buf.view(0)
    assert empty_view.numel() == 0
    v1 = buf.view(1024)
    v2 = buf.view(2048)
    assert v1.is_pinned() and v2.is_pinned()
    assert v1.data_ptr() == v2.data_ptr()
    v3 = buf.view(8192)
    assert v3.is_pinned() and v3.numel() == 8192
    buf.clear()

    if transfer.batch_memcpy_h2d_available():
        with transfer.preferred_device_numa(dev):
            host_a = torch.randint(1, 250, (1 << 20,), dtype=torch.uint8, pin_memory=True)
            host_b = torch.randint(1, 250, ((1 << 20) + 17,), dtype=torch.uint8, pin_memory=True)
        dst = torch.zeros((2 << 20) + 64, dtype=torch.uint8, device=device)
        dst_off_b = (1 << 20) + 16
        stream = torch.cuda.Stream(device=device)
        transfer.batch_memcpy_h2d_async(
            np.array([dst.data_ptr(), dst.data_ptr() + dst_off_b], dtype=np.uint64),
            np.array([host_a.data_ptr(), host_b.data_ptr()], dtype=np.uint64),
            np.array([host_a.numel(), host_b.numel()], dtype=np.uint64),
            dev,
            stream,
        )
        stream.synchronize()
        out = dst.cpu()
        torch.testing.assert_close(out[: host_a.numel()], host_a, rtol=0, atol=0)
        torch.testing.assert_close(out[dst_off_b : dst_off_b + host_b.numel()], host_b, rtol=0, atol=0)
