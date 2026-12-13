"""Runtime descriptor, pre-pause planning and lease contracts without CUDA.

Import the complete production module with only the Triton compiler mocked.
The CUDA suite separately checks native lowering and complete backing storage.
"""

import gc
import importlib.util
import math
import sys
import weakref
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from miles.backends.sglang_utils.gpu_delta.receiver import PreparedDelta


@pytest.fixture
def planner(monkeypatch):
    warmed, launched = [], []

    class Kernel:
        run = None

        def __getitem__(self, grid):
            return lambda *args: launched.append((grid, *args))

    def warmup(*args, **kwargs):
        warmed.append((args, kwargs))
        return Kernel()

    # No module slicing or assertions about function/source shape. Every host
    # method below is the real imported implementation.
    language = SimpleNamespace(constexpr=object())
    triton = SimpleNamespace(
        language=language,
        jit=lambda f=None, **_: f if f is not None else lambda f: f,
        cdiv=lambda n, d: (n + d - 1) // d,
    )
    with monkeypatch.context() as imports:
        imports.setitem(sys.modules, "triton", triton)
        imports.setitem(sys.modules, "triton.language", language)
        path = Path(importlib.util.find_spec("miles.utils.gpu_delta.apply").origin)
        spec = importlib.util.spec_from_file_location("apply_host_under_test", path)
        module = importlib.util.module_from_spec(spec)
        imports.setitem(sys.modules, spec.name, module)
        spec.loader.exec_module(module)
    monkeypatch.setattr(module, "_xor_batch", SimpleNamespace(warmup=warmup))
    monkeypatch.setattr(module, "_xor_blocked_2d", SimpleNamespace(warmup=warmup))
    monkeypatch.setattr(module, "_batched_transpose_2d", SimpleNamespace(warmup=warmup))
    monkeypatch.setattr(module, "_batched_gated_copy", SimpleNamespace(warmup=warmup))
    monkeypatch.setattr(module, "_batched_score_mul", SimpleNamespace(warmup=warmup))
    monkeypatch.setattr(module, "_batched_cast_bf16_fp32", SimpleNamespace(warmup=warmup))
    monkeypatch.setattr(module, "_check_decode", SimpleNamespace(warmup=warmup))
    monkeypatch.setattr(module, "_resident_ctas", lambda *args: 2)
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 8)
    module.warmed, module.launched = warmed, launched
    return module


def test_status_preparation_reuses_one_module_across_counts_and_binds_current_inputs(
    planner,
):
    error = object()
    for count in (0, 1, 1023, 1024, 1025):
        decoder = SimpleNamespace(
            statuses=SimpleNamespace(numel=lambda count=count: count, device=SimpleNamespace(index=0)),
            actual_sizes=object(),
            expected_sizes=object(),
        )
        launches_before = len(planner.launched)
        launch = planner.prepare_status_check(decoder, error)
        assert len(planner.launched) == launches_before
        launch()
        assert planner.launched[-1] == (
            ((count + 1023) // 1024, 1, 1),
            decoder.statuses,
            decoder.actual_sizes,
            decoder.expected_sizes,
            error,
            count,
        )
    assert len(planner.warmed) == 1
    assert len(planner.launched) == 5
    original = planner._compiled_status(0)
    assert planner._compiled_status(1) is not original
    assert planner._compiled_status(0) is original
    assert len(planner.warmed) == 2


def linear(size):
    return size, (size,), (1,), (size,), (1,)


def scratch(size=1 << 24, address=4096):
    return SimpleNamespace(numel=lambda: size, data_ptr=lambda: address)


def byte_offset(index, shape, strides):
    offset = 0
    for length, stride in zip(reversed(shape), reversed(strides), strict=False):
        index, coordinate = divmod(index, length)
        offset += coordinate * stride
    return offset


def records(group):
    for program in group.programs:
        family = ("packed", "word_affine", "general", "blocked_2d").index(program.family)
        start, stop = program.metadata_start, program.metadata_stop
        table = group.metadata_rows[start:stop]
        assert start % 2 == stop % 2 == 0
        for index in range(table[0]):
            record = table[1 + table[0] + index]
            yield family, table[record:]


def test_changed_membership_reuses_modules_and_preserves_pointer_order(planner):
    m = planner
    affine = (420, (420,), (1,), (3, 5, 7, 4), (140, 4, 20, 1))
    blocked = (4 * 16 * 20 * 4, (4 * 16 * 20 * 4,), (1,), (4, 16, 20, 4), (4, 16, 512, 1))
    reverse = (420, affine[3], affine[4], affine[1], affine[2])
    empty = (linear((1 << 63) - 1), 0)
    for contracts in (
        ((linear(17), 2),),
        ((affine, 2), (linear(8192), 1), (reverse, 1), (blocked, 2), empty),
        ((linear(4100), 3), (affine, 0)),
        (empty,),
    ):
        count = sum(n for _, n in contracts)
        group = m.ByteApplyGroup(
            [i * 16384 for i in range(count)],
            [0x100000 + i * 16384 for i in range(count)],
            contracts,
        )
        group.prepare_metadata(0)
        group.bind(scratch())
        expected, position = [], 0
        for _, n in contracts:
            if n:
                expected.append((position, n))
            position += 2 * n
        actual = [
            (r[1], r[0]) if fam == 3 else (r[7], r[6]) for fam, r in records(group) if (r[0] if fam == 3 else r[6])
        ]
        assert sorted(actual) == sorted(expected)
        assert group.tiles == sum(p.tiles for p in group.programs)
        assert len(group.metadata_rows) == group.metadata_size
        assert group.metadata_size % 2 == 0
        for program in group.programs:
            if program.family in ("packed", "word_affine"):
                expected_grid = program.tiles
            elif program.family == "blocked_2d":
                expected_grid = min(program.tiles, m.BLOCKED_2D_WAVES * program.resident_ctas)
            else:
                expected_grid = min(program.tiles, m.RESIDENT_WAVES * program.resident_ctas)
            assert program.grid[0] == expected_grid
    assert len(m.warmed) == 4
    # Working on other devices must not evict modules needed by existing ranks.
    original = tuple(m._compiled(0, f) for f in range(4))
    for device in range(1, 8):
        for family in range(4):
            m._compiled(device, family)
    assert tuple(m._compiled(0, f) for f in range(4)) == original
    assert len(m.warmed) == m.kernel_cache_info().currsize == 32


@pytest.mark.parametrize(
    "shape,strides",
    [
        ((3, 1028), (1040, 1)),
        ((3, 5, 7, 4), (140, 4, 20, 1)),
        ((2, 3, 2048), (16384, 2052, 1)),
        ((2, 3, 1, 5, 4), (60, 4, 123, 12, 1)),
        ((1, 1, 4), ((1 << 63) - 1, 17, 1)),
    ],
)
def test_word_coordinates_match_original_bytes_for_each_source_alignment(planner, shape, strides):
    m, size = planner, math.prod(shape)
    contract = (size, (size,), (1,), shape, strides)
    # A 16-byte aligned record offset admits word coordinates; an odd one keeps bytes.
    for source, family in ((0, 1), (1, 2)):
        group = m.ByteApplyGroup([source], [0x100000], ((contract, 1),))
        group.prepare_metadata(0)
        [(stored_family, row)] = records(group)
        axes = row[10]
        begin = 11 + 2 * axes
        stored_shape = row[begin : begin + axes]
        stored_stride = row[begin + axes : begin + 2 * axes]
        unit = 4 if family == 1 else 1
        assert stored_family == family
        assert math.prod(stored_shape) * unit == size
        for index in range(size // unit):
            assert unit * byte_offset(index, stored_shape, stored_stride) == byte_offset(index * unit, shape, strides)


@pytest.mark.parametrize(
    "contract,count,message",
    [
        (linear(0), 1, "size/count"),
        (linear(1), -1, "size/count"),
        (linear(1), True, "size/count"),
        ((3, (3,), (-1,), (3,), (1,)), 1, "affine geometry"),
        ((3, (4,), (1,), (3,), (1,)), 1, "affine extent"),
        ((1, (1,) * 65, (0,) * 65, (1,), (1,)), 1, "axis count"),
        ((1, (1,), (1 << 63,), (1,), (1,)), 1, "affine geometry"),
        (linear(1 << 42), 1, "launch grid overflow"),
    ],
)
def test_invalid_byte_contract_rejected_before_kernel_warmup(planner, contract, count, message):
    with pytest.raises(ValueError, match=message):
        planner.ByteApplyGroup([0], [4096], ((contract, count),)).prepare_metadata(0)
    assert planner.warmed == []


def test_source_bounds_empty_plans_and_missing_destinations(planner):
    assert planner.plan_apply([]) is None
    with pytest.raises(ValueError, match="affine byte destinations"):
        planner.plan_apply([(SimpleNamespace(destinations=()), 0, 16)])
    assert not planner.warmed and not planner.launched

    m = planner
    group = m.ByteApplyGroup([16], [4096], ((linear(17), 1),))
    group.prepare_metadata(0)
    assert group.prepare_metadata(0)
    with pytest.raises(ValueError, match="exceeds decoded"):
        group.bind(scratch(32))
    group.bind(scratch(33))
    for address in (0, -1, True, (1 << 63) - 16):
        with pytest.raises(ValueError, match="source pointer"):
            group.bind(scratch(33, address))
    for sources, targets in (([], [4096]), ([-1], [4096]), ([0], [0])):
        with pytest.raises(ValueError):
            m.ByteApplyGroup(sources, targets, ((linear(17), 1),)).prepare_metadata(0)
    empty = m.ByteApplyGroup([], [], ((linear((1 << 63) - 1), 0),))
    assert not empty.prepare_metadata(0)
    assert empty.prepare_metadata(0)
    empty.bind(scratch(0, 0))
    assert empty.bind_launch(None, None, None) is None


def test_cpu_views_share_one_mirror_and_require_fresh_paused_binding(planner, monkeypatch):
    from miles.backends.sglang_utils.gpu_delta.bindings import TensorBinding
    from miles.backends.sglang_utils.gpu_delta.byte_views import DestinationSegment
    from miles.backends.sglang_utils.gpu_delta.receiver import _BindingTable

    monkeypatch.setitem(sys.modules, "miles.utils.gpu_delta.apply", planner)
    storage = torch.zeros(96, dtype=torch.uint8)
    prefix = torch.zeros(3, dtype=torch.uint8)
    bindings = [
        TensorBinding("prefix", "U8", (3,), [[0, 3]], (prefix,), destinations=(prefix,)),
        TensorBinding(
            "segments",
            "U8",
            (32,),
            [[0, 32]],
            (storage,),
            segments=(
                DestinationSegment(((0, 16),), (storage[4:20],)),
                DestinationSegment(((16, 32),), (storage.as_strided((2, 8), (16, 1), 40),)),
            ),
        ),
    ]
    table = _BindingTable(
        SimpleNamespace(bindings=bindings, derived=[], computed=[]),
        {"prefix": (0, {"nbytes": 3}), "segments": (1, {"nbytes": 32})},
    )
    (full_plan,) = table.plan_batches([np.array([0, 1])], ())
    offsets, size, full = full_plan
    assert offsets.tolist() == [[0, 1], [0, 16]]
    assert size == 48 and full.sources == [0, 16, 32]
    assert len(full.cpu_storages) == 2
    # Dropping the prefix moves both segments without changing their physical CPU destinations.
    ((offsets, size, group),) = table.plan_batches([np.array([1])], [full_plan])
    assert offsets.tolist() == [[1], [0]] and size == 32
    group.prepare_metadata(0)
    assert len(group.cpu_storages) == 1
    key = next(iter(group.cpu_storages))
    assert group.cpu_storages[key] is full.cpu_storages[key]
    assert group.cpu_storages[key].data_ptr() == storage.data_ptr()
    with pytest.raises(ValueError, match="paused CUDA mirror"):
        list(group.pointer_rows(4096))
    pointers = list(group.pointer_rows(4096, allow_unbound_cpu=True))
    assert pointers == [4096, 20, 4112, 56]
    call = group.bind_launch(torch.tensor(pointers), torch.tensor(group.metadata_rows), torch.zeros(1))
    with pytest.raises(RuntimeError, match="not been bound"):
        call()
    mirror = SimpleNamespace(device=torch.device("cuda", 0), data_ptr=lambda: 8192, numel=storage.numel)
    assert group.bind_cpu_targets({key: mirror}) == [(1, 8196), (3, 8232)]
    call()
    assert group.prepare_metadata(0)
    with pytest.raises(RuntimeError, match="not been bound"):
        call()


def test_bind_uses_immutable_template_and_never_replans(planner, monkeypatch):
    m = planner
    contract = [4100, [4100], [1], [4100], [1]]
    sources, targets = [0], [4096]
    group = m.ByteApplyGroup(sources, targets, [(contract, 1)])
    assert not group.prepare_metadata(0)
    initial = list(group.metadata_rows)
    contract[1][0], sources[0], targets[0] = 1, 99, 101
    assert group.prepare_metadata(0)
    group.bind(scratch(address=8192))
    assert group.metadata_rows == initial
    assert list(group.pointer_rows(8192)) == [8192, 4096]
    state = group.metadata_rows, group.programs

    def forbidden(*args):
        pytest.fail("paused bind rebuilt a prepared plan")

    monkeypatch.setattr(group, "_plan_binding", forbidden)
    monkeypatch.setattr(group, "pointer_rows", forbidden)
    monkeypatch.setattr(m, "_validate_contract", forbidden)
    monkeypatch.setattr(m, "_compiled", forbidden)
    monkeypatch.setattr(m, "_resident_ctas", forbidden)
    for address in (16384, 32768):
        assert group.prepare_metadata(0)
        group.bind(scratch(address=address))
        with pytest.raises(ValueError, match="16-byte aligned"):
            group.bind(scratch(address=address + 4))
        assert all(a is b for a, b in zip(state, (group.metadata_rows, group.programs), strict=False))


def test_metadata_cache_rebuilds_for_changed_device_and_rejects_invalid_devices(planner, monkeypatch):
    monkeypatch.setattr(planner, "_resident_ctas", lambda kernel, device: 2 * (device + 1))
    # General family (size % 8 != 0 -> word4 general) exercises resident-CTA grid scaling across devices.
    group = planner.ByteApplyGroup([0], [4096], ((linear(81924), 1),))
    group.prepare_metadata(0)
    original_kernels = group.kernels
    assert not group.prepare_metadata(1)
    assert group.kernels != original_kernels
    assert group.programs[0].grid == (16, 1, 1)
    assert group.prepare_metadata(1)
    assert not group.prepare_metadata(0)
    assert group.kernels == original_kernels
    assert group.programs[0].grid == (8, 1, 1)
    group.bind(scratch())
    assert len(planner.warmed) == 8

    for device in (-1, False, 0.0, None):
        group = planner.ByteApplyGroup([0], [4096], ((linear(4100), 1),))
        group.prepare_metadata(0)
        with pytest.raises(ValueError, match="invalid GPU delta apply device"):
            group.prepare_metadata(device)
        with pytest.raises(RuntimeError, match="must be prepared"):
            group.bind(scratch())
        assert not group.prepare_metadata(0)


def test_failed_metadata_preparation_cannot_bind_and_is_retryable(planner, monkeypatch):
    group = planner.ByteApplyGroup([0], [4096], ((linear(4100), 1),))
    group.prepare_metadata(0)

    def failed_plan(*args):
        raise RuntimeError("injected planning failure")

    with monkeypatch.context() as patch:
        patch.setattr(group, "_plan_binding", failed_plan)
        with pytest.raises(RuntimeError, match="injected planning failure"):
            group.prepare_metadata(1)
        with pytest.raises(RuntimeError, match="must be prepared"):
            group.bind(scratch())
    assert not group.prepare_metadata(0)
    assert group.prepare_metadata(0)
    group.bind(scratch())


def owner(groups, device="cpu", *, slots=2, backend=None):
    """A PreparedDelta apply owner over real tensors; tests/manual reuses it on CUDA."""
    value = PreparedDelta.__new__(PreparedDelta)
    value.device = torch.device(device)
    if backend is None:
        backend = SimpleNamespace(
            batch_plan=None,
            apply_slab_cache=None,
            error=torch.zeros(1, dtype=torch.int32, device=value.device),
        )
    value.backend = backend
    value.decoder = SimpleNamespace(decoded_slot_count=slots)
    value.static_plans = [(None, None, g) for g in groups]
    value.error = backend.error
    value.batches, value.status_checks = [], []
    value.raw_apply = value.raw_apply_inputs = None
    value.raw_pointer_host = None
    value._staged_apply_meta = value._staged_raw_meta = value._staged_raw_pointers = None
    value.cpu_storages, value.cpu_mirrors = {}, {}
    value.cpu_target_groups, value.cpu_derived = [], []
    value.derived, value.computed = [], []
    value._get_or_build_apply_slab()
    return value


@pytest.mark.parametrize("slots", [1, 2])
def test_slab_patch_rejects_bad_slots_and_rebinds_fresh_owners_from_cache(planner, slots):
    m = planner
    affine = (420, (420,), (1,), (3, 5, 7, 4), (140, 4, 20, 1))
    g = m.ByteApplyGroup([0, 8192], [4096, 16384], ((linear(4104), 1), (affine, 1)))
    h = m.ByteApplyGroup([0], [65537], ((linear(17), 1),))
    for group in (g, h):
        group.prepare_metadata(0)
    template = tuple(g.metadata_rows)
    first = owner([g, h], slots=slots)
    prebound = list(first.apply_bindings)
    slab = first.backend.apply_slab_cache
    for origin in (4096, 8192):
        first.decoded = [scratch(address=origin + slot * 4096) for slot in range(slots)]
        calls = first._bind_apply_metadata()
        assert calls == prebound
        ptr_pos = meta_pos = 0
        for index, group in enumerate((g, h)):
            ptr_end = ptr_pos + 2 * len(group.sources)
            meta_end = meta_pos + group.metadata_size
            assert first.apply_host_view[ptr_pos:ptr_end].tolist() == list(
                group.pointer_rows(first.decoded[index % slots].data_ptr())
            )
            assert slab.device_metadata[meta_pos:meta_end].tolist() == group.metadata_rows
            assert ptr_end % 2 == ptr_pos % 2 == 0
            ptr_pos, meta_pos = ptr_end, meta_end
    # Undersized or misaligned slots fail before any slab patch.
    before = first.apply_host_view.copy()
    for bad, error in ((scratch(1), "exceeds decoded"), (scratch(address=4104), "16-byte aligned")):
        first.decoded = [bad, *(scratch() for _ in range(slots - 1))]
        with pytest.raises(ValueError, match=error):
            first._bind_apply_metadata()
        assert first.apply_host_view.tolist() == before.tolist()
    # Same backend and slot count reuse the cached slab without re-uploading descriptors.
    reused = owner([g, h], slots=slots, backend=first.backend)
    assert reused.backend.apply_slab_cache is slab
    assert reused.apply_metadata is first.apply_metadata and reused.apply_bindings == prebound
    reused._release_gpu()
    # The cached template, still unchanged, prepares a fresh backend's own slab
    # and error gate before any later bind.
    assert g.prepare_metadata(0)
    assert tuple(g.metadata_rows) == template
    assert [program.family for program in g.programs] == ["packed", "word_affine"]
    second = owner([g, h], slots=slots)
    assert second.apply_metadata is not first.apply_metadata and second.error is not first.error
    # Releasing the owner and clearing the backend slab cache drops all tensor leases;
    # cached ByteApplyGroup templates must not retain per-backend slab tensors.
    first_refs = [
        weakref.ref(t) for t in (first.apply_host_metadata, first.apply_metadata, slab.device_metadata, first.error)
    ]
    del calls, prebound, slab
    first._release_gpu()
    first.backend.apply_slab_cache = None
    first.backend.error = None
    gc.collect()
    assert all(ref() is None for ref in first_refs)
    prebound = list(second.apply_bindings)
    second.decoded = [scratch(address=8192 + slot * 4096) for slot in range(slots)]
    calls = second._bind_apply_metadata()
    assert calls == prebound
    assert not planner.launched
    calls[0]()
    assert len(planner.launched) == 2 and all(c[3] is second.error for c in planner.launched)
    assert second.backend.apply_slab_cache.device_metadata[: g.metadata_size].tolist() == list(template)
    del calls, prebound
    second._release_gpu()


def _fake_cuda_tensor(shape, strides=None, dtype=torch.float32, device_index=0, ptr=4096):
    if strides is None:
        strides = []
        step = 1
        for dim in reversed(shape):
            strides.append(step)
            step *= dim
        strides = tuple(reversed(strides))
    contiguous = True
    expected = 1
    for dim, step in zip(reversed(shape), reversed(strides), strict=True):
        if dim != 1 and step != expected:
            contiguous = False
            break
        expected *= dim
    size = math.prod(shape)
    strides_tuple = tuple(strides)
    return SimpleNamespace(
        device=torch.device("cuda", device_index),
        dtype=dtype,
        shape=tuple(shape),
        ndim=len(shape),
        stride=lambda s=strides_tuple: s,
        numel=lambda n=size: n,
        element_size=lambda e=dtype.itemsize: e,
        is_contiguous=lambda c=contiguous: c,
        data_ptr=lambda p=ptr: p,
    )


def test_prewarm_receiver_kernels_covers_full_layout_and_reuses_modules(planner):
    m = planner
    dev0 = torch.device("cuda", 0)
    # 3D bf16 transpose + 2D dual-orientation fp32 transpose + 1 static contiguous copy.
    t16_src = _fake_cuda_tensor((4, 32, 64), (2048, 64, 1), torch.bfloat16, ptr=0x1000)
    t16_dst = _fake_cuda_tensor((4, 32, 64), (2048, 1, 32), torch.bfloat16, ptr=0x2000)
    t32_src = _fake_cuda_tensor((16, 8), (1, 16), torch.float32, ptr=0x3000)
    t32_dst = _fake_cuda_tensor((16, 8), (8, 1), torch.float32, ptr=0x4000)
    c_src = _fake_cuda_tensor((8,), dtype=torch.float32, ptr=0x5000)
    c_dst = _fake_cuda_tensor((8,), dtype=torch.float32, ptr=0x6000)
    derived = [
        SimpleNamespace(source=t16_src, destination=t16_dst),
        SimpleNamespace(source=t32_src, destination=t32_dst),
        SimpleNamespace(source=c_src, destination=c_dst),
    ]
    # Single static contiguous copy (<2) warms only decode status, not gated_copy, until a DerivedUpdate brings total >= 2.
    m.prewarm_receiver_kernels(0, [derived[2]], (), ())
    assert len(m.warmed) == 1

    # A DerivedUpdate with empty sources or wrong device is ignored; an active CUDA update triggers gated_copy.
    inactive_update = SimpleNamespace(compute_device=dev0, destinations=(_fake_cuda_tensor((8,)),))
    other_dev_update = SimpleNamespace(
        compute_device=torch.device("cuda", 1),
        destinations=(_fake_cuda_tensor((8,), device_index=1),),
    )
    active_update = SimpleNamespace(
        compute_device=dev0,
        destinations=(_fake_cuda_tensor((8,), ptr=0x7000), _fake_cuda_tensor((8,), ptr=0x8000)),
    )
    derived_updates = (
        (inactive_update, ()),
        (other_dev_update, (("src", ()),)),
        (active_update, (("src", ()),)),
    )
    mul_bf16 = SimpleNamespace(
        batch_op="mul_bf16_fp32",
        sources=(
            _fake_cuda_tensor((16,), dtype=torch.bfloat16, ptr=0x9000),
            _fake_cuda_tensor((16,), dtype=torch.bfloat16, ptr=0xA000),
        ),
        destinations=(
            _fake_cuda_tensor((16,), dtype=torch.bfloat16, ptr=0xB000),
            _fake_cuda_tensor((16,), dtype=torch.float32, ptr=0xC000),
        ),
    )
    mul_mixed = SimpleNamespace(
        batch_op="mul_bf16_fp32",
        sources=(
            _fake_cuda_tensor((16,), dtype=torch.float32, ptr=0xD000),
            _fake_cuda_tensor((16,), dtype=torch.bfloat16, ptr=0xE000),
        ),
        destinations=(
            _fake_cuda_tensor((16,), dtype=torch.bfloat16, ptr=0xF000),
            _fake_cuda_tensor((16,), dtype=torch.float32, ptr=0x10000),
        ),
    )
    cast_img = SimpleNamespace(
        batch_op="cast_bf16_fp32",
        sources=(_fake_cuda_tensor((16,), dtype=torch.float32, ptr=0x11000),),
        destinations=(_fake_cuda_tensor((16,), dtype=torch.bfloat16, ptr=0x12000),),
    )
    computed = (mul_bf16, mul_mixed, cast_img)

    m.prewarm_receiver_kernels(0, derived, derived_updates, computed)
    # 1 decode status + 2 transpose widths (2, 4) + 1 gated_copy + 2 score_mul combos + 1 cast_bf16_fp32 = 7 modules.
    assert len(m.warmed) == 7
    # Subsequent lookups on any active subset reuse the prewarmed modules with 0 extra compilations.
    m.prewarm_receiver_kernels(0, derived[:1], derived_updates, computed[:1])
    assert m._compiled_status(0) is m._compiled_status(0)
    assert m._compiled_transpose(0, 2) is m._compiled_transpose(0, 2)
    assert m._compiled_transpose(0, 4) is m._compiled_transpose(0, 4)
    assert m._compiled_gated_copy(0) is m._compiled_gated_copy(0)
    assert m._compiled_score_mul(0, True, True) is m._compiled_score_mul(0, True, True)
    assert m._compiled_score_mul(0, False, True) is m._compiled_score_mul(0, False, True)
    assert m._compiled_cast_bf16_fp32(0) is m._compiled_cast_bf16_fp32(0)
    assert len(m.warmed) == 7
