"""CPU nvCOMP ABI, codec admission, outer payload integrity and prepared metadata ownership."""

import ctypes
import sys
import unittest
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import zstandard as zstd

from miles_gpu_delta.utils import codec, encoder, gap, memory, nvcomp
from miles_gpu_delta.utils.host_worker import HostPayloadPool, validate_codec

P, S = ctypes.c_void_p, ctypes.c_size_t


def _frame_table(batches):
    rows = [row for batch in batches for row in batch]
    table = np.asarray(rows, dtype=np.int64).reshape(-1, 4).T.copy()
    return table, list(map(len, batches))


@pytest.fixture
def fake_nvcomp(monkeypatch):
    """A recording nvCOMP 6 stand-in for both compression and decompression symbols."""
    fake = SimpleNamespace(calls=[], paths=[], functions={})
    fake.distribution = SimpleNamespace(version="6.0.0.12", locate_file=lambda path: path)

    class Function:
        def __init__(self, suffix):
            self.suffix = suffix

        def __call__(self, *args):
            fake.calls.append((self.suffix, args))
            if self.suffix == "GetRequiredAlignments":
                ctypes.cast(args[1], ctypes.POINTER(nvcomp._Alignments))[0] = nvcomp._Alignments(1, 16, 256)
            elif self.suffix == "GetTempSize":
                ctypes.cast(args[3], ctypes.POINTER(S))[0] = 4096
            elif self.suffix == "GetMaxOutputChunkSize":
                ctypes.cast(args[2], ctypes.POINTER(S))[0] = args[0] + 16
            return 0

    class Library:
        def __getattr__(self, name):
            for suffix in ("GetRequiredAlignments", "GetTempSize", "GetMaxOutputChunkSize", "Async"):
                if name.endswith(suffix):
                    return fake.functions.setdefault(name, Function(suffix))
            raise AttributeError(name)

    monkeypatch.setattr(nvcomp.importlib.metadata, "distribution", lambda _: fake.distribution)
    monkeypatch.setattr(nvcomp.ctypes, "CDLL", lambda path: fake.paths.append(path) or Library())
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    return fake


def _assert_bound_abi(fake, prefix, options, **signatures):
    """Plain fake callables never enforce argtypes; restate the nvCOMP 6 header signatures."""
    expected = {
        "GetTempSize": [S, S, options, ctypes.POINTER(S), S, P],
        "GetRequiredAlignments": [options, ctypes.POINTER(nvcomp._Alignments)],
        **signatures,
    }
    assert {name: (function.argtypes, function.restype) for name, function in fake.functions.items()} == {
        prefix + suffix: (argtypes, ctypes.c_int) for suffix, argtypes in expected.items()
    }


@pytest.mark.parametrize(
    "name,symbol,options",
    [
        ("snappy", "Snappy", nvcomp._Options),
        ("zstd", "Zstd", nvcomp._Options),
        ("lz4", "LZ4", nvcomp._LZ4Options),
        ("bitcomp", "Bitcomp", nvcomp._BitcompOptions),
    ],
)
def test_compressor_abi_and_stream_bound_workspace_queries(fake_nvcomp, name, symbol, options):
    compressor = nvcomp.NvcompCompressor(name, torch.device("cuda", 0))
    assert fake_nvcomp.paths == ["nvidia/libnvcomp/lib64/libnvcomp.so.6"]
    assert ctypes.sizeof(options) == 64
    if name == "bitcomp":
        assert ctypes.alignment(options) == 8
        assert [options.algorithm.offset, options.data_type.offset, options.delta.offset, options.mode.offset] == [
            0,
            4,
            8,
            16,
        ]
        assert compressor._options.algorithm == 1 and compressor._options.data_type == 1
        assert compressor._options.mode == 0 and compressor._options.delta == 0.0
        assert bytes(compressor._options)[20:] == bytes(44)
    else:
        assert bytes(compressor._options) == bytes(64)
        assert ctypes.alignment(options) == (ctypes.alignment(ctypes.c_int) if name == "lz4" else 1)
    if name == "lz4":
        assert options.data_type.offset == 0 and options.bitshuffle_mode.offset == 4 and options.reserved.offset == 8
        assert compressor._options.data_type == 0  # NVCOMP_TYPE_CHAR, not FLOAT8_E4M3.
    assert ctypes.sizeof(nvcomp._Alignments) == 24 and ctypes.alignment(nvcomp._Alignments) == 8
    assert [nvcomp._Alignments.input.offset, nvcomp._Alignments.output.offset, nvcomp._Alignments.temp.offset] == [
        0,
        8,
        16,
    ]
    _assert_bound_abi(
        fake_nvcomp,
        f"nvcompBatched{symbol}Compress",
        options,
        GetMaxOutputChunkSize=[S, options, ctypes.POINTER(S)],
        Async=[P, P, S, S, P, S, P, P, options, P, P],
    )
    assert (compressor.alignments.input, compressor.alignments.output, compressor.alignments.temp) == (1, 16, 256)
    assert compressor.temporary_bytes((2, 1024, 1536), 17) == 4096
    assert compressor.temporary_bytes((2, 1024, 1536), 17) == 4096
    assert compressor.temporary_bytes((2, 1024, 1536), 23) == 4096
    assert compressor.temporary_bytes((3, 1024, 2048), 23) == 4096
    queries = [args for suffix, args in fake_nvcomp.calls if suffix == "GetTempSize"]
    assert [(args[0], args[1], args[4], args[5]) for args in queries] == [
        (2, 1024, 1536, 17),
        (2, 1024, 1536, 23),
        (3, 1024, 2048, 23),
    ]
    assert compressor._output_bound(1024) == compressor._output_bound(1024) == 1040
    assert sum(suffix == "GetMaxOutputChunkSize" for suffix, _ in fake_nvcomp.calls) == 1


@pytest.mark.parametrize(
    "name,algorithm,capability,hardware,sorting",
    [
        ("snappy", "Snappy", (10, 0), True, "0"),
        ("lz4", "LZ4", (10, 3), True, "1"),
        # Requested sorting must stay off outside DE.
        ("snappy", "Snappy", (9, 0), False, "1"),
        ("lz4", "LZ4", (9, 0), False, "1"),
        ("bitcomp", "Bitcomp", (10, 3), False, "1"),
    ],
)
def test_decoder_abi_and_frozen_hardware_options(
    fake_nvcomp, monkeypatch, request, name, algorithm, capability, hardware, sorting
):
    codec.decoder_backend.cache_clear()
    request.addfinalizer(codec.decoder_backend.cache_clear)
    # Match nvCOMP 6 snappy.h, lz4.h and bitcomp.h: 64-byte options led by the backend
    # enum and the DE sorting flag (reserved in Bitcomp); zero later bytes select LZ4
    # CHAR without bitshuffle.
    options = codec._DecompressOptions
    assert ctypes.sizeof(options) == 64 and ctypes.alignment(options) == ctypes.alignment(ctypes.c_int)
    assert options.backend.offset == 0 and options.sort_before_hw_decompress.offset == 4
    assert options.reserved.offset == 8
    monkeypatch.setenv("GPU_DELTA_SORT_BEFORE_HW_DECOMPRESS", sorting)
    device_queries = []
    attributes = {136: {"Snappy": 2, "LZ4": 4, "Bitcomp": 0}[algorithm], 137: 4 << 20}

    def device_attribute(attribute, device):
        device_queries.append((attribute, device))
        return 0, attributes[attribute]

    monkeypatch.setitem(
        sys.modules,
        "miles_gpu_delta.utils.memory",
        SimpleNamespace(
            _check=memory._check,
            _driver=lambda: SimpleNamespace(
                CUdevice_attribute=SimpleNamespace(
                    CU_DEVICE_ATTRIBUTE_MEM_DECOMPRESS_ALGORITHM_MASK=136,
                    CU_DEVICE_ATTRIBUTE_MEM_DECOMPRESS_MAXIMUM_LENGTH=137,
                ),
                CUmemDecompressAlgorithm=SimpleNamespace(
                    CU_MEM_DECOMPRESS_ALGORITHM_SNAPPY=2,
                    CU_MEM_DECOMPRESS_ALGORITHM_LZ4=4,
                ),
                cuDeviceGetAttribute=device_attribute,
            ),
        ),
    )
    capability_queries = []
    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        lambda device: capability_queries.append(device) or capability,
    )
    for allocator_api in (
        "get_allocator_backend",
        "_snapshot",
        "_set_allocator_settings",
    ):
        monkeypatch.setattr(
            torch.cuda.memory,
            allocator_api,
            lambda *a: pytest.fail("global allocator access"),
        )
    decoder = codec.NvcompDecoder(torch.device("cuda", 0), name)
    assert fake_nvcomp.paths == ["nvidia/libnvcomp/lib64/libnvcomp.so.6"]
    assert decoder.inner_codec == name
    assert decoder.backend == ("hardware" if hardware else "cuda")
    assert codec.decoder_backend(decoder.device, name) == decoder.backend
    assert codec.decoder_backend(decoder.device, name) == decoder.backend
    assert capability_queries == ([decoder.device] if name != "bitcomp" else [])
    assert decoder.maximum_chunk_bytes == ((4 << 20) if hardware else codec._INT64_MAX)
    assert decoder._options.backend == (1 if hardware else 2)
    assert decoder._options.sort_before_hw_decompress == (int(sorting) if hardware else 0)
    assert bytes(decoder._options)[8:] == bytes(56)
    _assert_bound_abi(
        fake_nvcomp,
        f"nvcompBatched{algorithm}Decompress",
        options,
        Async=[P, P, P, P, S, P, S, P, options, P, P],
    )
    assert (decoder.alignments.input, decoder.alignments.output, decoder.alignments.temp) == (1, 16, 256)
    # Alignment and workspace queries must receive the same admitted options.
    assert decoder.temporary_bytes((1, 64, 64), 7) == decoder.temporary_bytes((1, 64, 64), 7) == 4096
    [(first, align), (second, query)] = fake_nvcomp.calls
    assert (first, second) == ("GetRequiredAlignments", "GetTempSize")
    assert align[0] is query[2] is decoder._options
    assert device_queries == ([(136, 0), (137, 0)] if hardware else [])
    # Allocation capability alone does not prove this codec exists. Frame
    # lengths are checked against the cached device limit during preparation.
    if hardware:
        attributes[136] = 0
        with pytest.raises(RuntimeError, match="no hardware"):
            codec.NvcompDecoder(decoder.device, name)
        attributes[136] = {"Snappy": 2, "LZ4": 4}[algorithm]
        attributes[137] = 1 << 20
        assert codec.NvcompDecoder(decoder.device, name).maximum_chunk_bytes == 1 << 20
        attributes[137] = 0
        with pytest.raises(RuntimeError, match="positive hardware decompression limit"):
            codec.NvcompDecoder(decoder.device, name)


@pytest.mark.parametrize("version", ["5.3.0.16", "7.0.0.0"])
@pytest.mark.parametrize(
    "create",
    [lambda device: nvcomp.NvcompCompressor("snappy", device), lambda device: codec.NvcompDecoder(device, "snappy")],
    ids=["compressor", "decoder"],
)
def test_other_nvcomp_major_versions_fail_before_loading_library(fake_nvcomp, create, version):
    fake_nvcomp.distribution.version = version
    with pytest.raises(RuntimeError, match="64-bit nvCOMP 6 ABI"):
        create(torch.device("cuda", 0))
    assert fake_nvcomp.paths == []


def test_workspace_query_cache_uses_geometry_and_stream_and_preserves_failure():
    # Exercise the real shared query/cache code without a CUDA device guard,
    # allocation or library; prepare_batches already selects the device.
    decoder = object.__new__(codec.NvcompDecoder)
    decoder._label = "snappy/hardware"
    decoder._options = codec._DecompressOptions()
    decoder._temporary_sizes = {}
    calls, fail = [], True

    def query(count, maximum, options, size, total, stream):
        calls.append((count, maximum, total, stream))
        if total == 31 and fail:
            return 1
        # Zero is also a valid cache entry; it must not trigger another query.
        ctypes.cast(size, ctypes.POINTER(ctypes.c_size_t))[0] = 0
        return 0

    decoder._temporary = query

    assert decoder.temporary_bytes((0, 0, 0), 7) == 0
    assert decoder.temporary_bytes((2, 20, 30), 7) == 0
    assert decoder.temporary_bytes((2, 20, 30), 7) == 0
    assert calls == [(2, 20, 30, 7)]
    # Same count and maximum, different total: the native query must run again.
    with pytest.raises(RuntimeError, match="status=1"):
        decoder.temporary_bytes((2, 20, 31), 7)
    fail = False
    assert decoder.temporary_bytes((2, 20, 31), 7) == 0
    assert decoder.temporary_bytes((2, 20, 31), 7) == 0
    # Query the actual DE stream once, then retain its own zero-sized cache entry.
    assert decoder.temporary_bytes((2, 20, 30), 9) == 0
    assert decoder.temporary_bytes((2, 20, 30), 9) == 0
    assert decoder.temporary_bytes((2, 20, 30), 7) == 0
    assert calls == [(2, 20, 30, 7), (2, 20, 31, 7), (2, 20, 31, 7), (2, 20, 30, 9)]


def test_prepared_stream_scratch_and_slot_status_ownership(monkeypatch):
    # Real tensor views/pointers exercise nonzero, non-aligned native workspace
    # requirements without a device. Native tests cover actual DE and ring reuse.
    decoder = object.__new__(codec.NvcompDecoder)
    decoder.device = torch.device("cpu")
    decoder.hardware = True
    decoder.alignments = nvcomp._Alignments(16, 16, 16)
    decoder._options = codec._DecompressOptions()
    decoder.temporary_bytes = lambda geometry, stream: geometry[0] * 13
    recorded = []
    # DE outputs were admitted by device_empty; binding queries no capability.
    monkeypatch.setitem(
        sys.modules,
        "miles_gpu_delta.utils.memory",
        SimpleNamespace(
            device_empty=lambda shape, dtype, device: torch.empty(shape, dtype=dtype),
            record_device_stream=lambda tensor, stream: recorded.append(
                (tensor.untyped_storage().data_ptr(), stream.cuda_stream)
            ),
        ),
    )
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())
    stream = SimpleNamespace(device=decoder.device, cuda_stream=1)
    counts = [1, 2, 0, 3] * 3
    workspace = decoder._allocate_workspace([(count, 32, count * 32) for count in counts], stream.cuda_stream)
    metadata = torch.zeros((4, sum(counts)), dtype=torch.int64)
    host_metadata = metadata.clone()
    plan = codec.PreparedDecodePlan(
        decoder,
        counts=counts,
        host_input=torch.empty(128, dtype=torch.uint8),
        workspace=workspace,
        host_metadata=host_metadata,
        metadata=metadata,
        stream=stream,
        output_offsets=np.zeros(sum(counts), dtype=np.int64),
        output_bounds=[128, 128],
        output_remainders=[0, 0],
    )
    assert workspace.temporary.shape == (39,)
    assert workspace.temporary.data_ptr() % decoder.alignments.temp == 0
    assert workspace.statuses.shape == workspace.actual_sizes.shape == (2, 3)
    for index, batch in enumerate(plan.batches):
        slot = index % 2
        assert batch.stream is stream
        if not counts[index]:
            batch.enqueue()  # Empty metadata must not call the native decoder.
            continue
        assert batch._arguments[-1] == stream.cuda_stream
        assert batch._arguments[5:7] == (
            workspace.temporary.data_ptr(),
            workspace.temporary.numel(),
        )
        assert batch.statuses.storage_offset() == slot * 3
        assert batch.actual_sizes.storage_offset() == slot * 3
        assert batch._arguments[3] == batch.actual_sizes.data_ptr()
        assert batch._arguments[9] == batch.statuses.data_ptr()
    outputs = [torch.empty(128, dtype=torch.uint8) for _ in range(2)]
    assert plan.bind_outputs(outputs) is plan.batches
    consumer = SimpleNamespace(device=decoder.device, cuda_stream=2)
    plan.record_stream(consumer)
    with pytest.raises(ValueError, match="consumer stream/device mismatch"):
        plan.record_stream(SimpleNamespace(device=torch.device("cuda", 0)))
    for tensor in (
        metadata,
        workspace.temporary,
        workspace.statuses,
        workspace.actual_sizes,
        *outputs,
    ):
        assert {(tensor.untyped_storage().data_ptr(), s.cuda_stream) for s in (stream, consumer)} <= set(recorded)
    offset = 0
    for index, count in enumerate(counts):
        assert metadata[3, offset : offset + count].tolist() == [outputs[index % 2].data_ptr()] * count
        offset += count


def test_host_input_plans_reject_invalid_geometry_before_device_work(monkeypatch):
    # Native tests exercise successful slab construction/slot reuse. Keep the
    # vector arithmetic and output-lease failures here without a fake CUDA API.
    decoder = object.__new__(codec.NvcompDecoder)
    decoder.device = torch.device("cpu")
    decoder.hardware = True
    decoder.inner_codec = "snappy"
    decoder.maximum_chunk_bytes = 4 << 20
    decoder.alignments = nvcomp._Alignments(16, 16, 16)
    table, counts = _frame_table([[(0, 20, 64, 0), (32, 17, 32, 128)]])
    geometry, bounds, remainders = decoder._frame_geometry(table, counts, 0, 512)
    assert (geometry, bounds, remainders) == (
        [(2, 64, 96)],
        [160, 0],
        [0, None],
    )
    for rows, error in (
        ([(496, 32, 64, 0)], "outside input"),
        ([(np.iinfo(np.int64).max, 32, 64, 0)], "outside input"),
        ([(0, 32, 64, np.iinfo(np.int64).max)], "Output arithmetic"),
        ([(1, 32, 64, 0)], "Misaligned encoded"),
        ([(0, 32, 64, 0), (32, 32, 64, 32)], "Overlapping"),
        ([(0, 32, 64, 0), (32, 32, 64, 65)], "Misaligned decoded"),
    ):
        with pytest.raises(ValueError, match=error):
            decoder._frame_geometry(*_frame_table([rows]), 0, 512)
    for invalid in (table.astype(np.int32), table[:, ::-1], table[:, :-1]):
        with pytest.raises(ValueError, match="contiguous int64"):
            decoder._frame_geometry(invalid, counts, 0, 512)
    maximum = decoder.maximum_chunk_bytes
    # A compressible full 4 MiB output is legal; either actual length exceeding
    # hardware's bound is not. This is independent of the inner algorithm.
    assert decoder._frame_geometry(*_frame_table([[(0, 20, maximum, 0)]]), 0, 512)[1] == [maximum, 0]
    for encoded, decoded in ((maximum + 1, 64), (20, maximum + 1)):
        with pytest.raises(ValueError, match="device limit"):
            decoder._frame_geometry(*_frame_table([[(0, encoded, decoded, 0)]]), 0, 512)
    decoder.maximum_chunk_bytes = 1 << 20
    with pytest.raises(ValueError, match="device limit"):
        decoder._frame_geometry(*_frame_table([[(0, 20, maximum, 0)]]), 0, 512)
    assert decoder._frame_geometry(*_frame_table([[], []]), 0, 512) == (
        [(0, 0, 0), (0, 0, 0)],
        [0, 0],
        [None, None],
    )

    plan = object.__new__(codec.PreparedDecodePlan)
    plan.decoder = decoder
    plan.output_bounds, plan.output_remainders = [128, 128], [0, 0]
    plan.decoded_slots = []
    # Every malformed output must fail before CUDA context, allocation or upload.
    monkeypatch.setattr(torch.cuda, "device", lambda _: pytest.fail("entered CUDA"))
    monkeypatch.setitem(
        sys.modules,
        "miles_gpu_delta.utils.memory",
        SimpleNamespace(
            device_empty=lambda *a, **kw: pytest.fail("allocated device storage"),
            record_device_stream=lambda *a: pytest.fail("recorded device"),
        ),
    )
    with pytest.raises(ValueError, match="Decoder stream/device mismatch"):
        decoder.prepare_batches(
            table,
            counts,
            torch.empty(512, dtype=torch.uint8),
            SimpleNamespace(device=torch.device("cuda", 0)),
        )
    a, b = [torch.empty(256, dtype=torch.uint8) for _ in range(2)]
    for slots, error in (
        ((a, b[:64]), "Out-of-bounds"),
        ((a, b[1:]), "Misaligned decoded"),
        ((a, a[16:]), "must not overlap"),
        ((a,), "count differs"),
        ((a, b, a), "count differs"),
    ):
        with pytest.raises(ValueError, match=error):
            plan.bind_outputs(slots)
        assert not plan.decoded_slots


def test_direct_apply_decoder_hook_validates_and_scatters_without_decoded_bounds(monkeypatch):
    launches = []

    class DirectStubDecoder(codec.NvcompDecoder):
        supports_direct_apply = True

        def __init__(self):
            self.device = torch.device("cpu")
            self.inner_codec = "stub"
            self.backend = "cuda"
            self.hardware = False
            self.maximum_chunk_bytes = codec._INT64_MAX
            self.alignments = nvcomp._Alignments(1, 16, 1)
            self._options = None

        def temporary_bytes(self, geometry, cuda_stream):
            return 0

        def _record_stream(self, tensor, stream):
            pass

        def _check(self, status):
            assert status == 0

        def _decode(self, *args):
            launches.append(("decode", args))
            return 0

        def _validate(self, *args):
            launches.append(("validate", args))

        def _scatter(self, *args):
            launches.append(("scatter", args))

    decoder = DirectStubDecoder()
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())
    stream = SimpleNamespace(device=decoder.device, cuda_stream=9)
    all_direct_table, all_direct_counts = _frame_table([[(0, 8, 64, 0), (16, 4, 48, 0)]])
    assert decoder._frame_geometry(all_direct_table, all_direct_counts, 0, 64, direct_counts=[2])[1:] == (
        [0],
        [None],
    )
    plan = decoder.prepare_batches(
        all_direct_table, all_direct_counts, torch.zeros(64, dtype=torch.uint8), stream, direct_counts=[2]
    )
    batches = plan.bind_outputs([torch.empty(0, dtype=torch.uint8)])
    batches[0].enqueue()
    direct_jobs = torch.tensor([[0, 1], [4096, 8192], [0, 0], [0, 0]], dtype=torch.int64)
    descriptors = torch.tensor([0, 0, 64, 1, 64, 64, 1], dtype=torch.int64)
    error = torch.zeros(1, dtype=torch.int32)
    batches[0].direct_apply(direct_jobs, descriptors, error)
    assert [kind for kind, _ in launches] == ["validate", "scatter"]
    rows = batches[0].metadata
    assert launches[0][1] == (
        rows[0].data_ptr(),
        rows[1].data_ptr(),
        batches[0].expected_sizes.data_ptr(),
        batches[0].actual_sizes.data_ptr(),
        2,
        batches[0].statuses.data_ptr(),
        9,
    )
    assert launches[1][1] == (
        rows[0].data_ptr(),
        rows[1].data_ptr(),
        direct_jobs[0].data_ptr(),
        direct_jobs[1].data_ptr(),
        direct_jobs[2].data_ptr(),
        direct_jobs[3].data_ptr(),
        descriptors.data_ptr(),
        error.data_ptr(),
        2,
        9,
    )
    # Mixed batch launches dense decode for the fallback prefix and validate/scatter for the direct suffix.
    launches.clear()
    mixed_table, mixed_counts = _frame_table(
        [[(0, 8, 64, 0), (16, 4, 48, 0)], [(32, 8, 64, 0), (48, 12, 32, 0), (64, 4, 16, 0)]]
    )
    mixed_plan = decoder.prepare_batches(
        mixed_table, mixed_counts, torch.zeros(128, dtype=torch.uint8), stream, direct_counts=[2, 2]
    )
    mixed_batches = mixed_plan.bind_outputs([torch.empty(64, dtype=torch.uint8)])
    for batch in mixed_batches:
        batch.enqueue()
    mixed_batches[1].direct_apply(direct_jobs, descriptors, error)
    assert [kind for kind, _ in launches] == ["validate", "decode", "validate", "scatter"]
    # Base NvcompDecoder rejects direct frame counts.
    nvcomp_decoder = object.__new__(codec.NvcompDecoder)
    nvcomp_decoder.hardware = False
    nvcomp_decoder.maximum_chunk_bytes = codec._INT64_MAX
    nvcomp_decoder.alignments = nvcomp._Alignments(1, 16, 1)
    with pytest.raises(ValueError, match="Direct frame apply is not supported"):
        nvcomp_decoder._frame_geometry(all_direct_table, all_direct_counts, 0, 64, direct_counts=[2])


def _gap_decoder(monkeypatch, launches, frame_bytes=1 << 20):
    """A gap decoder whose compiled kernels record each launch instead of running."""

    def make_kernel(kind):
        class Kernel:
            def __getitem__(self, grid):
                return lambda *arguments, stream: launches.append((kind, grid, arguments, stream))

        return Kernel()

    monkeypatch.setattr(gap, "compiled_decode", lambda device_index, gap_bytes=3: make_kernel("decode"))
    monkeypatch.setattr(gap, "compiled_validate", lambda device_index, gap_bytes=3: make_kernel("validate"))
    monkeypatch.setattr(gap, "compiled_scatter", lambda device_index, gap_bytes=3: make_kernel("scatter"))
    monkeypatch.setattr(codec, "compiled_gather_h2d", lambda device_index: make_kernel("gather"))
    return codec.create_decoder(torch.device("cuda", 0), "gap", frame_bytes=frame_bytes)


def test_gap_width_derives_from_frame_bytes_and_validates_geometry(monkeypatch):
    assert gap.gap_bytes_for_frame(1) == 1
    assert gap.gap_bytes_for_frame(256) == 1
    assert gap.gap_bytes_for_frame(257) == 2
    assert gap.gap_bytes_for_frame(65536) == 2
    assert gap.gap_bytes_for_frame(65537) == 3
    assert gap.gap_bytes_for_frame(1 << 20) == 3
    assert gap.gap_bytes_for_frame(4 << 20) == 3
    assert codec.decoder_cache_key("gap", 256) == ("gap", 1)
    assert codec.decoder_cache_key("gap", 1 << 16) == ("gap", 2)
    assert codec.decoder_cache_key("gap", 1 << 20) == ("gap", 3)

    decoder = _gap_decoder(monkeypatch, [])
    assert isinstance(decoder, codec.GapDecoder)
    assert (decoder.inner_codec, decoder.backend, decoder.hardware, decoder.gap_bytes, decoder.change_bytes) == (
        "gap",
        "cuda",
        False,
        3,
        4,
    )
    assert decoder.alignments.input == 1 and decoder.alignments.output == 16
    assert decoder.decoded_slot_count == 1
    assert decoder.temporary_bytes((3, 64, 192), 7) == 0
    # Unaligned input offset (3) is allowed since gap frames are byte-addressed, while decoded output stays 16B-aligned.
    table, counts = _frame_table([[(3, 8, 64, 0), (16, 256, 64, 64)], [(272, 4, 1, 0)]])
    assert decoder._frame_geometry(table, counts, 0, 512) == ([(2, 64, 128), (1, 1, 1)], [128], [0])
    # 100%-dense 4 MiB frame (encoded = 16 MiB) is admitted.
    dense_4m, dense_counts = _frame_table([[(0, 4 * (4 << 20), 4 << 20, 0)]])
    assert decoder._frame_geometry(dense_4m, dense_counts, 0, 4 * (4 << 20)) == (
        [(1, 4 << 20, 4 << 20)],
        [4 << 20],
        [0],
    )
    for rows, error in (
        ([(0, 7, 64, 0)], "4 bytes per change"),
        ([(0, 260, 64, 0)], "at most one change per decoded byte"),
        ([(0, 0, 64, 0)], "positive lengths"),
        ([(0, 8, (4 << 20) + 1, 0)], "positive lengths"),
        ([(0, 8, 64, 0), (16, 8, 64, 72)], "Misaligned decoded"),
    ):
        with pytest.raises(ValueError, match=error):
            decoder._frame_geometry(*_frame_table([rows]), 0, 512)

    # 64 KiB frame size uses 2-byte gaps (3 bytes/change), allows 100%-dense 64 KiB frames, and caps decoded at 64 KiB.
    dec2 = _gap_decoder(monkeypatch, [], frame_bytes=1 << 16)
    assert (dec2.gap_bytes, dec2.change_bytes, dec2.maximum_chunk_bytes) == (2, 3, 3 * 65536)
    t2, c2 = _frame_table([[(0, 6, 64, 0), (16, 3 * 65536, 65536, 64)]])
    assert dec2._frame_geometry(t2, c2, 0, 16 + 3 * 65536) == ([(2, 65536, 65600)], [65600], [0])
    with pytest.raises(ValueError, match="3 bytes per change"):
        dec2._frame_geometry(*_frame_table([[(0, 4, 64, 0)]]), 0, 512)
    with pytest.raises(ValueError, match="gap2 limit 65536"):
        dec2._frame_geometry(*_frame_table([[(0, 3, 65537, 0)]]), 0, 512)

    # 256 B frame size uses 1-byte gaps (2 bytes/change) and caps decoded at 256 B.
    dec1 = _gap_decoder(monkeypatch, [], frame_bytes=256)
    assert (dec1.gap_bytes, dec1.change_bytes, dec1.maximum_chunk_bytes) == (1, 2, 512)
    assert dec1._frame_geometry(*_frame_table([[(0, 512, 256, 0)]]), 0, 512) == ([(1, 256, 256)], [256], [0])
    with pytest.raises(ValueError, match="gap1 limit 256"):
        dec1._frame_geometry(*_frame_table([[(0, 2, 257, 0)]]), 0, 512)


def test_unchanged_frames_are_dropped_whatever_their_inner_output():
    tensors = [(torch.zeros(48, dtype=torch.uint8), torch.zeros(48, dtype=torch.uint8))]
    frames = list(torch.zeros(48, dtype=torch.uint8).split(16))
    owners = [(0, 0), (0, 16), (0, 32)]
    output = torch.arange(32, dtype=torch.uint8)
    batch = SimpleNamespace(outputs=[output[:0], output[:8], output[16:20]])
    descriptions, groups, changed = encoder._select_payloads(tensors, frames, owners, batch, [0, 8, 4], [0, 2, 1])
    assert descriptions == [
        [
            dict(decoded_offset=16, decoded_bytes=16, encoded_bytes=8),
            dict(decoded_offset=32, decoded_bytes=16, encoded_bytes=4),
        ]
    ]
    assert [payload.data_ptr() for payload in groups[0]] == [output.data_ptr(), output.data_ptr() + 16]
    assert changed == [3]
    for sizes, counts in (([0, 0, 4], [0, 2, 1]), ([0, 8, 4], [0, 17, 1]), ([0, 9, 4], [0, 2, 1])):
        with pytest.raises(RuntimeError, match="outside the frame"):
            encoder._select_payloads(tensors, frames, owners, batch, sizes, counts)


def test_cuda_input_packing_preserves_frame_bytes_and_alignment():
    # Reordered, duplicate and disjoint frames must share merged H2D spans
    # without copying large holes in the persistent host arena.
    inputs = np.array([48, 64, 160, 0, 16, 160, 1 << 20, 0], dtype=np.int64)
    sizes = np.array([12, 6, 8, 7, 20, 8, 9, 1], dtype=np.int64)
    counts = [2, 0, 5, 1]
    offsets, spans, capacities = codec._pack_inputs_batches(inputs, sizes, counts, 16)
    assert list(zip(*spans[2], strict=True)) == [(0, 0, 36), (160, 48, 8), (1 << 20, 64, 9)]
    assert capacities == [22, 0, 73, 1]
    assert offsets.tolist() == [0, 16, 48, 0, 16, 48, 64, 0]
    source = np.arange((1 << 20) + 9, dtype=np.uint8)
    index = 0
    for batch, capacity, count in zip(spans, capacities, counts, strict=True):
        destination = np.zeros(capacity, dtype=np.uint8)
        for start, offset, length in zip(*batch, strict=True):
            destination[offset : offset + length] = source[start : start + length]
        for _ in range(count):
            start, offset, size = inputs[index], offsets[index], sizes[index]
            np.testing.assert_array_equal(destination[offset : offset + size], source[start : start + size])
            index += 1


class TestOuterZstd(unittest.TestCase):
    def test_manifest_codec_and_frame_geometry_admission(self):
        admitted = dict(codec="snappy-zstd", frame_bytes=1 << 20)
        for codec_name in ("snappy-zstd", "lz4-zstd", "lz4", "bitcomp", "bitcomp-zstd", "gap", "gap-zstd"):
            for size in (1 << 16, 192 << 10, 1 << 19, 1 << 20, 2 << 20, 4 << 20):
                with self.subTest(codec=codec_name, size=size):
                    validate_codec(admitted | {"codec": codec_name, "frame_bytes": size})
        for patch_value in (
            {"codec": "zstd"},
            {"codec": None},
            {"frame_bytes": 0},
            {"frame_bytes": -1},
            {"frame_bytes": (4 << 20) + 1},
            {"frame_bytes": 1.5},
            {"frame_bytes": True},
        ):
            with (
                self.subTest(patch=patch_value),
                self.assertRaisesRegex(ValueError, "GPU delta requires"),
            ):
                validate_codec(admitted | patch_value)

    def test_invalid_frames_fail_without_publishing_a_decoded_result(self):
        raw = bytes(range(64)) * 128
        encoded = zstd.ZstdCompressor(write_checksum=True).compress(raw)
        corrupt = bytearray(encoded)
        corrupt[-1] ^= 1
        pool = HostPayloadPool(2)
        self.addCleanup(pool.close)
        for payload, size in (
            (encoded, len(raw) - 1),
            (encoded, len(raw) + 1),
            (encoded[:-1], len(raw)),
            (corrupt, len(raw)),
            (b"not-zstd", len(raw)),
        ):
            target = bytearray(2 * len(raw) + 1)
            with self.subTest(size=size, payload=bytes(payload[:8])):
                with self.assertRaises(zstd.ZstdError):
                    pool.executor.submit(
                        pool.decode_zstd,
                        zstd.BufferWithSegments(
                            encoded + bytes(payload),
                            np.asarray(
                                [[0, len(encoded)], [len(encoded), len(payload)]],
                                dtype=np.uint64,
                            ),
                        ),
                        [len(raw), size],
                        [0, len(raw)],
                        memoryview(target),
                    ).result()
                self.assertEqual(target, bytes(len(target)))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
