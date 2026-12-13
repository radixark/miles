"""Native producer and cached recovery oracles; CPU decoding is test-only.

python -m pytest tests/manual/gpu_delta/test_gpu_delta_encoder.py -q
Requires CUDA, nvCOMP 6, zstandard, python-snappy and lz4. No model is loaded.
"""

import ctypes
import json
from argparse import Namespace
from functools import cache
from pathlib import Path

import lz4.block
import numpy as np
import pytest
import safetensors.numpy
import snappy
import torch
import torch.distributed as dist
import zstandard

from miles.backends.training_utils.weight_update.protocols.gpu_delta import protocol as gpu_delta
from miles.utils.gpu_delta import encoder as gpu_delta_encoder
from miles.utils.gpu_delta.nvcomp import NvcompCompressor, _load_library
from miles.utils.gpu_delta.publication import (
    CODECS,
    FRAME_BYTES,
    PublicationWriter,
    read_publication_metadata,
    seal_publication,
    sha256,
)


@cache
def _bitcomp_host_decoder():
    library, _ = _load_library()
    pointer = ctypes.c_void_p
    library.bitcompCreatePlanFromCompressedData.argtypes = [ctypes.POINTER(pointer), pointer]
    library.bitcompHostUncompress.argtypes = [pointer, pointer, pointer]
    library.bitcompDestroyPlan.argtypes = [pointer]
    return library


def decode(codec, encoded, decoded_bytes):
    """Independent CPU byte oracle for the native GPU compressor."""
    if codec == "lz4":
        return lz4.block.decompress(encoded, uncompressed_size=decoded_bytes)
    if codec == "snappy":
        return snappy.decompress(encoded)
    if codec == "zstd":
        return zstandard.ZstdDecompressor().decompress(encoded)
    assert codec == "bitcomp"
    library = _bitcomp_host_decoder()
    source, target = ctypes.create_string_buffer(encoded), ctypes.create_string_buffer(decoded_bytes)
    handle = ctypes.c_void_p()
    assert library.bitcompCreatePlanFromCompressedData(ctypes.byref(handle), source) == 0
    try:
        assert library.bitcompHostUncompress(handle, source, target) == 0
        return target.raw
    finally:
        assert library.bitcompDestroyPlan(handle) == 0


@pytest.mark.parametrize("codec", ["zstd", "snappy", "lz4", "bitcomp"])
def test_nvcomp_compressor_submission_is_async(codec):
    device = torch.device("cuda", torch.cuda.current_device())
    compressor = NvcompCompressor(codec, device)
    stream = torch.cuda.Stream(device=device)
    assert compressor.compress([], stream).outputs == []
    with torch.cuda.stream(stream):
        value = torch.zeros(65536, dtype=torch.uint8, device=device)
        warm = compressor.compress([value], stream, compact_outputs=True)
        stream.synchronize()
        torch.cuda._sleep(500_000_000)
        delay = torch.cuda.Event()
        delay.record(stream)
        pending = compressor.compress([value], stream, compact_outputs=True)
        returned_before_delay = not delay.query()
        stream.synchronize()
    assert returned_before_delay, "compression submission synchronized its CUDA stream"
    assert pending.statuses.item() == 0 and warm.statuses.item() == 0


def _decode(frames, payload, outer, old, codec):
    arena = bytearray(outer["decoded_bytes"]) if outer is not None else bytearray()
    for frame in outer["frames"] if outer is not None else []:
        start, size = frame["encoded_offset"], frame["encoded_bytes"]
        decoded = zstandard.ZstdDecompressor().decompress(
            payload[start : start + size], max_output_size=frame["decoded_bytes"]
        )
        assert len(decoded) == frame["decoded_bytes"]
        begin = frame["decoded_offset"]
        arena[begin : begin + len(decoded)] = decoded
    if outer is not None and CODECS[codec][1] is None:
        assert outer["frames"] == [] and outer["encoded_bytes"] == outer["decoded_bytes"] == len(payload)
        arena[:] = payload
    target = old.copy()
    for frame in frames:
        start, size = frame["encoded_offset"], frame["encoded_bytes"]
        encoded = bytes(arena[start : start + size])
        raw = decode(CODECS[codec][0], encoded, frame["decoded_bytes"])
        assert len(raw) == frame["decoded_bytes"]
        begin = frame["decoded_offset"]
        target[begin : begin + len(raw)] ^= np.frombuffer(raw, dtype=np.uint8)
    return target


def _pinned(value):
    return torch.from_numpy(value.copy()).pin_memory()


def _snapshots(frame_bytes=FRAME_BYTES):
    rng = np.random.default_rng(113)
    sizes = [2 * frame_bytes + 139, frame_bytes + 1, frame_bytes + 37, 0, 4, 0]
    old = [rng.integers(0, 256, size, dtype=np.uint8) for size in sizes]
    current = [value.copy() for value in old]
    current[0][:frame_bytes:4096] ^= 3
    current[0][-139:] = rng.integers(0, 256, 139, dtype=np.uint8)
    current[2].fill(0)
    current[4] ^= 19
    return (
        old,
        current,
        [(_pinned(before), _pinned(after)) for before, after in zip(old, current, strict=True)],
    )


@pytest.mark.parametrize(
    "codec,frame_bytes",
    [(codec, FRAME_BYTES) for codec in CODECS]
    + [("bitcomp-zstd", frame_bytes) for frame_bytes in [1 << 16, 192 << 10, 1 << 22]],
)
def test_owner_batches_roundtrip_exact_immutable_bytes_with_one_final_transfer(
    frame_bytes, codec, monkeypatch, tmp_path
):
    device = torch.device("cuda", torch.cuda.current_device())
    encoder = gpu_delta_encoder.GpuBatchEncoder(device, frame_bytes=frame_bytes, codec=codec)
    old, current, inputs = _snapshots(frame_bytes)
    pointers = [(before.data_ptr(), after.data_ptr()) for before, after in inputs]
    compress, original_copy = encoder.compressor.compress, gpu_delta_encoder._copy_payload_slab
    original_outer = encoder.outer_compressor.compress if encoder.outer_compressor is not None else None
    calls, outer_calls, copies = [], [], []

    def capture_batch(frames, stream, **kwargs):
        calls.append([frame.numel() for frame in frames])
        return compress(frames, stream, **kwargs)

    def capture_outer(frames, stream, **kwargs):
        outer_calls.append([frame.numel() for frame in frames])
        return original_outer(frames, stream, **kwargs)

    def capture_copy(packed, transfer):
        copies.append(packed.numel())
        return original_copy(packed, transfer)

    monkeypatch.setattr(encoder.compressor, "compress", capture_batch)
    if encoder.outer_compressor is not None:
        monkeypatch.setattr(encoder.outer_compressor, "compress", capture_outer)
    monkeypatch.setattr(gpu_delta_encoder, "_copy_payload_slab", capture_copy)
    caller_stream = torch.cuda.Stream(device=device)
    with torch.device(device), torch.cuda.stream(caller_stream):
        inner = encoder.encode_device(inputs[:2]) + encoder.encode_device(inputs[2:])
        assert copies == []  # Inner arenas stay on the GPU until owner-wide finalization.
        results = encoder.finish_device(inner)
    assert calls == [[frame_bytes, frame_bytes, 139, frame_bytes, 1], [frame_bytes, 37, 4]]
    assert encoder.stream != caller_stream and encoder.stream.query()
    if CODECS[codec][1] is None:
        assert encoder.outer_compressor is None and not outer_calls
        assert (
            encoder.finalization_metrics["outer_zstd_frames"]
            == encoder.finalization_metrics["outer_zstd_metadata_wait_s"]
            == 0
        )
        assert encoder.finalization_metrics["outer_zstd_wall_s"] == 0
        assert encoder.finalization_metrics["pack_d2h_wall_s"] > 0
    else:
        assert len(outer_calls) == 1 and max(outer_calls[0]) <= FRAME_BYTES
    assert len(copies) == 1 and copies[0] == sum(result[4]["encoded_d2h_bytes"] for result in results)
    writer = PublicationWriter(
        tmp_path,
        stream_id="s",
        base_version=0,
        target_version=1,
        plan_digest="b" * 64,
        frame_bytes=frame_bytes,
        codec=codec,
    )
    payloads = []
    for index, (result, (before, after)) in enumerate(zip(results, inputs, strict=True)):
        frames, payload, outer, changed, metrics = result
        np.testing.assert_array_equal(_decode(frames, payload, outer, old[index], codec), current[index])
        np.testing.assert_array_equal(before.numpy(), old[index])
        np.testing.assert_array_equal(after.numpy(), current[index])
        assert (before.data_ptr(), after.data_ptr()) == pointers[index]
        assert changed == int(np.count_nonzero(old[index] != current[index]))
        assert metrics["baseline_h2d_bytes"] == metrics["current_h2d_bytes"] == after.numel()
        assert metrics["baseline_d2h_bytes"] == 0
        assert len(payload) <= metrics["encoded_d2h_bytes"] < len(payload) + 16
        # Each encode_device batch reports its span once, on its first tensor.
        assert metrics["timing_scope"] == ("batch" if index in (0, 2) else "none")
        if index not in (0, 2):
            assert metrics["encode_wall_s"] == 0
        if payload:
            payloads.append(payload)
        writer.add_encoded_tensor(f"w{index}", *result[:4], {"dtype": "U8", "shape": [1, len(old[index])]})
    assert writer.finish()["codec"] == codec
    assert [(results[i][4]["batch_tensors"], results[i][4]["nvcomp_frames"]) for i in (0, 2)] == [(2, 5), (4, 3)]
    assert [frame["decoded_offset"] for frame in results[0][0]] == [0, 2 * frame_bytes]
    # Incompressible tails remain in the selected inner format; there is no raw matrix fallback.
    assert results[0][0][-1]["encoded_bytes"] > results[0][0][-1]["decoded_bytes"]
    assert results[1][:4] == ([], memoryview(b""), None, 0)
    assert [frame["decoded_bytes"] for frame in results[2][0]] == [frame_bytes, 37]
    assert results[3][:4] == results[5][:4] == ([], memoryview(b""), None, 0)
    assert payloads and all(payload.obj is payloads[0].obj for payload in payloads)
    saved = [bytes(payload) for payload in payloads]
    another = encoder.finish_device(
        encoder.encode_device([(_pinned(np.zeros(4096, dtype=np.uint8)), _pinned(np.full(4096, 31, dtype=np.uint8)))])
    )
    assert another[0][1].obj is not payloads[0].obj
    assert [bytes(payload) for payload in payloads] == saved


def test_empty_and_all_unchanged_batches():
    encoder = gpu_delta_encoder.GpuBatchEncoder(
        torch.device("cuda", torch.cuda.current_device()), codec="bitcomp-zstd"
    )
    empty = _pinned(np.empty(0, dtype=np.uint8))
    assert encoder.finish_device(encoder.encode_device([])) == []
    assert encoder.finish_device(encoder.encode_device([(empty, empty)]))[0][:4] == (
        [],
        memoryview(b""),
        None,
        0,
    )
    value = _pinned(np.arange(4096, dtype=np.uint8))
    results = encoder.finish_device(encoder.encode_device([(value, value), (empty, empty)]))
    assert [result[:4] for result in results] == [([], memoryview(b""), None, 0)] * 2
    assert all(result[4]["encoded_d2h_bytes"] == 0 for result in results)
    np.testing.assert_array_equal(value.numpy(), np.arange(4096, dtype=np.uint8))
    assert encoder.stream.query()


def test_device_targets_avoid_reupload_and_keep_both_snapshots_immutable(monkeypatch):
    device = torch.device("cuda", torch.cuda.current_device())
    encoder = gpu_delta_encoder.GpuBatchEncoder(device, codec="bitcomp-zstd", frame_bytes=1 << 16)
    old, current, inputs = _snapshots(1 << 16)
    producer = torch.cuda.Stream(device=device)
    with torch.cuda.stream(producer):
        inputs = [
            (before, after.to(device, non_blocking=True) if index % 2 == 0 else after)
            for index, (before, after) in enumerate(inputs)
        ]
        ready = producer.record_event()
    encoder.stream.wait_event(ready)
    xor_frames = gpu_delta_encoder._xor_frames
    addresses = []

    def capture(previous, target, *args):
        addresses.extend(value.data_ptr() for value in target)
        return xor_frames(previous, target, *args)

    monkeypatch.setattr(gpu_delta_encoder, "_xor_frames", capture)
    results = encoder.finish_device(encoder.encode_device(inputs))
    for index, ((before, after), result) in enumerate(zip(inputs, results, strict=True)):
        frames, payload, outer, changed, metrics = result
        np.testing.assert_array_equal(_decode(frames, payload, outer, old[index], "bitcomp-zstd"), current[index])
        np.testing.assert_array_equal(before.numpy(), old[index])
        np.testing.assert_array_equal(after.cpu().numpy(), current[index])
        assert changed == int(np.count_nonzero(old[index] != current[index]))
        assert metrics["current_h2d_bytes"] == (after.numel() if after.device.type == "cpu" else 0)
        if after.device.type == "cuda":
            assert addresses[index] == after.data_ptr()
    assert encoder.stream.query()


def test_tiled_xor_counts_each_wire_frame_and_partial_tile_exactly():
    device = torch.device("cuda", torch.cuda.current_device())
    sizes = [2 * FRAME_BYTES + (1 << 16) + 1, (1 << 16) - 1, (1 << 16) + 1]
    masks = [np.zeros(size, dtype=np.uint8) for size in sizes]
    # Include full changed tiles, an unchanged full frame, both sides of a tile
    # boundary, and short final tiles. Wire-frame geometry remains unchanged.
    masks[0][: 1 << 16] = 255
    masks[0][(1 << 16) - 1 : (1 << 16) + 1] = 7
    masks[0][2 * FRAME_BYTES :] = 3
    masks[1][:] = 19
    masks[2][-1] = 23
    previous = [torch.zeros(size, dtype=torch.uint8, device=device) for size in sizes]
    current = [torch.from_numpy(mask).to(device) for mask in masks]
    keepalive = {}
    frames, owners, counts = gpu_delta_encoder._xor_frames(previous, current, FRAME_BYTES, keepalive)
    expected = [
        int(np.count_nonzero(masks[owner][offset : offset + frame.numel()]))
        for (owner, offset), frame in zip(owners, frames, strict=True)
    ]
    assert counts.dtype == torch.int64 and counts.cpu().tolist() == expected
    assert [frame.numel() for frame in frames] == [
        FRAME_BYTES,
        FRAME_BYTES,
        (1 << 16) + 1,
        (1 << 16) - 1,
        (1 << 16) + 1,
    ]
    for old_scratch, target, mask in zip(previous, current, masks, strict=True):
        np.testing.assert_array_equal(old_scratch.cpu().numpy(), mask)
        np.testing.assert_array_equal(target.cpu().numpy(), mask)


@pytest.mark.parametrize("codec,stage", [("bitcomp-zstd", "inner"), ("bitcomp-zstd", "outer"), ("lz4", "inner")])
def test_failed_batch_status_drains_stream_and_keeps_snapshots(stage, codec, monkeypatch):
    encoder = gpu_delta_encoder.GpuBatchEncoder(torch.device("cuda", torch.cuda.current_device()), codec=codec)
    compressor = encoder.compressor if stage == "inner" else encoder.outer_compressor
    compress, pending = compressor.compress, torch.cuda.Event()

    def failed_status(frames, stream, **kwargs):
        batch = compress(frames, stream, **kwargs)
        batch.statuses.fill_(1)
        torch.cuda._sleep(30_000_000)
        pending.record()
        return batch

    monkeypatch.setattr(compressor, "compress", failed_status)
    old, current, inputs = _snapshots()
    inputs[0] = (inputs[0][0], inputs[0][1].to(encoder.device))
    encoder.stream.wait_stream(torch.cuda.current_stream())
    with pytest.raises(RuntimeError, match="compression failed"):
        encoder.finish_device(encoder.encode_device(inputs))
    assert pending.query() and encoder.stream.query()
    for index, (before, after) in enumerate(inputs):
        np.testing.assert_array_equal(before.numpy(), old[index])
        np.testing.assert_array_equal(after.cpu().numpy(), current[index])


@pytest.mark.parametrize("codec", ["bitcomp", "bitcomp-zstd"])
def test_partial_payload_failure_drains_owned_slabs(codec, monkeypatch):
    encoder = gpu_delta_encoder.GpuBatchEncoder(torch.device("cuda", torch.cuda.current_device()), codec=codec)
    copy_payloads, pending = gpu_delta_encoder._copy_payload_slab, torch.cuda.Event()

    def fail_after_copy(*args):
        copy_payloads(*args)
        torch.cuda._sleep(30_000_000)
        pending.record()
        raise RuntimeError("injected partial payload failure")

    monkeypatch.setattr(gpu_delta_encoder, "_copy_payload_slab", fail_after_copy)
    before, after = _pinned(np.zeros(139, dtype=np.uint8)), _pinned(np.arange(139, dtype=np.uint8))
    with pytest.raises(RuntimeError, match="partial payload"):
        encoder.finish_device(encoder.encode_device([(before, after)]))
    assert pending.query() and encoder.stream.query()
    np.testing.assert_array_equal(before.numpy(), np.zeros(139, dtype=np.uint8))
    np.testing.assert_array_equal(after.numpy(), np.arange(139, dtype=np.uint8))


def _replay(publication, state, codec):
    path = Path(publication["manifest_path"])
    assert sha256(path.read_bytes()) == publication["manifest_sha256"]
    manifest = read_publication_metadata(path)
    assert manifest["codec"] == codec
    payloads = {item["name"]: (path.parent / item["name"]).read_bytes() for item in manifest["files"]}
    for item in manifest["files"]:
        assert sha256(payloads[item["name"]]) == item["sha256"]
    for tensor in manifest["tensors"]:
        if tensor["encoding"] == "xor_raw_bytes":
            if not tensor["changed_bytes"]:
                assert "raw" not in tensor
                continue
            raw = tensor["raw"]
            mask = payloads[raw["file"]][raw["encoded_offset"] : raw["encoded_offset"] + raw["encoded_bytes"]]
            assert not tensor["frames"] and "outer" not in tensor
            state[tensor["name"]] ^= np.frombuffer(mask, dtype=np.uint8)
            continue
        outer, payload = tensor.get("outer"), b""
        if outer:
            start = outer["encoded_offset"]
            payload = payloads[outer["file"]][start : start + outer["encoded_bytes"]]
        state[tensor["name"]] = _decode(tensor["frames"], payload, outer, state[tensor["name"]], codec)


def _write_and_replay(payload, directory, plan, base, expected):
    metadata = dict(stream_id="recovery-test", base_version=0, target_version=7, plan_digest="b" * 64)
    shard = payload.write(directory, metadata, owner=0, plan=plan)
    descriptor = seal_publication(directory, [shard])
    assert descriptor["base_version"] == 0 and descriptor["target_version"] == 7
    state = {name: value.numpy().copy() for name, value in base.items()}
    # Existing independent CPU oracle authenticates the manifest/payload and
    # replays omitted frames and both compressed and uncompressed XOR masks.
    _replay(descriptor, state, payload.codec)
    for name in state:
        np.testing.assert_array_equal(state[name], expected[name])
    manifest = json.loads(Path(descriptor["manifest_path"]).read_bytes())
    assert manifest["frame_bytes"] == FRAME_BYTES
    return {entry["name"]: (directory / entry["name"]).read_bytes() for entry in manifest["files"]}


@pytest.mark.parametrize("codec", ["bitcomp-zstd", "lz4"])
def test_cached_recovery_payload_survives_target_and_encoder_reuse(tmp_path, monkeypatch, codec):
    monkeypatch.setenv("GPU_DELTA_SKIP_PAYLOAD_HASH", "0")
    old, current, inputs = _snapshots()
    names = [f"tensor-{i}" for i in range(len(inputs))]
    base = {name: pair[0] for name, pair in zip(names, inputs, strict=True)}
    target = {name: pair[1] for name, pair in zip(names, inputs, strict=True)}
    expected = dict(zip(names, current, strict=True))
    pointers = {name: value.data_ptr() for name, value in target.items()}
    matrices, raw = names[:4], names[4:]
    batches = [matrices[:2], matrices[2:]]
    plan = {
        name: {"dtype": "U8", "shape": [1, value.numel()] if name in matrices else [value.numel()]}
        for name, value in base.items()
    }
    encoder = gpu_delta_encoder.GpuBatchEncoder(torch.device("cuda", torch.cuda.current_device()), codec=codec)
    cached = gpu_delta_encoder.RecoveryPayload.encode(encoder, batches, raw, base, target)
    assert encoder.stream.query()
    saved = [bytes(encoded[1]) for _, encoded in cached.matrices]
    first = _write_and_replay(cached, tmp_path / "first", plan, base, expected)

    # Reuse the same canonical target storage and encoder for a later step.
    # Recovery must still describe version 7, including its copied small masks.
    for i, value in enumerate(target.values()):
        value.fill_(i + 41)
    later = gpu_delta_encoder.RecoveryPayload.encode(encoder, batches, raw, base, target)
    assert encoder.stream.query()
    assert later.raw != cached.raw
    del later
    assert [bytes(encoded[1]) for _, encoded in cached.matrices] == saved
    assert _write_and_replay(cached, tmp_path / "reused", plan, base, expected) == first
    for name, original in zip(names, old, strict=True):
        np.testing.assert_array_equal(base[name].numpy(), original)
        assert target[name].data_ptr() == pointers[name]


def test_checkpoint_restore_forks_real_bitcomp_publications(tmp_path, monkeypatch):
    """Branch from a saved actor and replay both the rolling and HF-relative publications byte for byte."""
    name = "model.layers.0.weight"
    base = np.arange(65536, dtype=np.uint8).reshape(128, 512)
    safetensors.numpy.save_file({name: base}, tmp_path / "model.safetensors")
    (tmp_path / "config.json").write_text('{"architectures":["DeepseekV3ForCausalLM"],"num_hidden_layers":1}')
    args = Namespace(
        hf_checkpoint=tmp_path,
        update_weight_disk_dir=tmp_path,
        update_weight_transfer_mode="gpu-delta",
        update_weight_buffer_size=1 << 20,
        custom_update_weight_post_write_path=None,
        sglang=Namespace(models=[]),
    )
    monkeypatch.setenv("GPU_DELTA_CODEC", "bitcomp-zstd")
    monkeypatch.setenv("GPU_DELTA_INITIAL_SYNC_CODEC", "bitcomp-zstd")
    monkeypatch.setenv("GPU_DELTA_SKIP_PAYLOAD_HASH", "0")

    def sender():
        protocol = gpu_delta.UpdateWeightFromGpuDelta(args)
        protocol.is_sender = True
        protocol.initialize_export(None, None)
        return protocol

    target = torch.from_numpy(base).cuda()

    def export(materialize):
        assert materialize
        yield [(name, target)]

    dist.init_process_group("gloo", init_method=(tmp_path / "gloo").as_uri(), rank=0, world_size=1)
    monkeypatch.setattr(gpu_delta, "get_gloo_group", lambda: dist.group.WORLD)
    try:
        original = sender()
        target.bitwise_xor_(17)
        checkpoint = tmp_path / "iter_0000007"
        original.prepare_checkpoint(checkpoint, 7, 17, export)
        original.finalize_checkpoint()
        saved = json.loads((checkpoint / "gpu_delta/READY.json").read_bytes())
        old = {name: base.flatten().copy()}
        _replay(saved, old, "bitcomp-zstd")
        np.testing.assert_array_equal(old[name], target.flatten().cpu().numpy())

        resumed = sender()
        resumed.restore_checkpoint(checkpoint, 7, export)
        resumed._receivers = gpu_delta.gpu_delta_session.EngineIdentities((), ())
        resumed._engine_cell_ids = ()
        fresh = {name: base.flatten().copy()}
        for mask in (5, 23):
            target.bitwise_xor_(mask)
            # Even repeated caller step numbers must produce distinct publication endpoints.
            resumed.begin_sync(18, export, rollout_id=8)
            resumed.send_bucket(next(export(True)))
            resumed.after_base_weights()
            rolling = resumed._publish()
            _replay(rolling, old, "bitcomp-zstd")
            if mask == 5:
                assert (rolling["base_stream_id"], rolling["base_version"]) == (saved["stream_id"], 1)
                assert (rolling["stream_id"], rolling["target_version"]) == (resumed._stream_id, 2)
                assert rolling["stream_id"] != saved["stream_id"]
                resumed._cache_recovery_payload(resumed._next_snapshot, resumed._source_step)
                recovery = resumed._recovery_descriptor()
                assert (recovery["base_stream_id"], recovery["base_version"]) == (None, 0)
                assert recovery["target_version"] == rolling["target_version"]
                _replay(recovery, fresh, "bitcomp-zstd")
            else:
                assert (rolling["base_stream_id"], rolling["base_version"]) == (resumed._stream_id, 2)
                assert rolling["target_version"] == 3
                _replay(rolling, fresh, "bitcomp-zstd")
            resumed._commit_baseline()
            for state in (old, fresh):
                np.testing.assert_array_equal(state[name], target.flatten().cpu().numpy())
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("codec", ["bitcomp-zstd", "lz4"])
def test_finish_device_reuse_host_slab_and_recovery_immutability(codec):
    """Verify reuse_host_slab=True reuses pinned storage while default reuse_host_slab=False keeps slabs independent."""
    device = torch.device("cuda", torch.cuda.current_device())
    encoder = gpu_delta_encoder.GpuBatchEncoder(device, codec=codec)
    old = _pinned(np.zeros(8192, dtype=np.uint8))
    cur_a = _pinned(np.full(8192, 11, dtype=np.uint8))
    cur_b = _pinned(np.full(8192, 29, dtype=np.uint8))

    res_a = encoder.finish_device(encoder.encode_device([(old, cur_a)]), reuse_host_slab=True)
    slab_a, _ = encoder.take_last_slab()
    bytes_a = bytes(res_a[0][1])
    ptr_a = np.frombuffer(slab_a, dtype=np.uint8).ctypes.data
    res_b = encoder.finish_device(encoder.encode_device([(old, cur_b)]), reuse_host_slab=True)
    slab_b, _ = encoder.take_last_slab()
    ptr_b = np.frombuffer(slab_b, dtype=np.uint8).ctypes.data
    assert ptr_a == ptr_b
    assert bytes(res_b[0][1]) != bytes_a

    # Default reuse_host_slab=False must return independent immutable slabs across back-to-back calls.
    imm_a = encoder.finish_device(encoder.encode_device([(old, cur_a)]))
    imm_a_snapshot = bytes(imm_a[0][1])
    imm_b = encoder.finish_device(encoder.encode_device([(old, cur_b)]))
    assert bytes(imm_a[0][1]) == imm_a_snapshot == bytes_a
    assert bytes(imm_b[0][1]) == bytes(res_b[0][1])


def test_fast_outer_spans_matches_reference_finish():
    """Verify array-based outer Zstd + GPU span pack matches the reference finish_device path bit-for-bit."""
    device = torch.device("cuda", torch.cuda.current_device())
    rng = np.random.default_rng(777)
    # Mix: empty tensor, unchanged tensor, multi-frame >1 MiB inner payload (multi outer Zstd frames), odd-sized tensor.
    pairs = []
    for size, mode in ((0, "empty"), (65536, "zero"), (FRAME_BYTES * 2 + 137, "dense"), (513, "odd")):
        old_np = np.zeros(size, dtype=np.uint8)
        cur_np = old_np.copy()
        if mode == "dense":
            # Incompressible random bytes guarantee inner payload exceeds 1 MiB -> multiple outer Zstd frames.
            cur_np[:] = rng.integers(1, 256, size=size, dtype=np.uint8)
        elif mode == "odd":
            cur_np[[0, 17, 512]] = [3, 99, 255]
        pairs.append((_pinned(old_np), _pinned(cur_np)))

    fast_enc = gpu_delta_encoder.GpuBatchEncoder(device, codec="bitcomp-zstd")
    ref_enc = gpu_delta_encoder.GpuBatchEncoder(device, codec="bitcomp-zstd")
    # Force reference _compress_outer + _pack_device_arenas path via an instance attribute override.
    ref_enc.outer_compressor.compress = ref_enc.outer_compressor.compress

    fast_fin = fast_enc.finish_device(fast_enc.encode_device(pairs))
    ref_fin = ref_enc.finish_device(ref_enc.encode_device(pairs))
    assert fast_enc.finalization_metrics["outer_zstd_frames"] >= 3
    assert fast_enc.finalization_metrics["outer_zstd_frames"] == ref_enc.finalization_metrics["outer_zstd_frames"]
    for f_res, r_res in zip(fast_fin, ref_fin, strict=True):
        assert f_res[0] == r_res[0]
        assert bytes(f_res[1]) == bytes(r_res[1])
        assert f_res[2] == r_res[2]
        assert f_res[3] == r_res[3]
    fast_slab, fast_offs = fast_enc.take_last_slab()
    ref_slab, ref_offs = ref_enc.take_last_slab()
    assert fast_offs == ref_offs
    assert bytes(fast_slab) == bytes(ref_slab)
