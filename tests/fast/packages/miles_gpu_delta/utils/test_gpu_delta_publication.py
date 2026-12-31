"""Wire metadata, immutable payload and ownership checks without codec dependencies.

Opaque encoded bytes isolate publication from codecs. The manual encoder and
fixture replay suites independently reconstruct real inner-codec/Zstd target bytes.
"""

import copy
import hashlib
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import safetensors.numpy
import torch
from miles_gpu_delta.utils import checkpoint_digest, publication
from safetensors.torch import save_file


def _writer(path, owner=0, frame_bytes=publication.FRAME_BYTES, codec="snappy-zstd"):
    return publication.PublicationWriter(
        path,
        stream_id="test",
        base_version=0,
        target_version=1,
        plan_digest="b" * 64,
        owner=owner,
        publication_id="test:1",
        frame_bytes=frame_bytes,
        codec=codec,
    )


def _encoded(codec):
    # The encoder owns framing and compression. These opaque bytes exercise
    # publication offsets without copying those algorithms into the fixture.
    frames = [
        dict(decoded_offset=0, decoded_bytes=publication.FRAME_BYTES, encoded_offset=0, encoded_bytes=13),
        dict(decoded_offset=2 * publication.FRAME_BYTES, decoded_bytes=139, encoded_offset=16, encoded_bytes=9),
    ]
    inner = b"inner-frame-1" + bytes(3) + b"frame-two"
    payload = inner if publication.CODECS[codec][1] is None else b"opaque outer frame"
    outer_frames = (
        []
        if publication.CODECS[codec][1] is None
        else [dict(decoded_offset=0, decoded_bytes=len(inner), encoded_offset=0, encoded_bytes=len(payload))]
    )
    return frames, payload, dict(decoded_bytes=len(inner), encoded_bytes=len(payload), frames=outer_frames)


def _add(writer, name):
    return writer.add_encoded_tensor(
        name,
        *_encoded(writer.metadata["codec"]),
        changed_bytes=42,
        spec={"dtype": "U8", "shape": [1, 2 * publication.FRAME_BYTES + 139]},
    )


@pytest.mark.parametrize("codec", publication.CODECS)
def test_framed_publication_preserves_payload_ranges_and_final_file_hash(tmp_path, monkeypatch, codec):
    frames, payload, outer = _encoded(codec)
    outputs = []
    for skip_hash in (False, True):
        if skip_hash:
            monkeypatch.setenv("GPU_DELTA_SKIP_PAYLOAD_HASH", "1")
        else:
            monkeypatch.delenv("GPU_DELTA_SKIP_PAYLOAD_HASH", raising=False)
        directory = tmp_path / str(skip_hash)
        writer = _writer(directory, codec=codec)
        # Changing the environment after construction must not change this file's policy.
        monkeypatch.setenv("GPU_DELTA_SKIP_PAYLOAD_HASH", "0" if skip_hash else "1")
        writer.add_raw_xor_tensor("raw_prefix", b"abc", {"dtype": "U8", "shape": [3]})
        entry = _add(writer, "w")
        for name, shape in (("unchanged", [1, 2 * publication.FRAME_BYTES + 139]), ("empty", [1, 0])):
            writer.add_encoded_tensor(name, [], b"", None, changed_bytes=0, spec={"dtype": "U8", "shape": shape})
        writer.add_raw_xor_tensor("raw_tail", b"1234", {"dtype": "F32", "shape": []})
        descriptor = writer.finish()
        manifest_bytes = (directory / "manifest.json").read_bytes()
        manifest = publication.read_publication_metadata(directory / "manifest.json")
        wire = json.loads(manifest_bytes)
        assert "tensors" not in wire and "format" not in wire
        assert wire["catalog"]["file"] == "catalog.json"
        assert wire["metadata"]["file"] == "metadata.safetensors"
        blob = (directory / "owner-00000.bin").read_bytes()
        assert descriptor["manifest_sha256"] == hashlib.sha256(manifest_bytes).hexdigest()
        assert (
            manifest["payload_checksum_format"]
            == descriptor["payload_checksum_format"]
            == ("none" if skip_hash else "sha256")
        )
        assert manifest["files"] == [
            {
                "name": "owner-00000.bin",
                "nbytes": len(blob),
                "sha256": None if skip_hash else hashlib.sha256(blob).hexdigest(),
            }
        ]
        assert descriptor["codec"] == manifest["codec"] == codec
        assert descriptor["frame_bytes"] == publication.FRAME_BYTES
        assert entry["frames"] == frames and entry["changed_bytes"] == 42
        assert entry["outer"] == outer | {"file": "owner-00000.bin", "encoded_offset": 16}
        offset = entry["outer"]["encoded_offset"]
        assert offset == 16 and blob[:offset] == b"abc" + bytes(13)
        assert blob[offset : offset + len(payload)] == payload
        raw_offset = (offset + len(payload) + 15) // 16 * 16
        assert blob[offset + len(payload) : raw_offset] == bytes(raw_offset - offset - len(payload))
        assert blob[raw_offset:] == b"1234"
        assert writer.payload_metrics["matrix_payload_bytes"] == len(payload)
        assert writer.payload_metrics["matrix_inner_arena_bytes"] == entry["outer"]["decoded_bytes"]
        # Only file alignment is additive with raw and final matrix bytes.
        assert len(blob) - 7 - writer.payload_metrics["matrix_payload_bytes"] == 13 + raw_offset - offset - len(
            payload
        )
        for tensor in manifest["tensors"]:
            assert "views" not in tensor
            if tensor["name"] in ("empty", "unchanged"):
                assert not tensor["frames"] and "outer" not in tensor and tensor["changed_bytes"] == 0
        with pytest.raises(FileExistsError):
            _writer(directory)
        outputs.append((blob, manifest))
    hashed_blob, hashed = outputs[0]
    unhashed_blob, unhashed = outputs[1]
    assert unhashed_blob == hashed_blob
    hashed["payload_checksum_format"] = "none"
    hashed["files"][0]["sha256"] = None
    assert unhashed == hashed


def test_configured_codec_and_frame_bytes_read_env(monkeypatch):
    monkeypatch.delenv("GPU_DELTA_CODEC", raising=False)
    monkeypatch.delenv("GPU_DELTA_INITIAL_SYNC_CODEC", raising=False)
    monkeypatch.delenv("GPU_DELTA_FRAME_BYTES", raising=False)
    assert publication.configured_codec() == "gap-zstd"
    assert publication.configured_codec(initial_sync=True) == "gap-zstd"
    assert publication.configured_frame_bytes() == publication.FRAME_BYTES
    monkeypatch.setenv("GPU_DELTA_CODEC", "bitcomp-zstd")
    monkeypatch.setenv("GPU_DELTA_INITIAL_SYNC_CODEC", "gap")
    monkeypatch.setenv("GPU_DELTA_FRAME_BYTES", str(1 << 16))
    assert publication.configured_codec() == "bitcomp-zstd"
    assert publication.configured_codec(initial_sync=True) == "gap"
    assert publication.configured_frame_bytes() == 1 << 16
    for variable, initial_sync in (("GPU_DELTA_CODEC", False), ("GPU_DELTA_INITIAL_SYNC_CODEC", True)):
        monkeypatch.setenv(variable, "unknown-codec")
        with pytest.raises(ValueError, match=variable):
            publication.configured_codec(initial_sync=initial_sync)
        monkeypatch.delenv(variable)
    for bad in ("0", "-1", str((4 << 20) + 1), "abc"):
        monkeypatch.setenv("GPU_DELTA_FRAME_BYTES", bad)
        with pytest.raises(ValueError, match="frame_bytes|GPU_DELTA_FRAME_BYTES"):
            publication.configured_frame_bytes()
    monkeypatch.delenv("GPU_DELTA_FRAME_BYTES")


def test_frame_table_and_contiguous_run_merge_match_dict_and_gather_paths(tmp_path):
    # Verify FrameTable sequence semantics, gap calculation (0/1/multi frames with & without gaps),
    # and contiguous-run _merge_columns + streaming metadata.safetensors exactness across 3 shards.
    frame_bytes = publication.FRAME_BYTES
    n_per_owner = 40
    writers_ft = [_writer(tmp_path / "ft", i) for i in range(3)]
    writers_dict = [_writer(tmp_path / "dict", i) for i in range(3)]
    for owner in range(3):
        for j in range(n_per_owner):
            name = f"model.layers.{owner * n_per_owner + j:03d}.weight"
            shape = [1, 3 * frame_bytes + 17]
            spec = {"dtype": "U8", "shape": shape}
            if j % 5 == 0:
                # Unchanged matrix (0 frames -> single full gap)
                writers_ft[owner].add_encoded_tensor(name, [], b"", None, 0, spec)
                writers_dict[owner].add_encoded_tensor(name, [], b"", None, 0, spec)
            elif j % 5 == 1:
                # Single middle frame (leading + trailing gap)
                ft = publication.FrameTable(
                    np.asarray([0], dtype="<i8"),
                    np.asarray([12], dtype="<i8"),
                    np.asarray([frame_bytes], dtype="<i8"),
                    np.asarray([frame_bytes], dtype="<i8"),
                )
                oft = publication.FrameTable(
                    np.asarray([0], dtype="<i8"),
                    np.asarray([10], dtype="<i8"),
                    np.asarray([0], dtype="<i8"),
                    np.asarray([12], dtype="<i8"),
                )
                assert len(ft) == 1 and ft[0] == ft[-1] == list(ft)[0] and ft == list(ft)
                writers_ft[owner].add_encoded_tensor(
                    name, ft, b"0123456789", {"decoded_bytes": 12, "encoded_bytes": 10, "frames": oft}, 3, spec
                )
                writers_dict[owner].add_encoded_tensor(
                    name,
                    list(ft),
                    b"0123456789",
                    {"decoded_bytes": 12, "encoded_bytes": 10, "frames": list(oft)},
                    3,
                    spec,
                )
            elif j % 5 == 2:
                # Full coverage (4 contiguous frames -> zero gaps fast path)
                ft = publication.FrameTable(
                    np.asarray([0, 16, 32, 48], dtype="<i8"),
                    np.asarray([12, 12, 12, 8], dtype="<i8"),
                    np.asarray([0, frame_bytes, 2 * frame_bytes, 3 * frame_bytes], dtype="<i8"),
                    np.asarray([frame_bytes, frame_bytes, frame_bytes, 17], dtype="<i8"),
                )
                writers_ft[owner].add_encoded_tensor(
                    name, ft, b"a" * 56, {"decoded_bytes": 56, "encoded_bytes": 56, "frames": []}, 11, spec
                )
                writers_dict[owner].add_encoded_tensor(
                    name, list(ft), b"a" * 56, {"decoded_bytes": 56, "encoded_bytes": 56, "frames": []}, 11, spec
                )
            else:
                # Sparse multi-frame with internal + trailing gaps
                ft = publication.FrameTable(
                    np.asarray([0, 16], dtype="<i8"),
                    np.asarray([8, 8], dtype="<i8"),
                    np.asarray([0, 2 * frame_bytes], dtype="<i8"),
                    np.asarray([frame_bytes, frame_bytes], dtype="<i8"),
                )
                writers_ft[owner].add_encoded_tensor(
                    name, ft, b"b" * 24, {"decoded_bytes": 24, "encoded_bytes": 24, "frames": []}, 4, spec
                )
                writers_dict[owner].add_encoded_tensor(
                    name, list(ft), b"b" * 24, {"decoded_bytes": 24, "encoded_bytes": 24, "frames": []}, 4, spec
                )
    shards_ft = [w.finish_shard() for w in writers_ft]
    shards_dict = [w.finish_shard() for w in writers_dict]
    # Deliberately pass shards out of order so contiguous-run merge reorders runs across owners.
    order_shards_ft = [shards_ft[2], shards_ft[0], shards_ft[1]]
    order_shards_dict = [shards_dict[2], shards_dict[0], shards_dict[1]]
    cached = publication.build_cached_catalog(shards_ft[0]["metadata"]["plan_digest"], order_shards_ft)
    assert cached.owner_runs is not None and len(cached.owner_runs) == 3
    publication.seal_publication(tmp_path / "ft", order_shards_ft, cached_catalog=cached)
    publication.seal_publication(tmp_path / "dict", order_shards_dict)
    cols_ft = safetensors.numpy.load_file(tmp_path / "ft" / "metadata.safetensors")
    cols_dict = safetensors.numpy.load_file(tmp_path / "dict" / "metadata.safetensors")
    assert set(cols_ft) == set(cols_dict)
    for key in cols_ft:
        np.testing.assert_array_equal(cols_ft[key], cols_dict[key])
    assert publication.read_publication_metadata(tmp_path / "ft" / "manifest.json") == (
        publication.read_publication_metadata(tmp_path / "dict" / "manifest.json")
    )


def test_overlapped_write_and_hash_matches_direct_sha256(tmp_path, monkeypatch):
    fsync_calls = []
    real_fsync = os.fsync

    def count_fsync(fd):
        fsync_calls.append(fd)
        return real_fsync(fd)

    monkeypatch.setattr(publication.os, "fsync", count_fsync)
    payload = bytes(range(251)) * ((5 << 20) // 251)
    size = publication.FRAME_BYTES
    frame = dict(decoded_offset=0, decoded_bytes=size, encoded_offset=0, encoded_bytes=len(payload))
    outer = dict(decoded_bytes=len(payload), encoded_bytes=len(payload), frames=[])
    slab_dir = tmp_path / "slab"
    slab_dir.mkdir()
    writer = _writer(slab_dir)
    try:
        writer.add_encoded_slab(
            [("big", [frame], 0, outer, 1, {"dtype": "U8", "shape": [1, size]})],
            memoryview(payload),
        )
        assert len(fsync_calls) == 1
        shard = writer.finish_shard()
        # Final slab already fsynced at EOF; finish_shard skips a duplicate fsync.
        assert len(fsync_calls) == 1
    finally:
        writer.close()
    assert shard["files"][0]["sha256"] == publication.sha256(payload)
    assert (slab_dir / shard["files"][0]["name"]).read_bytes() == payload

    # Per-tensor add_raw_xor_tensor / add_encoded_tensor >= 4 MiB defer fsync to finish_shard().
    fsync_calls.clear()
    tensor_dir = tmp_path / "per_tensor"
    tensor_dir.mkdir()
    raw_payload = bytes([1]) * (4 << 20)
    t_writer = _writer(tensor_dir)
    try:
        t_writer.add_raw_xor_tensor("raw_big", raw_payload, {"dtype": "U8", "shape": [len(raw_payload)]})
        t_writer.add_encoded_tensor("enc_big", [frame], payload, outer, 1, {"dtype": "U8", "shape": [1, size]})
        assert len(fsync_calls) == 0
        t_shard = t_writer.finish_shard()
        assert len(fsync_calls) == 1
    finally:
        t_writer.close()
    blob = (tensor_dir / t_shard["files"][0]["name"]).read_bytes()
    assert t_shard["files"][0]["sha256"] == publication.sha256(blob)


def test_concurrent_shards_merge_interleaved_tensor_and_frame_rows(tmp_path):
    first, empty, last = [_writer(tmp_path, i) for i in range(3)]
    size = publication.FRAME_BYTES
    frame = dict(decoded_offset=0, decoded_bytes=size, encoded_offset=0, encoded_bytes=3)
    outer = dict(
        decoded_bytes=3,
        encoded_bytes=4,
        frames=[dict(decoded_offset=0, decoded_bytes=3, encoded_offset=0, encoded_bytes=4)],
    )
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [
            pool.submit(_add, last, "a.two_frames"),
            pool.submit(first.add_encoded_tensor, "e.unchanged", [], b"", None, 0, {"dtype": "U8", "shape": [2, 3]}),
            pool.submit(
                first.add_encoded_tensor,
                "c.one_frame",
                [frame],
                b"wrap",
                outer,
                2,
                {"dtype": "U8", "shape": [1, size + 11]},
            ),
            pool.submit(last.add_raw_xor_tensor, "d.unchanged", bytes(2), {"dtype": "U8", "shape": [2]}),
            pool.submit(first.add_raw_xor_tensor, "b.层.é", b"ab", {"dtype": "U8", "shape": [2]}),
        ]
        expected = sorted((future.result() for future in futures), key=lambda tensor: tensor["name"])
    shards = [writer.finish_shard() for writer in (last, empty, first)]
    descriptor = publication.seal_publication(tmp_path, shards)
    manifest = publication.read_publication_metadata(tmp_path / "manifest.json")
    assert manifest["tensors"] == expected
    assert [entry["name"] for entry in manifest["files"]] == [f"owner-{i:05d}.bin" for i in range(3)]
    # The expanded manifest omits gap columns, which receivers use to zero omitted frame ranges.
    columns = safetensors.numpy.load_file(tmp_path / "metadata.safetensors")
    np.testing.assert_array_equal(columns["tensors.gap_end"], [1, 1, 2, 2, 3])
    np.testing.assert_array_equal(columns["gaps.offset"], [size, size, 0])
    np.testing.assert_array_equal(columns["gaps.nbytes"], [size, 11, 6])
    assert descriptor["target_version"] == 1
    with pytest.raises(FileExistsError):
        publication.seal_publication(tmp_path, shards)


def test_seal_publication_cached_catalog_matches_cold_and_rejects_drift(tmp_path):
    cold_dir, warm_dir = tmp_path / "cold", tmp_path / "warm"
    writers_cold = [_writer(cold_dir, i) for i in range(2)]
    writers_warm = [_writer(warm_dir, i) for i in range(2)]
    for writers in (writers_cold, writers_warm):
        _add(writers[0], "b.weight")
        writers[0].add_raw_xor_tensor("d.bias", b"1234", {"dtype": "F32", "shape": []})
        _add(writers[1], "a.weight")
        writers[1].add_raw_xor_tensor("c.bias", b"abcd", {"dtype": "F32", "shape": []})
    cold_shards = [w.finish_shard(include_tensors=True) for w in writers_cold]
    warm_shards = [w.finish_shard(include_tensors=False) for w in writers_warm]
    cached = publication.build_cached_catalog(cold_shards[0]["metadata"]["plan_digest"], cold_shards)
    publication.seal_publication(cold_dir, cold_shards)
    publication.seal_publication(warm_dir, warm_shards, cached_catalog=cached)
    for filename in ("manifest.json", "catalog.json", "metadata.safetensors"):
        assert (warm_dir / filename).read_bytes() == (cold_dir / filename).read_bytes()

    # Plan digest mismatch fails cleanly.
    bad_digest = copy.deepcopy(warm_shards)
    for shard in bad_digest:
        shard["metadata"]["plan_digest"] = "c" * 64
    with pytest.raises(ValueError, match="plan_digest"):
        publication.seal_publication(tmp_path / "bad_digest", bad_digest, cached_catalog=cached)

    # Drifted total row count fails cleanly before indexing in _merge_columns.
    dropped_dir = tmp_path / "dropped"
    w0, w1 = _writer(dropped_dir, 0), _writer(dropped_dir, 1)
    _add(w0, "b.weight")
    _add(w1, "a.weight")
    w1.add_raw_xor_tensor("c.bias", b"abcd", {"dtype": "F32", "shape": []})
    with pytest.raises(ValueError, match="shard row counts"):
        publication.seal_publication(
            dropped_dir,
            [w0.finish_shard(include_tensors=False), w1.finish_shard(include_tensors=False)],
            cached_catalog=cached,
        )

    # Shifted per-shard ownership with the same total count fails cleanly too.
    shifted_dir = tmp_path / "shifted"
    w0, w1 = _writer(shifted_dir, 0), _writer(shifted_dir, 1)
    _add(w0, "b.weight")
    _add(w1, "a.weight")
    w1.add_raw_xor_tensor("c.bias", b"abcd", {"dtype": "F32", "shape": []})
    w1.add_raw_xor_tensor("d.bias", b"1234", {"dtype": "F32", "shape": []})
    with pytest.raises(ValueError, match="shard row counts"):
        publication.seal_publication(
            shifted_dir,
            [w0.finish_shard(include_tensors=False), w1.finish_shard(include_tensors=False)],
            cached_catalog=cached,
        )

    # Shard count mismatch (single-shard cached catalog reused with two shards) fails cleanly.
    single_dir = tmp_path / "single"
    ws = _writer(single_dir, 0)
    _add(ws, "a.weight")
    single_cached = publication.build_cached_catalog(cold_shards[0]["metadata"]["plan_digest"], [ws.finish_shard()])
    with pytest.raises(ValueError, match="shard row counts"):
        publication.seal_publication(tmp_path / "mismatch_shards", warm_shards, cached_catalog=single_cached)

    # Direct _merge_columns call with mismatched order length fails cleanly.
    file_ids = {s["files"][0]["name"]: i for i, s in enumerate(warm_shards)}
    with pytest.raises(ValueError, match="merge order length"):
        publication._merge_columns(warm_shards, file_ids, np.arange(3, dtype=np.intp))


@pytest.mark.parametrize(
    "conflict,message",
    [
        ("tensor", "Duplicate canonical tensor"),
        ("metadata", "identities differ"),
        ("file", "Duplicate owner payload"),
        ("checksum-policy", "identities differ"),
    ],
    ids=["tensor", "metadata", "file", "checksum-policy"],
)
def test_conflicting_owner_shards_cannot_publish(tmp_path, conflict, message):
    writer = _writer(tmp_path)
    writer.add_raw_xor_tensor("scale", b"1234", {"dtype": "F32", "shape": []})
    shard = writer.finish_shard()
    duplicate = copy.deepcopy(shard)
    if conflict == "metadata":
        duplicate["metadata"]["target_version"] += 1
    elif conflict == "file":
        duplicate = _writer(tmp_path / "duplicate").finish_shard()
    elif conflict == "checksum-policy":
        duplicate["metadata"]["payload_checksum_format"] = "none"
        duplicate["files"][0]["sha256"] = None
    with pytest.raises(ValueError, match=message):
        publication.seal_publication(tmp_path, [shard, duplicate])
    assert not (tmp_path / "manifest.json").exists()


def test_static_policy_and_tensor_rules():
    policy = publication.StaticPolicy(num_hidden_layers=1)
    for name, reason in (
        ("model.layers.0.mlp.down_proj.weight", None),
        ("model.layers.1.mlp.down_proj.weight", publication.STATIC_DRAFT),
        ("model.layers.12.self_attn.kv_b_proj.weight", publication.STATIC_DRAFT),
        ("model.layers.0.self_attn.rotary_emb.inv_freq", publication.COMPUTED_ROTARY),
        ("model.norm.weight", None),
        ("lm_head.weight", None),
    ):
        assert publication.static_tensor_reason(name, policy) == reason
    for architecture in (
        "DeepseekV2ForCausalLM",
        "DeepseekV3ForCausalLM",
        "DeepseekV32ForCausalLM",
        "GlmMoeDsaForCausalLM",
    ):
        assert publication.static_policy({"architectures": [architecture], "num_hidden_layers": 61}) == (
            publication.StaticPolicy(num_hidden_layers=61)
        )
    for config, message in (
        ({"num_hidden_layers": 1}, "declares no architectures"),
        ({"architectures": [], "num_hidden_layers": 1}, "declares no architectures"),
        (
            {"architectures": ["Qwen3MoeForCausalLM"], "num_hidden_layers": 1},
            r"architecture 'Qwen3MoeForCausalLM'; admitted checkpoint architectures: \['DeepseekV2ForCausalLM', ",
        ),
    ):
        with pytest.raises(ValueError, match=message):
            publication.static_policy(config)


@pytest.mark.parametrize("dtype", ["F8_E8M0", "F4"])
def test_published_tensors_never_carry_f8_e8m0_or_sub_byte_f4(dtype):
    # Only static tensors (DeepSeek-V4.1's drafter and Engram tables) keep F8_E8M0 scales; neither dtype has a row.
    with pytest.raises(KeyError, match=dtype):
        publication.tensor_metadata("w", dtype, [2, 2])


def test_checkpoint_prior_is_receiver_independent_and_keeps_frozen_tensors_out(tmp_path):
    assert publication.canonical_encoding([18432, 1, 4]) == "xor_bytes"
    # A ModelOpt NVFP4 checkpoint as tools/convert_hf_to_nvfp4.py writes it: decoder routed experts carry packed U8
    # weights, F8_E4M3 block scales and 0-d F32 weight_scale_2 and input_scale; shared experts, dense tensors and
    # the bundled draft stay BF16.
    stem = "model.layers.0.mlp.experts.0.gate_proj"
    shared = "model.layers.0.mlp.shared_experts.gate_proj.weight"
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["GlmMoeDsaForCausalLM"],
                "num_hidden_layers": 1,
                "quantization_config": {"quant_algo": "NVFP4", "quant_method": "modelopt", "group_size": 16},
            }
        )
    )
    save_file(
        {
            stem + ".weight": torch.zeros((32, 32), dtype=torch.uint8),
            stem + ".weight_scale": torch.ones((32, 4), dtype=torch.float8_e4m3fn),
            stem + ".weight_scale_2": torch.tensor(1.0),
            stem + ".input_scale": torch.tensor(1.0),
            "model.layers.1.mlp.experts.0.gate_proj.weight": torch.ones((32, 64), dtype=torch.bfloat16),
            "model.layers.0.rotary_emb.inv_freq": torch.ones(2),
            "model.norm.weight": torch.ones(64, dtype=torch.bfloat16),
            shared: torch.ones((16, 64), dtype=torch.bfloat16),
        },
        tmp_path / "model.safetensors",
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    stem + ".weight": "model.safetensors",
                }
            }
        )
    )
    # A non-selected conversion artifact must not replace the agreed prior.
    save_file({"model.norm.weight": torch.zeros(64, dtype=torch.float32)}, tmp_path / "other.safetensors")
    plan = publication.read_checkpoint_plan(tmp_path)
    expected = [
        (stem + ".weight", "U8", [32, 32], "xor_bytes"),
        (stem + ".weight_scale", "F8_E4M3", [32, 4], "xor_bytes"),
        (stem + ".weight_scale_2", "F32", [], "xor_raw_bytes"),
        (shared, "BF16", [16, 64], "xor_bytes"),
        ("model.norm.weight", "BF16", [64], "xor_raw_bytes"),
    ]
    # Whole specs: the plan drops input scales, the bundled draft and rotary buffers, carries no format, rank
    # view or layout key, and sends only scalars and vectors raw.
    assert sorted(plan, key=lambda spec: spec["name"]) == [
        {"name": name, "dtype": dtype, "shape": shape, "encoding": encoding}
        for name, dtype, shape, encoding in expected
    ]
    digest = publication.checkpoint_plan_digest(tmp_path, plan)
    assert digest == publication.checkpoint_plan_digest(tmp_path, plan[::-1])
    # Non-ASCII names must retain the original escaped JSON used for plan identities.
    unicode_plan = [{"name": "层.é.weight_scale"}]
    assert (
        publication.plan_digest(unicode_plan, "base")
        == hashlib.sha256(b'["base",[{"name":"\\u5c42.\\u00e9.weight_scale"}]]').hexdigest()
    )


def test_base_digest_tracks_bytes_and_reuses_one_hash_across_ranks(tmp_path, monkeypatch):
    trainer, receiver = tmp_path / "trainer", tmp_path / "receiver"
    trainer.mkdir()
    config = {"architectures": ["DeepseekV3ForCausalLM"], "num_hidden_layers": 1}
    (trainer / "config.json").write_text(json.dumps(config))
    shard = trainer / "model.safetensors"
    save_file({"model.norm.weight": torch.zeros(16)}, shard)
    plan = publication.read_checkpoint_plan(trainer)
    hashed = []
    original = checkpoint_digest._shard_hash

    def count_hashes(path):
        hashed.append(path)
        return original(path)

    monkeypatch.setattr(checkpoint_digest, "_shard_hash", count_hashes)
    with ThreadPoolExecutor(max_workers=8) as ranks:
        observed = list(ranks.map(lambda _: publication.checkpoint_plan_digest(trainer, plan), range(16)))
    assert len(set(observed)) == 1
    assert hashed == [shard]

    shutil.copytree(trainer, receiver)  # Copy the cached identity too, as when staging an HF checkpoint.
    assert publication.checkpoint_plan_digest(receiver, plan) == observed[0]
    copied = receiver / shard.name
    stat = copied.stat()
    with copied.open("r+b") as stream:
        stream.seek(-1, os.SEEK_END)
        stream.write(b"\x01")
    os.utime(copied, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert publication.read_checkpoint_plan(receiver) == plan
    assert publication.checkpoint_plan_digest(receiver, plan) != observed[0]
    assert hashed == [shard, copied, copied]
    # An incomplete or malformed sidecar is a cache miss, never an identity.
    record = trainer / ".miles-gpu-delta.sha256"
    record.write_text(json.dumps(json.loads(record.read_text()) | {"sha256": []}))
    assert publication.checkpoint_plan_digest(trainer, plan) == observed[0]
    assert hashed[-1] == shard


def test_readonly_base_reuses_a_local_digest(tmp_path, monkeypatch):
    source = tmp_path / "model.safetensors"
    save_file({"w": torch.ones(2)}, source)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    open_path = type(source).open

    def readonly(path, mode="r", *args, **kwargs):
        if path.parent == tmp_path and mode == "a":
            raise PermissionError(13, "read-only checkpoint")
        return open_path(path, mode, *args, **kwargs)

    monkeypatch.setattr(type(source), "open", readonly)
    digest = checkpoint_digest.checkpoint_content_digest(tmp_path, [source])
    monkeypatch.setattr(checkpoint_digest, "_shard_hash", lambda _: pytest.fail("hashed a cached base"))
    assert checkpoint_digest.checkpoint_content_digest(tmp_path, [source]) == digest
    assert not (tmp_path / ".miles-gpu-delta.sha256").exists()


def test_block128_plan_publishes_ue8m0_scales_that_writers_keep(tmp_path):
    stem = "model.layers.0.mlp.experts.0.gate_proj"
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["DeepseekV3ForCausalLM"],
                "num_hidden_layers": 1,
                "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]},
            }
        )
    )
    save_file(
        {
            stem + ".weight": torch.zeros((128, 128), dtype=torch.float8_e4m3fn),
            stem + ".weight_scale_inv": torch.ones((1, 1), dtype=torch.float32),
            "model.layers.0.mlp.shared_experts.gate_proj.weight": torch.ones((16, 16), dtype=torch.bfloat16),
        },
        tmp_path / "model.safetensors",
    )
    by_name = {spec["name"]: spec for spec in publication.read_checkpoint_plan(tmp_path)}
    # Routed-only block128: the BF16 shared expert keeps no format; the FP8 weight keeps its byte encoding.
    assert by_name["model.layers.0.mlp.shared_experts.gate_proj.weight"] == {
        "name": "model.layers.0.mlp.shared_experts.gate_proj.weight",
        "dtype": "BF16",
        "shape": [16, 16],
        "encoding": "xor_bytes",
    }
    assert by_name[stem + ".weight"] == {
        "name": stem + ".weight",
        "dtype": "F8_E4M3",
        "shape": [128, 128],
        "encoding": "xor_bytes",
        "format": "fp8-block128-ue8m0",
    }
    assert by_name[stem + ".weight_scale_inv"] == {
        "name": stem + ".weight_scale_inv",
        "dtype": "U8",
        "shape": [1, 1],
        "encoding": "xor_raw_bytes",
        "format": "fp8-block128-ue8m0",
        "checkpoint_dtype": "F32",
    }
    # Writers take plan specs directly, including their explicit wire format.
    scale = by_name[stem + ".weight_scale_inv"]
    writer = _writer(tmp_path / "publication")
    entry = writer.add_raw_xor_tensor(scale["name"], bytes(1), scale)
    writer.close()
    assert {key: entry[key] for key in scale} == scale


def test_block32_plan_relabels_release_scales_and_fp4_bytes_without_changing_them(tmp_path):
    # DeepSeek-V4.1's release: block-32 FP8 dense, MXFP4 routed experts, UE8M0 scales named .scale.
    dense, expert = "layers.0.attn.wq_a", "layers.0.ffn.experts.0.w1"
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["DeepseekV41ForCausalLM"],
                "num_hidden_layers": 1,
                "quantization_config": {"quant_method": "fp8", "weight_block_size": [32, 32], "scale_fmt": "ue8m0"},
            }
        )
    )
    codes = torch.arange(120, 124, dtype=torch.uint8)
    tensors = {
        dense + ".weight": torch.zeros((64, 64), dtype=torch.float8_e4m3fn),
        dense + ".scale": codes.clone().view(2, 2).view(torch.float8_e8m0fnu),
        expert + ".weight": torch.arange(-64, 64, dtype=torch.int8).view(4, 32),
        expert + ".scale": codes.view(4, 1).view(torch.float8_e8m0fnu),
        "layers.0.attn_norm.weight": torch.ones(64, dtype=torch.bfloat16),
    }
    save_file(tensors, tmp_path / "model.safetensors")
    by_name = {spec["name"]: spec for spec in publication.read_checkpoint_plan(tmp_path)}
    assert by_name["layers.0.attn_norm.weight"] == {
        "name": "layers.0.attn_norm.weight",
        "dtype": "BF16",
        "shape": [64],
        "encoding": "xor_raw_bytes",
    }
    assert by_name[dense + ".weight"]["format"] == "fp8-block32-ue8m0"
    # SGLang serves dense scales as their FP32 values, so they travel as raw UE8M0 masks.
    assert by_name[dense + ".scale"] == {
        "name": dense + ".scale",
        "dtype": "U8",
        "shape": [2, 2],
        "encoding": "xor_raw_bytes",
        "format": "fp8-block32-ue8m0",
        "checkpoint_dtype": "F8_E8M0",
    }
    for name in (expert + ".weight", expert + ".scale"):
        assert by_name[name]["dtype"] == "U8"
        assert by_name[name]["encoding"] == "xor_bytes"
        assert by_name[name]["format"] == "mxfp4"
    reader = publication.make_checkpoint_reader(str(tmp_path))
    for name, spec in by_name.items():
        expected = tensors[name].contiguous().view(torch.uint8).reshape(-1).numpy()
        np.testing.assert_array_equal(publication.read_canonical_tensor(reader, name, spec), expected)


def test_ue8m0_canonical_baseline_losslessly_reads_every_finite_exponent(tmp_path):
    exponents = np.arange(255, dtype=np.uint8)
    scales = np.exp2(exponents.astype(np.float64) - 127).astype(np.float32)
    safetensors.numpy.save_file({"scale": scales}, tmp_path / "model.safetensors")
    reader = publication.make_checkpoint_reader(str(tmp_path))
    spec = {"dtype": "U8", "shape": [255], "format": "fp8-block128-ue8m0", "checkpoint_dtype": "F32"}
    actual = publication.read_canonical_tensor(reader, "scale", spec)
    np.testing.assert_array_equal(actual, exponents)
    assert actual.dtype == np.uint8
    with pytest.raises(ValueError, match="Unsupported GPU-delta checkpoint representation"):
        publication.read_canonical_tensor(reader, "scale", {k: v for k, v in spec.items() if k != "format"})
    with pytest.raises(ValueError, match="Checkpoint tensor metadata changed: scale"):
        publication.read_canonical_tensor(reader, "scale", {k: v for k, v in spec.items() if k != "checkpoint_dtype"})


@pytest.mark.parametrize("value", [0.0, -1.0, 1.5, float("nan"), float("inf"), 2.0**-128])
def test_ue8m0_canonical_baseline_rejects_rounding_or_invalid_values(tmp_path, value):
    safetensors.numpy.save_file({"scale": np.array([value], dtype=np.float32)}, tmp_path / "model.safetensors")
    reader = publication.make_checkpoint_reader(str(tmp_path))
    spec = {"dtype": "U8", "shape": [1], "format": "fp8-block128-ue8m0", "checkpoint_dtype": "F32"}
    with pytest.raises(ValueError, match="not exact positive finite UE8M0"):
        publication.read_canonical_tensor(reader, "scale", spec)


def _admission_args(tmp_path, **overrides):
    from argparse import Namespace

    return Namespace(
        **(
            {
                "update_weight_transfer_mode": "custom",
                "update_weight_delta_encoding": "xor",
                "colocate": False,
                "offload_rollout": None,
                "ft_components": [],
                "train_backend": "megatron",
                "megatron_to_hf_mode": "raw",
                "lora_rank": 0,
                "prefill_num_servers": None,
                "pause_generation_mode": "retract",
                "check_weight_update_equal": False,
                "update_weight_disk_dir": str(tmp_path / "updates"),
                "hf_checkpoint": str(tmp_path),
                "mtp_num_layers": None,
                "sglang_load_format": "auto",
                "sglang_speculative_draft_load_format": None,
            }
            | overrides
        )
    )


@pytest.mark.parametrize(
    "field",
    [
        "sglang_load_format",
        "sglang_speculative_draft_load_format",
    ],
)
def test_dummy_target_or_draft_cannot_establish_delta_baseline(tmp_path, field):
    from miles_gpu_delta.utils.admission import validate_gpu_delta_args

    with pytest.raises(ValueError, match="checkpoint|safetensors"):
        validate_gpu_delta_args(_admission_args(tmp_path, **{field: "dummy"}))


@pytest.mark.parametrize("mode,admitted", [("retract", True), ("in_place", True), ("abort", False)])
def test_receiver_pause_modes_are_admitted_and_abort_is_rejected(tmp_path, mode, admitted):
    from contextlib import nullcontext

    from miles_gpu_delta.utils.admission import validate_gpu_delta_args

    with nullcontext() if admitted else pytest.raises(AssertionError, match="retract or in_place"):
        validate_gpu_delta_args(_admission_args(tmp_path, pause_generation_mode=mode))


def test_unsupported_launch_configuration_fails_before_startup(tmp_path, monkeypatch):
    from miles_gpu_delta.utils.admission import validate_gpu_delta_args

    with pytest.raises(AssertionError, match="sender baseline loss"):
        validate_gpu_delta_args(_admission_args(tmp_path, ft_components=["train"]))
    with pytest.raises(AssertionError, match="static receiver MTP"):
        validate_gpu_delta_args(_admission_args(tmp_path, mtp_num_layers=1))
    with pytest.raises(AssertionError, match="resident original rollout weight"):
        validate_gpu_delta_args(_admission_args(tmp_path, offload_rollout=True))
    monkeypatch.setenv("GPU_DELTA_SKIP_PAYLOAD_HASH", "yes")
    with pytest.raises(ValueError, match="SKIP_PAYLOAD_HASH"):
        validate_gpu_delta_args(_admission_args(tmp_path))
    monkeypatch.setenv("GPU_DELTA_SKIP_PAYLOAD_HASH", "1")
    monkeypatch.setenv("GPU_DELTA_KEEP_HF_BASE", "no")
    with pytest.raises(ValueError, match="KEEP_HF_BASE"):
        validate_gpu_delta_args(_admission_args(tmp_path))
    monkeypatch.delenv("GPU_DELTA_KEEP_HF_BASE", raising=False)
    assert publication.configured_keep_hf_base() is None
    for env_val, expected in (("auto", None), ("0", False), ("1", True)):
        monkeypatch.setenv("GPU_DELTA_KEEP_HF_BASE", env_val)
        assert publication.configured_keep_hf_base() is expected
        validate_gpu_delta_args(_admission_args(tmp_path))
    monkeypatch.setenv("GPU_DELTA_KEEP_HF_BASE", "0")
    for variable in ("GPU_DELTA_CODEC", "GPU_DELTA_INITIAL_SYNC_CODEC"):
        monkeypatch.setenv(variable, "unknown-codec")
        with pytest.raises(ValueError, match=variable):
            validate_gpu_delta_args(_admission_args(tmp_path))
        monkeypatch.delenv(variable)
    for bad in ("0", "-1", str((4 << 20) + 1), "abc"):
        monkeypatch.setenv("GPU_DELTA_FRAME_BYTES", bad)
        with pytest.raises(ValueError, match="frame_bytes|GPU_DELTA_FRAME_BYTES"):
            validate_gpu_delta_args(_admission_args(tmp_path))


def test_block32_rejects_ue8m0_nan_scales_while_preserving_i8_0xff_bytes(tmp_path):
    """0xff must be rejected on block-32 UE8M0 scales, while packed I8 0xff (-1) bytes stay intact."""
    dense, expert = "layers.0.attn.wq_a", "layers.0.ffn.experts.0.w1"
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["DeepseekV41ForCausalLM"],
                "num_hidden_layers": 1,
                "quantization_config": {"quant_method": "fp8", "weight_block_size": [32, 32], "scale_fmt": "ue8m0"},
            }
        )
    )
    nan_scale = torch.tensor([[127, 255]], dtype=torch.uint8).view(torch.float8_e8m0fnu)
    all_ff_i8 = torch.full((4, 32), -1, dtype=torch.int8)
    save_file(
        {
            dense + ".weight": torch.zeros((32, 64), dtype=torch.float8_e4m3fn),
            dense + ".scale": nan_scale,
            expert + ".weight": all_ff_i8,
            expert + ".scale": torch.full((4, 1), 255, dtype=torch.uint8).view(torch.float8_e8m0fnu),
        },
        tmp_path / "model.safetensors",
    )
    by_name = {spec["name"]: spec for spec in publication.read_checkpoint_plan(tmp_path)}
    reader = publication.make_checkpoint_reader(str(tmp_path))
    with pytest.raises(ValueError, match="UE8M0 NaN"):
        publication.read_canonical_tensor(reader, dense + ".scale", by_name[dense + ".scale"])
    with pytest.raises(ValueError, match="UE8M0 NaN"):
        publication.read_canonical_tensor(reader, expert + ".scale", by_name[expert + ".scale"])
    raw_i8 = publication.read_canonical_tensor(reader, expert + ".weight", by_name[expert + ".weight"])
    assert raw_i8.dtype == np.uint8 and np.all(raw_i8 == 0xFF)
