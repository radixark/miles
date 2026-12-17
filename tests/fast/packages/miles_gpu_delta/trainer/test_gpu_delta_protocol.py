"""Baseline ownership, publication commits, checkpoint reuse and recovery lifecycle."""

import asyncio
import json
import shutil
import threading
import time
from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import safetensors.numpy
import torch

from miles_gpu_delta.trainer import protocol as gpu_delta
from miles_gpu_delta.utils import encoder as gpu_delta_encoder
from miles_gpu_delta.utils import publication as gpu_delta_publication
from miles.utils.hf_utils.config import HF_EXPORT_COMPLETE_MARKER

_PARALLEL_STATE = SimpleNamespace(is_metrics_rank=True)


class _Engine:
    def __init__(self, protocol, events, index, fail=False):
        self.protocol, self.events, self.index, self.fail = protocol, events, index, fail
        self.version = "default"
        self.delta_version = 0
        self.stream_id = None

    async def _make_request(self, endpoint, payload):
        # The GPU-delta controls post through the engine client's request helper.
        return await getattr(self, endpoint)(**payload)

    async def get_gpu_delta_info(self, engine_id):
        return {
            "success": True,
            "participants": [
                {
                    "identity": {"engine_id": engine_id, "rank_id": str(self.index), "host_cache_id": engine_id},
                    "state": "IDLE" if self.delta_version == 0 else "RESUMED",
                    "version": self.delta_version,
                    "stream_id": self.stream_id,
                    "plan_digest": self.protocol._plan_digest,
                }
            ],
        }

    async def update_weight_version(self, weight_version):
        assert self.protocol._baseline_captured
        np.testing.assert_array_equal(self.protocol._snapshot["w"], [1, 2, 3, 4])
        await asyncio.sleep(0.01 if self.index else 0)
        self.events.append(self.index)
        if self.fail:
            raise RuntimeError("engine rejected base declaration")
        self.version = weight_version
        return {"success": True, "new_version": weight_version}


def _setup(tmp_path, fail=False, eval_models=()):
    safetensors.numpy.save_file({"w": np.array([1, 2, 3, 4], dtype=np.uint8)}, tmp_path / "model.safetensors")
    (tmp_path / "config.json").write_text('{"architectures": ["DeepseekV3ForCausalLM"], "num_hidden_layers": 1}')
    protocol = gpu_delta.UpdateWeightFromGpuDelta(
        Namespace(
            hf_checkpoint=str(tmp_path),
            run_uuid="run",
            update_weight_transfer_mode="custom",
            sglang=SimpleNamespace(models=list(eval_models)),
            update_weight_disk_dir=str(tmp_path / "delta"),
            custom_update_weight_post_write_path=None,
            update_weight_buffer_size=5,
            update_weight_engine_request_timeout=1,
            ft_components=[],
            pause_generation_mode="retract",
        )
    )
    protocol.get_export_plan()  # Read locally before any engine exists.
    protocol.is_sender = True
    protocol._receivers = gpu_delta.gpu_delta_session.EngineIdentities((), ())
    events = []
    protocol.rollout_engines = [_Engine(protocol, events, 0, fail), _Engine(protocol, events, 1)]
    protocol._engine_cell_ids = ("cell-0", "cell-1")
    protocol.cell_updaters_of_cell_id = gpu_delta.create_rollout_cell_updaters(
        protocol.args, protocol.rollout_engines, ["cell-0", "cell-1"]
    )
    return protocol, events


@pytest.fixture
def single_rank(monkeypatch):
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)
    empty = torch.empty
    monkeypatch.setattr(torch, "empty", lambda *args, **kwargs: empty(*args, **(kwargs | {"pin_memory": False})))
    with (
        patch.object(gpu_delta, "_gather_all", side_effect=lambda value: [value]),
        patch.object(gpu_delta, "get_gloo_group", return_value=None),
        patch.object(gpu_delta.dist, "get_rank", return_value=0),
        patch.object(gpu_delta.dist, "broadcast_object_list"),
    ):
        yield


def _buckets(materialize):
    assert materialize
    # The baseline must use the startup checkpoint, not this exported value.
    yield [("w", torch.tensor([5, 6, 7, 8], dtype=torch.uint8))]


def test_export_bucket_stages_after_all_conversions_with_one_stream_dependency(monkeypatch):
    protocol = gpu_delta.UpdateWeightFromGpuDelta(Namespace(custom_update_weight_post_write_path=None))
    bucket = [
        (name, torch.arange(6, dtype=torch.float32).reshape(2, 3) + index) for index, name in enumerate(("a", "b"))
    ]
    protocol._snapshot = {name: torch.zeros(tensor.nbytes, dtype=torch.uint8) for name, tensor in bucket}
    protocol._next_snapshot = {name: torch.empty_like(value) for name, value in protocol._snapshot.items()}
    protocol._seen = set()
    events, caller_stream = [], object()
    staging_active = False
    protocol._staging_stream = Mock()
    protocol._staging_stream.wait_stream.side_effect = lambda stream: events.append(("wait", stream))
    protocol._match_layout = lambda name, tensor: (events.append(("convert", name)), tensor)[1]

    @contextmanager
    def staging(stream):
        nonlocal staging_active
        assert stream is protocol._staging_stream
        staging_active = True
        yield
        staging_active = False

    copy = torch.Tensor.copy_

    def record_copy(destination, source, non_blocking):
        assert non_blocking and staging_active and ("wait", caller_stream) in events
        events.append(("copy", source.data_ptr()))
        return copy(destination, source)

    monkeypatch.setattr(torch.cuda, "current_stream", lambda: caller_stream)
    monkeypatch.setattr(torch.cuda, "stream", staging)
    monkeypatch.setattr(torch.Tensor, "copy_", record_copy)
    monkeypatch.setattr(
        torch.Tensor, "record_stream", lambda tensor, stream: events.append(("lease", tensor.data_ptr(), stream))
    )
    protocol.send_bucket(bucket)
    assert protocol._error is None
    protocol._staging_stream.wait_stream.assert_called_once_with(caller_stream)
    wait_index = events.index(("wait", caller_stream))
    assert {event[1] for event in events if event[0] == "convert"} == {"a", "b"}
    assert all(index < wait_index for index, event in enumerate(events) if event[0] == "convert")
    copied = [event[1] for event in events if event[0] == "copy"]
    leased = [event[1] for event in events if event[0] == "lease" and event[2] is protocol._staging_stream]
    assert sorted(copied) == sorted(leased) == sorted(tensor.data_ptr() for _, tensor in bucket)
    for name, tensor in bucket:
        assert torch.equal(protocol._next_snapshot[name], tensor.reshape(-1).view(torch.uint8))
        assert not torch.count_nonzero(protocol._snapshot[name])


def test_partial_version_acknowledgement_fails_before_rollout_without_replay(tmp_path, single_rank):
    protocol, events = _setup(tmp_path, fail=True)
    with pytest.raises(RuntimeError, match="engine rejected base declaration"):
        protocol.begin_sync(1, _buckets)
    assert sorted(events) == [0, 1]  # all submitted RPCs settled before broadcasting failure
    assert protocol._baseline_captured and protocol._uncommitted
    with pytest.raises(RuntimeError, match="automatic replay is forbidden"):
        protocol.begin_sync(1, _buckets)
    assert len(events) == 2


@pytest.mark.parametrize("dtype, shape", [("F32", [4]), ("U8", [2, 2])])
def test_checkpoint_reader_rejects_different_canonical_layout_before_rollout(tmp_path, single_rank, dtype, shape):
    protocol, events = _setup(tmp_path)
    protocol._plan["w"].update(dtype=dtype, shape=shape)
    tensor = torch.zeros(shape, dtype=torch.float32 if dtype == "F32" else torch.uint8)
    with pytest.raises(RuntimeError, match="Checkpoint tensor metadata changed: w"):
        protocol.begin_sync(1, lambda materialize: [[("w", tensor)]])
    assert not protocol._baseline_captured and not events


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_v41_fp32_trainer_gain_follows_hf_checkpoint_dtype(tmp_path, dtype):
    from safetensors.torch import save_file

    name = "layers.0.engram.q_weight"
    exported = torch.tensor([[1.003, 1.008]], dtype=torch.float32)
    save_file({name: torch.ones_like(exported, dtype=dtype)}, tmp_path / "model.safetensors")
    config = {"architectures": ["DeepseekV41ForCausalLM"], "text_config": {"num_hidden_layers": 1}}
    (tmp_path / "config.json").write_text(json.dumps(config))
    protocol = gpu_delta.UpdateWeightFromGpuDelta(
        Namespace(hf_checkpoint=tmp_path, custom_update_weight_post_write_path=None)
    )
    protocol.get_export_plan()
    canonical = protocol._match_layout(name, exported)
    assert torch.equal(canonical.view(torch.uint8), exported.to(dtype).view(torch.uint8))


def test_kimi_k3_narrowed_a_log_preserves_hf_tail_and_checkpoint_restore(tmp_path, single_rank, monkeypatch):
    from safetensors.torch import save_file

    name = "language_model.model.layers.0.self_attn.A_log"
    hf_tensor = torch.tensor([1.0, 2.0, 3.0, 4.0, 99.5, -7.25], dtype=torch.float32)
    save_file({name: hf_tensor}, tmp_path / "model.safetensors")
    config = {
        "architectures": ["KimiK3ForConditionalGeneration"],
        "text_config": {"num_hidden_layers": 1, "linear_attn_config": {"num_heads": 4, "head_dim": 6}},
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "current_stream", Mock)
    monkeypatch.setattr(torch.cuda, "Stream", Mock)
    monkeypatch.setattr(torch.cuda, "Event", Mock)
    monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda *a: None)
    monkeypatch.setattr(gpu_delta, "get_data_replica_rank_and_size", lambda *a: (0, 1))
    monkeypatch.setattr(gpu_delta.dist, "get_world_size", lambda: 1)
    monkeypatch.setattr(gpu_delta.dist, "gather_object", lambda shard, shards, **kw: shards.__setitem__(0, shard))
    monkeypatch.setattr(
        gpu_delta_encoder,
        "GpuBatchEncoder",
        lambda device, codec, frame_bytes: Mock(
            codec=codec,
            frame_bytes=frame_bytes,
            finalization_metrics={},
            finish_device=Mock(return_value=[]),
            take_last_slab=Mock(return_value=None),
        ),
    )

    def make_protocol():
        protocol = gpu_delta.UpdateWeightFromGpuDelta(
            Namespace(
                hf_checkpoint=str(tmp_path),
                run_uuid="run",
                update_weight_transfer_mode="custom",
                sglang=SimpleNamespace(models=[]),
                update_weight_disk_dir=str(tmp_path / "delta"),
                custom_update_weight_post_write_path=None,
                update_weight_buffer_size=64,
                update_weight_engine_request_timeout=1,
                ft_components=[],
                pause_generation_mode="retract",
            )
        )
        protocol.is_sender = True
        protocol.initialize_export(None, gpu_delta.UpdateWeightFromGpuDelta.required_placement)
        return protocol

    updated_heads = torch.tensor([10.0, 20.0, 30.0, 40.0], dtype=torch.float32)

    def updated_buckets(materialize):
        assert materialize
        yield [(name, updated_heads)]

    original = make_protocol()
    checkpoint = tmp_path / "iter_0000001"
    original.prepare_checkpoint(checkpoint, 1, 1, updated_buckets)
    original.finalize_checkpoint()
    # The active heads carry the update while the unused HF tail [4:6] stays bit-exact zero-delta.
    expected = torch.cat((updated_heads, hf_tensor[4:]), dim=0).view(torch.uint8)
    assert torch.equal(original._next_snapshot[name], expected)
    assert original._host_tail_bytes == hf_tensor.nbytes - updated_heads.nbytes
    xor_bytes = (checkpoint / "gpu_delta/owner-00000.bin").read_bytes()
    assert xor_bytes[updated_heads.nbytes :] == b"\x00" * (hf_tensor.nbytes - updated_heads.nbytes)

    resumed = make_protocol()
    resumed.restore_checkpoint(checkpoint, 1, updated_buckets)
    assert torch.equal(resumed._snapshot[name], expected)


@pytest.mark.parametrize("duplicate_owner", [False, True])
def test_pipeline_stage_inventory_requires_unique_owners_before_baseline_declaration(
    tmp_path, single_rank, monkeypatch, duplicate_owner
):
    protocol, events = _setup(tmp_path)
    peer_name = "w" if duplicate_owner else "stage1.weight"
    protocol._plan["stage1.weight"] = {
        "name": "stage1.weight",
        "dtype": "U8",
        "shape": [4],
        "encoding": "xor_raw_bytes",
    }

    def gather(value):
        if value is None:  # Existing collective error check.
            return [None] * 4
        # Two PP stages, each with one sender and one transport non-sender.
        # The local stage reads the real checkpoint through begin_sync; only
        # the remote inventory exchange is replaced in this CPU test.
        assert value == ["w"]
        return [value, [], [peer_name], []]

    monkeypatch.setattr(gpu_delta, "_gather_all", gather)
    if duplicate_owner:
        with pytest.raises(RuntimeError, match=r"ownership mismatch:.*duplicates=\['w'\]"):
            protocol.begin_sync(1, _buckets)
        assert not events and not protocol._baseline_captured
        assert [engine.version for engine in protocol.rollout_engines] == ["default", "default"]
    else:
        protocol._error, protocol._seen = None, set()
        protocol._capture_baseline(_buckets)
        assert protocol._baseline_captured and not protocol._uncommitted and not events
        assert not protocol._stream_dir.exists()
        assert protocol._raw_names == ("w",) and protocol._gpu_batch_names == ()
        assert set(protocol._snapshot) == {"w"}
        assert [engine.version for engine in protocol.rollout_engines] == ["default", "default"]


@pytest.mark.parametrize("initial_codec,codec", [(None, None), ("snappy-zstd", "lz4")], ids=["defaults", "overrides"])
def test_initial_delta_publishes_loaded_trainer_then_switches_to_cached_update_codec(
    tmp_path, single_rank, monkeypatch, initial_codec, codec
):
    # A trainer-only variable (--train-env-vars) never reaches driver admission: construction rejects it.
    monkeypatch.setenv("GPU_DELTA_SKIP_PAYLOAD_HASH", "yes")
    with pytest.raises(ValueError, match="GPU_DELTA_SKIP_PAYLOAD_HASH must be 0 or 1"):
        _setup(tmp_path)
    monkeypatch.delenv("GPU_DELTA_SKIP_PAYLOAD_HASH")
    if codec is None:
        monkeypatch.delenv("GPU_DELTA_CODEC", raising=False)
        monkeypatch.delenv("GPU_DELTA_INITIAL_SYNC_CODEC", raising=False)
        monkeypatch.delenv("GPU_DELTA_FRAME_BYTES", raising=False)
        initial_codec = codec = "bitcomp-zstd"
        frame_bytes = gpu_delta_publication.FRAME_BYTES
    else:
        frame_bytes = 1 << 16
        monkeypatch.setenv("GPU_DELTA_CODEC", codec)
        monkeypatch.setenv("GPU_DELTA_INITIAL_SYNC_CODEC", initial_codec)
        monkeypatch.setenv("GPU_DELTA_FRAME_BYTES", str(frame_bytes))
    protocol = _ready_protocol(tmp_path, monkeypatch, connect=False)
    events = protocol.rollout_engines[0].events
    monkeypatch.setenv("GPU_DELTA_CODEC", "invalid-after-construction")
    monkeypatch.setenv("GPU_DELTA_INITIAL_SYNC_CODEC", "invalid-after-construction")
    protocol._next_snapshot = {"w": torch.empty(4, dtype=torch.uint8)}
    encoders = {}

    def make_encoder(device, frame_bytes, codec):
        encoder = Mock(codec=codec, frame_bytes=frame_bytes, finalization_metrics={})
        encoder.finish_device.return_value = []  # This fixture contains only a raw vector.
        encoder.take_last_slab.return_value = None
        encoders[codec] = encoder
        return encoder

    encoder_type = Mock(side_effect=make_encoder)
    monkeypatch.setattr(gpu_delta_encoder, "GpuBatchEncoder", encoder_type)
    read_baseline = Mock(wraps=gpu_delta_publication.make_checkpoint_reader(str(tmp_path)))
    monkeypatch.setattr(gpu_delta_publication, "make_checkpoint_reader", lambda _: read_baseline)

    protocol.connect(protocol.rollout_engines, None, [0, 1], ["cell-0", "cell-1"], _PARALLEL_STATE, None, None)
    assert set(protocol.cell_updaters_of_cell_id) == {"cell-0", "cell-1"}
    assert all(not updater.is_errored for updater in protocol.cell_updaters_of_cell_id.values())
    assert set(encoders) == {initial_codec}
    assert all(encoder.frame_bytes == frame_bytes for encoder in encoders.values())
    assert protocol.begin_sync(17, _buckets) is True
    assert sorted(events) == [0, 1]
    assert not protocol._seen  # Baseline export does not consume this update's inventory.
    previous = [1, 2, 3, 4]
    # Model versions may repeat, jump or rewind; transport versions cannot.
    for version, (expected_codec, model_version) in enumerate(
        zip((initial_codec, codec, codec, codec), (17, 17, 99, 3), strict=True), 1
    ):
        if version > 1:
            assert protocol.begin_sync(model_version, _buckets) is True
        assert protocol._gpu_encoder is encoders[expected_codec]
        current = [4 * version + n for n in range(1, 5)]
        protocol.send_bucket([("w", torch.tensor(current, dtype=torch.uint8))])
        protocol.after_base_weights()
        publication = protocol._publish()
        assert protocol.codec == publication["codec"] == expected_codec
        assert publication["frame_bytes"] == frame_bytes
        assert publication["plan_digest"] == protocol._plan_digest
        assert publication["base_version"] == version - 1 and publication["target_version"] == version
        producer = publication["producer_metrics"][0]
        assert producer["encoded_hash_write_s"] == protocol._writer.payload_metrics["matrix_hash_write_s"]
        assert publication["summary_counts"]["raw_bytes"] == publication["summary_counts"]["wire_bytes"] == 4
        assert publication["summary_counts"]["matrix_inner_arena_bytes"] == 0
        assert publication["summary_counts"]["matrix_payload_bytes"] == 0
        assert (protocol._version_dir / "owner-00000.bin").read_bytes() == bytes(
            old ^ new for old, new in zip(previous, current, strict=True)
        )
        np.testing.assert_array_equal(protocol._snapshot["w"], previous)
        protocol._commit_baseline()
        np.testing.assert_array_equal(protocol._snapshot["w"], current)
        previous = current
    assert encoder_type.call_count == len({initial_codec, codec})
    assert set(encoders) == {initial_codec, codec}
    read_baseline.assert_called_once_with("w", expected_dtype="U8", expected_shape=[4])


def _encoded_batch(tensors):
    return [
        (
            [],
            [],
            current.numel(),
            {
                "encode_wall_s": 0.01,
                "baseline_h2d_bytes": previous.numel(),
                "current_h2d_bytes": current.numel(),
                "baseline_d2h_bytes": 0,
                "encoded_d2h_bytes": 5,
            },
        )
        for previous, current in tensors
    ]


def _gpu_pending(monkeypatch, fail_batch=None):
    """Real worker threads with CPU copies; native tests cover CUDA ordering."""
    protocol = gpu_delta.UpdateWeightFromGpuDelta(
        Namespace(
            update_weight_buffer_size=5,
            custom_update_weight_post_write_path=None,
            ft_components=[],
            update_weight_engine_request_timeout=1,
        )
    )
    # Baseline callback order intentionally differs from lexical order.
    sizes = {"d": 1, "b": 3, "c": 7, "a": 2}
    protocol._snapshot = {name: torch.zeros(size, dtype=torch.uint8) for name, size in sizes.items()}
    protocol._next_snapshot = {name: torch.empty(size, dtype=torch.uint8) for name, size in sizes.items()}
    protocol._plan = {name: {"dtype": "U8", "shape": [size], "encoding": "xor_bytes"} for name, size in sizes.items()}
    protocol._uncommitted = True
    protocol._stream_id = "stream"
    protocol._plan_digest = "plan"
    protocol._receivers = gpu_delta.gpu_delta_session.EngineIdentities((), ())
    protocol._engine_cell_ids = ()
    protocol.cell_updaters_of_cell_id = {}
    protocol._staging_stream = Mock()
    protocol._started = time.monotonic()
    protocol._match_layout = lambda name, tensor: tensor
    events = []
    worker_ready = threading.local()

    class Ready:
        def record(self, stream):
            assert stream is protocol._staging_stream
            self.recorded = True
            events.append("record")

        def synchronize(self):
            assert self.recorded
            events.append("drain")

    def wait_event(ready):
        assert ready.recorded
        worker_ready.value = True
        events.append("wait-event")

    def encode(tensors):
        assert worker_ready.value
        assert not any(isinstance(event, tuple) and event[0] == "write" for event in events)
        events.append(("encode", [current.numel() for old, current in tensors]))
        if sum(isinstance(event, tuple) and event[0] == "encode" for event in events) == fail_batch:
            raise RuntimeError("decoder-independent producer failure")
        for old, current in tensors:
            assert torch.equal(old, torch.zeros_like(old))
            assert torch.equal(current, torch.full_like(current, 7))
        return _encoded_batch(tensors)

    def finish(values, reuse_host_slab):
        assert reuse_host_slab and len(values) == 4
        events.append("finish-all")
        return [(frames, b"outer", {}, changed, metrics) for frames, _, changed, metrics in values]

    protocol._gpu_encoder = Mock(encode_device=Mock(side_effect=encode), finish_device=Mock(side_effect=finish))
    protocol._gpu_encoder.take_last_slab.return_value = None
    protocol._gpu_encoder.stream.wait_event.side_effect = wait_event
    protocol._writer = Mock()
    protocol._writer.payload_metrics = {"matrix_hash_write_s": 0.03}
    protocol._writer.add_encoded_tensor.side_effect = lambda name, *args, **kwargs: events.append(("write", name))
    monkeypatch.setattr(torch.cuda, "Event", Ready)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: Mock())
    monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda *args: None)
    protocol._prepare_gpu_schedule()
    _start_update(protocol)
    return protocol, events


def _start_update(protocol):
    writer = protocol._writer
    protocol._reset_sync()
    protocol._writer = writer
    protocol._target_version = protocol._publication_version + 1
    protocol._encoder_pool = ThreadPoolExecutor(max_workers=1)


def _export(protocol, names=None, value=7):
    for name in protocol._snapshot if names is None else names:
        protocol.send_bucket([(name, torch.full_like(protocol._snapshot[name], value))])


def test_ready_batches_overlap_export_without_waiting_for_earlier_incomplete_batch(monkeypatch, single_rank):
    protocol, events = _gpu_pending(monkeypatch)
    assert protocol._gpu_batch_names == (("d", "b"), ("c",), ("a",))
    encoding_started, later_exported = threading.Event(), threading.Event()
    encode = protocol._gpu_encoder.encode_device.side_effect
    caller = threading.get_ident()
    inputs = []
    exported = {name: torch.full_like(value, 7) for name, value in protocol._snapshot.items()}

    def encode_while_exporting(tensors):
        assert threading.get_ident() != caller
        inputs.extend(current for _, current in tensors)
        encoding_started.set()
        assert later_exported.wait(2)
        return encode(tensors)

    protocol._gpu_encoder.encode_device.side_effect = encode_while_exporting
    for name in ("d", "c"):
        protocol.send_bucket([(name, exported[name])])
    assert encoding_started.wait(2)  # c is ready; incomplete d+b must not block it.
    assert protocol._seen != protocol._snapshot.keys()
    for name in ("b", "a"):
        protocol.send_bucket([(name, exported[name])])
    later_exported.set()
    protocol.after_base_weights()
    assert protocol._encode_wall_s == sum([0.01] * 4)
    assert protocol._encoded_transfer_bytes == {
        "baseline_h2d_bytes": 13,
        "current_h2d_bytes": 13,
        "baseline_d2h_bytes": 0,
        "encoded_d2h_bytes": 20,
    }
    assert [event for event in events if isinstance(event, tuple) and event[0] == "encode"] == [
        ("encode", [7]),
        ("encode", [1, 3]),
        ("encode", [2]),
    ]
    assert events.index("finish-all") < next(
        i for i, event in enumerate(events) if isinstance(event, tuple) and event[0] == "write"
    )
    assert protocol._gpu_batch_count == 3 and not protocol._encoding_jobs
    assert all(torch.count_nonzero(value) == 0 for value in protocol._snapshot.values())
    # The immediately ready batch reuses its current export allocation. Batches
    # queued while it runs use snapshots, without retaining more GPU exports.
    assert inputs[0].data_ptr() == exported["c"].data_ptr()
    assert [value.data_ptr() for value in inputs[1:]] == [
        protocol._next_snapshot[name].data_ptr() for name in ("d", "b", "a")
    ]


@pytest.mark.parametrize("fail_raw", [False, True])
def test_raw_cpu_write_bypasses_gpu_batches_and_overlaps_compression(monkeypatch, single_rank, fail_raw):
    protocol, events = _gpu_pending(monkeypatch)
    protocol._plan["scale"] = {"dtype": "F32", "shape": [], "encoding": "xor_raw_bytes"}
    protocol._snapshot["scale"] = torch.zeros(4, dtype=torch.uint8)
    protocol._next_snapshot["scale"] = torch.empty(4, dtype=torch.uint8)
    protocol._prepare_gpu_schedule()
    raw_started, encoding_started = threading.Event(), threading.Event()
    encode = protocol._gpu_encoder.encode_device.side_effect

    def encode_after_raw_started(tensors):
        encoding_started.set()
        assert raw_started.wait(2), "Raw work did not overlap GPU batches"
        return encode(tensors)

    def raw(name, mask, spec):
        assert "drain" in events
        assert name == "scale" and spec["shape"] == []
        np.testing.assert_array_equal(mask, 1)
        raw_started.set()
        assert encoding_started.wait(2), "Raw work serialized the first GPU batch"
        if fail_raw:
            raise OSError("raw owner write failed")
        events.append(("raw", name))

    protocol._gpu_encoder.encode_device.side_effect = encode_after_raw_started
    protocol._writer.add_raw_xor_tensor.side_effect = raw
    _export(protocol, ["d", "b", "c", "a"])
    _export(protocol, ["scale"], value=1)
    assert protocol._raw_names == ("scale",)
    if fail_raw:
        with pytest.raises(RuntimeError, match="raw owner write failed"):
            protocol.after_base_weights()
        protocol._writer.close.assert_called_once()
        assert protocol._uncommitted
    else:
        protocol.after_base_weights()
        assert ("raw", "scale") in events and protocol._raw_cpu_write_s > 0
        protocol._writer.close.assert_not_called()
    assert protocol._gpu_batch_count == 3
    assert not any(call.args[0] == "scale" for call in protocol._writer.add_encoded_tensor.call_args_list)
    assert torch.count_nonzero(protocol._snapshot["scale"]) == 0


def test_cached_gpu_schedule_uses_current_buffers_after_commit(monkeypatch, single_rank):
    protocol, _ = _gpu_pending(monkeypatch)
    schedule = protocol._gpu_batch_names
    _export(protocol)
    protocol.after_base_weights()
    protocol._commit_baseline()
    _start_update(protocol)

    def encode(tensors):
        for previous, current in tensors:
            assert torch.all(previous == 7) and torch.all(current == 13)
        return _encoded_batch(tensors)

    protocol._gpu_encoder.encode_device.side_effect = encode
    protocol._prepare_gpu_schedule = Mock(side_effect=AssertionError("Update rebuilt immutable owner schedule"))
    _export(protocol, value=13)
    protocol.after_base_weights()
    assert protocol._gpu_batch_names is schedule
    protocol._prepare_gpu_schedule.assert_not_called()


@pytest.mark.parametrize("fail_batch,omit", [(2, None), (None, "c")])
def test_bulk_failure_retains_old_baseline_and_drains_before_closing(monkeypatch, single_rank, fail_batch, omit):
    protocol, events = _gpu_pending(monkeypatch, fail_batch=fail_batch)
    if fail_batch:
        protocol._gpu_encoder.stream.synchronize.side_effect = RuntimeError("deferred stream failure")
    _export(protocol, [name for name in protocol._snapshot if name != omit])
    jobs = [job for _, job in protocol._encoding_jobs]
    with pytest.raises(RuntimeError, match="GPU-delta encoding failed"):
        protocol.after_base_weights()
    assert "drain" in events
    protocol._gpu_encoder.stream.synchronize.assert_called_once()
    assert not protocol._encoding_jobs and all(job.done() for job in jobs)
    protocol._writer.add_encoded_tensor.assert_not_called()
    protocol._writer.close.assert_called_once()
    assert all(torch.count_nonzero(value) == 0 for value in protocol._snapshot.values())
    assert protocol._uncommitted
    with pytest.raises(RuntimeError, match="automatic replay"):
        protocol.begin_sync(2, None)


def _ready_protocol(tmp_path, monkeypatch, receiver_version=0, connect=True, eval_models=()):
    protocol, _ = _setup(tmp_path, eval_models=eval_models)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "current_stream", Mock)
    monkeypatch.setattr(torch.cuda, "Stream", Mock)
    monkeypatch.setattr(torch.cuda, "Event", Mock)
    monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda *a: None)
    monkeypatch.setattr(gpu_delta, "get_data_replica_rank_and_size", lambda *a: (0, 1))
    monkeypatch.setattr(gpu_delta.dist, "get_world_size", lambda: 1)
    monkeypatch.setattr(gpu_delta.dist, "gather_object", lambda shard, shards, **kw: shards.__setitem__(0, shard))
    monkeypatch.setattr(gpu_delta.gpu_delta_metrics, "activation_metrics", lambda result: {})

    def encoder(device, codec, frame_bytes):
        instance = Mock(codec=codec, frame_bytes=frame_bytes, finalization_metrics={})
        instance.finish_device.return_value = []
        instance.take_last_slab.return_value = None
        return instance

    monkeypatch.setattr(gpu_delta_encoder, "GpuBatchEncoder", encoder)
    if not connect:
        return protocol
    for client in protocol.rollout_engines:
        client.delta_version = receiver_version
    protocol.connect(protocol.rollout_engines, [1, 1], [0, 1], ["cell-0", "cell-1"], _PARALLEL_STATE, None, None)
    protocol._error, protocol._seen = None, set()
    protocol._capture_baseline(_buckets)
    return protocol


def _activation_result(cohort):
    return {
        "resumed_receipts": [{}] if cohort.engine_ids else [],
        "failed_engines": {},
        "succeeded_engine_ids": list(cohort.engine_ids),
    }


@pytest.mark.parametrize(
    "failure", ["transport", "fresh-version", "fresh-state", "committed-version", "committed-state", "fresh-base"]
)
def test_failed_receiver_description_keeps_healthy_cohort_and_failed_cell(tmp_path, single_rank, monkeypatch, failure):
    protocol, _ = _setup(tmp_path)
    protocol.args.ft_components = ["rollout", "weight_update"]
    monkeypatch.setattr(protocol, "_encoder", lambda codec: None)
    monkeypatch.setattr(gpu_delta, "get_data_replica_rank_and_size", lambda *a: (0, 1))
    committed = failure.startswith("committed")
    if committed:
        protocol.connect(protocol.rollout_engines, [1, 1], [0, 1], ["cell-0", "cell-1"], _PARALLEL_STATE, None, None)
        protocol._committed_incarnations = protocol._incarnations()
        protocol._base_stream_id = "old-stream"
        protocol._publication_version = 3
        for client in protocol.rollout_engines:
            client.delta_version = 3
            client.stream_id = "old-stream"
    describe = _Engine.get_gpu_delta_info
    calls = []

    async def describe_once(self, engine_id):
        calls.append(engine_id)
        if self.index == 1 and failure == "transport":
            raise RuntimeError("receiver exited before discovery")
        result = await describe(self, engine_id)
        if self.index == 1:
            if failure == "fresh-base":
                result["participants"][0]["plan_digest"] = "different-HF-bytes"
            elif failure.endswith("version"):
                result["participants"][0]["version"] = 2
            else:
                result["participants"][0]["state"] = "APPLYING"
        return result

    monkeypatch.setattr(_Engine, "get_gpu_delta_info", describe_once)
    original_clients = list(protocol.rollout_engines)
    protocol.connect(original_clients, [1, 1], [0, 1], ["cell-0", "cell-1"], _PARALLEL_STATE, None, None)
    assert sorted(calls) == ["engine-00000", "engine-00001"]
    assert protocol.rollout_engines == original_clients[:1]
    assert protocol._engine_cell_ids == ("cell-0",)
    assert protocol._receivers.engine_ids == ("engine-00000",)
    assert set(protocol.cell_updaters_of_cell_id) == {"cell-0", "cell-1"}
    assert not protocol.cell_updaters_of_cell_id["cell-0"].is_errored
    assert protocol.cell_updaters_of_cell_id["cell-1"].is_errored
    assert protocol._publication_version == (3 if committed else 0)


def test_sender_baseline_loss_never_relabels_existing_receiver_weights(tmp_path, single_rank, monkeypatch):
    async def unexpected_declaration(self, weight_version):
        pytest.fail("A sender without its rolling baseline must not declare existing weights as version zero")

    monkeypatch.setattr(_Engine, "update_weight_version", unexpected_declaration)
    with pytest.raises(RuntimeError, match="immutable HF base"):
        _ready_protocol(tmp_path, monkeypatch, receiver_version=4).begin_sync(1, _buckets)


def test_disk_resume_branches_from_exact_saved_bytes_and_keeps_fresh_receivers(tmp_path, single_rank, monkeypatch):
    original = _ready_protocol(tmp_path, monkeypatch)
    checkpoint = tmp_path / "iter_0000007"
    original.prepare_checkpoint(checkpoint, 7, 17, _buckets)
    original.finalize_checkpoint()
    saved = json.loads((checkpoint / "gpu_delta/READY.json").read_text())
    original.begin_sync(17, _buckets, rollout_id=7)
    original.after_base_weights()
    original._commit_baseline()
    # Saving the same step after activation records its committed coordinate, not the next version.
    original.prepare_checkpoint(checkpoint, 7, 17, _buckets)
    original.finalize_checkpoint()
    assert (
        json.loads((checkpoint / "gpu_delta/READY.json").read_text())["target_version"] == saved["target_version"] == 1
    )

    resumed = _ready_protocol(tmp_path, monkeypatch, connect=False)
    # A local expert owner can restore through a direct callback on a non-sender.
    resumed.is_sender = False

    def local_export(materialize):
        assert not materialize
        resumed.send_bucket(next(_buckets(True)))
        return ()

    resumed.restore_checkpoint(checkpoint, 7, local_export)
    assert resumed._base_stream_id == saved["stream_id"] != resumed._stream_id
    first, fresh = resumed.rollout_engines
    first.stream_id, first.delta_version = saved["stream_id"], 1
    resumed.connect([first, fresh], [1, 1], [0, 1], ["cell-0", "cell-1"], _PARALLEL_STATE, None, None)
    publications = {}

    async def activate(_clients, cohort, publication, **options):
        for engine_id in cohort.engine_ids:
            publications[engine_id] = publication
        return _activation_result(cohort)

    monkeypatch.setattr(gpu_delta.gpu_delta_session, "activate_publication", activate)
    resumed.begin_sync(18, _buckets, rollout_id=8)
    target = [9, 10, 11, 12]
    resumed.send_bucket([("w", torch.tensor(target, dtype=torch.uint8))])
    resumed.after_base_weights()
    resumed.finalize(18)
    for engine_id, old_bytes, parent, version in [
        ("engine-00000", [5, 6, 7, 8], saved["stream_id"], 1),
        ("engine-00001", [1, 2, 3, 4], None, 0),
    ]:
        desc = publications[engine_id]
        assert (desc["base_stream_id"], desc["base_version"]) == (parent, version)
        assert (desc["stream_id"], desc["target_version"]) == (resumed._stream_id, 2)
        xor = (Path(desc["manifest_path"]).parent / "owner-00000.bin").read_bytes()
        assert [a ^ b for a, b in zip(old_bytes, xor, strict=True)] == target

    # The old launch could also have reached v2; the matching integer gives it no claim on this fork.
    first.stream_id, first.delta_version = saved["stream_id"], 2
    with pytest.raises(RuntimeError, match="replacement required"):
        resumed._describe(["engine-00000", "engine-00001"])


def test_only_selected_restored_cell_publishes_eval_stream(tmp_path, single_rank, monkeypatch):
    models = [SimpleNamespace(name="eval")]
    original = _ready_protocol(tmp_path, monkeypatch, connect=False, eval_models=models)
    original.initialize_export(None, gpu_delta.UpdateWeightFromGpuDelta.required_placement)
    checkpoint = tmp_path / "iter_0000007"
    original.prepare_checkpoint(checkpoint, 7, 17, _buckets)
    original.finalize_checkpoint()
    first, standby = [_ready_protocol(tmp_path, monkeypatch, connect=False, eval_models=models) for _ in range(2)]
    first.restore_checkpoint(checkpoint, 7, _buckets, publish_eval_stream=True)
    standby.restore_checkpoint(checkpoint, 7, _buckets, publish_eval_stream=False)
    record = tmp_path / "delta" / "eval-stream-run" / "STREAM"
    predecessor = {"stream_id": original._stream_id, "target_version": 1, "training_step": 7}
    assert json.loads(record.read_bytes()) == {"stream_id": first._stream_id, "predecessor": predecessor}

    # The controller can select the standby for an eval export before that cell reconnects to rollout.
    standby.initialize_export(None, gpu_delta.UpdateWeightFromGpuDelta.required_placement)
    snapshot = standby.export_snapshot(tmp_path / "eval", 8, 18, _buckets)
    assert json.loads(record.read_bytes()) == {"stream_id": snapshot["stream_id"], "predecessor": predecessor}


def test_checkpoint_ancestry_requires_matching_step_and_reexported_bytes(tmp_path, single_rank, monkeypatch):
    original = _ready_protocol(tmp_path, monkeypatch)
    checkpoint = tmp_path / "iter_0000007"
    original.prepare_checkpoint(checkpoint, 7, 17, _buckets)
    original.finalize_checkpoint()
    resumed = _ready_protocol(tmp_path, monkeypatch, connect=False)
    with pytest.raises(RuntimeError, match="loaded step"):
        resumed.restore_checkpoint(checkpoint, 8, _buckets)
    with pytest.raises(ValueError, match="canonical bytes"):
        resumed.restore_checkpoint(checkpoint, 7, lambda materialize: [[("w", torch.zeros(4, dtype=torch.uint8))]])


def test_failed_activation_keeps_baseline_and_forbids_replay(tmp_path, single_rank, monkeypatch):
    protocol = _ready_protocol(tmp_path, monkeypatch)

    async def activate(*args, **kwargs):
        raise RuntimeError("uncertain receiver resume")

    monkeypatch.setattr(gpu_delta.gpu_delta_session, "activate_publication", activate)
    assert protocol.begin_sync(1, _buckets, rollout_id=0)
    protocol.send_bucket(next(_buckets(True)))
    protocol.after_base_weights()
    old, target = protocol._snapshot, protocol._next_snapshot
    with pytest.raises(RuntimeError, match="uncertain receiver resume"):
        protocol.finalize(1)
    assert protocol._snapshot is old and protocol._next_snapshot is target and protocol._uncommitted
    with pytest.raises(RuntimeError, match="automatic replay is forbidden"):
        protocol.begin_sync(2, _buckets, rollout_id=1)


@pytest.mark.parametrize("site", ["plan", "reused-target"])
def test_rank_local_setup_failure_reaches_every_rank(tmp_path, single_rank, monkeypatch, site):
    protocol = _ready_protocol(tmp_path, monkeypatch)
    if site == "plan":
        # For example, --hf-checkpoint is missing on one trainer node.
        protocol._plan, protocol.args.hf_checkpoint = {}, str(tmp_path / "missing")
        with pytest.raises(RuntimeError, match="canonical plan failed on rank 0: FileNotFoundError"):
            protocol.initialize_export(None, gpu_delta.UpdateWeightFromGpuDelta.required_placement)
    else:
        protocol.prepare_checkpoint(tmp_path / "iter_0000001", 0, 1, _buckets)
        monkeypatch.setattr(protocol, "_enqueue_ready_batches", Mock(side_effect=RuntimeError("enqueue failed")))
        with pytest.raises(RuntimeError, match="publication setup failed on rank 0: RuntimeError: enqueue failed"):
            protocol.begin_sync(1, _buckets, rollout_id=0)


def test_checkpoint_target_reuse_and_healthy_updates_skip_recovery_encoding(tmp_path, single_rank, monkeypatch):
    protocol = _ready_protocol(tmp_path, monkeypatch)
    exports = []

    def export(materialize):
        exports.append(True)
        yield from _buckets(materialize)

    checkpoint = tmp_path / "iter_0000001"
    assert protocol.requires_export  # Captures outside an update always export.
    protocol.prepare_checkpoint(checkpoint, 0, 1, export)
    protocol.finalize_checkpoint()
    stale = json.loads((checkpoint / "gpu_delta/READY.json").read_text())
    # Like Megatron, a save replaces the companion an earlier job left here, even a finalized one (--ckpt-step).
    protocol._recovery_step = None
    inside_root, removals, on_root, rmtree = [], [], gpu_delta._on_root, shutil.rmtree

    def recording_on_root(action, broadcast_value=True):
        inside_root.append(True)
        try:
            return on_root(action, broadcast_value)
        finally:
            inside_root.pop()

    monkeypatch.setattr(gpu_delta, "_on_root", recording_on_root)
    monkeypatch.setattr(
        gpu_delta.shutil, "rmtree", lambda *a, **k: removals.append(bool(inside_root)) or rmtree(*a, **k)
    )
    protocol.prepare_checkpoint(checkpoint, 0, 1, export)
    cached = protocol._recovery_payload
    # Only rank 0 removes it, inside _on_root: peers wait on its broadcast before any owner writes.
    assert exports == [True] and removals == [True]
    assert (checkpoint / "gpu_delta/owner-00000.bin").read_bytes() == bytes([4, 4, 4, 12])
    assert not (checkpoint / "gpu_delta/READY.json").exists()
    protocol.finalize_checkpoint()
    assert json.loads((checkpoint / "gpu_delta/READY.json").read_text())["publication_id"] != stale["publication_id"]
    protocol.finalize_checkpoint()  # No pending Megatron save, no second publication.
    assert protocol.begin_sync(1, export, rollout_id=0)
    assert not protocol.requires_export and exports == [True]
    protocol.after_base_weights()

    async def activate(clients, cohort, publication, weight_version=None, **options):
        return _activation_result(cohort)

    monkeypatch.setattr(gpu_delta.gpu_delta_session, "activate_publication", activate)
    protocol.finalize(1)
    assert protocol.requires_export  # The skip ends with the update that reused the capture.
    assert protocol._recovery_payload is cached
    assert protocol._snapshot is not protocol._hf_snapshot
    assert protocol._next_snapshot == {}
    assert protocol._hf_snapshot["w"].tolist() == [1, 2, 3, 4]
    assert protocol._snapshot["w"].tolist() == [5, 6, 7, 8]

    assert protocol.begin_sync(2, export, rollout_id=1) and protocol.requires_export
    protocol.send_bucket([("w", torch.tensor([9, 10, 11, 12], dtype=torch.uint8))])
    protocol.after_base_weights()
    encode = Mock(side_effect=AssertionError("Healthy updates must not encode an unused HF-relative payload"))
    cache_recovery = protocol._cache_recovery_payload
    monkeypatch.setattr(protocol, "_cache_recovery_payload", encode)
    protocol.finalize(2)
    encode.assert_not_called()
    assert protocol.update_weight_metrics["perf/update_weights_wire_bytes"] == 4
    assert protocol._hf_snapshot["w"].tolist() == [1, 2, 3, 4]
    assert protocol._snapshot["w"].tolist() == [9, 10, 11, 12]
    assert cached.raw["w"] == bytes([4, 4, 4, 12])
    assert protocol._recovery_payload is None  # Only the committed step's payload is kept.
    assert protocol.update_weight_metrics["perf/gpu_delta/recovery_owner_encode_s"] == 0
    # The earlier checkpoint remains intact; no recovery publication is needed.
    assert not (protocol._stream_dir / "recovery_v000002").exists()
    # Eval after commit uses the already captured current target, even though
    # the healthy update did not encode an HF-relative recovery payload.
    monkeypatch.setattr(protocol, "_cache_recovery_payload", cache_recovery)
    exports.clear()
    current, reusable = protocol._snapshot, protocol._next_snapshot
    incarnations = protocol._committed_incarnations.copy()
    evaluation = protocol.export_snapshot(tmp_path / "eval-committed", 1, 2, export)
    assert exports == [] and evaluation["base_version"] == 0 and evaluation["target_version"] == 2
    assert protocol._recovery_payload.raw["w"] == bytes([8, 8, 8, 8])
    assert protocol._snapshot is current and protocol._next_snapshot is reusable
    assert protocol._publication_version == 2 and protocol._target_step is None
    assert protocol._committed_incarnations == incarnations and not protocol._uncommitted
    # A load_state rollback repeats (rollout, model version) with other weights; the
    # first sync after a hot restart has no rollout and drops the stale payload.
    assert protocol.begin_sync(3, export, rollout_id=None)
    protocol.send_bucket([("w", torch.tensor([2, 2, 2, 2], dtype=torch.uint8))])
    protocol.after_base_weights()
    protocol.finalize(3)
    protocol.export_snapshot(tmp_path / "eval-rolled-back", 1, 2, export)
    assert exports == [True] and protocol._recovery_payload.raw["w"] == bytes([4, 4, 4, 12])


def test_eval_snapshot_needs_no_receivers_and_shares_checkpoint_payload(tmp_path, single_rank, monkeypatch):
    protocol = _ready_protocol(tmp_path, monkeypatch, connect=False)
    protocol.is_sender = None
    describe = Mock(side_effect=AssertionError("Snapshot export must not contact receivers"))
    monkeypatch.setattr(protocol, "_describe", describe)
    published = []
    protocol._post_write_hook = lambda args, directory, readers: published.append(
        (Path(directory).resolve(), readers, (Path(directory) / "READY.json").exists())
    )
    monkeypatch.setattr(gpu_delta, "compute_custom_function_config", lambda args, path: args)
    exports = []

    def export(materialize):
        exports.append(True)
        yield from _buckets(materialize)

    assert not protocol._baseline_captured
    protocol.initialize_export(None, gpu_delta.UpdateWeightFromGpuDelta.required_placement)
    build_catalog = Mock(wraps=gpu_delta_publication.build_cached_catalog)
    monkeypatch.setattr(gpu_delta_publication, "build_cached_catalog", build_catalog)
    first = protocol.export_snapshot(str(tmp_path / "eval-first"), 0, 1, export)
    assert exports == [True, True]  # Once for HF ownership, once for current weights.
    cached = protocol._recovery_payload
    assert cached.raw["w"] == bytes([4, 4, 4, 12])
    assert (tmp_path / "eval-first/gpu_delta/READY.json").is_file()
    assert not (tmp_path / "eval-first/.complete").exists()  # The actor owns snapshot completion.
    again = protocol.export_snapshot(str(tmp_path / "eval-again"), 0, 1, export)
    # Retiring the eval queue's staging directory must not remove the XOR
    # publication needed to cancel a previously applied snapshot.
    first_manifest = Path(first["manifest_path"])
    assert first_manifest.parent.parent == protocol._stream_dir
    shutil.rmtree(tmp_path / "eval-first")
    assert first_manifest.is_file()
    assert (first_manifest.parent / "owner-00000.bin").read_bytes() == cached.raw["w"]
    protocol.prepare_checkpoint(tmp_path / "checkpoint", 0, 1, export)
    assert not (tmp_path / "checkpoint/gpu_delta/READY.json").exists() and len(published) == 2
    protocol.finalize_checkpoint()
    assert (tmp_path / "checkpoint/gpu_delta/READY.json").is_file()
    # The first eval can precede rollout. Its catalog is reused, but every
    # publication must remain independently readable after eval queue cleanup.
    build_catalog.assert_called_once()
    catalog = (first_manifest.parent / "catalog.json").read_bytes()
    assert (Path(again["manifest_path"]).parent / "catalog.json").read_bytes() == catalog
    assert (tmp_path / "checkpoint/gpu_delta/catalog.json").read_bytes() == catalog
    assert first["publication_id"] != again["publication_id"]
    assert first["stream_id"] == again["stream_id"] == protocol._stream_id
    assert first["base_version"] == again["base_version"] == 0
    assert first["target_version"] == again["target_version"] == 1
    assert exports == [True, True] and protocol._recovery_payload is cached
    assert protocol._gpu_encoders[protocol._initial_sync_codec].finish_device.call_count == 1
    assert protocol._publication_version == 0 and protocol._snapshot is protocol._hf_snapshot
    assert protocol._target_step == (0, 1) and not protocol._committed_incarnations
    assert [engine.version for engine in protocol.rollout_engines] == ["default", "default"]
    describe.assert_not_called()
    # Every publication passes the post-write hook once, complete and before any reader: a companion only after
    # its READY. No rollout engine reads these.
    assert published == [
        (Path(first["manifest_path"]).parent, [], False),
        (Path(again["manifest_path"]).parent, [], False),
        ((tmp_path / "checkpoint/gpu_delta").resolve(), [], True),
    ]


@pytest.mark.parametrize(
    "rank,rank0_marked,locally_marked", [(0, False, False), (0, True, True), (1, False, True), (1, True, False)]
)
def test_save_hf_eval_snapshot_follows_rank0s_hf_export_completion(
    tmp_path, single_rank, monkeypatch, rank, rank0_marked, locally_marked
):
    protocol = _ready_protocol(tmp_path, monkeypatch)
    hf_export = tmp_path / "hf" / "6"
    hf_export.mkdir(parents=True)
    if locally_marked:
        (hf_export / HF_EXPORT_COMPLETE_MARKER).touch()
    exports = []

    def export(materialize):
        exports.append(True)
        if rank:
            raise RuntimeError("peer joined snapshot capture")
        yield from _buckets(materialize)

    if rank:
        # Only rank 0 writes the marker; peers receive its answer, whatever their own filesystem view.
        monkeypatch.setattr(gpu_delta.dist, "get_rank", lambda: rank)
        monkeypatch.setattr(
            gpu_delta.dist, "broadcast_object_list", lambda out, **kwargs: out.__setitem__(0, {"value": rank0_marked})
        )
    if rank and rank0_marked:
        with pytest.raises(RuntimeError, match="peer joined snapshot capture"):
            protocol.export_snapshot(hf_export, 6, 42, export, in_hf_export=True)
        return
    descriptor = protocol.export_snapshot(hf_export, 6, 42, export, in_hf_export=True)
    # A failed HF export stays a skipped eval point with no snapshot, capture or publication.
    assert (descriptor is not None) == rank0_marked
    assert exports == ([True] if rank0_marked else [])
    assert (hf_export / "gpu_delta" / "READY.json").exists() == rank0_marked
    assert len(list(protocol._stream_dir.glob("eval-*"))) == int(rank0_marked)


@pytest.mark.parametrize("dedicated_eval", [True, False])
def test_trainer_records_each_stream_it_starts_for_dedicated_eval(tmp_path, single_rank, monkeypatch, dedicated_eval):
    models = [SimpleNamespace(name="eval")] if dedicated_eval else []
    protocol = _ready_protocol(tmp_path, monkeypatch, connect=False, eval_models=models)
    record = tmp_path / "delta" / "eval-stream-run" / "STREAM"
    published = []
    protocol._post_write_hook = lambda args, directory, readers: published.append(
        (Path(directory), readers, record.read_text() if record.exists() else None)
    )
    monkeypatch.setattr(gpu_delta, "compute_custom_function_config", lambda args, path: args)
    protocol.initialize_export(None, gpu_delta.UpdateWeightFromGpuDelta.required_placement)

    descriptor = protocol.export_snapshot(tmp_path / "eval", 0, 1, _buckets)

    if dedicated_eval:
        # The record names this trainer's stream and passes the hook, complete, before any snapshot of that stream.
        assert json.loads(record.read_bytes()) == {"stream_id": descriptor["stream_id"], "predecessor": None}
        assert published[0] == (record.parent, [], record.read_text())
        assert len(published) == 2
    else:
        assert not record.parent.exists() and len(published) == 1


@pytest.mark.parametrize("failure", ["capture", "stream-setup", "stream-drain", "compression", "peer-compression"])
def test_failed_snapshot_preserves_baseline_and_previous_recovery_payload(tmp_path, single_rank, monkeypatch, failure):
    protocol = _ready_protocol(tmp_path, monkeypatch)
    protocol.export_snapshot(tmp_path / "valid", 0, 1, _buckets)
    cached, baseline = protocol._recovery_payload, protocol._snapshot

    def export(materialize):
        yield [("w", torch.tensor([9, 10, 11, 12], dtype=torch.uint8))]
        if failure == "capture":
            yield [("w", torch.tensor([13, 14, 15, 16], dtype=torch.uint8))]

    if failure == "stream-setup":
        protocol._staging_stream = None
        monkeypatch.setattr(torch.cuda, "Stream", Mock(side_effect=RuntimeError("stream unavailable")))
    elif failure == "stream-drain":
        protocol._staging_stream.synchronize.side_effect = RuntimeError("staging failed")
    elif failure == "compression":
        monkeypatch.setattr(
            gpu_delta_encoder.RecoveryPayload, "encode", Mock(side_effect=RuntimeError("encode failed"))
        )
    elif failure == "peer-compression":
        collective_check = gpu_delta._collective_check
        compression_checks = []

        def fail_peer_once(error, phase):
            collective_check(error, phase)
            if phase == "snapshot compression":
                compression_checks.append(True)
                if len(compression_checks) == 1:
                    raise RuntimeError("snapshot compression failed on peer")

        monkeypatch.setattr(gpu_delta, "_collective_check", fail_peer_once)
    with pytest.raises(RuntimeError, match="snapshot (capture|compression)"):
        protocol.export_snapshot(tmp_path / "failed", 1, 2, export)
    assert protocol._snapshot is baseline and baseline["w"].tolist() == [1, 2, 3, 4]
    assert protocol._recovery_payload is cached and protocol._recovery_step == (0, 1)
    assert cached.raw["w"] == bytes([4, 4, 4, 12])
    assert protocol._target_step == ((1, 2) if failure.endswith("compression") else None)
    assert not protocol._capture_only and not protocol._uncommitted and protocol._publication_version == 0
    assert not (tmp_path / "failed/gpu_delta/READY.json").exists()
    if failure == "capture":
        checkpoint = tmp_path / "ckpt-after-failed-export"
        protocol.prepare_checkpoint(checkpoint, 0, 1, _buckets)
        protocol.finalize_checkpoint()
        descriptor = json.loads((checkpoint / "gpu_delta/READY.json").read_bytes())
        assert descriptor["target_version"] == 2
        assert protocol._recovery_payload.raw["w"] == bytes([4, 4, 4, 12])
        assert descriptor["state_sha256"] == protocol._state_digest(protocol._next_snapshot)
    if failure == "peer-compression":
        protocol.export_snapshot(tmp_path / "retry", 1, 2, export)
        assert compression_checks == [True, True]  # A local cache hit must not skip the retry collective.
        assert protocol._recovery_step == (1, 2)
        assert protocol._recovery_payload.raw["w"] == bytes([8, 8, 8, 8])
        assert (tmp_path / "retry/gpu_delta/READY.json").is_file()


@pytest.mark.parametrize(
    "rollout_id,model_version,reuse_payload,recovery_fails",
    [
        pytest.param(0, 17, True, False, id="same-snapshot"),
        pytest.param(0, 42, False, False, id="same-rollout-new-model"),
        pytest.param(1, 42, False, True, id="failed-recovery"),
    ],
)
def test_restarted_engine_uses_negotiated_update_and_retains_cache(
    tmp_path, single_rank, monkeypatch, recovery_fails, rollout_id, model_version, reuse_payload
):
    protocol = _ready_protocol(tmp_path, monkeypatch)
    protocol.args.ft_components = ["rollout", "weight_update"]
    protocol.args.pause_generation_mode = "in_place"
    hook = protocol._post_write_hook = Mock()
    monkeypatch.setattr(gpu_delta, "compute_custom_function_config", lambda args, path: args)
    calls, model_versions = [], []

    async def activate(clients, cohort, publication, weight_version=None, **options):
        recovery = publication["base_version"] == 0 and publication["target_version"] == 2
        # Rollout syncs pause in the run's mode; a replacement's recovery keeps the receiver's retracting default.
        assert options == {
            "fault_tolerant": True,
            "request_timeout": 1,
            "pause_mode": None if recovery else "in_place",
        }
        calls.append((cohort.engine_ids, publication["base_version"], publication["target_version"]))
        model_versions.append(weight_version)
        if recovery:
            assert clients == [protocol.rollout_engines[1]]
            assert cohort.engine_ids == ("engine-00001",)
            assert cohort.participants == (protocol._receivers.participants[1],)
            assert cohort.participants[0][0]["rank_id"] == "2"
            return await load(publication, weight_version)
        if publication["target_version"] == 1:
            # A lost reply can hide an applied XOR: the sender quarantines that engine without replay.
            return {
                "failed_engines": {"engine-00001": "lost activation reply"},
                "succeeded_engine_ids": ["engine-00000"],
                "resumed_receipts": [{"state": "RESUMED", "target_version": 1}],
            }
        return _activation_result(cohort)

    monkeypatch.setattr(gpu_delta.gpu_delta_session, "activate_publication", activate)
    # Checkpoints remain an explicit consumer of the cached HF-relative target.
    protocol.prepare_checkpoint(tmp_path / "checkpoint-initial", 0, 17, _buckets)
    protocol.finalize_checkpoint()
    assert protocol.begin_sync(17, _buckets, rollout_id=0)
    assert not protocol.requires_export
    protocol.after_base_weights()
    protocol.finalize(17)
    assert calls == [(("engine-00000", "engine-00001"), 0, 1)]
    # Ordinary updates also pass the hook, with their rollout engines, before activation.
    update = (protocol._stream_dir / "weight_v000001").resolve()
    assert (Path(hook.call_args.args[1]).resolve(), hook.call_args.args[2]) == (update, protocol.rollout_engines)
    assert protocol.cell_updaters_of_cell_id["cell-1"].is_errored
    assert set(protocol._committed_incarnations) == {"engine-00000"}
    calls.clear()
    assert model_versions == ["17"]
    previous_descriptor = protocol._recovery_descriptor()
    cached_payload = protocol._recovery_payload
    assert previous_descriptor["target_version"] == 1
    # A checkpoint can capture this rollout before the next sync, even before its model version
    # changes. That sync must not reuse a stale target, its HF-relative bytes or the companion.
    if rollout_id == 0:
        protocol.prepare_checkpoint(tmp_path / "checkpoint-before-change", 0, 17, _buckets)
        protocol.finalize_checkpoint()
        assert protocol._recovery_payload is cached_payload

    # Existing Miles FT replaced one engine between ordinary weight updates.
    protocol.rollout_engines[1].index = 2
    protocol.rollout_engines[0].stream_id = protocol._stream_id
    protocol.rollout_engines[0].delta_version = 1
    protocol.connect(protocol.rollout_engines, [1, 1], [0, 1], ["cell-0", "cell-1"], _PARALLEL_STATE, None, None)
    assert protocol.begin_sync(model_version, _buckets, rollout_id=rollout_id)
    assert protocol.requires_export
    expected = bytes([5, 6, 7, 8] if reuse_payload else [9, 10, 11, 12])
    protocol.send_bucket([("w", torch.tensor(list(expected), dtype=torch.uint8))])
    protocol.after_base_weights()
    old, target = protocol._snapshot, protocol._next_snapshot
    loads = []

    async def load(publication, weight_version):
        assert weight_version == str(model_version)
        assert protocol._snapshot is old and protocol._next_snapshot is target
        # The replacement reads a recovery publication under the shared publication directory, never a
        # checkpoint companion, and the post-write hook made it visible just before.
        recovery = (protocol._stream_dir / "recovery_v000002").resolve()
        assert Path(publication["manifest_path"]).parent == recovery
        assert (Path(hook.call_args.args[1]).resolve(), hook.call_args.args[2]) == (recovery, protocol.rollout_engines)
        assert (protocol._recovery_payload is cached_payload) == reuse_payload
        assert protocol._recovery_payload.raw["w"] == bytes(
            base ^ target for base, target in zip((1, 2, 3, 4), expected, strict=True)
        )
        manifest = json.loads(Path(publication["manifest_path"]).read_text())
        loads.append((manifest["base_version"], manifest["target_version"], manifest["codec"]))
        if recovery_fails:
            raise RuntimeError("recovery apply failed")
        return {
            "resumed_receipts": [{"state": "RESUMED", "target_version": 2}],
            "failed_engines": {},
            "succeeded_engine_ids": ["engine-00001"],
        }

    if recovery_fails:
        with pytest.raises(RuntimeError, match="recovery apply failed"):
            protocol.finalize(model_version)
        assert protocol._snapshot is old and protocol._next_snapshot is target and protocol._uncommitted
    else:
        protocol.finalize(model_version)
        assert protocol._snapshot is target and not protocol._uncommitted
        assert protocol._committed_incarnations == protocol._incarnations()
        # The retained recovery cache leaves this incarnation on the ordinary
        # rolling path at the next update; HF-relative recovery is not repeated.
        assert protocol.begin_sync(3, _buckets, rollout_id=2)
        protocol.send_bucket([("w", torch.tensor([13, 14, 15, 16], dtype=torch.uint8))])
        protocol.after_base_weights()
        protocol.finalize(3)
        assert calls[-1] == (("engine-00000", "engine-00001"), 2, 3)
    assert calls[:2] == [(("engine-00000",), 1, 2), (("engine-00001",), 0, 2)]
    assert model_versions[1:3] == [str(model_version), str(model_version)]
    assert previous_descriptor["target_version"] == 1
    assert loads == [(0, 2, "bitcomp-zstd")]
    assert protocol._hf_snapshot["w"].tolist() == [1, 2, 3, 4]


def test_participant_reply_order_does_not_change_engine_incarnation(tmp_path):
    protocol, _ = _setup(tmp_path)
    cohort_type = gpu_delta.gpu_delta_session.EngineIdentities
    participants = ({"rank_id": "a", "process": "one"}, {"rank_id": "b", "process": "two"})
    protocol._receivers = cohort_type((participants,), ("engine",))
    initial = protocol._incarnations()
    protocol._receivers = cohort_type((participants[::-1],), ("engine",))
    assert initial == protocol._incarnations()
