"""Baseline ownership, publication commits, checkpoint reuse and recovery lifecycle."""

import asyncio
import json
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


def test_v41_release_scales_and_fp4_bytes_travel_as_their_own_u8_bytes(tmp_path):
    from safetensors.torch import save_file

    scale, packed = "layers.0.ffn.experts.0.w1.scale", "layers.0.ffn.experts.0.w1.weight"
    codes = torch.tensor([[120, 127]], dtype=torch.uint8)
    nibbles = torch.tensor([[-3, 17]], dtype=torch.int8)
    save_file({scale: codes.view(torch.float8_e8m0fnu), packed: nibbles}, tmp_path / "model.safetensors")
    quantization = {"quant_method": "fp8", "weight_block_size": [32, 32], "scale_fmt": "ue8m0"}
    config = {"architectures": ["DeepseekV41ForCausalLM"], "num_hidden_layers": 1, "quantization_config": quantization}
    (tmp_path / "config.json").write_text(json.dumps(config))
    protocol = gpu_delta.UpdateWeightFromGpuDelta(
        Namespace(hf_checkpoint=tmp_path, custom_update_weight_post_write_path=None)
    )
    protocol.get_export_plan()
    assert torch.equal(protocol._match_layout(scale, codes.view(torch.float8_e8m0fnu)), codes)
    assert torch.equal(protocol._match_layout(packed, nibbles), nibbles.view(torch.uint8))
    # a relabel never admits a numeric cast
    with pytest.raises(ValueError, match="packed dtype differs"):
        protocol._match_layout(scale, codes.float())


def test_kimi_k3_narrowed_a_log_preserves_hf_tail(tmp_path, single_rank, monkeypatch):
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

    protocol = make_protocol()
    protocol._capture_baseline(updated_buckets)
    protocol._seen.clear()
    protocol._staging_stream = torch.cuda.Stream()
    protocol.send_bucket(next(updated_buckets(True)))
    # The active heads carry the update while the unused HF tail [4:6] stays bit-exact zero-delta.
    expected = torch.cat((updated_heads, hf_tensor[4:]), dim=0).view(torch.uint8)
    assert torch.equal(protocol._next_snapshot[name], expected)
    assert protocol._host_tail_bytes == hf_tensor.nbytes - updated_heads.nbytes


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
        initial_codec = codec = "gap-zstd"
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

    protocol.connect(
        protocol.rollout_engines,
        None,
        [0, 1],
        ["cell-0", "cell-1"],
        _PARALLEL_STATE,
        gpu_delta.UpdateWeightFromGpuDelta.required_placement,
        None,
    )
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
    protocol.connect(
        protocol.rollout_engines,
        [1, 1],
        [0, 1],
        ["cell-0", "cell-1"],
        _PARALLEL_STATE,
        gpu_delta.UpdateWeightFromGpuDelta.required_placement,
        None,
    )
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
        protocol.connect(
            protocol.rollout_engines,
            [1, 1],
            [0, 1],
            ["cell-0", "cell-1"],
            _PARALLEL_STATE,
            gpu_delta.UpdateWeightFromGpuDelta.required_placement,
            None,
        )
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
    protocol.connect(
        original_clients,
        [1, 1],
        [0, 1],
        ["cell-0", "cell-1"],
        _PARALLEL_STATE,
        gpu_delta.UpdateWeightFromGpuDelta.required_placement,
        None,
    )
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


def test_failed_activation_keeps_baseline_and_forbids_replay(tmp_path, single_rank, monkeypatch):
    protocol = _ready_protocol(tmp_path, monkeypatch)

    async def activate(*args, **kwargs):
        raise RuntimeError("uncertain receiver resume")

    monkeypatch.setattr(gpu_delta.gpu_delta_session, "activate_publication", activate)
    assert protocol.begin_sync(1, _buckets)
    protocol.send_bucket(next(_buckets(True)))
    protocol.after_base_weights()
    old, target = protocol._snapshot, protocol._next_snapshot
    with pytest.raises(RuntimeError, match="uncertain receiver resume"):
        protocol.finalize(1)
    assert protocol._snapshot is old and protocol._next_snapshot is target and protocol._uncommitted
    with pytest.raises(RuntimeError, match="automatic replay is forbidden"):
        protocol.begin_sync(2, _buckets)


def test_rank_local_setup_failure_reaches_every_rank(tmp_path, single_rank, monkeypatch):
    protocol = _ready_protocol(tmp_path, monkeypatch)
    # For example, --hf-checkpoint is missing on one trainer node.
    protocol._plan, protocol.args.hf_checkpoint = {}, str(tmp_path / "missing")
    with pytest.raises(RuntimeError, match="canonical plan failed on rank 0: FileNotFoundError"):
        protocol.initialize_export(None, gpu_delta.UpdateWeightFromGpuDelta.required_placement)


def test_healthy_updates_skip_recovery_encoding(tmp_path, single_rank, monkeypatch):
    protocol = _ready_protocol(tmp_path, monkeypatch)

    async def activate(clients, cohort, publication, weight_version=None, **options):
        return _activation_result(cohort)

    monkeypatch.setattr(gpu_delta.gpu_delta_session, "activate_publication", activate)
    encode = Mock(side_effect=AssertionError("Healthy updates must not encode an unused HF-relative payload"))
    monkeypatch.setattr(protocol, "_cache_recovery_payload", encode)
    for version, values in ((1, [5, 6, 7, 8]), (2, [9, 10, 11, 12])):
        assert protocol.begin_sync(version, _buckets)
        protocol.send_bucket([("w", torch.tensor(values, dtype=torch.uint8))])
        protocol.after_base_weights()
        protocol.finalize(version)
        assert protocol._snapshot["w"].tolist() == values
    encode.assert_not_called()
    assert protocol.update_weight_metrics["perf/update_weights_wire_bytes"] == 4
    assert protocol.update_weight_metrics["perf/gpu_delta/recovery_owner_encode_s"] == 0
    assert protocol._hf_snapshot is None
    assert protocol._recovery_payload is None
    assert not (protocol._stream_dir / "recovery_v000002").exists()


def test_engine_weights_export_publishes_committed_weights_against_the_anchor(tmp_path, single_rank, monkeypatch):
    protocol = _ready_protocol(tmp_path, monkeypatch)

    async def activate(clients, cohort, publication, weight_version=None, **options):
        return _activation_result(cohort)

    monkeypatch.setattr(gpu_delta.gpu_delta_session, "activate_publication", activate)
    assert gpu_delta.UpdateWeightFromGpuDelta.engine_weights_formats == ("gpu-delta",)
    for version, values in ((1, [5, 6, 7, 8]), (2, [9, 10, 11, 12])):
        assert protocol.begin_sync(version, _buckets)
        protocol.send_bucket([("w", torch.tensor(values, dtype=torch.uint8))])
        protocol.after_base_weights()
        protocol.finalize(version)
    export_dir = tmp_path / "weights" / "step_2"
    writer = protocol.engine_weights_writer(export_dir, "gpu-delta")
    assert not writer.consumes_buckets
    writer.close()
    export = writer.poll(wait=True)
    assert (export.state, export.format, export.error) == ("saved", "gpu-delta", None)
    assert export.files == {"manifest.json": "manifest.json", "READY.json": "READY.json"}
    manifest = json.loads((export_dir / "manifest.json").read_text())
    # Relative to the anchor, not to the previous update: an engine started from --hf-checkpoint applies it.
    assert (manifest["base_version"], manifest["target_version"]) == (0, 2)
    assert (export_dir / "owner-00000.bin").read_bytes() == bytes(
        b ^ t for b, t in zip((1, 2, 3, 4), (9, 10, 11, 12), strict=True)
    )
    assert json.loads((export_dir / "READY.json").read_text())["manifest_sha256"]
    # The live stream is untouched: no recovery publication, and the next update still rolls from step 2.
    assert not (protocol._stream_dir / "recovery_v000002").exists()
    assert protocol._snapshot["w"].tolist() == [9, 10, 11, 12] and protocol._publication_version == 2

    failed = protocol.engine_weights_writer(tmp_path / "weights" / "step_3", "gpu-delta")
    failed.close(failed=RuntimeError("update stopped"))
    assert failed.poll(wait=True).state == "failed" and not (tmp_path / "weights" / "step_3").exists()


def test_without_a_kept_hf_base_the_first_commit_recycles_it_and_exports_read_the_checkpoint(
    tmp_path, single_rank, monkeypatch
):
    monkeypatch.setenv("GPU_DELTA_KEEP_HF_BASE", "0")
    protocol = _ready_protocol(tmp_path, monkeypatch)

    async def activate(clients, cohort, publication, weight_version=None, **options):
        return _activation_result(cohort)

    monkeypatch.setattr(gpu_delta.gpu_delta_session, "activate_publication", activate)
    hf_base = protocol._snapshot["w"]
    assert protocol._hf_snapshot is None and hf_base.tolist() == [1, 2, 3, 4]
    assert protocol.begin_sync(1, _buckets)
    protocol.send_bucket([("w", torch.tensor([5, 6, 7, 8], dtype=torch.uint8))])
    protocol.after_base_weights()
    protocol.finalize(1)
    # Two pinned copies: the committed target and the recycled HF allocation for the next one.
    assert protocol._next_snapshot["w"] is hf_base
    first = tmp_path / "weights" / "step_1"
    protocol.publish_committed_weights(first)
    assert (first / "owner-00000.bin").read_bytes() == bytes([4, 4, 4, 12])

    assert protocol.begin_sync(2, _buckets)
    protocol.send_bucket([("w", torch.tensor([9, 10, 11, 12], dtype=torch.uint8))])
    protocol.after_base_weights()
    protocol.finalize(2)
    assert protocol._snapshot["w"] is hf_base
    second = tmp_path / "weights" / "step_2"
    protocol.publish_committed_weights(second)
    # Relative to the checkpoint's bytes, not to the allocation that once held them.
    assert (second / "owner-00000.bin").read_bytes() == bytes([8, 8, 8, 8])


def test_without_a_kept_hf_base_reads_matrix_tensors_once_caches_headers_and_closes_reader(
    tmp_path, single_rank, monkeypatch
):
    monkeypatch.setenv("GPU_DELTA_KEEP_HF_BASE", "0")
    mat_hf = np.arange(8, dtype=np.uint8).reshape(2, 4)
    raw_hf = np.array([1, 2, 3, 4], dtype=np.uint8)
    safetensors.numpy.save_file({"mat": mat_hf, "w": raw_hf}, tmp_path / "model.safetensors")
    (tmp_path / "config.json").write_text('{"architectures": ["DeepseekV3ForCausalLM"], "num_hidden_layers": 1}')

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
            save_engine_weights_format="gpu-delta",
            save_engine_weights_interval=1,
        )
    )
    protocol.get_export_plan()
    protocol.is_sender = True
    protocol._receivers = gpu_delta.gpu_delta_session.EngineIdentities((), ())

    class _FakeMatrixEncoder:
        codec = "bitcomp-zstd"
        frame_bytes = 64
        device = SimpleNamespace(index=None)

        def __init__(self):
            self.seen_pairs = []

        def encode_device(self, pairs):
            self.seen_pairs.extend(pairs)
            return pairs

        def finish_device(self, encoded):
            return encoded

        def take_last_slab(self):
            return None

    fake_encoder = _FakeMatrixEncoder()
    protocol._gpu_encoders[protocol._initial_sync_codec] = fake_encoder

    def init_buckets(materialize):
        assert materialize
        yield [("mat", torch.from_numpy(mat_hf)), ("w", torch.from_numpy(raw_hf))]

    protocol._capture_baseline(init_buckets)
    assert protocol._gpu_batch_names == (("mat",),) and protocol._raw_names == ("w",)
    assert protocol._checkpoint_locations is not None

    read_counts = []
    orig_read = gpu_delta.gpu_delta_publication.read_canonical_tensor

    def spy_read(reader, name, entry):
        read_counts.append(name)
        return orig_read(reader, name, entry)

    header_scans = []
    orig_headers = gpu_delta.gpu_delta_publication.read_safetensors_headers

    def spy_headers(files):
        header_scans.append(files)
        return orig_headers(files)

    exit_handles = []
    orig_exit = gpu_delta._CheckpointBase.__exit__

    def spy_exit(self, *exc):
        before = len(self._read._handles)
        result = orig_exit(self, *exc)
        exit_handles.append((before, len(self._read._handles)))
        return result

    monkeypatch.setattr(gpu_delta.gpu_delta_publication, "read_canonical_tensor", spy_read)
    monkeypatch.setattr(gpu_delta.gpu_delta_publication, "read_safetensors_headers", spy_headers)
    monkeypatch.setattr(gpu_delta._CheckpointBase, "__exit__", spy_exit)

    # Before first commit (_snapshot_step is None), _snapshot still holds the pinned HF base: zero disk reads.
    target = {"mat": torch.from_numpy((mat_hf ^ 1).reshape(-1)), "w": torch.tensor([5, 6, 7, 8], dtype=torch.uint8)}
    protocol._cache_recovery_payload(target, source_step=0)
    assert read_counts == [] and header_scans == [] and exit_handles == []

    # After first commit, HF base is recycled and recovery reads each tensor from disk once, reuses headers, and closes.
    protocol._snapshot_step = 1
    fake_encoder.seen_pairs.clear()
    protocol._cache_recovery_payload(target, source_step=1)
    assert read_counts == ["mat", "w"]
    assert header_scans == []
    assert exit_handles == [(1, 0)]
    assert len(fake_encoder.seen_pairs) == 1
    np.testing.assert_array_equal(fake_encoder.seen_pairs[0][0].numpy(), mat_hf.reshape(-1))


@pytest.mark.parametrize("recovery_fails", [False, True], ids=["recovered", "failed-recovery"])
def test_replacement_engine_gets_an_anchor_relative_recovery(tmp_path, single_rank, monkeypatch, recovery_fails):
    model_version = 42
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
    assert protocol.begin_sync(17, _buckets)
    protocol.send_bucket(next(_buckets(True)))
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

    # Existing Miles FT replaced one engine between ordinary weight updates.
    protocol.rollout_engines[1].index = 2
    protocol.rollout_engines[0].stream_id = protocol._stream_id
    protocol.rollout_engines[0].delta_version = 1
    protocol.connect(
        protocol.rollout_engines,
        [1, 1],
        [0, 1],
        ["cell-0", "cell-1"],
        _PARALLEL_STATE,
        gpu_delta.UpdateWeightFromGpuDelta.required_placement,
        None,
    )
    assert protocol.begin_sync(model_version, _buckets)
    expected = bytes([9, 10, 11, 12])
    protocol.send_bucket([("w", torch.tensor(list(expected), dtype=torch.uint8))])
    protocol.after_base_weights()
    old, target = protocol._snapshot, protocol._next_snapshot
    loads = []

    async def load(publication, weight_version):
        assert weight_version == str(model_version)
        assert protocol._snapshot is old and protocol._next_snapshot is target
        # The replacement reads a recovery publication under the shared publication directory, and the post-write
        # hook made it visible just before.
        recovery = (protocol._stream_dir / "recovery_v000002").resolve()
        assert Path(publication["manifest_path"]).parent == recovery
        assert (Path(hook.call_args.args[1]).resolve(), hook.call_args.args[2]) == (recovery, protocol.rollout_engines)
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
        assert protocol.begin_sync(3, _buckets)
        protocol.send_bucket([("w", torch.tensor([13, 14, 15, 16], dtype=torch.uint8))])
        protocol.after_base_weights()
        protocol.finalize(3)
        assert calls[-1] == (("engine-00000", "engine-00001"), 2, 3)
    assert calls[:2] == [(("engine-00000",), 1, 2), (("engine-00001",), 0, 2)]
    assert model_versions[1:3] == [str(model_version), str(model_version)]
    assert loads == [(0, 2, "gap-zstd")]
    assert protocol._hf_snapshot is None


@pytest.mark.parametrize(
    "env_value,save_format,save_interval,expect_kept",
    [
        (None, None, None, False),
        ("auto", "gpu-delta", 1, True),
        ("auto", "gpu-delta", None, False),
        ("1", None, None, True),
        ("0", "gpu-delta", 1, False),
    ],
)
def test_keep_hf_base_policy_contiguous_slabs_and_in_place_unpin(
    tmp_path, single_rank, monkeypatch, env_value, save_format, save_interval, expect_kept
):
    if env_value is None:
        monkeypatch.delenv("GPU_DELTA_KEEP_HF_BASE", raising=False)
    else:
        monkeypatch.setenv("GPU_DELTA_KEEP_HF_BASE", env_value)
    monkeypatch.setenv("GPU_DELTA_INITIAL_SYNC_CODEC", "bitcomp-zstd")
    monkeypatch.setenv("GPU_DELTA_CODEC", "gap-zstd")

    m1 = np.arange(18, dtype=np.uint8).reshape(3, 6)
    m2 = np.arange(20, 40, dtype=np.uint8).reshape(4, 5)
    v1 = np.array([1, 2, 3, 4], dtype=np.uint8)
    safetensors.numpy.save_file({"m1": m1, "m2": m2, "v1": v1}, tmp_path / "model.safetensors")
    (tmp_path / "config.json").write_text('{"architectures": ["DeepseekV3ForCausalLM"], "num_hidden_layers": 1}')

    protocol = gpu_delta.UpdateWeightFromGpuDelta(
        Namespace(
            hf_checkpoint=str(tmp_path),
            run_uuid="run",
            update_weight_transfer_mode="custom",
            sglang=SimpleNamespace(models=[]),
            update_weight_disk_dir=str(tmp_path / "delta"),
            custom_update_weight_post_write_path=None,
            update_weight_buffer_size=1024,
            update_weight_engine_request_timeout=1,
            ft_components=[],
            pause_generation_mode="retract",
            save_engine_weights_format=save_format,
            save_engine_weights_interval=save_interval,
        )
    )
    assert protocol._keep_hf_base is expect_kept
    protocol.get_export_plan()
    protocol.is_sender = True
    protocol._receivers = gpu_delta.gpu_delta_session.EngineIdentities((), ())
    protocol._engine_cell_ids = ()
    protocol.cell_updaters_of_cell_id = {}
    initial_encoder = Mock(codec="bitcomp-zstd", frame_bytes=64, finalization_metrics={})
    protocol._gpu_encoders["bitcomp-zstd"] = initial_encoder

    def init_buckets(materialize):
        assert materialize
        yield [
            ("m1", torch.from_numpy(m1)),
            ("v1", torch.from_numpy(v1)),
            ("m2", torch.from_numpy(m2)),
        ]

    protocol._capture_baseline(init_buckets)
    # All owned tensors share one contiguous slab laid out in batch-then-raw order at 16-byte offsets.
    assert list(protocol._snapshot) == ["m1", "m2", "v1"]
    storages = {tensor.untyped_storage().data_ptr() for tensor in protocol._snapshot.values()}
    assert len(storages) == 1
    assert protocol._snapshot["m2"].data_ptr() - protocol._snapshot["m1"].data_ptr() == 32  # align_up(18, 16)
    assert protocol._snapshot["v1"].data_ptr() - protocol._snapshot["m2"].data_ptr() == 32  # align_up(20, 16)

    protocol._ensure_next_snapshot()
    next_storages = {tensor.untyped_storage().data_ptr() for tensor in protocol._next_snapshot.values()}
    assert len(next_storages) == 1 and next_storages != storages

    unpin_calls = []
    startup_slab = protocol._snapshot_slab
    orig_unpin = startup_slab.unpin
    monkeypatch.setattr(startup_slab, "unpin", lambda: (unpin_calls.append(True), orig_unpin())[1])

    protocol._target_version = 1
    protocol._source_step = 1
    protocol._commit_baseline(active=[])
    initial_encoder.clear_host_slab.assert_called_once_with()

    if expect_kept:
        assert protocol._hf_snapshot is not None and protocol._hf_snapshot_slab is startup_slab
        assert unpin_calls == [True]
        assert protocol._next_snapshot == {} and protocol._next_snapshot_slab is None
        np.testing.assert_array_equal(protocol._hf_snapshot["m1"].numpy(), m1.reshape(-1))
    else:
        assert protocol._hf_snapshot is None and protocol._hf_snapshot_slab is None
        assert unpin_calls == []
        # Startup slab is recycled into _next_snapshot: only 2 slabs total.
        assert protocol._next_snapshot_slab is startup_slab
    protocol.close()


def test_close_drains_pools_and_streams_before_closing_slabs():
    protocol = gpu_delta.UpdateWeightFromGpuDelta(Namespace(custom_update_weight_post_write_path=None))
    events = []
    enc_pool, raw_pool = Mock(), Mock()
    enc_pool.shutdown.side_effect = lambda wait=True: events.append(("enc_pool", wait))
    raw_pool.shutdown.side_effect = lambda wait=True: events.append(("raw_pool", wait))
    staging_stream = Mock()
    staging_stream.synchronize.side_effect = lambda: events.append(("staging_sync",))
    encoder = Mock()
    encoder.clear_host_slab.side_effect = lambda: events.append(("encoder_clear",))
    snap_slab, next_slab = Mock(), Mock()
    snap_slab.close.side_effect = lambda: events.append(("snap_close",))
    next_slab.close.side_effect = lambda: events.append(("next_close",))

    protocol._encoder_pool = enc_pool
    protocol._raw_pool = raw_pool
    protocol._staging_stream = staging_stream
    protocol._gpu_encoders["gap-zstd"] = encoder
    protocol._snapshot_slab = snap_slab
    protocol._next_snapshot_slab = next_slab
    protocol._snapshot = {"a": torch.zeros(4, dtype=torch.uint8)}
    protocol._next_snapshot = {"a": torch.zeros(4, dtype=torch.uint8)}

    protocol.close()

    assert events == [
        ("enc_pool", True),
        ("raw_pool", True),
        ("staging_sync",),
        ("encoder_clear",),
        ("snap_close",),
        ("next_close",),
    ]
    assert protocol._encoder_pool is None and protocol._raw_pool is None
    assert protocol._snapshot_slab is None and protocol._next_snapshot_slab is None
    assert protocol._snapshot == {} and protocol._next_snapshot == {}


def test_participant_reply_order_does_not_change_engine_incarnation(tmp_path):
    protocol, _ = _setup(tmp_path)
    cohort_type = gpu_delta.gpu_delta_session.EngineIdentities
    participants = ({"rank_id": "a", "process": "one"}, {"rank_id": "b", "process": "two"})
    protocol._receivers = cohort_type((participants,), ("engine",))
    initial = protocol._incarnations()
    protocol._receivers = cohort_type((participants[::-1],), ("engine",))
    assert initial == protocol._incarnations()


@pytest.mark.parametrize("columns", [1, 5, 8])
def test_expert_scales_match_the_compact_block128_checkpoint(columns):
    protocol = gpu_delta.UpdateWeightFromGpuDelta(Namespace(custom_update_weight_post_write_path=None))
    weight = "model.layers.0.mlp.experts.0.down_proj.weight"
    scale = weight + "_scale_inv"
    protocol._plan = {
        weight: {"shape": [384, columns * 128]},
        scale: {"format": "fp8-block128-ue8m0", "shape": [3, columns], "dtype": "U8"},
    }
    expected = torch.arange(110, 110 + 3 * columns, dtype=torch.uint8).reshape(3, columns)
    fp32 = (expected.int() << 23).view(torch.float32)
    padded = torch.nn.functional.pad(expected, (0, -columns % 4))
    packed = padded.repeat_interleave(128, dim=0).view(torch.int32).T.contiguous().T
    for exported in (fp32, packed):
        assert torch.equal(protocol._match_layout(scale, exported), expected)


def test_inexact_expert_scale_cannot_be_published():
    protocol = gpu_delta.UpdateWeightFromGpuDelta(Namespace(custom_update_weight_post_write_path=None))
    name = "model.layers.0.mlp.experts.0.down_proj.weight_scale_inv"
    protocol._plan = {name: {"format": "fp8-block128-ue8m0", "shape": [1, 1], "dtype": "U8"}}
    protocol._raw_names = (name,)
    protocol._next_snapshot[name] = protocol._match_layout(name, torch.tensor([[1.5]]))
    with pytest.raises(ValueError, match="not exact positive finite UE8M0"):
        protocol._write_raw_tensors()


def test_inplace_snapshot_env_validation(tmp_path, monkeypatch):
    monkeypatch.setenv("GPU_DELTA_INPLACE_SNAPSHOT", "yes")
    with pytest.raises(ValueError, match="GPU_DELTA_INPLACE_SNAPSHOT must be 0 or 1"):
        _setup(tmp_path)
    monkeypatch.setenv("GPU_DELTA_INPLACE_SNAPSHOT", "1")
    monkeypatch.setenv("GPU_DELTA_KEEP_HF_BASE", "1")
    with pytest.raises(ValueError, match="GPU_DELTA_INPLACE_SNAPSHOT=1 requires GPU_DELTA_KEEP_HF_BASE=0"):
        _setup(tmp_path)


def test_inplace_snapshot_overwrites_matrices_without_next_snapshot_and_recovers_from_checkpoint(
    tmp_path, single_rank, monkeypatch
):
    monkeypatch.setenv("GPU_DELTA_KEEP_HF_BASE", "0")
    monkeypatch.setenv("GPU_DELTA_INPLACE_SNAPSHOT", "1")
    mat_a_hf = np.array([[1, 2], [3, 4]], dtype=np.uint8)
    mat_b_hf = np.array([[10, 20, 30], [40, 50, 60]], dtype=np.uint8)
    raw_hf = np.array([7, 8, 9, 10], dtype=np.uint8)
    safetensors.numpy.save_file({"mat_a": mat_a_hf, "mat_b": mat_b_hf, "w": raw_hf}, tmp_path / "model.safetensors")
    (tmp_path / "config.json").write_text('{"architectures": ["DeepseekV3ForCausalLM"], "num_hidden_layers": 1}')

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

    seen_encode_pairs = []
    slab_releases = []

    class _FakeEncoder:
        def open_streaming_publisher(self, writer, plan):
            return None

        def __init__(self, device, codec, frame_bytes):
            self.device = SimpleNamespace(index=None)
            self.codec = codec
            self.frame_bytes = frame_bytes
            self.stream = Mock()
            self.finalization_metrics = {}

        def encode_device(self, pairs):
            seen_encode_pairs.append([(old.clone().numpy(), cur.clone().numpy()) for old, cur in pairs])
            return _encoded_batch(pairs)

        def finish_device(self, encoded, reuse_host_slab=False):
            return [
                ([], b"x", {"encoded_bytes": 1, "decoded_bytes": 1, "frames": []}, changed, metrics)
                for _, _, changed, metrics in encoded
            ]

        def take_last_slab(self):
            return None

        def clear_host_slab(self):
            slab_releases.append(self.codec)

    monkeypatch.setattr(gpu_delta_encoder, "GpuBatchEncoder", _FakeEncoder)
    protocol = gpu_delta.UpdateWeightFromGpuDelta(
        Namespace(
            hf_checkpoint=str(tmp_path),
            run_uuid="run",
            update_weight_transfer_mode="custom",
            sglang=SimpleNamespace(models=[]),
            update_weight_disk_dir=str(tmp_path / "delta"),
            custom_update_weight_post_write_path=None,
            update_weight_buffer_size=5,
            update_weight_engine_request_timeout=1,
            ft_components=["rollout", "weight_update"],
            pause_generation_mode="retract",
        )
    )
    protocol.get_export_plan()
    protocol.is_sender = True
    events = []
    protocol.rollout_engines = [_Engine(protocol, events, 0), _Engine(protocol, events, 1)]
    protocol._engine_cell_ids = ("cell-0", "cell-1")
    protocol.cell_updaters_of_cell_id = gpu_delta.create_rollout_cell_updaters(
        protocol.args, protocol.rollout_engines, ["cell-0", "cell-1"]
    )
    protocol.connect(
        protocol.rollout_engines,
        [1, 1],
        [0, 1],
        ["cell-0", "cell-1"],
        _PARALLEL_STATE,
        gpu_delta.UpdateWeightFromGpuDelta.required_placement,
        None,
    )

    def init_buckets(materialize):
        assert materialize
        yield [
            ("mat_a", torch.from_numpy(mat_a_hf)),
            ("mat_b", torch.from_numpy(mat_b_hf)),
            ("w", torch.from_numpy(raw_hf)),
        ]

    async def activate(clients, cohort, publication, weight_version=None, **options):
        return _activation_result(cohort)

    monkeypatch.setattr(gpu_delta.gpu_delta_session, "activate_publication", activate)

    # Step 1: mat_a (4B) and mat_b (6B) form two batches under limit=5; both overwrite _snapshot in-place.
    step1_a = mat_a_hf + 5
    step1_b = mat_b_hf + 3
    step1_w = raw_hf + 2
    assert protocol.begin_sync(1, init_buckets)
    protocol.send_bucket([("mat_a", torch.from_numpy(step1_a)), ("mat_b", torch.from_numpy(step1_b))])
    protocol.send_bucket([("w", torch.from_numpy(step1_w))])
    protocol.after_base_weights()
    assert set(protocol._next_snapshot) == {"w"}
    assert not protocol._ephemeral_staging
    assert len(slab_releases) == 1
    # Encoder saw original HF bytes vs step 1 target, then _snapshot was overwritten in place.
    np.testing.assert_array_equal(seen_encode_pairs[0][0][0], mat_a_hf.reshape(-1))
    np.testing.assert_array_equal(seen_encode_pairs[0][0][1], step1_a.reshape(-1))
    np.testing.assert_array_equal(seen_encode_pairs[1][0][0], mat_b_hf.reshape(-1))
    np.testing.assert_array_equal(seen_encode_pairs[1][0][1], step1_b.reshape(-1))
    np.testing.assert_array_equal(protocol._snapshot["mat_a"].numpy(), step1_a.reshape(-1))
    np.testing.assert_array_equal(protocol._snapshot["mat_b"].numpy(), step1_b.reshape(-1))
    protocol.finalize(1)
    np.testing.assert_array_equal(protocol._snapshot["w"].numpy(), step1_w)

    # Step 2 with a replaced engine: recovery must XOR against disk HF checkpoint, not overwritten _snapshot.
    protocol.rollout_engines[1].index = 2
    protocol.rollout_engines[0].stream_id = protocol._stream_id
    protocol.rollout_engines[0].delta_version = 1
    protocol.connect(
        protocol.rollout_engines,
        [1, 1],
        [0, 1],
        ["cell-0", "cell-1"],
        _PARALLEL_STATE,
        gpu_delta.UpdateWeightFromGpuDelta.required_placement,
        None,
    )
    step2_a = mat_a_hf + 11
    step2_b = mat_b_hf + 7
    step2_w = raw_hf + 4
    seen_encode_pairs.clear()
    assert protocol.begin_sync(2, init_buckets)
    protocol.send_bucket([("mat_b", torch.from_numpy(step2_b))])
    protocol.send_bucket([("mat_a", torch.from_numpy(step2_a)), ("w", torch.from_numpy(step2_w))])
    protocol.after_base_weights()
    assert set(protocol._next_snapshot) == {"w"}
    assert len(slab_releases) == 2
    # Step 2 ordinary delta used step 1 as baseline.
    np.testing.assert_array_equal(seen_encode_pairs[0][0][0], step1_b.reshape(-1))
    np.testing.assert_array_equal(seen_encode_pairs[0][0][1], step2_b.reshape(-1))
    np.testing.assert_array_equal(seen_encode_pairs[1][0][0], step1_a.reshape(-1))
    np.testing.assert_array_equal(seen_encode_pairs[1][0][1], step2_a.reshape(-1))

    seen_encode_pairs.clear()
    protocol.finalize(2)
    # Recovery inside finalize() XORed step 2 targets (including new raw tensor w!) against disk HF checkpoint.
    np.testing.assert_array_equal(seen_encode_pairs[0][0][0], mat_a_hf.reshape(-1))
    np.testing.assert_array_equal(seen_encode_pairs[0][0][1], step2_a.reshape(-1))
    np.testing.assert_array_equal(seen_encode_pairs[1][0][0], mat_b_hf.reshape(-1))
    np.testing.assert_array_equal(seen_encode_pairs[1][0][1], step2_b.reshape(-1))
    assert protocol._recovery_payload.raw["w"] == bytes(int(b) ^ int(t) for b, t in zip(raw_hf, step2_w, strict=True))
    assert set(protocol._next_snapshot) == {"w"}
    np.testing.assert_array_equal(protocol._snapshot["w"].numpy(), step2_w)


def test_dsv41_release_delta_still_attempts_reverse_on_measurement_failure(monkeypatch):
    """If logprobs measurement fails after forward activation, reverse activation must still run."""
    import asyncio
    import importlib.util
    from pathlib import Path

    harness_path = Path(__file__).resolve().parents[4] / "manual" / "gpu_delta" / "dsv41_release_delta.py"
    spec = importlib.util.spec_from_file_location("dsv41_release_delta_test", harness_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    calls = []

    async def fake_activate(_clients, _identities, _pub, *, reverse=False):
        calls.append(("activate", reverse))
        return {"ok": True}

    async def fake_logprobs(_client):
        calls.append(("logprobs",))
        raise RuntimeError("measurement failed")

    async def fake_clear(_client):
        calls.append(("clear",))
        return {"cleared": True}

    monkeypatch.setattr(mod, "activate_publication", fake_activate)
    monkeypatch.setattr(mod, "_logprobs", fake_logprobs)
    monkeypatch.setattr(mod, "clear_gpu_delta_state", fake_clear)

    report = {}
    with pytest.raises(RuntimeError, match="measurement failed"):
        asyncio.run(mod._apply_measure_and_reverse(object(), object(), object(), report))
    assert calls == [("activate", False), ("logprobs",), ("activate", True), ("clear",)]


def test_inplace_snapshot_bounds_incomplete_staging_on_reordered_partial_batches(monkeypatch):
    """Interleaved partial batches must not grow ephemeral staging past the batch buffer limit."""
    protocol = object.__new__(gpu_delta.UpdateWeightFromGpuDelta)
    protocol.args = Namespace(update_weight_buffer_size=8)
    protocol._inplace_snapshot = True
    protocol._error = None
    protocol._kimi_k3_linear_num_heads = None
    protocol._direct_gpu = {}
    protocol._direct_gpu_bytes = 0
    protocol._ephemeral_staging = {}
    protocol._ephemeral_staging_bytes = 0
    protocol._next_snapshot = {}
    protocol._encoding_jobs = []
    protocol._gpu_batch_names = [[f"b{i}_a", f"b{i}_b"] for i in range(10)]
    protocol._batch_by_name = {name: idx for idx, names in enumerate(protocol._gpu_batch_names) for name in names}
    protocol._batch_remaining = [2] * 10
    protocol._snapshot = {
        name: torch.zeros(4, dtype=torch.uint8) for names in protocol._gpu_batch_names for name in names
    }
    protocol._plan = {
        name: {"name": name, "dtype": "U8", "shape": [4], "encoding": "xor_bytes"} for name in protocol._snapshot
    }
    protocol._seen = set()
    protocol._capturing = False
    protocol._encoder_pool = None
    protocol._raw_pool = None

    class _NoopStream:
        def wait_stream(self, _other):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            pass

    protocol._staging_stream = _NoopStream()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: _NoopStream())
    monkeypatch.setattr(torch.cuda, "stream", lambda s: s)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, _s: None)
    orig_empty = torch.empty
    monkeypatch.setattr(torch, "empty", lambda *a, pin_memory=False, **kw: orig_empty(*a, **kw))

    for i in range(10):
        protocol.send_bucket([(f"b{i}_a", torch.full((4,), i, dtype=torch.uint8))])
        if protocol._error is not None:
            break
    assert isinstance(protocol._error, ValueError)
    assert "incomplete staging exceeded" in str(protocol._error)
    assert protocol._direct_gpu_bytes + protocol._ephemeral_staging_bytes <= 8


def test_inplace_snapshot_enqueues_completed_batch_mid_bucket_before_charging_next(monkeypatch):
    """In-order export whose bucket spans two encoder batches must enqueue batch 0 before charging batch 1."""
    protocol = object.__new__(gpu_delta.UpdateWeightFromGpuDelta)
    protocol.args = Namespace(update_weight_buffer_size=28)
    protocol._inplace_snapshot = True
    protocol._error = None
    protocol._kimi_k3_linear_num_heads = None
    protocol._direct_gpu = {}
    protocol._direct_gpu_bytes = 0
    protocol._ephemeral_staging = {}
    protocol._ephemeral_staging_bytes = 0
    protocol._next_snapshot = {}
    protocol._encoding_jobs = []
    protocol._gpu_batch_names = [["a", "b", "c"], ["d", "e", "f"]]
    protocol._batch_by_name = {name: idx for idx, names in enumerate(protocol._gpu_batch_names) for name in names}
    protocol._batch_remaining = [3, 3]
    protocol._snapshot = {
        "norm": torch.zeros(6, dtype=torch.uint8),
        **{name: torch.zeros(8, dtype=torch.uint8) for name in ("a", "b", "c", "d", "e", "f")},
    }
    protocol._plan = {
        "norm": {"name": "norm", "dtype": "BF16", "shape": [3], "encoding": "raw"},
        **{
            name: {"name": name, "dtype": "BF16", "shape": [2, 2], "encoding": "bitcomp_zstd"}
            for name in ("a", "b", "c", "d", "e", "f")
        },
    }
    protocol._seen = set()
    protocol._capturing = False
    protocol._raw_pool = None
    protocol._streaming_publisher = None
    protocol._inplace_d2h_stream = None

    events = []

    class _TrackedStream:
        def __init__(self, label):
            self.label = label

        def wait_stream(self, other):
            events.append(("wait_stream", self.label, other.label))

        def wait_event(self, ev):
            assert ev.recorded
            events.append(("wait_event", self.label, ev.stream_label))

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            pass

    class _TrackedEvent:
        def __init__(self):
            self.recorded = False
            self.stream_label = None

        def record(self, stream):
            self.recorded = True
            self.stream_label = stream.label
            events.append(("record_event", stream.label))

    caller_stream = _TrackedStream("caller")
    staging_stream = _TrackedStream("staging")
    encoder_stream = _TrackedStream("encoder")
    protocol._staging_stream = staging_stream

    encoded_batches = []

    def fake_encode(tensors):
        encoded_batches.append([cur.clone() for _old, cur in tensors])
        events.append(("encode", len(tensors)))
        return _encoded_batch(tensors)

    protocol._gpu_encoder = Mock(stream=encoder_stream, encode_device=Mock(side_effect=fake_encode))

    class _InlinePool:
        def submit(self, fn, *args):
            result = fn(*args)
            fut = Mock()
            fut.done.return_value = True
            fut.result.return_value = result
            return fut

        def shutdown(self, wait=False):
            pass

    protocol._encoder_pool = _InlinePool()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: caller_stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: s)
    monkeypatch.setattr(torch.cuda, "Event", _TrackedEvent)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, _s: None)
    orig_empty = torch.empty
    monkeypatch.setattr(torch, "empty", lambda *a, pin_memory=False, **kw: orig_empty(*a, **kw))

    def bf16_matrix(val):
        return torch.full((2, 2), val, dtype=torch.bfloat16)

    protocol.send_bucket(
        [("norm", torch.full((3,), 1.0, dtype=torch.bfloat16)), ("a", bf16_matrix(2.0)), ("b", bf16_matrix(3.0))]
    )
    assert protocol._error is None
    assert len(protocol._encoding_jobs) == 0

    # Bucket 2 completes batch 0 at "c" (24B <= 28B) and then stages "d", "e" (16B <= 28B) without exceeding 28B.
    protocol.send_bucket([("c", bf16_matrix(4.0)), ("d", bf16_matrix(5.0)), ("e", bf16_matrix(6.0))])
    assert protocol._error is None
    assert len(protocol._encoding_jobs) == 1

    protocol.send_bucket([("f", bf16_matrix(7.0))])
    assert protocol._error is None
    assert len(protocol._encoding_jobs) == 2
    assert protocol._direct_gpu_bytes == 0
    assert protocol._ephemeral_staging_bytes == 0
    assert len(encoded_batches) == 2
    # Every encode must be preceded by a staging wait_stream + record_event -> encoder wait_event.
    assert events.count(("record_event", "staging")) == 2
    assert events.count(("wait_event", "encoder", "staging")) == 2
    for name, expected_val in [("a", 2.0), ("b", 3.0), ("c", 4.0)]:
        assert torch.equal(protocol._snapshot[name], bf16_matrix(expected_val).reshape(-1).view(torch.uint8))
    for name, expected_val in [("d", 5.0), ("e", 6.0), ("f", 7.0)]:
        assert torch.equal(protocol._snapshot[name], bf16_matrix(expected_val).reshape(-1).view(torch.uint8))
