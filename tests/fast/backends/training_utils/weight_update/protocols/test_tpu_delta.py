"""CPU unit tests for UpdateWeightTpuDelta protocol, gap_byteplane codec, and routing."""

from __future__ import annotations

import contextlib
import json
import socketserver
import threading
import time
import urllib.error
import urllib.request
from argparse import Namespace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Replicate, Shard
from torch.testing._internal.distributed.fake_pg import FakeStore

from miles.backends.training_utils.weight_update.hf_weight_iterator import WeightUpdatePlacement
from miles.backends.training_utils.weight_update.protocol import get_weight_transfer_protocol
from miles.backends.training_utils.weight_update.protocols import tpu_delta as proto_mod
from miles.backends.training_utils.weight_update.protocols.tpu_delta import (
    UpdateWeightTpuDelta,
    _assert_engines_serve_bf16,
    _RegistrationServer,
    _route_shard,
)
from miles.backends.training_utils.weight_update.protocols.tpu_sync import _ShardBlock
from miles.utils import arguments, gap_byteplane
from miles.utils.distributed_utils import RanksFailedError


def _args(**overrides) -> Namespace:
    defaults = dict(
        update_weight_transfer_mode="tpu-delta",
        custom_weight_transfer_protocol_path=None,
        colocate=False,
        lora_rank=0,
        train_backend="torchtitan",
        prefill_num_servers=None,
        pipeline_model_parallel_size=1,
        sglang_speculative_algorithm=None,
        enable_mtp_training=False,
        titan_fp8_recipe=None,
        # the trainer's config keeps the torchtitan arguments on `backend`
        backend=SimpleNamespace(titan_fp8_recipe=None),
        update_weight_engine_request_timeout=30.0,
        ft_components=(),
        tpu_sync_registration_timeout=10.0,
    )
    defaults.update(overrides)
    return Namespace(**defaults)


@contextlib.contextmanager
def _single_rank_dist(rank: int = 0, world_size: int = 1):
    with contextlib.ExitStack() as stack:
        stack.enter_context(patch.object(proto_mod.NodeProbeMixin, "_get_node_ip", return_value="127.0.0.1"))
        stack.enter_context(
            patch(
                "miles.backends.fsdp_utils.dtensor.current_platform.current_device",
                return_value=torch.device("cpu"),
            )
        )
        stack.enter_context(patch.object(proto_mod, "get_gloo_group", return_value=None))
        stack.enter_context(
            patch("miles.backends.training_utils.weight_update.protocols.tpu_sync.get_gloo_group", return_value=None)
        )
        stack.enter_context(patch("miles.utils.distributed_utils.get_gloo_group", return_value=None))
        stack.enter_context(patch("torch.distributed.is_initialized", return_value=True))
        stack.enter_context(patch("torch.distributed.get_rank", return_value=rank))
        stack.enter_context(patch("torch.distributed.get_world_size", return_value=world_size))
        stack.enter_context(patch("torch.distributed.barrier"))
        stack.enter_context(patch("torch.distributed.broadcast_object_list"))
        stack.enter_context(patch("torch.distributed.all_reduce"))
        stack.enter_context(
            patch(
                "torch.distributed.all_gather_object",
                side_effect=lambda out, obj, group=None: out.__setitem__(0, obj),
            )
        )
        yield


def _start_loopback_receiver():
    received_syncs: list[tuple[int, bool, dict[str, bytes]]] = []
    server_state: dict = {"active": None, "mirror": {}, "init_calls": 0, "fail_next_install": False}
    cond = threading.Condition(threading.Lock())

    class _Srv(socketserver.ThreadingMixIn, socketserver.TCPServer):
        allow_reuse_address = True
        daemon_threads = True

    class _H(socketserver.BaseRequestHandler):
        def handle(self) -> None:
            while (frame := gap_byteplane.read_frame(self.request)) is not None:
                mtype, sid, bv, tv, payload = frame
                with cond:
                    active = server_state["active"]
                    assert active is not None and sid == active["sid"] and bv == active["bv"] and tv == active["tv"]
                if mtype == gap_byteplane.MSG_SHARD:
                    meta, body = gap_byteplane.decode_shard_payload(payload)
                    name = meta["name"]
                    assert gap_byteplane.adler32_u32(body) == meta["adler32"]
                    if meta["encoding"] == gap_byteplane.ENCODING_FULL_RAW:
                        buf = np.frombuffer(body, dtype=np.uint8).copy()
                    else:
                        buf = server_state["mirror"][name].copy()
                        gap_byteplane.apply_gap_byteplane_zstd(buf, body, dtype_name=meta["dtype"])
                    with cond:
                        server_state["mirror"][name] = buf
                        active["dirty"][name] = buf.tobytes()
                        active["shards"] += 1
                        cond.notify_all()
                elif mtype == gap_byteplane.MSG_SYNC_DONE:
                    sender, count = gap_byteplane.SYNC_DONE_STRUCT.unpack(payload)
                    with cond:
                        active["done"][sender] = count
                        cond.notify_all()

    tcp = _Srv(("127.0.0.1", 0), _H)
    tcp_addr = f"127.0.0.1:{tcp.server_address[1]}"
    threading.Thread(target=tcp.serve_forever, daemon=True).start()

    class _FakeEngine:
        async def get_server_info(self):
            return {"quantization": None}

        async def plugin_weight_update(self, handler: str, payload: dict, flush_cache: bool = False):
            if handler == "tpu_delta.init_receiver":
                with cond:
                    server_state["init_calls"] += 1
                    server_state["active"] = None
                    server_state["mirror"].clear()
                req = urllib.request.Request(
                    f"http://{payload['controller_address']}/register",
                    data=json.dumps(
                        {
                            "job_name": payload["job_name"],
                            "stream_id": payload["stream_id"],
                            "tp_rank": 0,
                            "tp_size": 1,
                            "ep_rank": 0,
                            "ep_size": 1,
                            "data_addr": tcp_addr,
                        }
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5.0) as resp:
                    assert resp.status == 200
            elif handler == "tpu_delta.begin_receive":
                with cond:
                    assert server_state["active"] is None, "stale _active_sync left open"
                    server_state["active"] = {
                        "sid": payload["stream_id"],
                        "bv": payload["base_version"],
                        "tv": payload["target_version"],
                        "is_full": payload["is_full"],
                        "expected": set(payload["expected_senders"]),
                        "done": {},
                        "shards": 0,
                        "dirty": {},
                    }
            elif handler == "tpu_delta.install":
                with cond:
                    a = server_state["active"]
                    deadline = time.monotonic() + 5.0
                    while not (a["done"].keys() == a["expected"] and a["shards"] == sum(a["done"].values())):
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise TimeoutError("loopback install timed out waiting for shards/done")
                        cond.wait(timeout=remaining)
                    server_state["active"] = None
                    if server_state["fail_next_install"]:
                        server_state["fail_next_install"] = False
                        return {"success": False, "message": "injected install failure"}
                    received_syncs.append((a["tv"], a["is_full"], dict(a["dirty"])))
            return {"success": True}

    return tcp, _FakeEngine, received_syncs, server_state


def test_factory_and_validate_args() -> None:
    proto = get_weight_transfer_protocol(_args())
    assert isinstance(proto, UpdateWeightTpuDelta)
    assert proto.required_placement == WeightUpdatePlacement(gather_pp=False, gather_ep=False, gather_fsdp=False)
    assert proto.supports_sender_failover is False
    UpdateWeightTpuDelta.validate_args(_args())

    with pytest.raises(AssertionError, match="colocate"):
        UpdateWeightTpuDelta.validate_args(_args(colocate=True))
    with pytest.raises(AssertionError, match="LoRA"):
        UpdateWeightTpuDelta.validate_args(_args(lora_rank=8))


def test_validate_args_takes_fp8_recipe_only_with_layered_reload(monkeypatch) -> None:
    monkeypatch.delenv("SGLANG_TPU_DELTA_LAYERED_RELOAD", raising=False)
    with pytest.raises(ValueError, match="SGLANG_TPU_DELTA_LAYERED_RELOAD=1"):
        UpdateWeightTpuDelta.validate_args(_args(titan_fp8_recipe="rowwise_with_gw_hp"))
    monkeypatch.setenv("SGLANG_TPU_DELTA_LAYERED_RELOAD", "1")
    UpdateWeightTpuDelta.validate_args(_args(titan_fp8_recipe="rowwise_with_gw_hp"))


def test_speculation_check_rejects_tpu_delta_per_group_override() -> None:
    class _FakeSglang:
        def actor_values(self, key: str):
            return ["EAGLE"] if key == "speculative_algorithm" else []

    with pytest.raises(ValueError, match="tpu-delta weight transfer does not support speculative decoding"):
        arguments._check_tpu_sync_speculation(_args(update_weight_transfer_mode="tpu-delta"), sglang=_FakeSglang())


def test_assert_engines_serve_bf16_rejects_none_and_quantized() -> None:
    class _FakeUpdater:
        def __init__(self, info):
            self._info = info

        def submit_client_call(self, _method: str):
            class _Fut:
                def __init__(self, val):
                    self._val = val

                def result(self):
                    return self._val

            return _Fut(self._info)

    with pytest.raises(RuntimeError, match="get_server_info"):
        _assert_engines_serve_bf16({"c0": _FakeUpdater(None)})
    with pytest.raises(ValueError, match="--quantization 'fp8'"):
        _assert_engines_serve_bf16({"c0": _FakeUpdater({"quantization": "fp8"})})
    with pytest.raises(ValueError, match="--dtype 'float16'"):
        _assert_engines_serve_bf16({"c0": _FakeUpdater({"quantization": None, "dtype": "float16"})})
    for dtype in ("bfloat16", "auto"):
        _assert_engines_serve_bf16({"c0": _FakeUpdater({"quantization": None, "dtype": dtype})})


def test_registration_server_validates_tp_size_and_rank() -> None:
    srv = _RegistrationServer("127.0.0.1", stream_id="secret-stream")
    try:
        base = {"stream_id": "secret-stream", "ep_rank": 0, "ep_size": 1}
        srv.record({**base, "job_name": "j0", "tp_rank": 0, "tp_size": 2, "data_addr": "h:1"})
        # Idempotent identical re-registration is allowed; conflicting overwrite is rejected.
        srv.record({**base, "job_name": "j0", "tp_rank": 0, "tp_size": 2, "data_addr": "h:1"})
        with pytest.raises(ValueError, match="conflicting re-registration"):
            srv.record({**base, "job_name": "j0", "tp_rank": 0, "tp_size": 2, "data_addr": "evil:9999"})
        srv.record({**base, "job_name": "j0", "tp_rank": 1, "tp_size": 2, "data_addr": "h:2"})
        with pytest.raises(ValueError, match="tp_size=2, expected 4"):
            srv.wait_for_engines({"j0": 4}, timeout_s=0.1)
        with pytest.raises(ValueError, match="tp_rank=2"):
            srv.record({**base, "job_name": "j1", "tp_rank": 2, "tp_size": 2, "data_addr": "h:3"})
        with pytest.raises(ValueError, match="port"):
            srv.record({**base, "job_name": "j2", "tp_rank": 0, "tp_size": 1, "data_addr": "h:99999"})
        # Per-job errors stay isolated when another job is dropped.
        srv._set_error("bad_job", ValueError("bad reg"))
        srv.drop_job("other_job")
        with pytest.raises(ValueError, match="bad reg"):
            srv.wait_for_engines({"bad_job": 1}, timeout_s=0.1)
        # Wrong stream_id and non-numeric Content-Length return HTTP 400 without poisoning registration.
        for data, headers in (
            (
                json.dumps(
                    {
                        "job_name": "j0",
                        "stream_id": "wrong-\u00e9",
                        "tp_rank": 0,
                        "tp_size": 2,
                        "ep_rank": 0,
                        "ep_size": 1,
                        "data_addr": "evil:9999",
                    }
                ).encode("utf-8"),
                {"Content-Type": "application/json"},
            ),
            (b"{}", {"Content-Length": "abc", "Content-Type": "application/json"}),
        ):
            req = urllib.request.Request(f"http://{srv.address}/register", data=data, headers=headers, method="POST")
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                urllib.request.urlopen(req, timeout=2.0)
            assert exc_info.value.code == 400
        assert srv.wait_for_engines({"j0": 2}, timeout_s=0.1)["j0"][0]["data_addr"] == "h:1"
    finally:
        srv.shutdown()


def test_route_shard_handles_replicated_dim1_and_grouped_ep_overlap() -> None:
    eps = [
        {"data_addr": "h0:1", "ep_size": 2, "ep_rank": 0},
        {"data_addr": "h1:2", "ep_size": 2, "ep_rank": 1},
    ]
    assert _route_shard(
        name="model.layers.0.input_layernorm.weight",
        local_tensor=torch.zeros(8),
        block=None,
        global_shape=[8],
        rank=0,
        endpoints=eps,
    ) == [("h0:1", None, None), ("h1:2", None, None)]
    assert (
        _route_shard(
            name="model.layers.0.input_layernorm.weight",
            local_tensor=torch.zeros(8),
            block=None,
            global_shape=[8],
            rank=1,
            endpoints=eps,
        )
        == []
    )
    assert _route_shard(
        name="model.layers.0.linear_attn.in_proj_qkv.weight",
        local_tensor=torch.zeros(8, 4),
        block=_ShardBlock(dim=1, count=4, index=2),
        global_shape=[8, 16],
        rank=2,
        endpoints=eps,
    ) == [("h0:1", None, (1, 8, 4)), ("h1:2", None, (1, 8, 4))]
    assert _route_shard(
        name="model.layers.0.mlp.experts.down_proj",
        local_tensor=torch.zeros(2, 4, 8),
        block=_ShardBlock(dim=0, count=4, index=1),
        global_shape=[8, 4, 8],
        rank=1,
        endpoints=eps,
    ) == [("h0:1", None, (0, 2, 2))]
    assert (
        _route_shard(
            name="model.layers.0.mlp.experts.down_proj",
            local_tensor=torch.zeros(0, 4, 8),
            block=_ShardBlock(dim=0, count=4, index=0),
            global_shape=[0, 4, 8],
            rank=0,
            endpoints=eps,
        )
        == []
    )
    with pytest.raises(ValueError, match="dim=0 sharding"):
        _route_shard(
            name="model.layers.0.mlp.experts.down_proj",
            local_tensor=torch.zeros(8, 2, 8),
            block=_ShardBlock(dim=1, count=2, index=0),
            global_shape=[8, 4, 8],
            rank=0,
            endpoints=eps,
        )


@pytest.mark.parametrize(
    ("length", "positions"),
    [
        (1024, [0, 3, 10, 250]),
        (100_000, [5, 40_000, 80_000]),
        (500_000, [10, 250_000, 499_999]),
        (17_000_000, [1, 16_900_000]),
    ],
)
def test_gap_byteplane_gap_widths_and_roundtrip(length: int, positions: list[int]) -> None:
    old_t = torch.zeros(length, dtype=torch.bfloat16)
    new_t = old_t.clone()
    for idx in positions:
        new_t[idx] = 1.5
    old_u8 = old_t.view(torch.uint8).numpy()
    new_u8 = new_t.view(torch.uint8).numpy()
    enc, body = gap_byteplane.encode_gap_byteplane_zstd(old_u8, new_u8, dtype_name="bfloat16")
    assert enc == gap_byteplane.ENCODING_GAP_BP_ZSTD1
    dst = old_u8.copy()
    assert gap_byteplane.apply_gap_byteplane_zstd(dst, body, dtype_name="bfloat16") == len(positions)
    np.testing.assert_array_equal(dst, new_u8)


def test_gap_byteplane_fallbacks_and_bounds() -> None:
    import zstandard

    s_old = torch.zeros(4, dtype=torch.bfloat16).view(torch.uint8).numpy()
    s_new = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.bfloat16).view(torch.uint8).numpy()
    enc_s, body_s = gap_byteplane.encode_gap_byteplane_zstd(s_old, s_new, dtype_name="bfloat16")
    assert enc_s == gap_byteplane.ENCODING_FULL_RAW
    assert body_s == s_new.tobytes()

    fp_old = torch.zeros(8, dtype=torch.float32).view(torch.uint8).numpy()
    fp_new = torch.arange(8, dtype=torch.float32).view(torch.uint8).numpy()
    assert gap_byteplane.encode_gap_byteplane_zstd(fp_old, fp_new, dtype_name="float32") == (
        gap_byteplane.ENCODING_FULL_RAW,
        fp_new.tobytes(),
    )

    dst = np.zeros(32, dtype=np.uint8)
    packed_big = gap_byteplane.GAP_HEADER_STRUCT.pack(200, 4) + b"\x01" * (200 * 6)
    for write_size, pattern in ((True, "exceeds limit"), (False, "content size")):
        comp_big = zstandard.ZstdCompressor(level=1, write_content_size=write_size).compress(packed_big)
        with pytest.raises(ValueError, match=pattern):
            gap_byteplane.apply_gap_byteplane_zstd(dst, comp_big, dtype_name="bfloat16")
    packed_ok = gap_byteplane.GAP_HEADER_STRUCT.pack(1, 1) + bytes([0, 1, 0])
    with pytest.raises(zstandard.ZstdError):
        gap_byteplane.apply_gap_byteplane_zstd(
            dst, zstandard.ZstdCompressor(level=1).compress(packed_ok) + b"junk", dtype_name="bfloat16"
        )
    with pytest.raises(ValueError, match="1D C-contiguous uint8"):
        gap_byteplane.encode_gap_byteplane_zstd(
            np.zeros((2, 4), dtype=np.uint8), np.zeros((2, 4), dtype=np.uint8), dtype_name="bfloat16"
        )


@pytest.mark.parametrize("recipe", [None, "rowwise_with_gw_hp"])
def test_connect_requires_fp8_engines_exactly_when_the_trainer_has_an_fp8_recipe(recipe) -> None:
    """The recipe lives on the trainer config's `backend`, not at its top level."""
    tcp, fake_engine_cls, _, _ = _start_loopback_receiver()
    seen: dict = {}
    try:
        proto = UpdateWeightTpuDelta(_args(backend=SimpleNamespace(titan_fp8_recipe=recipe)))
        with (
            _single_rank_dist(),
            patch.object(
                proto_mod,
                "_assert_engines_serve_bf16",
                side_effect=lambda updaters, require_fp8=False: seen.update(require_fp8=require_fp8),
            ),
        ):
            proto.connect([fake_engine_cls()], [1], [0], ["c0"], None, proto.required_placement, "all")
    finally:
        tcp.shutdown()
        tcp.server_close()
    assert seen == {"require_fp8": recipe is not None}


def test_end_to_end_protocol_and_failure_recovery() -> None:
    tcp, fake_engine_cls, received_syncs, server_state = _start_loopback_receiver()
    try:
        proto = UpdateWeightTpuDelta(_args())
        with _single_rank_dist():
            proto.connect([fake_engine_cls()], [1], [0], ["c0"], None, proto.required_placement, "all")
            w0 = torch.zeros(1024, 64, dtype=torch.bfloat16)
            a0 = torch.arange(16, dtype=torch.float32)

            # Duplicate tensor name within one sync is rejected loudly.
            assert proto.begin_sync(1, lambda **_: iter(()))
            with pytest.raises(ValueError, match="duplicate weight name"):
                proto.send_bucket([("w", w0), ("w", w0)])

            # Sync 1 (full).
            assert proto.begin_sync(1, lambda **_: iter(()))
            proto.send_bucket([("w", w0), ("a", a0)])
            proto.after_base_weights()
            assert proto.update_weight_metrics["tpu_delta/is_full"] == 1.0
            assert proto._committed_version == 1

            # Sync 2 (delta): only 2 elements in w change; a is unchanged and omitted.
            w1 = w0.clone()
            w1[0, 5] = 4.0
            w1[500, 12] = -1.5
            assert proto.begin_sync(2, lambda **_: iter(()))
            proto.send_bucket([("w", w1), ("a", a0)])
            proto.after_base_weights()
            assert proto.update_weight_metrics["tpu_delta/is_full"] == 0.0
            assert proto.update_weight_metrics["tpu_delta/dirty_shards"] == 1.0
            assert proto.update_weight_metrics["tpu_delta/wire_bytes"] < 2000
            assert received_syncs[1][2].keys() == {"w"}
            assert received_syncs[1][2]["w"] == w1.view(torch.uint8).numpy().tobytes()

            # Install failure resets trainer state and forces receiver re-init + full sync on retry.
            old_stream_id = proto._stream_id
            server_state["fail_next_install"] = True
            assert proto.begin_sync(3, lambda **_: iter(()))
            proto.send_bucket([("w", w1), ("a", a0)])
            with pytest.raises(RanksFailedError, match="tpu_delta.install"):
                proto.after_base_weights()
            assert proto._committed_version is None
            assert proto._prev_slices == {}
            assert proto._registered_cells == set()
            assert proto._stream_id != old_stream_id

            # Retry without connect() re-inits the receiver and completes a full sync cleanly.
            assert proto.begin_sync(3, lambda **_: iter(()))
            proto.send_bucket([("w", w1), ("a", a0)])
            proto.after_base_weights()
            assert server_state["init_calls"] == 2
            assert proto.update_weight_metrics["tpu_delta/is_full"] == 1.0

            # Single-rank encode failure is wrapped in agree_on_failure_context and triggers clean reset.
            assert proto.begin_sync(4, lambda **_: iter(()))
            proto.send_bucket([("w", w1), ("a", a0)])
            with patch.object(proto_mod, "_encode_one_task", side_effect=RuntimeError("encode boom")):
                with pytest.raises(RanksFailedError, match="encode boom"):
                    proto.after_base_weights()
            assert proto._committed_version is None
            assert proto._registered_cells == set()
            proto.shutdown()
    finally:
        tcp.shutdown()
        tcp.server_close()


def test_send_bucket_skips_d2h_for_replicated_weights_on_nonzero_rank() -> None:
    proto = UpdateWeightTpuDelta(_args())
    with _single_rank_dist(rank=1, world_size=2):
        assert proto.begin_sync(1, lambda **_: iter(()))
        w = torch.zeros(4, 4, dtype=torch.bfloat16)
        proto.send_bucket([("w", w)])
        assert len(proto._collected_weights) == 1
        assert proto._collected_weights[0][1].device.type == "meta"
        assert proto._d2h_buffers == {}
        encoded, meta_by_key, routes = proto._build_routes_and_encode(
            proto._collected_weights,
            rank=1,
            all_endpoints=[{"data_addr": "h:1", "ep_size": 1, "ep_rank": 0}],
            is_full=True,
        )
        assert encoded == []
        assert meta_by_key == {}
        assert routes == {}


@pytest.mark.parametrize("placements", [(Replicate(), Shard(0)), (Shard(0), Replicate())])
def test_hsdp_sends_each_shard_once_and_preserves_the_manifest(placements):
    routes = []
    for rank in range(4):
        dist.init_process_group("fake", rank=rank, world_size=4, store=FakeStore())
        try:
            mesh = init_device_mesh("cpu", (2, 2))
            weight = DTensor.from_local(torch.ones(2, 2, dtype=torch.bfloat16), mesh, placements)
            proto = UpdateWeightTpuDelta(_args())
            assert proto.begin_sync(1, lambda **_: iter(()))
            proto.send_bucket([("w", weight)])
            [(_, local, block)] = proto._collected_weights
            assert proto_mod._full_shape(local, block) == [4, 2]
            encoded, _, destinations = proto._build_routes_and_encode(
                proto._collected_weights,
                rank=rank,
                all_endpoints=[{"data_addr": "h:1", "ep_size": 1, "ep_rank": 0}],
                is_full=True,
            )
            assert len(encoded) == len(proto._d2h_buffers) == len(destinations)
            routes.extend(dst for _, _, dst in destinations)
        finally:
            dist.destroy_process_group()
    assert sorted(routes) == [(0, 0, 2), (0, 2, 2)]


class _ServerInfo:
    def __init__(self, info):
        self._info = info

    def submit_client_call(self, _method: str):
        return type("_Done", (), {"result": lambda _self: self._info})()


def test_fp8_engines_pass_only_with_layered_reload(monkeypatch) -> None:
    fp8 = {"c0": _ServerInfo({"quantization": "fp8", "dtype": "bfloat16"})}
    monkeypatch.delenv("SGLANG_TPU_DELTA_LAYERED_RELOAD", raising=False)
    with pytest.raises(ValueError, match="SGLANG_TPU_DELTA_LAYERED_RELOAD=1"):
        _assert_engines_serve_bf16(fp8)
    monkeypatch.setenv("SGLANG_TPU_DELTA_LAYERED_RELOAD", "1")
    _assert_engines_serve_bf16(fp8)
    with pytest.raises(ValueError, match="quantization 'awq'"):
        _assert_engines_serve_bf16({"c0": _ServerInfo({"quantization": "awq", "dtype": "bfloat16"})})


def test_fp8_recipe_requires_fp8_engines(monkeypatch) -> None:
    monkeypatch.setenv("SGLANG_TPU_DELTA_LAYERED_RELOAD", "1")
    bf16 = {"c0": _ServerInfo({"quantization": None, "dtype": "bfloat16"})}
    fp8 = {"c0": _ServerInfo({"quantization": "fp8", "dtype": "bfloat16"})}
    with pytest.raises(ValueError, match="--quantization None"):
        _assert_engines_serve_bf16(bf16, require_fp8=True)
    _assert_engines_serve_bf16(fp8, require_fp8=True)
    _assert_engines_serve_bf16(bf16)
    # the dtype check still applies to a layered FP8 engine
    with pytest.raises(ValueError, match="--dtype 'float16'"):
        _assert_engines_serve_bf16({"c0": _ServerInfo({"quantization": "fp8", "dtype": "float16"})}, require_fp8=True)
