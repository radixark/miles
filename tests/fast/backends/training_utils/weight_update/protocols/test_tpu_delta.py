"""CPU unit tests for UpdateWeightTpuDelta protocol, gap_byteplane codec, and routing."""

from __future__ import annotations

import asyncio
import contextlib
import json
import socketserver
import threading
import time
import urllib.error
import urllib.request
from argparse import Namespace
from unittest.mock import AsyncMock, patch

import numpy as np
import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Replicate, Shard
from torch.testing._internal.distributed.fake_pg import FakeStore

# Accelerator-specific extras are optional in the general CPU test image.
pytest.importorskip("tpu_weight_sync", reason="install the tpu-delta extra", exc_type=ModuleNotFoundError)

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
from miles.ray import placement_group as pg_mod
from miles.ray.train_actor import WeightUpdateOutput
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
        update_weight_engine_request_timeout=30.0,
        ft_components=(),
        tpu_sync_registration_timeout=10.0,
        tpu_sync_return_after_d2h=False,
        fully_async=False,
        pause_generation_mode="in_place",
        log_inference_engine_weight_checksums=False,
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
                side_effect=lambda out, obj, group=None: out.__setitem__(slice(None), [obj] * len(out)),
            )
        )
        yield


class _SessionEngine:
    async def pause_generation(self, mode):
        assert mode == "in_place"

    async def begin_weight_update(self, selector, sync_base):
        assert sync_base

    async def end_weight_update(self, expected_lora_checksums):
        assert expected_lora_checksums is None

    async def update_weight_version(self, weight_version):
        assert isinstance(weight_version, str)

    async def continue_generation(self):
        pass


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

    class _FakeEngine(_SessionEngine):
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
                            "stream_install": True,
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
                    assert payload["stream_id"] == a["sid"]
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
    with pytest.raises(ValueError, match="BF16-to-BF16"):
        UpdateWeightTpuDelta.validate_args(_args(titan_fp8_recipe="rowwise"))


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
        srv.drop_job("bad_job")
        assert srv._errors == {}
        for bad_addr in (
            ":1234",
            "127.0.0.1:+80",
            "127.0.0.1:1_0",
            "[::1:1234",
            "::1:1234",
            "[[::1]]:1234",
            "[::1]]:1234",
            "foo]:1234",
        ):
            with pytest.raises(ValueError, match="data_addr"):
                srv.record({**base, "job_name": "j_addr", "tp_rank": 0, "tp_size": 1, "data_addr": bad_addr})
        srv.record({**base, "job_name": "j_ipv6", "tp_rank": 0, "tp_size": 1, "data_addr": "[::1]:1234"})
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
        for bad_val in ("yes", 1, None):
            with pytest.raises(ValueError, match="tp_shard_non_expert"):
                srv.record(
                    {
                        **base,
                        "job_name": "j3",
                        "tp_rank": 0,
                        "tp_size": 2,
                        "data_addr": "h:4",
                        "tp_shard_non_expert": bad_val,
                    }
                )
        # Unauthenticated HTTP POST with invalid tp_shard_non_expert returns 400 without poisoning _errors.
        bad_req = urllib.request.Request(
            f"http://{srv.address}/register",
            data=json.dumps(
                {
                    **base,
                    "stream_id": "wrong-stream-id",
                    "job_name": "j0",
                    "tp_rank": 1,
                    "tp_size": 2,
                    "data_addr": "h:9",
                    "tp_shard_non_expert": "yes",
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(bad_req, timeout=2.0)
        assert exc_info.value.code == 400
        assert srv._errors == {}
        srv.record({**base, "job_name": "j_default", "tp_rank": 0, "tp_size": 2, "data_addr": "h:6"})
        assert srv._endpoints["j_default"][0]["tp_shard_non_expert"] is False
        srv.record(
            {**base, "job_name": "j4", "tp_rank": 0, "tp_size": 2, "data_addr": "h:5", "tp_shard_non_expert": True}
        )
        assert srv._endpoints["j4"][0]["tp_shard_non_expert"] is True
        assert srv._endpoints["j_default"][0]["supports_relay"] is False
        for bad_val in ("yes", 1, None):
            with pytest.raises(ValueError, match="supports_relay"):
                srv.record(
                    {
                        **base,
                        "job_name": "j_relay_bad",
                        "tp_rank": 0,
                        "tp_size": 2,
                        "data_addr": "h:7",
                        "supports_relay": bad_val,
                    }
                )
        srv.record(
            {**base, "job_name": "j_relay", "tp_rank": 0, "tp_size": 2, "data_addr": "h:8", "supports_relay": True}
        )
        assert srv._endpoints["j_relay"][0]["supports_relay"] is True
        with pytest.raises(ValueError, match="conflicting re-registration"):
            srv.record(
                {
                    **base,
                    "job_name": "j_relay",
                    "tp_rank": 0,
                    "tp_size": 2,
                    "data_addr": "h:8",
                    "supports_relay": False,
                }
            )
        assert srv.wait_for_engines({"j0": 2}, timeout_s=0.1)["j0"][0]["data_addr"] == "h:1"
    finally:
        srv.shutdown()


def test_route_shard_handles_replicated_dim1_and_grouped_ep_overlap() -> None:
    eps = [
        {"data_addr": "h0:1", "tp_size": 2, "tp_rank": 0, "ep_size": 2, "ep_rank": 0, "tp_shard_non_expert": False},
        {"data_addr": "h1:2", "tp_size": 2, "tp_rank": 1, "ep_size": 2, "ep_rank": 1, "tp_shard_non_expert": False},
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


def test_route_shard_tp_shards_large_non_expert_tensors() -> None:
    eps = [
        {"data_addr": "tp0:1", "tp_size": 4, "tp_rank": 0, "ep_size": 1, "ep_rank": 0, "tp_shard_non_expert": True},
        {"data_addr": "tp1:2", "tp_size": 4, "tp_rank": 1, "ep_size": 1, "ep_rank": 0, "tp_shard_non_expert": True},
        {"data_addr": "tp2:3", "tp_size": 4, "tp_rank": 2, "ep_size": 1, "ep_rank": 0, "tp_shard_non_expert": True},
        {"data_addr": "tp3:4", "tp_size": 4, "tp_rank": 3, "ep_size": 1, "ep_rank": 0, "tp_shard_non_expert": True},
    ]
    # Replicated >= 1 MiB non-expert tensor splits across TP ranks from rank 0.
    assert _route_shard(
        name="model.embed_tokens.weight",
        local_tensor=torch.zeros(256, 2048, dtype=torch.bfloat16),
        block=None,
        global_shape=[256, 2048],
        rank=0,
        endpoints=eps,
    ) == [
        ("tp0:1", (0, 0, 64), None),
        ("tp1:2", (0, 64, 64), None),
        ("tp2:3", (0, 128, 64), None),
        ("tp3:4", (0, 192, 64), None),
    ]
    # FSDP count=8 > tp_size=4 maps rank 3 directly to TP rank 1's second half.
    assert _route_shard(
        name="model.embed_tokens.weight",
        local_tensor=torch.zeros(32, 2048, dtype=torch.bfloat16),
        block=_ShardBlock(dim=0, count=8, index=3),
        global_shape=[256, 2048],
        rank=3,
        endpoints=eps,
    ) == [("tp1:2", None, (0, 32, 32))]
    # FSDP count=2 < tp_size=4 slices into TP ranks 0 and 1 only.
    assert _route_shard(
        name="model.embed_tokens.weight",
        local_tensor=torch.zeros(128, 2048, dtype=torch.bfloat16),
        block=_ShardBlock(dim=0, count=2, index=0),
        global_shape=[256, 2048],
        rank=0,
        endpoints=eps,
    ) == [("tp0:1", (0, 0, 64), None), ("tp1:2", (0, 64, 64), None)]
    # Small (< 1 MiB) and dim0-indivisible tensors stay replicated.
    assert (
        len(
            _route_shard(
                name="model.layers.0.norm.weight",
                local_tensor=torch.zeros(128, 128, dtype=torch.bfloat16),
                block=None,
                global_shape=[128, 128],
                rank=0,
                endpoints=eps,
            )
        )
        == 4
    )
    assert (
        len(
            _route_shard(
                name="model.embed_tokens.weight",
                local_tensor=torch.zeros(258, 2048, dtype=torch.bfloat16),
                block=None,
                global_shape=[258, 2048],
                rank=0,
                endpoints=eps,
            )
        )
        == 4
    )
    # Grouped expert >= 1 MiB with ep_size=1, tp_size>1 stays replicated (never TP-sharded).
    assert (
        len(
            _route_shard(
                name="model.layers.0.mlp.experts.gate_up_proj",
                local_tensor=torch.zeros(16, 256, 256, dtype=torch.bfloat16),
                block=None,
                global_shape=[16, 256, 256],
                rank=0,
                endpoints=eps,
            )
        )
        == 4
    )
    with pytest.raises(ValueError, match="dim=0 sharding"):
        _route_shard(
            name="model.embed_tokens.weight",
            local_tensor=torch.zeros(256, 1024, dtype=torch.bfloat16),
            block=_ShardBlock(dim=1, count=2, index=0),
            global_shape=[256, 2048],
            rank=0,
            endpoints=eps,
        )
    # Mixed tp_shard_non_expert across tp_size > 1 endpoints is rejected loudly.
    proto = UpdateWeightTpuDelta(_args())
    with pytest.raises(ValueError, match="mixed rollout tp_shard_non_expert"):
        proto._collect_encode_jobs(
            [],
            rank=0,
            all_endpoints=[
                {
                    "data_addr": "a:1",
                    "tp_size": 2,
                    "tp_rank": 0,
                    "ep_size": 1,
                    "ep_rank": 0,
                    "tp_shard_non_expert": True,
                },
                {
                    "data_addr": "b:1",
                    "tp_size": 2,
                    "tp_rank": 0,
                    "ep_size": 1,
                    "ep_rank": 0,
                    "tp_shard_non_expert": False,
                },
            ],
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
            assert proto._sender.committed_version == proto._coordinator.committed_version == 1

            # Sync 2 (delta): only 2 elements in w change; a is unchanged and omitted.
            w1 = w0.clone()
            w1[0, 5] = 4.0
            w1[500, 12] = -1.5
            assert proto.begin_sync(2, lambda **_: iter(()))
            proto.send_bucket([("w", w1), ("a", a0)])
            proto.after_base_weights()
            assert proto.update_weight_metrics["tpu_delta/is_full"] == 0.0
            assert proto.update_weight_metrics["tpu_delta/dirty_shards"] == 1.0
            assert proto._sender.committed_version == proto._coordinator.committed_version == 2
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

            # An uncertain install cannot be retried against the same engine, even after reconnect.
            proto.connect([fake_engine_cls()], [1], [0], ["c0"], None, proto.required_placement, "all")
            with pytest.raises(RuntimeError, match="quarantined"):
                proto.begin_sync(3, lambda **_: iter(()))
            proto.set_target_snapshot({"c0": "replacement"})
            proto.connect([fake_engine_cls()], [1], [0], ["c0"], None, proto.required_placement, "all")
            assert proto.begin_sync(3, lambda **_: iter(()))
            proto.send_bucket([("w", w1), ("a", a0)])
            proto.after_base_weights()
            assert server_state["init_calls"] == 2
            assert proto.update_weight_metrics["tpu_delta/is_full"] == 1.0

            # Single-rank encode failure is wrapped in agree_on_failure_context and triggers clean reset.
            assert proto.begin_sync(4, lambda **_: iter(()))
            proto.send_bucket([("w", w1), ("a", a0)])
            with patch("tpu_weight_sync.delta.sender._encode_one_task", side_effect=RuntimeError("encode boom")):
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
        encode_jobs, meta_by_key, routes = proto._collect_encode_jobs(
            proto._collected_weights,
            rank=1,
            all_endpoints=[
                {"data_addr": "h:1", "tp_size": 1, "ep_size": 1, "ep_rank": 0, "tp_shard_non_expert": False}
            ],
        )
        assert encode_jobs == {}
        assert meta_by_key == {}
        assert routes == {}


@pytest.mark.parametrize("placements", [(Replicate(), Shard(0)), (Shard(0), Replicate())])
def test_hsdp_sends_each_shard_once_and_preserves_the_manifest(placements, monkeypatch):
    monkeypatch.setattr(UpdateWeightTpuDelta, "_agree_iteration", lambda *_: None)  # FakeStore has no Gloo group.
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
            encode_jobs, _, destinations = proto._collect_encode_jobs(
                proto._collected_weights,
                rank=rank,
                all_endpoints=[
                    {"data_addr": "h:1", "tp_size": 1, "ep_size": 1, "ep_rank": 0, "tp_shard_non_expert": False}
                ],
            )
            assert len(encode_jobs) == len(proto._d2h_buffers) == len(destinations)
            routes.extend(dst for _, _, dst in destinations)
        finally:
            dist.destroy_process_group()
    assert sorted(routes) == [(0, 0, 2), (0, 2, 2)]


def test_send_bucket_gathers_only_tp_sharded_dim1_non_experts(monkeypatch) -> None:
    monkeypatch.setattr(UpdateWeightTpuDelta, "_agree_iteration", lambda *_: None)  # FakeStore has no Gloo group.

    def _cpu_gather(t: torch.Tensor) -> torch.Tensor:
        return t.redistribute(placements=[Replicate()] * t.device_mesh.ndim).to_local()

    # Large dim-0-divisible Shard(1) non-expert is gathered and routed as TP dim-0 slices.
    gather_calls = 0
    routes = []
    eps = [
        {"data_addr": "tp0:1", "tp_size": 2, "tp_rank": 0, "ep_size": 1, "ep_rank": 0, "tp_shard_non_expert": True},
        {"data_addr": "tp1:2", "tp_size": 2, "tp_rank": 1, "ep_size": 1, "ep_rank": 0, "tp_shard_non_expert": True},
    ]

    def _counting_gather(t: torch.Tensor) -> torch.Tensor:
        nonlocal gather_calls
        gather_calls += 1
        return _cpu_gather(t)

    for rank in range(4):
        dist.init_process_group("fake", rank=rank, world_size=4, store=FakeStore())
        try:
            mesh = init_device_mesh("cpu", (2, 2))
            proto = UpdateWeightTpuDelta(_args())
            proto._engine_tp_sizes = {"c0": 2}
            assert proto.begin_sync(1, lambda **_: iter(()))
            large = DTensor.from_local(torch.ones(256, 1024, dtype=torch.bfloat16), mesh, (Replicate(), Shard(1)))
            small = DTensor.from_local(torch.ones(64, 32, dtype=torch.bfloat16), mesh, (Replicate(), Shard(1)))
            indiv = DTensor.from_local(torch.ones(257, 1024, dtype=torch.bfloat16), mesh, (Replicate(), Shard(1)))
            expert = DTensor.from_local(torch.ones(2, 512, 512, dtype=torch.bfloat16), mesh, (Replicate(), Shard(1)))
            with patch.object(proto_mod, "gather_full_param", side_effect=_counting_gather):
                proto.send_bucket(
                    [
                        ("model.language_model.layers.0.linear_attn.in_proj_qkv.weight", large),
                        ("model.language_model.layers.0.small_qkv.weight", small),
                        ("model.language_model.layers.0.indiv_qkv.weight", indiv),
                        ("model.language_model.layers.0.mlp.experts.gate_up_proj", expert),
                    ]
                )
            by_name = {n: (t, b) for n, t, b in proto._collected_weights}
            assert by_name["model.language_model.layers.0.linear_attn.in_proj_qkv.weight"][1] is None
            assert tuple(by_name["model.language_model.layers.0.linear_attn.in_proj_qkv.weight"][0].shape) == (
                256,
                2048,
            )
            owner = proto_mod._replicated_owner("model.language_model.layers.0.linear_attn.in_proj_qkv.weight", 4)
            assert (
                by_name["model.language_model.layers.0.linear_attn.in_proj_qkv.weight"][0].device.type == "meta"
            ) == (rank != owner)
            # Small (< 1 MiB), dim-0-indivisible, and grouped-expert Shard(1) tensors keep block != None (no gather).
            assert by_name["model.language_model.layers.0.small_qkv.weight"][1].dim == 1
            assert by_name["model.language_model.layers.0.indiv_qkv.weight"][1].dim == 1
            assert by_name["model.language_model.layers.0.mlp.experts.gate_up_proj"][1].dim == 1
            routes.extend(
                _route_shard(
                    name="model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
                    local_tensor=by_name["model.language_model.layers.0.linear_attn.in_proj_qkv.weight"][0],
                    block=None,
                    global_shape=[256, 2048],
                    rank=rank,
                    endpoints=eps,
                    world_size=4,
                )
            )
        finally:
            dist.destroy_process_group()
    assert gather_calls == 4
    assert routes == [("tp0:1", (0, 0, 128), None), ("tp1:2", (0, 128, 128), None)]

    # tp_size == 1 never gathers Shard(1) non-experts.
    dist.init_process_group("fake", rank=0, world_size=2, store=FakeStore())
    try:
        mesh = init_device_mesh("cpu", (2,))
        proto = UpdateWeightTpuDelta(_args())
        proto._engine_tp_sizes = {"c0": 1}
        assert proto.begin_sync(1, lambda **_: iter(()))
        large = DTensor.from_local(torch.ones(256, 1024, dtype=torch.bfloat16), mesh, (Shard(1),))
        with patch.object(proto_mod, "gather_full_param") as mock_gather:
            proto.send_bucket([("model.language_model.layers.0.linear_attn.in_proj_qkv.weight", large)])
        mock_gather.assert_not_called()
    finally:
        dist.destroy_process_group()

    # Mixed tp_size engines (1 and 2) gather Shard(1) non-expert and route full vs dim-0 slices.
    owner = proto_mod._replicated_owner("model.language_model.layers.0.linear_attn.in_proj_qkv.weight", 2)
    dist.init_process_group("fake", rank=owner, world_size=2, store=FakeStore())
    try:
        mesh = init_device_mesh("cpu", (2,))
        proto = UpdateWeightTpuDelta(_args())
        proto._engine_tp_sizes = {"c0": 1, "c1": 2}
        assert proto.begin_sync(1, lambda **_: iter(()))
        large = DTensor.from_local(torch.ones(256, 1024, dtype=torch.bfloat16), mesh, (Shard(1),))
        with patch.object(proto_mod, "gather_full_param", side_effect=_cpu_gather):
            proto.send_bucket([("model.language_model.layers.0.linear_attn.in_proj_qkv.weight", large)])
        mixed_eps = [
            {
                "data_addr": "c0:1",
                "tp_size": 1,
                "tp_rank": 0,
                "ep_size": 1,
                "ep_rank": 0,
                "tp_shard_non_expert": False,
            },
            *eps,
        ]
        name, collected, block = proto._collected_weights[0]
        assert block is None
        assert _route_shard(
            name=name,
            local_tensor=collected,
            block=None,
            global_shape=[256, 2048],
            rank=owner,
            endpoints=mixed_eps,
            world_size=2,
        ) == [("c0:1", None, None), ("tp0:1", (0, 0, 128), None), ("tp1:2", (0, 128, 128), None)]
    finally:
        dist.destroy_process_group()


def test_full_sync_uses_ring_relay_when_all_engines_support_it() -> None:
    seen_begin: dict[str, dict] = {}
    wait_expected: dict[str, int] = {}
    received_lock = threading.Condition()
    received: dict[str, list[tuple[int, int | None, bytes]]] = {"e0": [], "e1": []}
    handler_errors: list[BaseException] = []
    servers: list[socketserver.TCPServer] = []
    addrs: dict[str, str] = {}

    def _reset_received(expected: dict[str, int]) -> None:
        seen_begin.clear()
        handler_errors.clear()
        wait_expected.clear()
        wait_expected.update(expected)
        with received_lock:
            received["e0"].clear()
            received["e1"].clear()

    def _snapshot(tag: str) -> list[tuple[int, int | None, bytes]]:
        with received_lock:
            return list(received[tag])

    def _make_engine(
        tag: str,
        *,
        supports_relay: bool = True,
        ep_rank: int = 0,
        ep_size: int = 1,
        fail_init: bool = False,
        fail_begin: bool = False,
    ):
        class _Srv(socketserver.ThreadingMixIn, socketserver.TCPServer):
            allow_reuse_address = True
            daemon_threads = True

        class _H(socketserver.BaseRequestHandler):
            def handle(self) -> None:
                try:
                    while (frame := gap_byteplane.read_frame(self.request)) is not None:
                        mtype, _sid, _bv, _tv, payload = frame
                        if mtype in (gap_byteplane.MSG_RELAY_SHARD, gap_byteplane.MSG_RELAY_DONE):
                            hops = gap_byteplane.RELAY_HOPS_STRUCT.unpack_from(payload, 0)[0]
                            inner = bytes(payload[gap_byteplane.RELAY_HOPS_STRUCT.size :])
                        else:
                            hops = None
                            inner = bytes(payload)
                        with received_lock:
                            received[tag].append((mtype, hops, inner))
                            received_lock.notify_all()
                except BaseException as exc:  # noqa: BLE001
                    handler_errors.append(exc)

        srv = _Srv(("127.0.0.1", 0), _H)
        addrs[tag] = f"127.0.0.1:{srv.server_address[1]}"
        servers.append(srv)
        threading.Thread(target=srv.serve_forever, daemon=True).start()

        class _FakeEngine(_SessionEngine):
            async def get_server_info(self):
                return {"quantization": None}

            async def plugin_weight_update(self, handler: str, payload: dict, flush_cache: bool = False):
                if handler == "tpu_delta.init_receiver":
                    if fail_init:
                        return {"success": False, "message": "init failed"}
                    req = urllib.request.Request(
                        f"http://{payload['controller_address']}/register",
                        data=json.dumps(
                            {
                                "stream_install": True,
                                "job_name": payload["job_name"],
                                "stream_id": payload["stream_id"],
                                "tp_rank": 0,
                                "tp_size": 1,
                                "ep_rank": ep_rank,
                                "ep_size": ep_size,
                                "supports_relay": supports_relay,
                                "data_addr": addrs[tag],
                            }
                        ).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=5.0) as resp:
                        assert resp.status == 200
                elif handler == "tpu_delta.begin_receive":
                    if fail_begin:
                        return {"success": False, "message": "begin failed"}
                    seen_begin[tag] = dict(payload)
                elif handler == "tpu_delta.install":
                    need = wait_expected.get(tag, 0)
                    if need > 0:
                        deadline = time.monotonic() + 5.0
                        with received_lock:
                            while len(received[tag]) < need and time.monotonic() < deadline:
                                received_lock.wait(timeout=0.1)
                return {"success": True}

        return _FakeEngine()

    try:
        proto = UpdateWeightTpuDelta(_args())
        with _single_rank_dist():
            # Full sync 1 relays to root engine e0 with MSG_RELAY_SHARD/MSG_RELAY_DONE.
            _reset_received({"e0": 2})
            proto.connect(
                [_make_engine("e0"), _make_engine("e1")],
                [1, 1],
                [0, 1],
                ["e0", "e1"],
                None,
                proto.required_placement,
                "all",
            )
            w0 = torch.ones(8, 8, dtype=torch.bfloat16)
            assert proto.begin_sync(1, lambda **_: iter(()))
            proto.send_bucket([("w", w0)])
            proto.after_base_weights()
            assert handler_errors == []
            assert seen_begin["e0"]["relay_next_by_tp"] == [addrs["e1"]]
            assert seen_begin["e1"]["relay_next_by_tp"] == [addrs["e0"]]
            e0_msgs, e1_msgs = _snapshot("e0"), _snapshot("e1")
            assert len(e0_msgs) == 2 and len(e1_msgs) == 0
            assert e0_msgs[0][0] == gap_byteplane.MSG_RELAY_SHARD and e0_msgs[0][1] == 1
            meta, body = gap_byteplane.decode_shard_payload(e0_msgs[0][2])
            assert meta["name"] == "w"
            assert body.tobytes() == w0.view(torch.uint8).numpy().tobytes()
            assert e0_msgs[1][0] == gap_byteplane.MSG_RELAY_DONE and e0_msgs[1][1] == 1
            assert gap_byteplane.SYNC_DONE_STRUCT.unpack(e0_msgs[1][2]) == (0, 1)

            # Delta sync after a relayed full sync sends directly to both engines without relay_next_by_tp.
            _reset_received({"e0": 2, "e1": 2})
            w1 = w0.clone()
            w1[0, 0] = 2.0
            assert proto.begin_sync(2, lambda **_: iter(()))
            proto.send_bucket([("w", w1)])
            proto.after_base_weights()
            assert handler_errors == []
            assert "relay_next_by_tp" not in seen_begin["e0"]
            assert "relay_next_by_tp" not in seen_begin["e1"]
            e0_msgs, e1_msgs = _snapshot("e0"), _snapshot("e1")
            assert [m[0] for m in e0_msgs] == [gap_byteplane.MSG_SHARD, gap_byteplane.MSG_SYNC_DONE]
            assert [m[0] for m in e1_msgs] == [gap_byteplane.MSG_SHARD, gap_byteplane.MSG_SYNC_DONE]

            # Fallback to direct fanout when any engine lacks supports_relay.
            _reset_received({"e0": 2, "e1": 2})
            proto.connect(
                [_make_engine("e0", supports_relay=True), _make_engine("e1", supports_relay=False)],
                [1, 1],
                [0, 1],
                ["e0", "e1"],
                None,
                proto.required_placement,
                "all",
            )
            assert proto.begin_sync(3, lambda **_: iter(()))
            proto.send_bucket([("w", w1)])
            proto.after_base_weights()
            assert handler_errors == []
            assert "relay_next_by_tp" not in seen_begin["e0"]
            assert "relay_next_by_tp" not in seen_begin["e1"]
            e0_msgs, e1_msgs = _snapshot("e0"), _snapshot("e1")
            assert [m[0] for m in e0_msgs] == [gap_byteplane.MSG_SHARD, gap_byteplane.MSG_SYNC_DONE]
            assert [m[0] for m in e1_msgs] == [gap_byteplane.MSG_SHARD, gap_byteplane.MSG_SYNC_DONE]

            # Differing lane layouts disable ring relay; mixed ep_size is rejected loudly.
            proto._endpoint_table["e0"] = [
                {"data_addr": "e0:0", "tp_rank": 0, "tp_size": 2, "ep_rank": 0, "ep_size": 2, "supports_relay": True},
                {"data_addr": "e0:1", "tp_rank": 1, "tp_size": 2, "ep_rank": 1, "ep_size": 2, "supports_relay": True},
            ]
            proto._endpoint_table["e1"] = [
                {"data_addr": "e1:0", "tp_rank": 0, "tp_size": 2, "ep_rank": 1, "ep_size": 2, "supports_relay": True},
                {"data_addr": "e1:1", "tp_rank": 1, "tp_size": 2, "ep_rank": 0, "ep_size": 2, "supports_relay": True},
            ]
            assert not proto._can_relay_full(list(proto.cell_updaters_of_cell_id.values()))
            proto.connect(
                [_make_engine("e0", ep_rank=0, ep_size=1), _make_engine("e1", ep_rank=0, ep_size=2)],
                [1, 1],
                [0, 1],
                ["e0", "e1"],
                None,
                proto.required_placement,
                "all",
            )
            assert proto.begin_sync(3, lambda **_: iter(()))
            proto.send_bucket([("w", w1)])
            with pytest.raises(RanksFailedError, match="mixed rollout ep_size"):
                proto.after_base_weights()

            # Under FT, partial init_receiver and begin_receive failures drop the bad engine and send directly.
            ft_proto = UpdateWeightTpuDelta(_args(ft_components=("weight_update",)))
            for label, engines in (
                ("init", [_make_engine("e0"), _make_engine("e1", fail_init=True)]),
                ("begin", [_make_engine("e0"), _make_engine("e1", fail_begin=True)]),
            ):
                _reset_received({"e0": 2})
                ft_proto.set_target_snapshot({"e0": "healthy", "e1": label})
                ft_proto.connect(engines, [1, 1], [0, 1], ["e0", "e1"], None, ft_proto.required_placement, "all")
                assert ft_proto.begin_sync(4, lambda **_: iter(()))
                ft_proto.send_bucket([("w", w1)])
                ft_proto.after_base_weights()
                assert ("e1", label) in ft_proto._quarantined
                assert handler_errors == [], label
                if label == "init":
                    assert "relay_next_by_tp" not in seen_begin["e0"]
                e0_msgs, e1_msgs = _snapshot("e0"), _snapshot("e1")
                assert [m[0] for m in e0_msgs] == [gap_byteplane.MSG_SHARD, gap_byteplane.MSG_SYNC_DONE]
                assert e1_msgs == []
            ft_proto.shutdown()
            proto.shutdown()
    finally:
        for srv in servers:
            srv.shutdown()
            srv.server_close()


def test_background_delta_sync_lifecycle_and_failure_reset() -> None:
    tcp, fake_engine_cls, received_syncs, server_state = _start_loopback_receiver()
    try:
        args = _args(tpu_sync_return_after_d2h=True, fully_async=False)
        proto = UpdateWeightTpuDelta(args)
        assert proto.use_weight_update_session is False
        events: list[str] = []
        with (
            _single_rank_dist(),
            patch.object(proto_mod, "maybe_pause_engines", side_effect=lambda *_: events.append("pause")),
            patch.object(proto_mod, "begin_weight_update", side_effect=lambda *_, **__: events.append("begin")),
            patch.object(proto_mod, "end_weight_update", side_effect=lambda *_: events.append("end")),
            patch.object(proto_mod, "set_weight_version", side_effect=lambda *_: events.append("version")),
            patch.object(proto_mod, "maybe_resume_engines", side_effect=lambda *_: events.append("resume")),
        ):
            proto.connect([fake_engine_cls()], [1], [0], ["c0"], None, proto.required_placement, "all")
            w0 = torch.zeros(1024, 64, dtype=torch.bfloat16)

            # Sync 1 (full) runs synchronously inside the protocol-owned session.
            assert proto.begin_sync(1, lambda **_: iter(()))
            proto.send_bucket([("w", w0)])
            proto.after_base_weights()
            assert not proto.has_pending_sync
            assert events == ["pause", "begin", "end", "version", "resume"]
            assert proto._committed_version == 1

            # Sync 2 (delta) returns after D2H with engine paused and runs encode/send/install in background.
            events.clear()
            w1 = w0.clone()
            w1[1, 2] = 3.0
            assert proto.begin_sync(2, lambda **_: iter(()))
            proto.send_bucket([("w", w1)])
            proto.after_base_weights()
            assert proto.has_pending_sync
            assert events[:2] == ["pause", "begin"]
            proto.wait_pending_sync()
            assert not proto.has_pending_sync
            assert events == ["pause", "begin", "end", "version", "resume"]
            assert proto._committed_version == 2
            assert proto.update_weight_metrics["tpu_delta/bg_total_s"] >= 0.0
            raw_bytes = w1.numel() * w1.element_size()
            assert proto.update_weight_metrics["tpu_delta/bg_raw_bytes"] == float(raw_bytes)
            assert proto.update_weight_metrics["tpu_delta/bg_wire_bytes"] > 0.0
            assert proto.update_weight_metrics["tpu_delta/bg_dirty_shards"] == 1.0
            assert received_syncs[1][2]["w"] == w1.view(torch.uint8).numpy().tobytes()

            # Sync 3 background install failure resets state on wait_pending_sync().
            server_state["fail_next_install"] = True
            assert proto.begin_sync(3, lambda **_: iter(()))
            proto.send_bucket([("w", w1)])
            proto.after_base_weights()
            assert proto.has_pending_sync
            with pytest.raises(RanksFailedError, match="background transfer"):
                proto.wait_pending_sync()
            assert not proto.has_pending_sync
            assert proto._committed_version is None
            assert proto._registered_cells == set()

            with pytest.raises(RuntimeError, match="quarantined"):
                proto.begin_sync(4, lambda **_: iter(()))
            proto.set_target_snapshot({"c0": "replacement"})
            proto.connect([fake_engine_cls()], [1], [0], ["c0"], None, proto.required_placement, "all")
            # Sync 4 (full re-anchor) preserves prior settled bg_* byte metrics.
            bg_raw = proto.update_weight_metrics["tpu_delta/bg_raw_bytes"]
            bg_wire = proto.update_weight_metrics["tpu_delta/bg_wire_bytes"]
            bg_dirty = proto.update_weight_metrics["tpu_delta/bg_dirty_shards"]
            assert proto.begin_sync(4, lambda **_: iter(()))
            proto.send_bucket([("w", w1)])
            proto.after_base_weights()
            assert proto._committed_version == 1
            assert proto.update_weight_metrics["tpu_delta/is_full"] == 1.0
            assert proto.update_weight_metrics["tpu_delta/bg_raw_bytes"] == bg_raw
            assert proto.update_weight_metrics["tpu_delta/bg_wire_bytes"] == bg_wire
            assert proto.update_weight_metrics["tpu_delta/bg_dirty_shards"] == bg_dirty
    finally:
        proto.shutdown()
        tcp.shutdown()
        tcp.server_close()


def test_bg_done_http_retry_and_failures() -> None:
    stream_id = "deadbeef" * 4
    reg = _RegistrationServer("127.0.0.1", stream_id=stream_id)
    try:
        reg.expect_bg_done(1, 2, {0, 1})
        real_urlopen = urllib.request.urlopen
        attempts = 0

        def _flaky_urlopen(req, timeout=None):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise urllib.error.URLError("transient")
            return real_urlopen(req, timeout=timeout)

        with patch.object(urllib.request, "urlopen", side_effect=_flaky_urlopen):
            proto_mod._post_bg_json(
                reg.address,
                "/bg_done",
                {"stream_id": stream_id, "bg_sync_id": 1, "target_version": 2, "rank": 1, "ok": True, "error": None},
                timeout_s=5.0,
            )
        assert attempts == 2
        reg.record_bg_done(
            {"stream_id": stream_id, "bg_sync_id": 1, "target_version": 2, "rank": 0, "ok": True, "error": None}
        )
        reg.wait_for_bg_done(1, {0, 1}, timeout_s=1.0, target_version=2)

        # Conflicting overwrite for the same (bg_sync_id, rank) is rejected.
        with pytest.raises(ValueError, match="conflicting bg_done"):
            reg.record_bg_done(
                {"stream_id": stream_id, "bg_sync_id": 1, "target_version": 2, "rank": 1, "ok": False, "error": "x"}
            )

        # HTTPError fails immediately without retrying; total deadline caps retries.
        http_calls = 0

        def _http_400(req, timeout=None):
            nonlocal http_calls
            http_calls += 1
            raise urllib.error.HTTPError(req.full_url, 400, "bad", {}, None)

        with (
            patch.object(urllib.request, "urlopen", side_effect=_http_400),
            pytest.raises(urllib.error.HTTPError),
        ):
            proto_mod._post_bg_json(reg.address, "/bg_done", {"stream_id": stream_id}, timeout_s=5.0)
        assert http_calls == 1

        timeouts: list[float] = []

        def _slow_fail(req, timeout=None):
            timeouts.append(timeout)
            time.sleep(0.06)
            raise urllib.error.URLError("slow")

        with (
            patch.object(urllib.request, "urlopen", side_effect=_slow_fail),
            pytest.raises(urllib.error.URLError),
        ):
            proto_mod._post_bg_json(reg.address, "/bg_done", {"stream_id": stream_id}, timeout_s=0.1, max_attempts=5)
        assert len(timeouts) <= 2 and all(0.0 < t <= 0.1 for t in timeouts)

        reg.clear_bg_sync(1)
        reg.expect_bg_done(2, 3, {0, 1})
        with pytest.raises(TimeoutError, match="ranks"):
            reg.wait_for_bg_done(2, {0, 1}, timeout_s=0.05, target_version=3)
        proto_mod._post_bg_json(
            reg.address,
            "/bg_done",
            {"stream_id": stream_id, "bg_sync_id": 2, "target_version": 3, "rank": 1, "ok": False, "error": "boom"},
            timeout_s=5.0,
        )
        with pytest.raises(RuntimeError, match="rank 1 failed for v=3: boom"):
            reg.wait_for_bg_done(2, {0, 1}, timeout_s=1.0, target_version=3)
    finally:
        reg.shutdown()


def test_prepare_failure_quarantines_only_the_unclosed_generation():
    proto = UpdateWeightTpuDelta(_args())
    proto.set_target_snapshot({"good": "a", "bad": "b"})
    good = Namespace(cell_id="good", is_errored=False)
    bad = Namespace(cell_id="bad", is_errored=True)
    session = proto_mod._EngineSession(cells=[good, bad])
    session.opened = True
    with (
        patch.object(proto_mod, "end_weight_update") as end,
        patch.object(proto_mod, "maybe_resume_engines") as resume,
    ):
        proto._abandon_engine_session(session)
    end.assert_called_once_with([good])
    resume.assert_called_once_with(proto.args, [good])
    assert proto._quarantined == {("bad", "b")}


def test_abandon_engine_session_and_pending_weight_update_settle() -> None:
    proto = UpdateWeightTpuDelta(_args(tpu_sync_return_after_d2h=True, fully_async=False))
    events: list[str] = []

    class _Cell:
        is_errored = False

    session = proto_mod._EngineSession(cells=[_Cell()])
    session.opened = True
    with (
        patch.object(proto_mod, "end_weight_update", side_effect=lambda *_: events.append("end")),
        patch.object(proto_mod, "maybe_resume_engines", side_effect=lambda *_: events.append("resume")),
    ):
        proto._abandon_engine_session(session)
    assert events == ["end", "resume"]

    order: list[str] = []

    async def _slow_wait():
        await asyncio.sleep(0.02)
        order.append("wait")

    actor = Namespace(wait_pending_weight_update=AsyncMock(side_effect=_slow_wait))
    rollout = Namespace(set_weight_version=AsyncMock(side_effect=lambda v, **_: order.append(f"version:{v}")))
    controller = Namespace(
        end_update_weights=AsyncMock(side_effect=lambda **_: order.append("end") or []),
        abort_update_weights=AsyncMock(side_effect=lambda: order.append("abort")),
    )
    info = Namespace(snapshot_cell_id_to_hashes={})
    output = WeightUpdateOutput(weight_version=7, failed_cell_ids=(), pending_weight_update=True)
    args = Namespace(
        update_weight_transfer_mode="broadcast",
        log_inference_engine_weight_checksums=False,
        debug_train_only=False,
        debug_rollout_only=False,
    )
    pending = pg_mod.PendingWeightUpdate(
        args=args,
        actor_model=actor,
        rollout_executor=rollout,
        inference_controller=controller,
        info=info,
        output=output,
        rollout_id=1,
        trainer_model_id=None,
        replay_checkpoint_dir=None,
    )

    async def _concurrent_settle():
        await asyncio.gather(pending.settle(), pending.settle())
        await pending.settle()

    asyncio.run(_concurrent_settle())
    assert order == ["wait", "end", "version:7"]

    order.clear()
    failing_actor = Namespace(wait_pending_weight_update=AsyncMock(side_effect=RuntimeError("bg failed")))
    failing_pending = pg_mod.PendingWeightUpdate(
        args=args,
        actor_model=failing_actor,
        rollout_executor=rollout,
        inference_controller=controller,
        info=info,
        output=output,
        rollout_id=2,
        trainer_model_id=None,
        replay_checkpoint_dir=None,
    )
    with pytest.raises(RuntimeError, match="bg failed"):
        asyncio.run(failing_pending.settle())
    assert order == ["abort"]


@pytest.mark.parametrize("background", [False, True])
def test_receipt_requires_successful_publication(background):
    args = _args()
    args.run_uuid = "receipt-test"
    args.check_weight_update_replay_dir = None
    snapshot = pg_mod.UpdatableEngines([object()], [1], [0], ["c0"], {"c0": "a"})
    controller = Namespace(
        start_update_weights=AsyncMock(return_value=snapshot),
        end_update_weights=AsyncMock(return_value=[]),
        abort_update_weights=AsyncMock(),
    )
    actor = Namespace(update_weights=AsyncMock(), wait_pending_weight_update=AsyncMock())
    executor = Namespace(set_weight_version=AsyncMock())

    async def attempt(token, expected):
        actor.update_weights.return_value = WeightUpdateOutput(
            weight_version=7, failed_cell_ids=(), debug_weight_update_id=token, pending_weight_update=background
        )
        pending = await pg_mod.update_weights(args, actor, executor, controller)
        assert actor.update_weights.call_args.kwargs["info"].published_delta == expected
        if background:
            assert (args.run_uuid, None, "rollout") not in pg_mod._delta_receipts
            await pending.settle()

    async def run():
        await attempt("one", None)
        executor.set_weight_version.side_effect = RuntimeError("rejected")
        with pytest.raises(RuntimeError, match="rejected"):
            await attempt("two", ("one", 7))
        executor.set_weight_version.side_effect = None
        await attempt("three", None)
        controller.start_update_weights.return_value = pg_mod.UpdatableEngines(
            [object()], [1], [0], ["c0"], {"c0": "b"}
        )
        controller.end_update_weights.side_effect = RuntimeError("failed end")
        with pytest.raises(RuntimeError, match="failed end"):
            await attempt("four", None)
        assert (args.run_uuid, None, "rollout") not in pg_mod._delta_receipts

    asyncio.run(run())


@pytest.mark.parametrize("flag", ["TPU_DELTA_SKIP_TOWERS", "TPU_DELTA_PROF", "TPU_DELTA_BATCH_SMALL_GATHERS"])
def test_delta_flags_must_match_before_iteration(flag):
    def disagree(states, local, **kwargs):
        (flags, *other), failed, towers = local
        remote = ({**flags, flag: not flags[flag]}, *other)
        states[:] = [local, (remote, failed, towers)]

    with _single_rank_dist(world_size=2), patch.object(dist, "all_gather_object", side_effect=disagree):
        with pytest.raises(RuntimeError, match=flag):
            UpdateWeightTpuDelta(_args()).begin_sync(1, lambda **_: iter(()))


@pytest.mark.parametrize("background", [False, True])
@pytest.mark.parametrize(
    "failed",
    ["pause_generation", "begin_weight_update", "end_weight_update", "update_weight_version", "continue_generation"],
)
def test_delta_session_failure_never_commits_or_reuses_uncertain_engines(background, failed):
    tcp, engine_cls, _, _ = _start_loopback_receiver()
    engine = engine_cls()
    proto = UpdateWeightTpuDelta(_args(tpu_sync_return_after_d2h=background))
    try:
        with _single_rank_dist():
            proto.set_target_snapshot({"c0": "original"})
            proto.connect([engine], [1], [0], ["c0"], None, proto.required_placement, "target")
            assert not proto.use_weight_update_session
            weight = torch.ones(8, dtype=torch.bfloat16)
            proto.begin_sync(1, lambda **_: iter(()))
            proto.send_bucket([("w", weight)])
            proto.after_base_weights()
            assert proto._committed_version == 1

            failure = AsyncMock(return_value={"success": False, "message": "rejected"})
            if failed in ("pause_generation", "continue_generation"):
                failure.side_effect = TimeoutError("generation acknowledgement lost")
            engine.continue_generation = AsyncMock()
            engine.pause_generation = AsyncMock()
            setattr(engine, failed, failure)
            proto.begin_sync(2, lambda **_: iter(()))
            proto.send_bucket([("w", weight + 1)])
            with pytest.raises(RanksFailedError):
                proto.after_base_weights()
                proto.wait_pending_sync()
            failure.assert_awaited_once()
            assert proto._committed_version is None
            assert not proto.has_pending_sync
            if failed == "continue_generation":
                assert engine.pause_generation.await_count == 2
            else:
                engine.continue_generation.assert_not_awaited()
            with pytest.raises(RuntimeError, match="quarantined"):
                proto.begin_sync(3, lambda **_: iter(()))
    finally:
        proto.shutdown()
        tcp.shutdown()
        tcp.server_close()


def test_delta_updater_skips_only_checkpoint_towers_and_keeps_exports_complete(monkeypatch):
    from miles.backends.torchtitan_utils import hf_weight_iterator as titan
    from miles.backends.training_utils.weight_update import updater

    monkeypatch.setenv("TPU_DELTA_SKIP_TOWERS", "1")
    tcp, engine_cls, received, _ = _start_loopback_receiver()
    args = _args(hf_checkpoint="unused", update_weight_buffer_size=1024, save_engine_weights_interval=None)
    frozen = "model.audio.encoder.weight"
    live = "model.visual.encoder.weight"
    tensor = torch.zeros(8, dtype=torch.bfloat16)
    try:
        with (
            _single_rank_dist(),
            patch.object(updater, "get_gloo_group", return_value=None),
            patch.object(titan, "_checkpoint_dtypes", return_value={}),
            patch.object(titan, "load_hf_config", return_value=Namespace()),
            patch.object(titan, "has_checkpoint_towers", return_value=True),
            patch.object(titan, "get_hf_atomic_update_groups", return_value=[]),
            patch.object(titan, "hf_weights", return_value=[(live, tensor)]),
            patch.object(titan, "iter_checkpoint_tower_units", return_value=[[(frozen, tensor)]]) as towers,
        ):
            trainer = updater.WeightUpdater(
                args,
                [],
                weights_getter=lambda: None,
                model_name="test",
                quantization_config=None,
                iterator_factory=titan.TitanHfWeightIterator.build,
                parallel_state=None,
                is_lora=False,
            )
            trainer.connect_rollout_engines([engine_cls()], [1], [0], ["c0"])
            try:
                trainer.update_weights(1)
                assert set(received[0][2]) == {live, frozen}
                tensor.add_(1)
                trainer.update_weights(2)
                assert trainer.protocol._frozen_towers == {frozen}
                assert set(received[1][2]) == {live}
                towers.assert_called_once()
                with patch.object(trainer, "_start_export", return_value=None):
                    trainer.update_weights(3, export_dir="export")
                assert towers.call_count == 2
                trainer.protocol.invalidate_baseline()
                trainer.update_weights(4)
                assert towers.call_count == 3
                assert set(received[-1][2]) == {live, frozen}
            finally:
                trainer.protocol.shutdown()
    finally:
        tcp.shutdown()
        tcp.server_close()
