"""CPU unit tests for UpdateWeightTpuDelta protocol, gap_byteplane codec, and routing."""

from __future__ import annotations

import contextlib
import threading
from argparse import Namespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from miles.backends.training_utils.weight_update.hf_weight_iterator import WeightUpdatePlacement
from miles.backends.training_utils.weight_update.protocol import get_weight_transfer_protocol
from miles.backends.training_utils.weight_update.protocols import tpu_delta as proto_mod
from miles.backends.training_utils.weight_update.protocols.tpu_delta import UpdateWeightTpuDelta, _route_shard
from miles.backends.training_utils.weight_update.protocols.tpu_sync import _ShardBlock
from miles.utils import gap_byteplane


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
    )
    defaults.update(overrides)
    return Namespace(**defaults)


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


def test_route_shard_handles_replicated_dim1_and_grouped_ep_overlap() -> None:
    eps = [
        {"data_addr": "h0:1", "ep_size": 2, "ep_rank": 0},
        {"data_addr": "h1:2", "ep_size": 2, "ep_rank": 1},
    ]
    # Replicated tensor sent by rank 0 only.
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

    # Non-expert dim-1 shard goes to every engine rank with dst slice [1, start, len].
    assert _route_shard(
        name="model.layers.0.linear_attn.in_proj_qkv.weight",
        local_tensor=torch.zeros(8, 4),
        block=_ShardBlock(dim=1, count=4, index=2),
        global_shape=[8, 16],
        rank=2,
        endpoints=eps,
    ) == [("h0:1", None, (1, 8, 4)), ("h1:2", None, (1, 8, 4))]

    # Grouped 3D expert: trainer fsdp=4 ([2,4)), engine ep=2 (ep0=[0,4), ep1=[4,8)) -> routes only to ep0 at [0,2,2].
    assert _route_shard(
        name="model.layers.0.mlp.experts.down_proj",
        local_tensor=torch.zeros(2, 4, 8),
        block=_ShardBlock(dim=0, count=4, index=1),
        global_shape=[8, 4, 8],
        rank=1,
        endpoints=eps,
    ) == [("h0:1", None, (0, 2, 2))]

    # Grouped 3D expert sharded on non-zero dim must fail loudly.
    with pytest.raises(ValueError, match="dim=0 sharding"):
        _route_shard(
            name="model.layers.0.mlp.experts.down_proj",
            local_tensor=torch.zeros(8, 2, 8),
            block=_ShardBlock(dim=1, count=2, index=0),
            global_shape=[8, 4, 8],
            rank=0,
            endpoints=eps,
        )


def test_gap_byteplane_golden_roundtrip_and_raw_fallback() -> None:
    old_t = torch.zeros(4096, dtype=torch.bfloat16)
    new_t = old_t.clone()
    new_t[0] = 1.5
    new_t[3000] = -3.25
    old_u8 = old_t.view(torch.uint8).numpy()
    new_u8 = new_t.view(torch.uint8).numpy()
    enc, body = gap_byteplane.encode_gap_byteplane_zstd(old_u8, new_u8, dtype_name="bfloat16")
    assert enc == gap_byteplane.ENCODING_GAP_BP_ZSTD1
    dst = old_u8.copy()
    assert gap_byteplane.apply_gap_byteplane_zstd(dst, body, dtype_name="bfloat16") == 2
    np.testing.assert_array_equal(dst, new_u8)

    # Small all-changed BF16 falls back to FULL_RAW when zstd delta isn't smaller.
    s_old = torch.zeros(4, dtype=torch.bfloat16).view(torch.uint8).numpy()
    s_new = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.bfloat16).view(torch.uint8).numpy()
    enc_s, body_s = gap_byteplane.encode_gap_byteplane_zstd(s_old, s_new, dtype_name="bfloat16")
    assert enc_s == gap_byteplane.ENCODING_FULL_RAW
    assert body_s == s_new.tobytes()


def test_end_to_end_protocol_with_loopback_tcp_receiver() -> None:
    # Minimal loopback TBD1 receiver mirroring TpuDeltaReceiver semantics to verify real TCP framing.
    received_syncs: list[tuple[int, bool, dict[str, bytes]]] = []
    server_state: dict = {"active": None, "mirror": {}}
    cond = threading.Condition(threading.Lock())

    import socketserver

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
    try:

        class _FakeEngine:
            async def get_server_info(self):
                return {"quantization": None}

            async def plugin_weight_update(self, handler: str, payload: dict, flush_cache: bool = False):
                if handler == "tpu_delta.init_receiver":
                    import json
                    import urllib.request

                    req = urllib.request.Request(
                        f"http://{payload['controller_address']}/register",
                        data=json.dumps(
                            {
                                "job_name": payload["job_name"],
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
                        while not (a["done"].keys() == a["expected"] and a["shards"] == sum(a["done"].values())):
                            cond.wait(timeout=5.0)
                        received_syncs.append((a["tv"], a["is_full"], dict(a["dirty"])))
                        server_state["active"] = None
                return {"success": True}

        proto = UpdateWeightTpuDelta(_args())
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
                patch(
                    "miles.backends.training_utils.weight_update.protocols.tpu_sync.get_gloo_group", return_value=None
                )
            )
            stack.enter_context(patch("miles.utils.distributed_utils.get_gloo_group", return_value=None))
            stack.enter_context(patch("torch.distributed.get_rank", return_value=0))
            stack.enter_context(patch("torch.distributed.get_world_size", return_value=1))
            stack.enter_context(patch("torch.distributed.barrier"))
            stack.enter_context(patch("torch.distributed.broadcast_object_list"))
            stack.enter_context(patch("torch.distributed.all_reduce"))
            stack.enter_context(
                patch(
                    "torch.distributed.all_gather_object",
                    side_effect=lambda out, obj, group=None: out.__setitem__(0, obj),
                )
            )
            proto.connect([_FakeEngine()], [1], [0], ["c0"], None, proto.required_placement, "all")
            w0 = torch.zeros(1024, 64, dtype=torch.bfloat16)
            a0 = torch.arange(16, dtype=torch.float32)
            assert proto.begin_sync(1, lambda **_: iter(()))
            proto.send_bucket([("w", w0), ("a", a0)])
            proto.after_base_weights()
            assert proto.update_weight_metrics["tpu_delta/is_full"] == 1.0

            # Sync 2: only 2 elements in w change; a is unchanged and omitted.
            w1 = w0.clone()
            w1[0, 5] = 4.0
            w1[500, 12] = -1.5
            assert proto.begin_sync(2, lambda **_: iter(()))
            proto.send_bucket([("w", w1), ("a", a0)])
            proto.after_base_weights()
            assert proto.update_weight_metrics["tpu_delta/is_full"] == 0.0
            assert proto.update_weight_metrics["tpu_delta/dirty_shards"] == 1.0
            assert proto.update_weight_metrics["tpu_delta/wire_bytes"] < 2000
            assert len(received_syncs) == 2
            assert received_syncs[1][2].keys() == {"w"}
            assert received_syncs[1][2]["w"] == w1.view(torch.uint8).numpy().tobytes()
            proto._close_conns()
            if proto._registrar is not None:
                proto._registrar.shutdown()
    finally:
        tcp.shutdown()
        tcp.server_close()
