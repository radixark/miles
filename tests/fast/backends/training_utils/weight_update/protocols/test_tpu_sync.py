"""CPU unit tests for UpdateWeightTpuSync protocol, factory dispatch, and DTensor collection."""

from __future__ import annotations

import asyncio
import contextlib
import sys
from argparse import Namespace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Partial, Replicate, Shard
from torch.distributed.tensor.placement_types import _StridedShard
from torch.testing._internal.distributed.fake_pg import FakeStore

from miles.backends.training_utils.weight_update.hf_weight_iterator import WeightUpdatePlacement
from miles.backends.training_utils.weight_update.protocol import get_weight_transfer_protocol
from miles.backends.training_utils.weight_update.protocols import tpu_sync as proto_mod
from miles.backends.training_utils.weight_update.protocols.tpu_sync import (
    UpdateWeightTpuSync,
    _fsdp_shard_block,
    _full_shape,
    _gather_and_validate_manifest,
    _pick_data_endpoint,
    _ShardBlock,
    _trainer_variable,
)
from miles.utils.distributed_utils import RanksFailedError


class _FakeTransfer:
    async def wait(self) -> None:
        return None


class _FakeController:
    def __init__(self, port: int = 0) -> None:
        self.port = port
        self.registered: set[str] = set()
        self.transfers: list[dict] = []

    def get_registered_units(self) -> set[str]:
        return set(self.registered)

    def start_transfer(self, **kwargs) -> _FakeTransfer:
        self.transfers.append(kwargs)
        return _FakeTransfer()


class _FakeControllerServer:
    def __init__(self, controller: _FakeController) -> None:
        self.controller = controller

    def start(self) -> int:
        return 51234


class _FakeSynchronizer:
    def __init__(self, tensors, *, parallelism: int, bind_ip: str) -> None:
        self.bound = tensors
        self.parallelism = parallelism
        self.bind_ip = bind_ip
        self.local_port = 41000
        self.listener_port = 42000
        self.events: list[str] = []

    def get_local_endpoints(self):
        return [{"endpoint": f"{self.bind_ip}:{self.local_port}"}]

    def bind_weights(self, tensors) -> None:
        self.bound = tensors
        self.events.append("bind")

    def unbind_weights(self) -> None:
        self.bound = None
        self.events.append("unbind")


class _FakeEngine:
    def __init__(self, controller: _FakeController) -> None:
        self.calls: list[tuple[str, dict]] = []
        self._controller = controller

    async def plugin_weight_update(self, handler: str, payload: dict, flush_cache: bool = False) -> dict:
        self.calls.append((handler, payload))
        if handler == "tpu_sync.init_receiver":
            job = payload["job_name"]
            for rank in range(4):
                self._controller.registered.add(f"{job}/{rank}")
        return {"success": True}


def _tpu_sync_args(**overrides) -> Namespace:
    defaults = dict(
        update_weight_transfer_mode="tpu-sync",
        custom_weight_transfer_protocol_path=None,
        colocate=False,
        update_weight_engine_request_timeout=30.0,
        ft_components=(),
        tpu_sync_parallelism=8,
        tpu_sync_group_size=16,
        tpu_sync_num_groups=1,
        tpu_sync_registration_timeout=120.0,
        tpu_sync_release_staging_hbm=True,
    )
    defaults.update(overrides)
    return Namespace(**defaults)


def _run_sync(protocol: UpdateWeightTpuSync, buckets: list[list[tuple[str, torch.Tensor]]], version: int = 1) -> None:
    assert protocol.begin_sync(version, lambda **_: iter(()))
    for bucket in buckets:
        protocol.send_bucket(bucket)
    protocol.after_base_weights()


def _patch_protocol_runtime(
    ctrl: _FakeController,
    created_ws: list[_FakeSynchronizer],
    *,
    registered_vars: list | None = None,
):
    class _FakeFacade:
        def __init__(self, address: str, name_resolver=None) -> None:
            self.address = address

        def register_work_unit(self, unit_id, *_args, variables=None, **_kwargs) -> None:
            ctrl.registered.add(unit_id)
            if registered_vars is not None and variables is not None:
                registered_vars.extend(variables)

    def _make_ws(tensors, *, parallelism: int, bind_ip: str) -> _FakeSynchronizer:
        ws = _FakeSynchronizer(tensors, parallelism=parallelism, bind_ip=bind_ip)
        created_ws.append(ws)
        return ws

    fake_ctrl_module = SimpleNamespace(
        RaidenController=lambda port=0: ctrl,
        RaidenControllerServer=_FakeControllerServer,
        RaidenControllerClientFacade=_FakeFacade,
        RaidenMemoryType=SimpleNamespace(DRAM="DRAM"),
    )
    return (
        patch.object(proto_mod, "_controller_module", return_value=fake_ctrl_module),
        patch.object(proto_mod, "_new_weight_synchronizer", side_effect=_make_ws),
        patch.object(proto_mod, "_unit_id", side_effect=lambda job, rank: f"{job}/{rank}"),
        patch.object(proto_mod, "_trainer_variable", side_effect=lambda i, n, t, b: (i, n, tuple(t.shape), b)),
        patch.object(proto_mod.NodeProbeMixin, "_get_node_ip", return_value="127.0.0.1"),
        patch.object(proto_mod.current_platform, "current_device", return_value=torch.device("cpu")),
        patch("miles.backends.fsdp_utils.dtensor.current_platform.current_device", return_value=torch.device("cpu")),
        patch.object(proto_mod, "get_gloo_group", return_value=None),
        patch("miles.utils.distributed_utils.get_gloo_group", return_value=None),
        patch("torch.distributed.get_rank", return_value=0),
        patch("torch.distributed.get_world_size", return_value=1),
        patch("torch.distributed.barrier"),
        patch("torch.distributed.all_gather_object", side_effect=lambda out, obj, group=None: out.__setitem__(0, obj)),
        patch("torch.distributed.broadcast_object_list"),
    )


@pytest.fixture
def rank_1_of_4_mesh():
    dist.init_process_group("fake", rank=1, world_size=4, store=FakeStore())
    try:
        yield init_device_mesh("cpu", (4,))
    finally:
        dist.destroy_process_group()


def test_factory_dispatches_tpu_sync() -> None:
    args = _tpu_sync_args()
    protocol = get_weight_transfer_protocol(args)
    assert isinstance(protocol, UpdateWeightTpuSync)
    assert protocol.required_placement == WeightUpdatePlacement(gather_pp=False, gather_ep=False, gather_fsdp=False)
    assert protocol.use_weight_update_session is True


def test_fsdp_shard_block(rank_1_of_4_mesh) -> None:
    def _dtensor(shape: tuple[int, ...], local_shape: tuple[int, ...], placements, mesh=rank_1_of_4_mesh) -> DTensor:
        return DTensor.from_local(
            torch.zeros(local_shape),
            mesh,
            placements,
            shape=shape,
            stride=torch.empty(shape).stride(),
            run_check=False,
        )

    # Non-DTensor and 1D tensors always gather whole (None).
    assert _fsdp_shard_block(torch.zeros(8, 16)) is None
    assert _fsdp_shard_block(_dtensor((8,), (2,), [Shard(0)])) is None

    # 1D mesh (4,) on rank 1: even single-axis splits along dim 0, dim 1 (e.g. Qwen3.5 GDN in_proj_qkv), and dim -1.
    assert _fsdp_shard_block(_dtensor((8, 16), (2, 16), [Shard(0)])) == _ShardBlock(dim=0, count=4, index=1)
    assert _fsdp_shard_block(_dtensor((8, 16), (8, 4), [Shard(1)])) == _ShardBlock(dim=1, count=4, index=1)
    assert _fsdp_shard_block(_dtensor((8, 16), (8, 4), [Shard(-1)])) == _ShardBlock(dim=1, count=4, index=1)
    assert _fsdp_shard_block(_dtensor((8, 4), (8, 1), [Shard(1)])) == _ShardBlock(dim=1, count=4, index=1)
    assert _fsdp_shard_block(_dtensor((4, 8, 16), (4, 8, 4), [Shard(2)])) == _ShardBlock(dim=2, count=4, index=1)

    # Uneven splits, replicated, Partial, and _StridedShard placements fall back to None.
    assert _fsdp_shard_block(_dtensor((6, 16), (2, 16), [Shard(0)])) is None
    assert _fsdp_shard_block(_dtensor((8, 6), (8, 2), [Shard(1)])) is None
    assert _fsdp_shard_block(_dtensor((8, 16), (8, 16), [Replicate()])) is None
    assert _fsdp_shard_block(_dtensor((8, 16), (8, 16), [Partial()])) is None
    assert _fsdp_shard_block(_dtensor((8, 16), (2, 16), [_StridedShard(0, split_factor=2)])) is None
    assert _fsdp_shard_block(_dtensor((8, 16), (8, 4), [_StridedShard(1, split_factor=2)])) is None

    # 2D mesh (edp_shard=2, ep=2) on rank 1 -> mesh coordinate (0, 1).
    mesh_2d = init_device_mesh("cpu", (2, 2), mesh_dim_names=("edp_shard", "ep"))
    assert _fsdp_shard_block(_dtensor((8, 16), (2, 16), [Shard(0), Shard(0)], mesh_2d)) == _ShardBlock(0, 4, 1)
    assert _fsdp_shard_block(_dtensor((256, 32, 16), (64, 32, 16), [Shard(0), Shard(0)], mesh_2d)) == _ShardBlock(
        0, 4, 1
    )
    assert _fsdp_shard_block(_dtensor((8, 16), (8, 4), [Shard(1), Shard(1)], mesh_2d)) == _ShardBlock(1, 4, 1)
    assert _fsdp_shard_block(_dtensor((6, 16), (1, 16), [Shard(0), Shard(0)], mesh_2d)) is None
    assert _fsdp_shard_block(_dtensor((8, 16), (4, 16), [Replicate(), Shard(0)], mesh_2d)) == _ShardBlock(0, 2, 1)
    assert _fsdp_shard_block(_dtensor((8, 16), (4, 16), [Shard(0), Replicate()], mesh_2d)) == _ShardBlock(0, 2, 0)
    assert _fsdp_shard_block(_dtensor((8, 16), (8, 8), [Replicate(), Shard(1)], mesh_2d)) == _ShardBlock(1, 2, 1)
    assert _fsdp_shard_block(_dtensor((8, 16), (8, 8), [Shard(1), Replicate()], mesh_2d)) == _ShardBlock(1, 2, 0)
    # FSDP over EP-sharded experts: ep rank 1 holds rows 4-7, its edp_shard rank 0 the first half -> block 2 of 4.
    assert _fsdp_shard_block(_dtensor((8, 16), (2, 16), [_StridedShard(0, split_factor=2), Shard(0)], mesh_2d)) == (
        _ShardBlock(0, 4, 2)
    )
    # Reversed [Shard(0), _StridedShard(0)] or mismatched split_factor are interleaved, not contiguous -> None.
    assert _fsdp_shard_block(_dtensor((8, 16), (2, 16), [Shard(0), _StridedShard(0, split_factor=2)], mesh_2d)) is None
    assert _fsdp_shard_block(_dtensor((8, 16), (2, 16), [_StridedShard(0, split_factor=4), Shard(0)], mesh_2d)) is None
    # Multi-axis sharding and strided non-dim-0 sharding fall back to None.
    assert _fsdp_shard_block(_dtensor((8, 16), (4, 8), [Shard(0), Shard(1)], mesh_2d)) is None
    assert _fsdp_shard_block(_dtensor((8, 16), (4, 8), [_StridedShard(0, split_factor=2), Shard(1)], mesh_2d)) is None


def test_full_shape_and_manifest_preserve_mixed_dtypes() -> None:
    sharded_dim0 = torch.empty(4, 16, dtype=torch.bfloat16)
    sharded_dim1 = torch.empty(16, 4, dtype=torch.bfloat16)
    gdn_alog = torch.empty(16, dtype=torch.float32)
    weights = [
        ("model.layers.0.linear_attn.A_log", gdn_alog, None),
        ("model.layers.0.linear_attn.in_proj_qkv.weight", sharded_dim1, _ShardBlock(dim=1, count=8, index=3)),
        ("model.layers.0.mlp.weight", sharded_dim0, _ShardBlock(dim=0, count=8, index=3)),
    ]
    assert _full_shape(sharded_dim0, _ShardBlock(0, 8, 3)) == [32, 16]
    assert _full_shape(sharded_dim1, _ShardBlock(1, 8, 3)) == [16, 32]
    assert _full_shape(gdn_alog, None) == [16]
    with (
        patch.object(proto_mod, "get_gloo_group", return_value=None),
        patch("torch.distributed.get_world_size", return_value=1),
        patch("torch.distributed.all_gather_object", side_effect=lambda out, obj, group=None: out.__setitem__(0, obj)),
    ):
        shapes, dtypes = _gather_and_validate_manifest(weights)
    assert shapes == {
        "model.layers.0.linear_attn.A_log": [16],
        "model.layers.0.linear_attn.in_proj_qkv.weight": [16, 32],
        "model.layers.0.mlp.weight": [32, 16],
    }
    assert dtypes == {
        "model.layers.0.linear_attn.A_log": "float32",
        "model.layers.0.linear_attn.in_proj_qkv.weight": "bfloat16",
        "model.layers.0.mlp.weight": "bfloat16",
    }


def test_trainer_variable_encodes_sharding_along_shard_dim() -> None:
    """_trainer_variable puts mesh_shape and sharding_spec='fsdp' on the tensor's sharded axis."""
    fake_pb2 = SimpleNamespace(VariableMetadataProto=lambda **kw: kw)
    fake_rpc = SimpleNamespace(raiden_service_pb2=fake_pb2)
    fake_tpu_sync = SimpleNamespace(rpc=fake_rpc)
    with patch.dict(
        sys.modules,
        {"tpu_sync": fake_tpu_sync, "tpu_sync.rpc": fake_rpc, "tpu_sync.rpc.raiden_service_pb2": fake_pb2},
    ):
        dim0_var = _trainer_variable(0, "w0", torch.empty(4, 16, dtype=torch.bfloat16), _ShardBlock(0, 8, 3))
        dim1_var = _trainer_variable(1, "w1", torch.empty(16, 4, dtype=torch.bfloat16), _ShardBlock(1, 8, 3))
        whole_var = _trainer_variable(2, "w2", torch.empty(16, dtype=torch.float32), None)

    assert dim0_var == {
        "name": "w0",
        "shape": [32, 16],
        "layout": [1, 0],
        "item_size": 2,
        "layer_idx": 0,
        "mesh_shape": [8, 1],
        "sharding_spec": ["fsdp", ""],
        "global_shard_indices": [3],
    }
    assert dim1_var == {
        "name": "w1",
        "shape": [16, 32],
        "layout": [1, 0],
        "item_size": 2,
        "layer_idx": 1,
        "mesh_shape": [1, 8],
        "sharding_spec": ["", "fsdp"],
        "global_shard_indices": [3],
    }
    assert whole_var == {
        "name": "w2",
        "shape": [16],
        "layout": [0],
        "item_size": 4,
        "layer_idx": 2,
        "mesh_shape": [1],
        "sharding_spec": [""],
    }


def test_send_bucket_keeps_single_axis_shards_local_and_sorts_for_layer_idx(rank_1_of_4_mesh) -> None:
    """Single-axis sharded DTensors (dim-0 and dim-1) stay local, and buckets are sorted by name before bind."""
    ctrl = _FakeController()
    engine = _FakeEngine(ctrl)
    protocol = UpdateWeightTpuSync(_tpu_sync_args())
    protocol.connect(
        rollout_engines=[engine],
        engine_gpu_counts=[4],
        engine_gpu_offsets=[0],
        engine_cell_ids=["cell-0"],
        parallel_state=None,
        placement=protocol.required_placement,
        selector="all",
    )

    sharded_dim0 = DTensor.from_local(
        torch.ones(2, 8, dtype=torch.bfloat16),
        rank_1_of_4_mesh,
        [Shard(0)],
        shape=(8, 8),
        stride=(8, 1),
        run_check=False,
    )
    sharded_dim1 = DTensor.from_local(
        torch.ones(8, 4, dtype=torch.bfloat16),
        rank_1_of_4_mesh,
        [Shard(1)],
        shape=(8, 16),
        stride=(16, 1),
        run_check=False,
    )
    plain_tower = torch.ones(4, dtype=torch.float32)
    gathered_calls: list[str] = []

    def _fake_gather(t):
        gathered_calls.append(str(tuple(t.shape)))
        return t

    created_ws: list[_FakeSynchronizer] = []
    registered_vars: list = []
    # Deliver buckets out of alphabetical order (tower first, then dim-1 and dim-0 weights).
    buckets = [
        [("visual.blocks.0.norm.weight", plain_tower)],
        [
            ("model.layers.0.linear_attn.in_proj_qkv.weight", sharded_dim1),
            ("model.layers.0.weight", sharded_dim0),
        ],
    ]

    with contextlib.ExitStack() as stack:
        for ctx in _patch_protocol_runtime(ctrl, created_ws, registered_vars=registered_vars):
            stack.enter_context(ctx)
        stack.enter_context(patch.object(proto_mod, "gather_full_param", side_effect=_fake_gather))
        _run_sync(protocol, buckets)

    # Only the plain tower went through gather_full_param; both dim-0 and dim-1 DTensors stayed local.
    assert gathered_calls == ["(4,)"]
    assert registered_vars == [
        (0, "model.layers.0.linear_attn.in_proj_qkv.weight", (8, 4), _ShardBlock(dim=1, count=4, index=1)),
        (1, "model.layers.0.weight", (2, 8), _ShardBlock(dim=0, count=4, index=1)),
        (2, "visual.blocks.0.norm.weight", (4,), None),
    ]
    assert engine.calls[0][1]["weight_shapes"] == {
        "model.layers.0.linear_attn.in_proj_qkv.weight": [8, 16],
        "model.layers.0.weight": [8, 8],
        "visual.blocks.0.norm.weight": [4],
    }
    assert engine.calls[0][1]["weight_dtypes"] == {
        "model.layers.0.linear_attn.in_proj_qkv.weight": "bfloat16",
        "model.layers.0.weight": "bfloat16",
        "visual.blocks.0.norm.weight": "float32",
    }
    assert protocol._collected_weights == []


def test_transfer_lifecycle_sync1_and_sync2_with_release_hbm() -> None:
    ctrl = _FakeController()
    engine = _FakeEngine(ctrl)
    protocol = UpdateWeightTpuSync(
        _tpu_sync_args(
            tpu_sync_release_staging_hbm=True,
            update_weight_engine_request_timeout=45.0,
        )
    )
    protocol.connect(
        rollout_engines=[engine],
        engine_gpu_counts=[4],
        engine_gpu_offsets=[0],
        engine_cell_ids=["cell-0"],
        parallel_state=None,
        placement=protocol.required_placement,
        selector="all",
    )

    buckets = [
        [("model.layers.0.weight", torch.ones(4, 8, dtype=torch.bfloat16))],
        [("model.layers.0.linear_attn.A_log", torch.ones(16, dtype=torch.float32))],
    ]
    created_ws: list[_FakeSynchronizer] = []

    with contextlib.ExitStack() as stack:
        for ctx in _patch_protocol_runtime(ctrl, created_ws):
            stack.enter_context(ctx)

        # Sync #1: init_receiver -> start_transfer -> install -> unbind.
        _run_sync(protocol, buckets, version=1)
        assert [h for h, _ in engine.calls] == [
            "tpu_sync.init_receiver",
            "tpu_sync.install",
        ]
        assert engine.calls[0][1]["transfer_timeout_s"] == 45.0
        assert engine.calls[1][1]["timeout_s"] == 45.0
        assert created_ws[0].events == ["unbind"]

        engine.calls.clear()
        # Sync #2: prepare_receive -> start_transfer -> install -> unbind.
        _run_sync(protocol, buckets, version=2)
        assert [h for h, _ in engine.calls] == [
            "tpu_sync.prepare_receive",
            "tpu_sync.install",
        ]
        assert engine.calls[1][1]["timeout_s"] == 45.0
        assert created_ws[0].events == ["unbind", "bind", "unbind"]

        engine.calls.clear()
        # Sync #3: same steady-state cycle.
        _run_sync(protocol, buckets, version=3)
        assert [h for h, _ in engine.calls] == [
            "tpu_sync.prepare_receive",
            "tpu_sync.install",
        ]
        assert len(ctrl.transfers) == 3


def test_fault_tolerance_skips_errored_engine_and_excludes_from_dst_units() -> None:
    ctrl = _FakeController()
    eng0 = _FakeEngine(ctrl)
    eng1 = _FakeEngine(ctrl)
    fail_handlers: dict[int, set[str]] = {0: set(), 1: set()}

    def _wrap(eng: _FakeEngine, idx: int):
        orig = eng.plugin_weight_update

        async def _wrapped(handler: str, payload: dict, flush_cache: bool = False) -> dict:
            if handler in fail_handlers[idx]:
                raise ConnectionError(f"engine {idx} unreachable during {handler}")
            return await orig(handler, payload, flush_cache=flush_cache)

        eng.plugin_weight_update = _wrapped

    _wrap(eng0, 0)
    _wrap(eng1, 1)

    protocol = UpdateWeightTpuSync(_tpu_sync_args(ft_components=("weight_update",)))
    protocol.connect(
        rollout_engines=[eng0, eng1],
        engine_gpu_counts=[4, 4],
        engine_gpu_offsets=[0, 4],
        engine_cell_ids=["cell-0", "cell-1"],
        parallel_state=None,
        placement=protocol.required_placement,
        selector="all",
    )
    buckets = [[("model.layers.0.weight", torch.ones(4, 8, dtype=torch.bfloat16))]]
    created_ws: list[_FakeSynchronizer] = []

    with contextlib.ExitStack() as stack:
        for ctx in _patch_protocol_runtime(ctrl, created_ws):
            stack.enter_context(ctx)

        # Sync #1: both engines healthy -> 8 dst_units.
        _run_sync(protocol, buckets, version=1)
        assert len(ctrl.transfers[-1]["dst_units"]) == 8

        # Sync #2: cell-1 fails during prepare_receive -> skipped and omitted from dst_units.
        eng0.calls.clear()
        eng1.calls.clear()
        fail_handlers[1].add("tpu_sync.prepare_receive")
        _run_sync(protocol, buckets, version=2)
        assert not protocol.cell_updaters_of_cell_id["cell-0"].is_errored
        assert protocol.cell_updaters_of_cell_id["cell-1"].is_errored
        assert ctrl.transfers[-1]["dst_units"] == [f"engine-cell-0-g0/{r}" for r in range(4)]
        assert [h for h, _ in eng0.calls] == ["tpu_sync.prepare_receive", "tpu_sync.install"]
        assert eng1.calls == []

        # Sync #3: if the last remaining healthy engine also fails, transfer raises.
        fail_handlers[0].add("tpu_sync.prepare_receive")
        with pytest.raises(RanksFailedError, match="failed on all rollout engines"):
            _run_sync(protocol, buckets, version=3)


def test_fail_fast_raises_on_single_engine_rejection_without_ft() -> None:
    ctrl = _FakeController()
    eng0 = _FakeEngine(ctrl)
    eng1 = _FakeEngine(ctrl)

    async def _reject(handler: str, payload: dict, flush_cache: bool = False) -> dict:
        return {"success": False, "error": "rejected"}

    eng1.plugin_weight_update = _reject

    protocol = UpdateWeightTpuSync(_tpu_sync_args())
    protocol.connect(
        rollout_engines=[eng0, eng1],
        engine_gpu_counts=[4, 4],
        engine_gpu_offsets=[0, 4],
        engine_cell_ids=["cell-0", "cell-1"],
        parallel_state=None,
        placement=protocol.required_placement,
        selector="all",
    )
    buckets = [[("model.layers.0.weight", torch.ones(4, 8, dtype=torch.bfloat16))]]
    created_ws: list[_FakeSynchronizer] = []

    with contextlib.ExitStack() as stack:
        for ctx in _patch_protocol_runtime(ctrl, created_ws):
            stack.enter_context(ctx)
        with pytest.raises(RanksFailedError, match="rejected by cell cell-1"):
            _run_sync(protocol, buckets)


def test_cross_rank_manifest_mismatch_raises_before_bind() -> None:
    """Split-expert MoE adapters emit different weight names per rank and must fail fast."""
    ctrl = _FakeController()
    eng = _FakeEngine(ctrl)
    protocol = UpdateWeightTpuSync(_tpu_sync_args())
    protocol.connect(
        rollout_engines=[eng],
        engine_gpu_counts=[4],
        engine_gpu_offsets=[0],
        engine_cell_ids=["cell-0"],
        parallel_state=None,
        placement=protocol.required_placement,
        selector="all",
    )
    rank0_buckets = [[("model.layers.0.mlp.experts.0.gate_proj.weight", torch.ones(4, 8, dtype=torch.bfloat16))]]
    rank1_manifest = [
        ("model.layers.0.mlp.experts.1.gate_proj.weight", [4, 8], "bfloat16"),
    ]
    created_ws: list[_FakeSynchronizer] = []

    def _fake_all_gather(out, obj, group=None):
        out[0] = obj
        out[1] = rank1_manifest

    with contextlib.ExitStack() as stack:
        for ctx in _patch_protocol_runtime(ctrl, created_ws):
            stack.enter_context(ctx)
        stack.enter_context(patch("torch.distributed.get_world_size", return_value=2))
        stack.enter_context(patch("torch.distributed.all_gather_object", side_effect=_fake_all_gather))
        with pytest.raises(ValueError, match="weight manifest mismatch between rank 0 and rank 1"):
            _run_sync(protocol, rank0_buckets)
    assert created_ws == []
    assert eng.calls == []
    assert protocol._collected_weights == []


@pytest.mark.parametrize("enable_ft", [False, True])
def test_transfer_wait_timeout_marks_cells_errored_or_raises(enable_ft: bool) -> None:
    class _HangingTransfer:
        async def wait(self) -> None:
            await asyncio.sleep(5.0)

    class _HangingController(_FakeController):
        def start_transfer(self, **kwargs):
            self.transfers.append(kwargs)
            return _HangingTransfer()

    ctrl = _HangingController()
    eng0 = _FakeEngine(ctrl)
    eng1 = _FakeEngine(ctrl)
    ft = ("weight_update",) if enable_ft else ()
    protocol = UpdateWeightTpuSync(_tpu_sync_args(update_weight_engine_request_timeout=0.05, ft_components=ft))
    protocol.connect(
        rollout_engines=[eng0, eng1],
        engine_gpu_counts=[4, 4],
        engine_gpu_offsets=[0, 4],
        engine_cell_ids=["cell-0", "cell-1"],
        parallel_state=None,
        placement=protocol.required_placement,
        selector="all",
    )
    buckets = [[("model.layers.0.weight", torch.ones(4, 8, dtype=torch.bfloat16))]]
    created_ws: list[_FakeSynchronizer] = []

    with contextlib.ExitStack() as stack:
        for ctx in _patch_protocol_runtime(ctrl, created_ws):
            stack.enter_context(ctx)
        if enable_ft:
            _run_sync(protocol, buckets)
            assert protocol.cell_updaters_of_cell_id["cell-0"].is_errored
            assert protocol.cell_updaters_of_cell_id["cell-1"].is_errored
            assert [h for h, _ in eng0.calls] == ["tpu_sync.init_receiver"]
            assert [h for h, _ in eng1.calls] == ["tpu_sync.init_receiver"]
        else:
            with pytest.raises(RanksFailedError, match="timed out after 0.05s") as exc_info:
                _run_sync(protocol, buckets)
            assert isinstance(exc_info.value.__cause__, TimeoutError)
    assert created_ws[0].events == ["unbind"]
    assert protocol._collected_weights == []


def test_pick_data_endpoint_raises_on_error_and_falls_back_when_empty() -> None:
    ws_ok = SimpleNamespace(
        local_port=41000,
        get_local_endpoints=lambda: [{"endpoint": "10.0.0.1:5000"}, {"endpoint": "10.0.0.2:5001"}],
    )
    assert _pick_data_endpoint(ws_ok, "127.0.0.1", rank=0) == "10.0.0.1:5000"
    assert _pick_data_endpoint(ws_ok, "127.0.0.1", rank=3) == "10.0.0.2:5001"

    ws_empty = SimpleNamespace(local_port=41000, get_local_endpoints=lambda: [])
    assert _pick_data_endpoint(ws_empty, "127.0.0.1", rank=0) == "127.0.0.1:41000"

    def _boom():
        raise RuntimeError("NIC probe failed")

    ws_broken = SimpleNamespace(local_port=41000, get_local_endpoints=_boom)
    with pytest.raises(RuntimeError, match="NIC probe failed"):
        _pick_data_endpoint(ws_broken, "127.0.0.1", rank=0)


def test_bind_registration_failure_unbinds_and_does_not_cache_signature() -> None:
    """If get_local_endpoints or register_work_unit fails after WeightSynchronizer creation, unbind and retry cleanly."""
    ctrl = _FakeController()
    eng = _FakeEngine(ctrl)
    protocol = UpdateWeightTpuSync(_tpu_sync_args())
    protocol.connect(
        rollout_engines=[eng],
        engine_gpu_counts=[4],
        engine_gpu_offsets=[0],
        engine_cell_ids=["cell-0"],
        parallel_state=None,
        placement=protocol.required_placement,
        selector="all",
    )
    buckets = [[("model.layers.0.weight", torch.ones(4, 8, dtype=torch.bfloat16))]]
    created_ws: list[_FakeSynchronizer] = []

    with contextlib.ExitStack() as stack:
        for ctx in _patch_protocol_runtime(ctrl, created_ws):
            stack.enter_context(ctx)
        stack.enter_context(patch.object(proto_mod, "_pick_data_endpoint", side_effect=RuntimeError("endpoint boom")))
        with pytest.raises(RanksFailedError, match="endpoint boom"):
            _run_sync(protocol, buckets)

    assert created_ws[0].events == ["unbind"]
    assert protocol._groups[0].signature is None
    assert protocol._collected_weights == []


def test_layer_groups_keep_a_layer_together_and_put_unlayered_weights_first() -> None:
    names = ["lm_head.weight", "model.layers.0.a", "model.layers.0.b", "model.layers.1.a", "model.layers.3.a"]
    weights = [(name, torch.empty(1), None) for name in names]
    groups = proto_mod._split_into_layer_groups(weights, 2)
    assert [[name for name, _, _ in group] for group in groups] == [
        ["lm_head.weight", "model.layers.0.a", "model.layers.0.b", "model.layers.1.a"],
        ["model.layers.3.a"],
    ]
    # More groups than layers leaves no empty transfer round.
    assert len(proto_mod._split_into_layer_groups(weights, 8)) == 3


@pytest.mark.parametrize("release", [True, False])
def test_each_layer_group_is_its_own_transfer_to_its_own_receivers(release: bool) -> None:
    """An engine stages one group at a time: each group registers, transfers and installs on its own job."""
    ctrl = _FakeController()
    eng = _FakeEngine(ctrl)
    protocol = UpdateWeightTpuSync(_tpu_sync_args(tpu_sync_num_groups=2, tpu_sync_release_staging_hbm=release))
    protocol.connect(
        rollout_engines=[eng],
        engine_gpu_counts=[4],
        engine_gpu_offsets=[0],
        engine_cell_ids=["cell-0"],
        parallel_state=None,
        placement=None,
        selector="all",
    )
    buckets = [[(f"model.layers.{i}.weight", torch.ones(4, 8, dtype=torch.bfloat16)) for i in range(2)]]
    created_ws: list[_FakeSynchronizer] = []

    with contextlib.ExitStack() as stack:
        for ctx in _patch_protocol_runtime(ctrl, created_ws):
            stack.enter_context(ctx)
        _run_sync(protocol, buckets, version=1)
        _run_sync(protocol, buckets, version=2)

    inits = [payload for handler, payload in eng.calls if handler == "tpu_sync.init_receiver"]
    assert [(p["job_name"], list(p["weight_shapes"])) for p in inits] == [
        ("engine-cell-0-g0", ["model.layers.0.weight"]),
        ("engine-cell-0-g1", ["model.layers.1.weight"]),
    ]
    assert [t["dst_units"] for t in ctrl.transfers] == [
        [f"engine-cell-0-g{i}/{r}" for r in range(4)] for _ in range(2) for i in range(2)
    ]
    assert [t["src_units"] for t in ctrl.transfers] == [[f"trainer-g{i}/0"] for _ in range(2) for i in range(2)]
    installs = [payload["job_name"] for handler, payload in eng.calls if handler == "tpu_sync.install"]
    assert installs == ["engine-cell-0-g0", "engine-cell-0-g1"] * 2
    preps = [payload["job_name"] for handler, payload in eng.calls if handler == "tpu_sync.prepare_receive"]
    assert preps == (["engine-cell-0-g0", "engine-cell-0-g1"] if release else [])
    assert [ws.events for ws in created_ws] == [["unbind", "bind", "unbind"]] * 2
