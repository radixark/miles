"""CPU unit tests for UpdateWeightTpuSync trainer-side staging, factory dispatch, and DTensor collection."""

from __future__ import annotations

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
from miles.ray.train_actor import StagedWeights
from miles.utils.distributed_utils import RanksFailedError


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

    def d2h(self):
        self.events.append("d2h")
        if hasattr(self, "d2h_result"):
            return self.d2h_result
        return SimpleNamespace(wait=lambda: self.events.append("d2h_wait"), ok=lambda: True, error_message=lambda: "")


def _tpu_sync_args(**overrides) -> Namespace:
    defaults = dict(
        update_weight_transfer_mode="tpu-sync",
        custom_weight_transfer_protocol_path=None,
        colocate=False,
        update_weight_engine_request_timeout=30.0,
        ft_components=(),
        tpu_sync_parallelism=8,
        tpu_sync_group_size=16,
        tpu_sync_registration_timeout=120.0,
        tpu_sync_release_staging_hbm=True,
    )
    defaults.update(overrides)
    return Namespace(**defaults)


def _connect_protocol(protocol: UpdateWeightTpuSync) -> None:
    protocol.connect(
        rollout_engines=[],
        engine_gpu_counts=[],
        engine_gpu_offsets=[],
        engine_cell_ids=[],
        parallel_state=None,
        placement=protocol.required_placement,
        selector="all",
    )


def _stage_sync(
    protocol: UpdateWeightTpuSync,
    buckets: list[list[tuple[str, torch.Tensor]]],
    *,
    controller_address: str = "10.0.0.1:51234",
    version: int = 1,
    d2h_and_unbind: bool = False,
) -> StagedWeights | None:
    protocol.configure_stage(controller_address=controller_address, d2h_and_unbind=d2h_and_unbind)
    assert protocol.begin_sync(version, lambda **_: iter(()))
    for bucket in buckets:
        protocol.send_bucket(bucket)
    protocol.after_base_weights()
    return protocol.pop_staged_weights()


def _patch_protocol_runtime(
    created_ws: list[_FakeSynchronizer],
    *,
    registered_units: list[tuple[str, str]] | None = None,
    registered_vars: list | None = None,
    world_size: int = 1,
):
    class _FakeFacade:
        def __init__(self, address: str, name_resolver=None) -> None:
            self.address = address

        def register_work_unit(self, unit_id, *_args, variables=None, **_kwargs) -> None:
            if registered_units is not None:
                registered_units.append((self.address, unit_id))
            if registered_vars is not None and variables is not None:
                registered_vars.extend(variables)

    def _make_ws(tensors, *, parallelism: int, bind_ip: str) -> _FakeSynchronizer:
        ws = _FakeSynchronizer(tensors, parallelism=parallelism, bind_ip=bind_ip)
        created_ws.append(ws)
        return ws

    fake_ctrl_module = SimpleNamespace(RaidenControllerClientFacade=_FakeFacade)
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
        patch("torch.distributed.get_world_size", return_value=world_size),
        patch("torch.distributed.barrier"),
        patch("torch.distributed.all_gather_object", side_effect=lambda out, obj, group=None: out.__setitem__(0, obj)),
    )


@pytest.fixture
def rank_1_of_4_mesh():
    dist.init_process_group("fake", rank=1, world_size=4, store=FakeStore())
    try:
        yield init_device_mesh("cpu", (4,))
    finally:
        dist.destroy_process_group()


def test_factory_dispatches_tpu_sync_without_trainer_session() -> None:
    args = _tpu_sync_args()
    protocol = get_weight_transfer_protocol(args)
    assert isinstance(protocol, UpdateWeightTpuSync)
    assert protocol.required_placement == WeightUpdatePlacement(gather_pp=False, gather_ep=False, gather_fsdp=False)
    assert protocol.use_weight_update_session is False
    assert protocol.supports_sender_failover is False


def test_connect_creates_no_rollout_cell_updaters() -> None:
    protocol = UpdateWeightTpuSync(_tpu_sync_args())
    protocol.connect(
        rollout_engines=[object()],
        engine_gpu_counts=[4],
        engine_gpu_offsets=[0],
        engine_cell_ids=["cell-0"],
        parallel_state=None,
        placement=protocol.required_placement,
        selector="all",
    )
    assert protocol.is_sender is True
    assert protocol.group_name == "miles-tpu-sync"
    assert protocol.cell_updaters_of_cell_id == {}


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

    assert _fsdp_shard_block(torch.zeros(8, 16)) is None
    assert _fsdp_shard_block(_dtensor((8,), (2,), [Shard(0)])) is None

    assert _fsdp_shard_block(_dtensor((8, 16), (2, 16), [Shard(0)])) == _ShardBlock(dim=0, count=4, index=1)
    assert _fsdp_shard_block(_dtensor((8, 16), (8, 4), [Shard(1)])) == _ShardBlock(dim=1, count=4, index=1)
    assert _fsdp_shard_block(_dtensor((8, 16), (8, 4), [Shard(-1)])) == _ShardBlock(dim=1, count=4, index=1)
    assert _fsdp_shard_block(_dtensor((8, 4), (8, 1), [Shard(1)])) == _ShardBlock(dim=1, count=4, index=1)
    assert _fsdp_shard_block(_dtensor((4, 8, 16), (4, 8, 4), [Shard(2)])) == _ShardBlock(dim=2, count=4, index=1)

    assert _fsdp_shard_block(_dtensor((6, 16), (2, 16), [Shard(0)])) is None
    assert _fsdp_shard_block(_dtensor((8, 6), (8, 2), [Shard(1)])) is None
    assert _fsdp_shard_block(_dtensor((8, 16), (8, 16), [Replicate()])) is None
    assert _fsdp_shard_block(_dtensor((8, 16), (8, 16), [Partial()])) is None
    assert _fsdp_shard_block(_dtensor((8, 16), (2, 16), [_StridedShard(0, split_factor=2)])) is None
    assert _fsdp_shard_block(_dtensor((8, 16), (8, 4), [_StridedShard(1, split_factor=2)])) is None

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
    assert _fsdp_shard_block(_dtensor((8, 16), (4, 8), [Shard(0), Shard(1)], mesh_2d)) is None
    assert _fsdp_shard_block(_dtensor((8, 16), (2, 16), [_StridedShard(0, split_factor=2), Shard(0)], mesh_2d)) is None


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
    protocol = UpdateWeightTpuSync(_tpu_sync_args())
    _connect_protocol(protocol)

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
    registered_units: list[tuple[str, str]] = []
    buckets = [
        [("visual.blocks.0.norm.weight", plain_tower)],
        [
            ("model.layers.0.linear_attn.in_proj_qkv.weight", sharded_dim1),
            ("model.layers.0.weight", sharded_dim0),
        ],
    ]

    with contextlib.ExitStack() as stack:
        for ctx in _patch_protocol_runtime(
            created_ws, registered_units=registered_units, registered_vars=registered_vars
        ):
            stack.enter_context(ctx)
        stack.enter_context(patch.object(proto_mod, "gather_full_param", side_effect=_fake_gather))
        staged = _stage_sync(protocol, buckets)

    assert gathered_calls == ["(4,)"]
    assert registered_units == [("10.0.0.1:51234", "trainer/0")]
    assert registered_vars == [
        (0, "model.layers.0.linear_attn.in_proj_qkv.weight", (8, 4), _ShardBlock(dim=1, count=4, index=1)),
        (1, "model.layers.0.weight", (2, 8), _ShardBlock(dim=0, count=4, index=1)),
        (2, "visual.blocks.0.norm.weight", (4,), None),
    ]
    assert staged == StagedWeights(
        manifest=(
            ("model.layers.0.linear_attn.in_proj_qkv.weight", (8, 16), "bfloat16"),
            ("model.layers.0.weight", (8, 8), "bfloat16"),
            ("visual.blocks.0.norm.weight", (4,), "float32"),
        ),
        num_trainer_ranks=1,
    )
    assert protocol.pop_staged_weights() is None
    assert len(protocol._collected_weights) == 3

    protocol.unbind_weights()
    assert created_ws[0].events == ["unbind"]
    assert protocol._collected_weights == []
    with patch.object(proto_mod.dist, "get_rank", return_value=0):
        protocol.record_publish_metrics(
            {
                "tpu_sync/pause_s": 0.1,
                "tpu_sync/init_receiver_s": 0.2,
                "tpu_sync/prepare_receive_s": 0.0,
                "tpu_sync/registration_s": 0.3,
                "tpu_sync/d2h_net_s": 1.5,
                "tpu_sync/engine_install_s": 0.4,
                "tpu_sync/finalize_s": 0.05,
            },
            unbind_s=0.02,
        )
    assert protocol.update_weight_metrics["tpu_sync/d2h_net_s"] == 1.5
    assert protocol.update_weight_metrics["tpu_sync/engine_install_s"] == 0.4
    expected_total = (
        protocol.update_weight_metrics["tpu_sync/iter_local_s"]
        + protocol.update_weight_metrics["tpu_sync/bind_s"]
        + 0.2
        + 0.0
        + 0.3
        + 1.5
        + 0.4
        + 0.02
    )
    assert protocol.update_weight_metrics["tpu_sync/total_transfer_s"] == pytest.approx(expected_total)


def test_stage_lifecycle_keeps_refs_until_unbind_and_reregisters_on_new_controller() -> None:
    protocol = UpdateWeightTpuSync(_tpu_sync_args())
    _connect_protocol(protocol)
    buckets = [[("model.layers.0.weight", torch.ones(4, 8, dtype=torch.bfloat16))]]
    created_ws: list[_FakeSynchronizer] = []
    registered_units: list[tuple[str, str]] = []

    with contextlib.ExitStack() as stack:
        for ctx in _patch_protocol_runtime(created_ws, registered_units=registered_units):
            stack.enter_context(ctx)

        staged1 = _stage_sync(protocol, buckets, controller_address="10.0.0.1:5000", version=1)
        assert staged1 is not None
        assert len(protocol._collected_weights) == 1
        assert created_ws[0].events == []

        with pytest.raises(RuntimeError, match="still bound"):
            protocol.configure_stage(controller_address="10.0.0.1:5000")

        protocol.unbind_weights()
        protocol.unbind_weights()
        assert created_ws[0].events == ["unbind"]
        assert protocol._collected_weights == []

        # Same controller + signature reuses the synchronizer and calls bind_weights without re-registering.
        _stage_sync(protocol, buckets, controller_address="10.0.0.1:5000", version=2)
        assert len(created_ws) == 1
        assert created_ws[0].events == ["unbind", "bind"]
        assert registered_units == [("10.0.0.1:5000", "trainer/0")]
        protocol.unbind_weights()

        # New controller address invalidates the cached signature and registers again.
        _stage_sync(protocol, buckets, controller_address="10.0.0.2:6000", version=3)
        assert len(created_ws) == 2
        assert registered_units == [("10.0.0.1:5000", "trainer/0"), ("10.0.0.2:6000", "trainer/0")]
        protocol.unbind_weights()


def test_stage_requires_configuration_and_rejects_invalid_args() -> None:
    protocol = UpdateWeightTpuSync(_tpu_sync_args())
    _connect_protocol(protocol)

    with pytest.raises(RuntimeError, match="configure_stage"):
        protocol.begin_sync(1, lambda **_: iter(()))
    with pytest.raises(RuntimeError, match="configure_stage"):
        protocol.after_base_weights()
    with pytest.raises(ValueError, match="non-empty"):
        protocol.configure_stage(controller_address="")


def test_cross_rank_manifest_mismatch_raises_before_bind() -> None:
    protocol = UpdateWeightTpuSync(_tpu_sync_args())
    _connect_protocol(protocol)
    rank0_buckets = [[("model.layers.0.mlp.experts.0.gate_proj.weight", torch.ones(4, 8, dtype=torch.bfloat16))]]
    rank1_manifest = [("model.layers.0.mlp.experts.1.gate_proj.weight", [4, 8], "bfloat16")]
    created_ws: list[_FakeSynchronizer] = []

    def _fake_all_gather(out, obj, group=None):
        out[0] = obj
        out[1] = rank1_manifest

    with contextlib.ExitStack() as stack:
        for ctx in _patch_protocol_runtime(created_ws, world_size=2):
            stack.enter_context(ctx)
        stack.enter_context(patch("torch.distributed.all_gather_object", side_effect=_fake_all_gather))
        with pytest.raises(ValueError, match="weight manifest mismatch between rank 0 and rank 1"):
            _stage_sync(protocol, rank0_buckets)
    assert created_ws == []
    assert protocol._collected_weights == []
    assert protocol.pop_staged_weights() is None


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
    protocol = UpdateWeightTpuSync(_tpu_sync_args())
    _connect_protocol(protocol)
    buckets = [[("model.layers.0.weight", torch.ones(4, 8, dtype=torch.bfloat16))]]
    created_ws: list[_FakeSynchronizer] = []

    with contextlib.ExitStack() as stack:
        for ctx in _patch_protocol_runtime(created_ws):
            stack.enter_context(ctx)
        stack.enter_context(patch.object(proto_mod, "_pick_data_endpoint", side_effect=RuntimeError("endpoint boom")))
        with pytest.raises(RanksFailedError, match="endpoint boom"):
            _stage_sync(protocol, buckets)

    assert created_ws[0].events == ["unbind"]
    assert protocol._signature is None
    assert protocol._collected_weights == []
    assert protocol.pop_staged_weights() is None


def test_d2h_and_unbind_only_runs_when_signature_is_reused() -> None:
    protocol = UpdateWeightTpuSync(_tpu_sync_args())
    _connect_protocol(protocol)
    buckets = [[("model.layers.0.weight", torch.ones(4, 8, dtype=torch.bfloat16))]]
    created_ws: list[_FakeSynchronizer] = []

    with contextlib.ExitStack() as stack:
        for ctx in _patch_protocol_runtime(created_ws):
            stack.enter_context(ctx)

        # First sync (cold signature) ignores d2h_and_unbind and leaves weights bound.
        staged1 = _stage_sync(protocol, buckets, version=1, d2h_and_unbind=True)
        assert staged1 is not None and staged1.skip_d2h is False
        assert created_ws[0].events == []
        assert protocol._weights_bound is True
        protocol.unbind_weights()

        # Reused signature runs d2h().wait() and unbinds immediately.
        staged2 = _stage_sync(protocol, buckets, version=2, d2h_and_unbind=True)
        assert staged2 is not None and staged2.skip_d2h is True
        assert created_ws[0].events == ["unbind", "bind", "d2h", "d2h_wait", "unbind"]
        assert protocol._weights_bound is False
        assert protocol._collected_weights == []
        assert {"tpu_sync/d2h_s", "tpu_sync/unbind_s", "tpu_sync/exposed_s"} <= set(protocol.update_weight_metrics)

        # Changed signature falls back to keeping weights bound.
        changed = [[("model.layers.0.weight", torch.ones(8, 8, dtype=torch.bfloat16))]]
        staged3 = _stage_sync(protocol, changed, version=3, d2h_and_unbind=True)
        assert staged3 is not None and staged3.skip_d2h is False
        assert protocol._weights_bound is True
        protocol.unbind_weights()


@pytest.mark.parametrize(
    "d2h_result,match",
    [
        (None, "returned None"),
        (
            SimpleNamespace(wait=lambda: None, ok=lambda: False, error_message=lambda: "dma fault"),
            "D2H failed: dma fault",
        ),
    ],
)
def test_d2h_failure_raises_and_unbinds(d2h_result, match: str) -> None:
    protocol = UpdateWeightTpuSync(_tpu_sync_args())
    _connect_protocol(protocol)
    buckets = [[("model.layers.0.weight", torch.ones(4, 8, dtype=torch.bfloat16))]]
    created_ws: list[_FakeSynchronizer] = []

    with contextlib.ExitStack() as stack:
        for ctx in _patch_protocol_runtime(created_ws):
            stack.enter_context(ctx)
        _stage_sync(protocol, buckets, version=1)
        protocol.unbind_weights()
        created_ws[0].d2h_result = d2h_result
        with pytest.raises(RanksFailedError, match=match):
            _stage_sync(protocol, buckets, version=2, d2h_and_unbind=True)

    assert protocol._weights_bound is False
    assert protocol._collected_weights == []
