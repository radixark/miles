"""CPU unit tests for UpdateWeightTpuSync protocol, factory dispatch, and arg validation."""

from __future__ import annotations

import asyncio
import contextlib
from argparse import Namespace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from miles.backends.training_utils.weight_update.protocol import get_weight_transfer_protocol
from miles.backends.training_utils.weight_update.protocols import tpu_sync as proto_mod
from miles.backends.training_utils.weight_update.protocols.tpu_sync import (
    UpdateWeightTpuSync,
    _full_shape,
    _gather_and_validate_manifest,
)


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


class _FakeIterator:
    def __init__(self, weights) -> None:
        self._weights = weights

    def iter_local_weights(self):
        return iter(self._weights)


def _tpu_sync_args(**overrides) -> Namespace:
    defaults = dict(
        update_weight_transfer_mode="tpu-sync",
        colocate=False,
        update_weight_engine_request_timeout=30.0,
        ft_components=(),
        tpu_sync_parallelism=8,
        tpu_sync_group_size=16,
        tpu_sync_registration_timeout=120.0,
        tpu_sync_release_staging_hbm=True,
        tpu_sync_num_groups=1,
    )
    defaults.update(overrides)
    return Namespace(**defaults)


def test_factory_dispatches_tpu_sync() -> None:
    args = _tpu_sync_args()
    protocol = get_weight_transfer_protocol(args)
    assert isinstance(protocol, UpdateWeightTpuSync)
    assert protocol.streams_buckets is False
    assert protocol.use_weight_update_session is True


def test_full_shape_and_manifest_preserve_mixed_dtypes() -> None:
    sharded = torch.empty(4, 16, dtype=torch.bfloat16)
    gdn_alog = torch.empty(16, dtype=torch.float32)
    weights = [
        ("model.layers.0.mlp.weight", sharded, (8, 3)),
        ("model.layers.0.linear_attn.A_log", gdn_alog, None),
    ]
    assert _full_shape(sharded, (8, 3)) == [32, 16]
    assert _full_shape(gdn_alog, None) == [16]
    with (
        patch.object(proto_mod, "get_gloo_group", return_value=None),
        patch("torch.distributed.get_world_size", return_value=1),
        patch("torch.distributed.all_gather_object", side_effect=lambda out, obj, group=None: out.__setitem__(0, obj)),
    ):
        shapes, dtypes = _gather_and_validate_manifest(weights)
    assert shapes == {
        "model.layers.0.mlp.weight": [32, 16],
        "model.layers.0.linear_attn.A_log": [16],
    }
    assert dtypes == {
        "model.layers.0.mlp.weight": "bfloat16",
        "model.layers.0.linear_attn.A_log": "float32",
    }


def test_transfer_lifecycle_sync1_and_sync2_with_release_hbm() -> None:
    protocol = UpdateWeightTpuSync(
        _tpu_sync_args(
            tpu_sync_release_staging_hbm=True,
            update_weight_engine_request_timeout=45.0,
        )
    )

    created_controllers: list[_FakeController] = []
    created_ws: list[_FakeSynchronizer] = []

    class _FakeFacade:
        def __init__(self, address: str, name_resolver=None) -> None:
            self.address = address

        def register_work_unit(self, unit_id, *_args, **_kwargs) -> None:
            created_controllers[-1].registered.add(unit_id)

    def _make_controller(port: int = 0) -> _FakeController:
        c = _FakeController(port=port)
        created_controllers.append(c)
        return c

    def _make_ws(tensors, *, parallelism: int, bind_ip: str) -> _FakeSynchronizer:
        ws = _FakeSynchronizer(tensors, parallelism=parallelism, bind_ip=bind_ip)
        created_ws.append(ws)
        return ws

    fake_ctrl_module = SimpleNamespace(
        RaidenController=_make_controller,
        RaidenControllerServer=_FakeControllerServer,
        RaidenControllerClientFacade=_FakeFacade,
        RaidenMemoryType=SimpleNamespace(DRAM="DRAM"),
    )

    # Pre-create controller reference for engine mock registration.
    placeholder_ctrl = _make_controller()
    engine = _FakeEngine(placeholder_ctrl)
    created_controllers.clear()

    def _reuse_controller(port: int = 0) -> _FakeController:
        created_controllers.append(placeholder_ctrl)
        return placeholder_ctrl

    fake_ctrl_module.RaidenController = _reuse_controller

    protocol.connect(
        rollout_engines=[engine],
        engine_gpu_counts=[4],
        engine_gpu_offsets=[0],
        engine_cell_ids=["cell-0"],
        parallel_state=None,
        placement=None,
        selector="all",
    )

    weights = [
        ("model.layers.0.weight", torch.ones(4, 8, dtype=torch.bfloat16), (2, 0)),
        ("model.layers.0.linear_attn.A_log", torch.ones(16, dtype=torch.float32), None),
    ]
    iterator = _FakeIterator(weights)

    with (
        patch.object(proto_mod, "_controller_module", return_value=fake_ctrl_module),
        patch.object(proto_mod, "_new_weight_synchronizer", side_effect=_make_ws),
        patch.object(proto_mod, "_unit_id", side_effect=lambda job, rank: f"{job}/{rank}"),
        patch.object(proto_mod, "_trainer_variable", side_effect=lambda i, n, t, b: (i, n, tuple(t.shape), b)),
        patch.object(proto_mod, "_local_ip", return_value="127.0.0.1"),
        patch.object(proto_mod, "get_gloo_group", return_value=None),
        patch("torch.distributed.get_rank", return_value=0),
        patch("torch.distributed.get_world_size", return_value=1),
        patch("torch.distributed.barrier"),
        patch("torch.distributed.all_gather_object", side_effect=lambda out, obj, group=None: out.__setitem__(0, obj)),
        patch("torch.distributed.broadcast_object_list"),
    ):
        # Sync #1: init_receiver -> start_transfer -> install -> unbind.
        protocol.transfer(iterator)
        assert [h for h, _ in engine.calls] == [
            "tpu_sync.init_receiver",
            "tpu_sync.install",
        ]
        assert engine.calls[0][1]["transfer_timeout_s"] == 45.0
        assert engine.calls[1][1]["timeout_s"] == 45.0
        assert created_ws[0].events == ["unbind"]

        engine.calls.clear()
        # Sync #2: prepare_receive -> start_transfer -> install -> unbind.
        protocol.transfer(iterator)
        assert [h for h, _ in engine.calls] == [
            "tpu_sync.prepare_receive",
            "tpu_sync.install",
        ]
        assert engine.calls[1][1]["timeout_s"] == 45.0
        assert created_ws[0].events == ["unbind", "bind", "unbind"]

        engine.calls.clear()
        # Sync #3: same steady-state cycle.
        protocol.transfer(iterator)
        assert [h for h, _ in engine.calls] == [
            "tpu_sync.prepare_receive",
            "tpu_sync.install",
        ]
        assert len(placeholder_ctrl.transfers) == 3


def _patch_protocol_runtime(ctrl: _FakeController, created_ws: list[_FakeSynchronizer]):
    class _FakeFacade:
        def __init__(self, address: str, name_resolver=None) -> None:
            self.address = address

        def register_work_unit(self, unit_id, *_args, **_kwargs) -> None:
            ctrl.registered.add(unit_id)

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
        patch.object(proto_mod, "_local_ip", return_value="127.0.0.1"),
        patch.object(proto_mod, "get_gloo_group", return_value=None),
        patch("torch.distributed.get_rank", return_value=0),
        patch("torch.distributed.get_world_size", return_value=1),
        patch("torch.distributed.barrier"),
        patch("torch.distributed.all_gather_object", side_effect=lambda out, obj, group=None: out.__setitem__(0, obj)),
        patch("torch.distributed.broadcast_object_list"),
    )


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
        placement=None,
        selector="all",
    )
    iterator = _FakeIterator([("model.layers.0.weight", torch.ones(4, 8, dtype=torch.bfloat16), (2, 0))])
    created_ws: list[_FakeSynchronizer] = []

    with contextlib.ExitStack() as stack:
        for ctx in _patch_protocol_runtime(ctrl, created_ws):
            stack.enter_context(ctx)

        # Sync #1: both engines healthy -> 8 dst_units.
        protocol.transfer(iterator)
        assert len(ctrl.transfers[-1]["dst_units"]) == 8

        # Sync #2: cell-1 fails during prepare_receive -> skipped and omitted from dst_units.
        eng0.calls.clear()
        eng1.calls.clear()
        fail_handlers[1].add("tpu_sync.prepare_receive")
        protocol.transfer(iterator)
        assert not protocol.cell_updaters_of_cell_id["cell-0"].is_errored
        assert protocol.cell_updaters_of_cell_id["cell-1"].is_errored
        assert ctrl.transfers[-1]["dst_units"] == [f"engine-cell-0-g0/{r}" for r in range(4)]
        assert [h for h, _ in eng0.calls] == ["tpu_sync.prepare_receive", "tpu_sync.install"]
        assert eng1.calls == []

        # Sync #3: if the last remaining healthy engine also fails, transfer raises.
        fail_handlers[0].add("tpu_sync.prepare_receive")
        with pytest.raises(RuntimeError, match="failed on all rollout engines"):
            protocol.transfer(iterator)


def test_layer_groups_keep_a_layer_together_and_put_unlayered_weights_first() -> None:
    names = ["lm_head.weight", "model.layers.0.a", "model.layers.0.b", "model.layers.1.a", "model.layers.3.a"]
    weights = [(name, torch.empty(1), None) for name in names]
    groups = proto_mod._split_into_layer_groups(weights, 2)
    assert [[name for name, _, _ in group] for group in groups] == [
        ["lm_head.weight", "model.layers.0.a", "model.layers.0.b", "model.layers.1.a"],
        ["model.layers.3.a"],
    ]
    # more groups than layers leaves no empty transfer round
    assert len(proto_mod._split_into_layer_groups(weights, 8)) == 3


def test_each_layer_group_is_its_own_transfer_to_its_own_receivers() -> None:
    """An engine stages one group at a time: each group registers, transfers and installs on its own job."""
    ctrl = _FakeController()
    eng = _FakeEngine(ctrl)
    protocol = UpdateWeightTpuSync(_tpu_sync_args(tpu_sync_num_groups=2))
    protocol.connect(
        rollout_engines=[eng],
        engine_gpu_counts=[4],
        engine_gpu_offsets=[0],
        engine_cell_ids=["cell-0"],
        parallel_state=None,
        placement=None,
        selector="all",
    )
    weights = [(f"model.layers.{i}.weight", torch.ones(4, 8, dtype=torch.bfloat16), (2, 0)) for i in range(2)]
    created_ws: list[_FakeSynchronizer] = []

    with contextlib.ExitStack() as stack:
        for ctx in _patch_protocol_runtime(ctrl, created_ws):
            stack.enter_context(ctx)
        protocol.transfer(_FakeIterator(weights))
        protocol.transfer(_FakeIterator(weights))

    inits = [payload for handler, payload in eng.calls if handler == "tpu_sync.init_receiver"]
    assert [(p["job_name"], list(p["weight_shapes"])) for p in inits] == [
        ("engine-cell-0-g0", ["model.layers.0.weight"]),
        ("engine-cell-0-g1", ["model.layers.1.weight"]),
    ]
    installs = [(p["job_name"], p["sync_uuid"]) for handler, p in eng.calls if handler == "tpu_sync.install"]
    assert installs == [
        ("engine-cell-0-g0", 2),
        ("engine-cell-0-g1", 3),
        ("engine-cell-0-g0", 4),
        ("engine-cell-0-g1", 5),
    ]
    assert [t["uuid"] for t in ctrl.transfers] == [2, 3, 4, 5]
    assert [t["src_units"] for t in ctrl.transfers[:2]] == [["trainer-g0/0"], ["trainer-g1/0"]]
    # one trainer synchronizer per group, each bound only during its own round
    assert [ws.events for ws in created_ws] == [["unbind", "bind", "unbind"], ["unbind", "bind", "unbind"]]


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
        placement=None,
        selector="all",
    )
    iterator = _FakeIterator([("model.layers.0.weight", torch.ones(4, 8, dtype=torch.bfloat16), (2, 0))])
    created_ws: list[_FakeSynchronizer] = []

    with contextlib.ExitStack() as stack:
        for ctx in _patch_protocol_runtime(ctrl, created_ws):
            stack.enter_context(ctx)
        with pytest.raises(RuntimeError, match="rejected by cell cell-1"):
            protocol.transfer(iterator)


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
        placement=None,
        selector="all",
    )
    rank0_weights = [
        ("model.layers.0.mlp.experts.0.gate_proj.weight", torch.ones(4, 8, dtype=torch.bfloat16), None),
    ]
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
            protocol.transfer(_FakeIterator(rank0_weights))
    assert created_ws == []
    assert eng.calls == []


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
        placement=None,
        selector="all",
    )
    iterator = _FakeIterator([("model.layers.0.weight", torch.ones(4, 8, dtype=torch.bfloat16), (2, 0))])
    created_ws: list[_FakeSynchronizer] = []

    with contextlib.ExitStack() as stack:
        for ctx in _patch_protocol_runtime(ctrl, created_ws):
            stack.enter_context(ctx)
        if enable_ft:
            protocol.transfer(iterator)
            assert protocol.cell_updaters_of_cell_id["cell-0"].is_errored
            assert protocol.cell_updaters_of_cell_id["cell-1"].is_errored
            assert [h for h, _ in eng0.calls] == ["tpu_sync.init_receiver"]
            assert [h for h, _ in eng1.calls] == ["tpu_sync.init_receiver"]
        else:
            with pytest.raises(TimeoutError, match="timed out after 0.05s"):
                protocol.transfer(iterator)
    assert created_ws[0].events == ["unbind"]
