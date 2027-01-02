import asyncio
from argparse import Namespace
from collections.abc import Iterator
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from miles.backends.training_utils.weight_update.protocols.cuda_ipc import (
    UpdateWeightFromLocalExperts,
    UpdateWeightFromTensor,
    _send_to_colocated_engine,
    _validate_local_receiver,
)
from miles.utils import async_utils

_TENSOR_MODULE = "miles.backends.training_utils.weight_update.protocols.cuda_ipc"

_ENGINE_GPU_COUNTS = [2, 2, 2, 2]
_SPARSE_GPU_OFFSETS = [0, 2, 6, 8]


class _FakeFlattenedTensorBucket:
    supports_multi_dtypes = False

    def __init__(self, named_tensors: list[tuple[str, torch.Tensor]]) -> None:
        self._named_tensors = named_tensors

    def get_flattened_tensor(self) -> str:
        return self._named_tensors[0][0]

    def get_metadata(self) -> None:
        return None


class _FakeMultiprocessingSerializer:
    @staticmethod
    def serialize(data: dict, output_str: bool = False) -> str:
        return f"serialized:{data['flattened_tensor']}"


class _SerialProbeEngine:
    def __init__(self) -> None:
        self.received: list[str] = []
        self.active = 0
        self.max_active = 0

    async def update_weights_from_tensor(self, **kwargs) -> dict:
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        self.received.append(kwargs["serialized_named_tensors"][0])
        await asyncio.sleep(0.01)
        self.active -= 1
        return {"success": True}


def _gather_object_onto_source(obj, object_gather_list=None, dst=None, group=None) -> None:
    object_gather_list[0] = obj


class TestConnect:
    @staticmethod
    def _make_protocol() -> UpdateWeightFromTensor:
        protocol = UpdateWeightFromTensor.__new__(UpdateWeightFromTensor)
        protocol.args = Namespace(
            train_backend="megatron",
            rollout_num_gpus_per_engine=2,
            actor_num_nodes=1,
            actor_num_gpus_per_node=8,
            check_weight_update_equal=False,
            colocate=True,
            offload_rollout=True,
            lora_sync_sends_base=True,
        )
        protocol.rollout_engines = None
        protocol._model_update_groups = None
        protocol._ipc_gather_group = MagicMock(name="gather_group_from_init")
        protocol._ipc_gather_src = 0
        return protocol

    @staticmethod
    def _connect(
        protocol: UpdateWeightFromTensor,
        engines: list,
        *,
        rank: int,
        tp_rank: int,
        world_size: int = 8,
        engine_gpu_counts: list[int] = _ENGINE_GPU_COUNTS,
        engine_gpu_offsets: list[int] = _SPARSE_GPU_OFFSETS,
    ) -> tuple[MagicMock, MagicMock, MagicMock]:
        parallel_state = SimpleNamespace(
            intra_dp_cp=SimpleNamespace(rank=0),
            tp=SimpleNamespace(rank=tp_rank),
            pp=SimpleNamespace(rank=0),
        )
        with (
            patch(f"{_TENSOR_MODULE}.dist") as dist_mock,
            patch(f"{_TENSOR_MODULE}.lora_rollout_enabled", return_value=False),
            patch(f"{_TENSOR_MODULE}.connect_rollout_engines_from_distributed") as connect,
            patch(f"{_TENSOR_MODULE}.disconnect_rollout_engines_from_distributed") as disconnect,
        ):
            dist_mock.get_rank.return_value = rank
            dist_mock.get_world_size.return_value = world_size
            protocol.connect(
                engines,
                engine_gpu_counts=engine_gpu_counts,
                engine_gpu_offsets=engine_gpu_offsets,
                engine_cell_ids=[f"cell-{i}" for i in range(len(engine_gpu_counts))],
                parallel_state=parallel_state,
                placement=SimpleNamespace(gather_pp=True),
                selector="all",
            )
        return dist_mock, connect, disconnect

    @pytest.mark.parametrize(
        ("rank", "expected_engine_index", "expected_gather_src"),
        [(0, 0, 0), (6, 2, 6)],
        ids=["first_engine", "engine_after_sparse_gap"],
    )
    def test_connect_splits_clients_and_maps_sparse_gpu_offsets(
        self, rank: int, expected_engine_index: int, expected_gather_src: int
    ) -> None:
        """Only remote engines use NCCL, while ranks on either side of a sparse gap map to their covered colocated engine."""
        engines = [MagicMock(name=f"engine{i}") for i in range(4)]
        protocol = self._make_protocol()
        protocol._ipc_gather_src = expected_gather_src
        gather_group_from_init = protocol._ipc_gather_group

        dist_mock, connect, disconnect = self._connect(protocol, engines, rank=rank, tp_rank=0)

        assert protocol.use_distribute is True
        assert protocol.rollout_engines == engines[:3]
        assert set(protocol.cell_updaters_of_cell_id) == {f"cell-{i}" for i in range(len(engines))}
        assert protocol.distributed_rollout_engines == engines[3:]
        connect.assert_called_once_with("miles", engines[3:], engine_gpu_counts=[2])
        disconnect.assert_not_called()
        assert protocol._model_update_groups is connect.return_value
        assert protocol._ipc_engine is engines[expected_engine_index]
        assert protocol._ipc_gather_group is gather_group_from_init
        assert protocol._ipc_gather_src == expected_gather_src
        assert protocol.is_sender is True
        dist_mock.new_group.assert_not_called()

    def test_placeholder_still_sends_to_remote_receivers_when_it_owns_the_broadcast(self) -> None:
        engines = [MagicMock(name=f"engine{i}") for i in range(4)]
        protocol = self._make_protocol()
        self._connect(protocol, engines, rank=4, tp_rank=0)

        assert protocol._ipc_gather_group is None
        assert protocol.is_sender is True
        with patch(f"{_TENSOR_MODULE}.update_weights_from_distributed", return_value=[]) as send:
            protocol.send_bucket([])
        send.assert_called_once_with("miles", protocol._model_update_groups, engines[3:], [], selector="all")

    def test_connect_clears_ipc_state_for_a_placeholder_rank(self) -> None:
        """A reserved GPU slot that no engine covers drops its stale gather group, or it would enter a collective nobody else joins."""
        engines = [MagicMock(name=f"engine{i}") for i in range(4)]
        protocol = self._make_protocol()

        _dist_mock, connect, _disconnect = self._connect(protocol, engines, rank=4, tp_rank=1)

        assert protocol._ipc_gather_group is None
        assert protocol._ipc_gather_src is None
        assert protocol._ipc_engine is None
        assert protocol.is_sender is False
        connect.assert_not_called()

    @pytest.mark.parametrize("rank", [0, 1], ids=["broadcast_source", "other_rank"])
    def test_connect_refuses_an_engine_on_gpu_0_that_outgrows_the_trainer_world(self, rank: int) -> None:
        """NCCL cannot hold trainer rank 0 and an engine on one GPU. Every rank refuses, so none waits in the barrier after connect."""
        engines = [MagicMock(name=f"engine{i}") for i in range(2)]
        protocol = self._make_protocol()

        with pytest.raises(ValueError, match="uses 4 GPUs, but a trainer cell has only 2"):
            self._connect(
                protocol,
                engines,
                rank=rank,
                tp_rank=rank,
                world_size=2,
                engine_gpu_counts=[4, 2],
                engine_gpu_offsets=[0, 4],
            )

    def test_connect_accepts_a_remote_engine_that_spans_the_world_edge_past_gpu_0(self) -> None:
        """An engine that starts inside the trainer world and ends outside it is a remote receiver, as long as GPU 0 is not one of its GPUs."""
        engines = [MagicMock(name=f"engine{i}") for i in range(3)]
        protocol = self._make_protocol()

        _dist_mock, connect, _disconnect = self._connect(
            protocol,
            engines,
            rank=0,
            tp_rank=0,
            world_size=2,
            engine_gpu_counts=[1, 2, 1],
            engine_gpu_offsets=[0, 1, 3],
        )

        assert protocol.rollout_engines == engines[:1]
        assert protocol._ipc_engine is engines[0]
        connect.assert_called_once_with("miles", engines[1:], engine_gpu_counts=[2, 1])


class TestColocatedBaseSend:
    def test_bucket_storage_is_released_after_all_ipc_consumers_finish(self) -> None:
        protocol = UpdateWeightFromTensor.__new__(UpdateWeightFromTensor)
        protocol.use_distribute = False
        protocol._ipc_engine = MagicMock()
        protocol._ipc_gather_src = 0
        protocol._ipc_gather_group = MagicMock(name="ipc_group")
        protocol._selector = "all"
        future = MagicMock(name="engine_future")

        with (
            patch(f"{_TENSOR_MODULE}._send_to_colocated_engine", return_value=([future], object())),
            patch(f"{_TENSOR_MODULE}.async_utils.wait_futures", return_value=[{"success": True}]) as wait,
            patch(f"{_TENSOR_MODULE}.check_weight_sync_results") as check,
            patch(f"{_TENSOR_MODULE}.dist.barrier") as barrier,
        ):
            protocol.send_bucket([("weight", torch.zeros(1))])

        wait.assert_called_once_with([future])
        check.assert_called_once_with([{"success": True}], is_lora=False)
        barrier.assert_called_once_with(group=protocol._ipc_gather_group)

    def test_multiple_colocated_buckets_are_sent_serially_in_source_order(self) -> None:
        """Two dtype buckets reach the engine one at a time and in the order they were built."""
        engine = _SerialProbeEngine()
        named_tensors = [
            ("model.layers.0.mlp.gate_proj.weight", torch.zeros(2, dtype=torch.float32)),
            ("model.layers.0.mlp.up_proj.weight", torch.zeros(2, dtype=torch.float16)),
        ]

        with (
            patch(f"{_TENSOR_MODULE}.dist") as dist_mock,
            patch(f"{_TENSOR_MODULE}.FlattenedTensorBucket", _FakeFlattenedTensorBucket),
            patch(f"{_TENSOR_MODULE}.MultiprocessingSerializer", _FakeMultiprocessingSerializer),
        ):
            dist_mock.get_rank.return_value = 0
            dist_mock.get_world_size.return_value = 1
            dist_mock.gather_object.side_effect = _gather_object_onto_source
            futures, _long_lived_tensors = _send_to_colocated_engine(
                named_tensors,
                ipc_engine=engine,
                ipc_gather_src=0,
                ipc_gather_group=MagicMock(name="gather_group"),
            )
            async_utils.wait_futures(futures)

        assert engine.received == [
            "serialized:model.layers.0.mlp.gate_proj.weight",
            "serialized:model.layers.0.mlp.up_proj.weight",
        ]
        assert engine.max_active == 1


@pytest.fixture
def allocator_settings() -> Iterator[list[str]]:
    """Every allocator settings string the process is given, the last one current. Stands in for torch's
    binding, which the older torch of CPU CI lacks, and keeps a test off this process's real allocator."""
    applied = [""]
    with (
        patch.object(torch._C, "_accelerator_getAllocatorSettings", lambda: applied[-1], create=True),
        patch.object(torch._C, "_accelerator_setAllocatorSettings", applied.append, create=True),
    ):
        yield applied


def _send_one_bucket_from_a_non_source_rank(bucket_class: type) -> None:
    with (
        patch(f"{_TENSOR_MODULE}.dist") as dist_mock,
        patch(f"{_TENSOR_MODULE}.FlattenedTensorBucket", bucket_class),
        patch(f"{_TENSOR_MODULE}.MultiprocessingSerializer", _FakeMultiprocessingSerializer),
    ):
        dist_mock.get_rank.return_value = 1
        dist_mock.get_world_size.return_value = 2
        _send_to_colocated_engine(
            [("weight", torch.zeros(1))],
            ipc_engine=MagicMock(),
            ipc_gather_src=0,
            ipc_gather_group=MagicMock(name="gather_group"),
        )


class TestIpcShareableBucket:
    def test_the_bucket_is_allocated_outside_expandable_segments(self, allocator_settings: list[str]) -> None:
        """An engine in another pod cannot open an expandable segment, so the shared bucket must avoid one."""
        original = "expandable_segments:True,garbage_collection_threshold:0.6"
        allocator_settings.append(original)
        seen: list[str] = []

        class _RecordingBucket(_FakeFlattenedTensorBucket):
            def __init__(self, named_tensors: list[tuple[str, torch.Tensor]]) -> None:
                super().__init__(named_tensors)
                seen.append(torch._C._accelerator_getAllocatorSettings())

        _send_one_bucket_from_a_non_source_rank(_RecordingBucket)

        assert seen == ["expandable_segments:False,garbage_collection_threshold:0.6"]
        assert allocator_settings[-1] == original

    def test_a_torch_without_the_settings_getter_keeps_the_allocator(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """torch before 2.12, as in the ROCm image, has only the setter, and the bucket is built as before."""
        monkeypatch.delattr(torch._C, "_accelerator_getAllocatorSettings", raising=False)
        set_settings = MagicMock()
        monkeypatch.setattr(torch._C, "_accelerator_setAllocatorSettings", set_settings, raising=False)

        _send_one_bucket_from_a_non_source_rank(_FakeFlattenedTensorBucket)

        set_settings.assert_not_called()


class TestObservedWorldSize:
    def test_colocation_uses_the_live_world_instead_of_declared_actor_capacity(self) -> None:
        """A smaller live trainer world sends engines outside that world through distributed transfer."""
        protocol = TestConnect._make_protocol()
        protocol.args.actor_num_gpus_per_node = 32
        engines = [MagicMock(name=f"engine{i}") for i in range(4)]

        _, connect, _ = TestConnect._connect(protocol, engines, rank=0, tp_rank=0)

        assert protocol.rollout_engines == engines[:3]
        assert protocol.distributed_rollout_engines == engines[3:]
        connect.assert_called_once_with("miles", engines[3:], engine_gpu_counts=[2])


class TestLocalExpertIPC:
    @pytest.fixture
    def server(self):
        return dict(
            tp_size=2,
            ep_size=2,
            pp_size=1,
            dp_size=1,
            init_expert_location="trivial",
            ep_num_redundant_experts=0,
            enable_eplb=False,
            ep_join_mode=None,
            elastic_ep_initial_size=None,
            dwdp_size=1,
            kt_weight_path=None,
            speculative_algorithm=None,
        )

    @pytest.mark.parametrize(
        "override",
        [
            {"enable_eplb": True},
            {"ep_size": 1},
            {"tp_size": 4},
            {"init_expert_location": "random"},
            {"ep_num_redundant_experts": 2},
            {"dwdp_size": 2},
            {"pp_size": 2},
        ],
    )
    def test_rejects_engine_overrides(self, server, override):
        with pytest.raises(ValueError, match="static expert placement"):
            _validate_local_receiver(server | override, 2)

    @pytest.fixture
    def protocol(self, monkeypatch):
        monkeypatch.setattr(f"{_TENSOR_MODULE}.get_gloo_group", lambda: None)
        monkeypatch.setattr(f"{_TENSOR_MODULE}.dist.get_world_size", lambda: 4)
        monkeypatch.setattr(f"{_TENSOR_MODULE}.dist.get_rank", lambda: 0)
        monkeypatch.setattr(f"{_TENSOR_MODULE}.dist.new_group", MagicMock())
        monkeypatch.setattr(f"{_TENSOR_MODULE}.dist.all_reduce", MagicMock())
        return UpdateWeightFromLocalExperts(TestConnect._make_protocol().args)

    def test_connect_needs_one_complete_engine_per_stage(self, protocol, server):
        async def get_server_info():
            return server

        engine = SimpleNamespace(get_server_info=get_server_info)
        layout = dict(
            rollout_engines=[engine, object()],
            engine_gpu_counts=[2, 2],
            engine_gpu_offsets=[0, 2],
            engine_cell_ids=["a", "b"],
            parallel_state=SimpleNamespace(ep=SimpleNamespace(size=2)),
            placement=protocol.required_placement,
            selector="all",
        )
        protocol.connect(**layout)
        assert protocol.is_sender and protocol._ipc_engine is engine
        for override in (
            {"engine_gpu_offsets": [0, 3]},
            {"engine_gpu_counts": [1, 3]},
            {"rollout_engines": []},
            {"engine_cell_ids": ["a", "a"]},
        ):
            with pytest.raises(ValueError, match="complete, contiguous"):
                protocol.connect(**(layout | override))

    @pytest.mark.parametrize("reply", [None, {}, {"success": False}, TimeoutError()])
    def test_rejects_missing_or_failed_ack(self, protocol, reply):
        future = Future()
        if isinstance(reply, Exception):
            future.set_exception(reply)
        else:
            future.set_result(reply)
        with pytest.raises(RuntimeError, match="IPC failed"):
            protocol._wait_for_receivers([future])

    def test_stops_all_ranks_when_another_engine_failed(self, protocol, monkeypatch):
        future = Future()
        future.set_result({"success": True})
        protocol._wait_for_receivers([future])
        monkeypatch.setattr(f"{_TENSOR_MODULE}.dist.all_reduce", lambda ok, **kw: ok.zero_())
        with pytest.raises(RuntimeError, match="IPC failed"):
            protocol._wait_for_receivers([future])
