import asyncio
import threading
from argparse import Namespace
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from miles.backends.training_utils.weight_update.protocols.broadcast import (
    UpdateWeightFromDistributed,
    connect_rollout_engines_from_distributed,
    disconnect_rollout_engines_from_distributed,
    update_weights_from_distributed,
)
from miles.platforms import Platform, current_platform
from miles.platforms.neuron import NeuronPlatform
from miles.platforms.xpu import XpuPlatform
from miles.utils import async_utils

_BROADCAST_MODULE = "miles.backends.training_utils.weight_update.protocols.broadcast"

_BASE_NAMED_TENSORS = [
    ("model.layers.0.mlp.gate_proj.weight", torch.zeros(2, 3)),
    ("model.layers.0.mlp.up_proj.weight", torch.arange(6, dtype=torch.float32).reshape(2, 3).t()),
]


class _GatedEngine:
    def __init__(self, started: threading.Semaphore, release: threading.Event) -> None:
        self.calls: list[tuple[str, tuple, dict]] = []
        self._started = started
        self._release = release

    def __getattr__(self, name: str):
        async def method(*args, **kwargs):
            self.calls.append((name, args, kwargs))
            self._started.release()
            released = await asyncio.get_running_loop().run_in_executor(None, self._release.wait, 5)
            if not released:
                raise AssertionError("the caller waited for an engine before reaching the collective")
            return {"success": True}

        return method


class _AcceptingEngine:
    async def init_weights_update_group(self, *args, **kwargs) -> dict:
        return {"success": True}


class _RefusingEngine:
    async def init_weights_update_group(self, *args, **kwargs) -> None:
        raise RuntimeError("engine refused the group")


class _SlowTeardownEngine:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []
        self.finished = False

    async def destroy_weights_update_group(self, group_name: str) -> dict:
        self.calls.append(("destroy_weights_update_group", group_name))
        await asyncio.sleep(0.05)
        self.finished = True
        return {"success": True}


class _RecordingHandle:
    def __init__(self) -> None:
        self.waited = False

    def wait(self) -> None:
        self.waited = True


class TestConnectRolloutEnginesFromDistributed:
    def test_group_init_starts_all_engines_before_local_join_with_heterogeneous_offsets(self) -> None:
        """Every engine is asked to join, at its own rank offset, before rank zero blocks on the handshake."""
        started = threading.Semaphore(0)
        release = threading.Event()
        engines = [_GatedEngine(started, release) for _ in range(3)]
        group = MagicMock(name="nccl_group")

        def join(**kwargs):
            for _ in engines:
                assert started.acquire(timeout=30), "an engine had not been asked before the local join"
            release.set()
            return group

        with (
            patch(f"{_BROADCAST_MODULE}.ray") as ray_mock,
            patch(f"{_BROADCAST_MODULE}.init_process_group", side_effect=join) as init_process_group,
        ):
            ray_mock._private.services.get_node_ip_address.return_value = "10.0.0.1"
            result = connect_rollout_engines_from_distributed(
                "miles-pp_0",
                engines,
                engine_gpu_counts=[2, 4, 1],
            )

        assert result is group
        master_port = engines[0].calls[0][1][1]
        assert [engine.calls for engine in engines] == [
            [("init_weights_update_group", ("10.0.0.1", master_port, 1, 8, "miles-pp_0"), {"backend": "nccl"})],
            [("init_weights_update_group", ("10.0.0.1", master_port, 3, 8, "miles-pp_0"), {"backend": "nccl"})],
            [("init_weights_update_group", ("10.0.0.1", master_port, 7, 8, "miles-pp_0"), {"backend": "nccl"})],
        ]
        assert init_process_group.call_args.kwargs == {
            "backend": "nccl",
            "init_method": f"tcp://10.0.0.1:{master_port}",
            "world_size": 8,
            "rank": 0,
            "group_name": "miles-pp_0",
        }

    def test_missing_gpu_counts_are_rejected_before_any_engine_is_asked(self) -> None:
        """The inference controller always reports per-engine GPU counts, so a caller without them is a bug."""
        engines = [MagicMock(spec=_AcceptingEngine) for _ in range(2)]

        with (
            patch(f"{_BROADCAST_MODULE}.init_process_group") as init_process_group,
            pytest.raises(AssertionError),
        ):
            connect_rollout_engines_from_distributed("miles-pp_0", engines)

        init_process_group.assert_not_called()
        for engine in engines:
            engine.init_weights_update_group.assert_not_called()

    def test_an_engine_that_refuses_the_group_fails_the_connect(self) -> None:
        """The submitted joins are awaited, so a refusing engine surfaces instead of being dropped."""
        with (
            patch(f"{_BROADCAST_MODULE}.ray") as ray_mock,
            patch(f"{_BROADCAST_MODULE}.init_process_group", return_value=MagicMock(name="nccl_group")),
        ):
            ray_mock._private.services.get_node_ip_address.return_value = "10.0.0.1"
            with pytest.raises(RuntimeError, match="engine refused the group"):
                connect_rollout_engines_from_distributed(
                    "miles-pp_0",
                    [_AcceptingEngine(), _AcceptingEngine(), _RefusingEngine()],
                    engine_gpu_counts=[2, 2, 2],
                )


class TestUpdateWeightFromDistributedConnect:
    def test_the_protocol_forwards_discovered_gpu_counts_to_the_group_builder(self) -> None:
        """The protocol must not replace heterogeneous discovered counts with the uniform fallback."""
        initial_parallel_state = SimpleNamespace(
            pp=SimpleNamespace(size=1, rank=0),
            tp=SimpleNamespace(rank=0),
            intra_dp_cp=SimpleNamespace(rank=0),
        )
        with patch(f"{_BROADCAST_MODULE}.get_parallel_state", return_value=initial_parallel_state):
            protocol = UpdateWeightFromDistributed(Namespace(check_weight_update_equal=False))

        engines = [MagicMock(name="prefill"), MagicMock(name="decode")]
        parallel_state = SimpleNamespace(pp=SimpleNamespace(rank=0))
        with (
            patch(f"{_BROADCAST_MODULE}.get_data_replica_rank_and_size", return_value=(0, 1)),
            patch(f"{_BROADCAST_MODULE}.disconnect_rollout_engines_from_distributed"),
            patch(f"{_BROADCAST_MODULE}.connect_rollout_engines_from_distributed") as connect,
        ):
            protocol.connect(
                engines,
                engine_gpu_counts=[2, 4],
                engine_gpu_offsets=[0, 2],
                engine_cell_ids=["cell-0", "cell-1"],
                parallel_state=parallel_state,
                placement=SimpleNamespace(gather_pp=False),
                selector="all",
            )

        connect.assert_called_once_with(
            "miles-pp_0",
            engines,
            engine_gpu_counts=[2, 4],
        )


class TestDisconnectRolloutEnginesFromDistributed:
    def test_disconnect_awaits_engine_cleanup_when_local_destroy_fails(self) -> None:
        """A failed local teardown still surfaces, and it must not abandon the engine-side teardown."""
        engines = [_SlowTeardownEngine(), _SlowTeardownEngine()]

        with patch(f"{_BROADCAST_MODULE}.dist") as dist_mock:
            dist_mock.destroy_process_group.side_effect = RuntimeError("nccl teardown failed")
            with pytest.raises(RuntimeError, match="nccl teardown failed"):
                disconnect_rollout_engines_from_distributed(
                    "miles-pp_0",
                    MagicMock(name="nccl_group"),
                    engines,
                )

        assert [engine.calls for engine in engines] == [
            [("destroy_weights_update_group", "miles-pp_0")],
            [("destroy_weights_update_group", "miles-pp_0")],
        ]
        assert [engine.finished for engine in engines] == [True, True]


class TestUpdateWeightsFromDistributed:
    def test_base_metadata_is_in_flight_before_broadcast_and_all_handles_finish(self) -> None:
        """No engine is still unasked when the first tensor goes out, every tensor is staged contiguously, and no handle is left unwaited."""
        started = threading.Semaphore(0)
        release = threading.Event()
        engines = [_GatedEngine(started, release) for _ in range(3)]
        handles: list[_RecordingHandle] = []
        broadcast_tensors: list[torch.Tensor] = []

        def broadcast(tensor, src, group=None, async_op=False):
            broadcast_tensors.append(tensor)
            if len(broadcast_tensors) == 1:
                for _ in engines:
                    assert started.acquire(timeout=30), "an engine had not been asked before the first broadcast"
                release.set()
            handles.append(_RecordingHandle())
            return handles[-1]

        with patch(f"{_BROADCAST_MODULE}.dist") as dist_mock:
            dist_mock.broadcast.side_effect = broadcast
            futures = update_weights_from_distributed(
                "miles-pp_0",
                MagicMock(name="nccl_group"),
                engines,
                _BASE_NAMED_TENSORS,
                selector="target",
            )
            async_utils.wait_futures(futures)

        assert [len(engine.calls) for engine in engines] == [1, 1, 1]
        assert engines[0].calls[0][2]["names"] == [name for name, _ in _BASE_NAMED_TENSORS]
        assert engines[0].calls[0][2]["selector"] == "target"
        assert [handle.waited for handle in handles] == [True, True]
        assert [tensor.is_contiguous() for tensor in broadcast_tensors] == [True, True]
        assert torch.equal(broadcast_tensors[1], _BASE_NAMED_TENSORS[1][1])


class TestUpdateWeightFromDistributedLoraBaseResync:
    @pytest.mark.parametrize("checker", [True, False])
    def test_the_weight_checker_forces_a_base_resync(self, checker: bool) -> None:
        """The checker scrambles the engine base before the first sync, so a LoRA sync must resend it."""
        parallel_state = SimpleNamespace(
            pp=SimpleNamespace(size=1, rank=0),
            tp=SimpleNamespace(rank=0),
            intra_dp_cp=SimpleNamespace(rank=0),
        )
        with patch(f"{_BROADCAST_MODULE}.get_parallel_state", return_value=parallel_state):
            protocol = UpdateWeightFromDistributed(Namespace(check_weight_update_equal=checker))

        assert protocol.needs_base_resync_for_lora is checker


class TestPlatformWeightSyncGroup:
    """A platform whose devices no shared group spans (one runtime world per process) broadcasts host tensors."""

    def test_the_group_uses_the_platforms_weight_sync_backend_on_both_sides(self, monkeypatch) -> None:
        monkeypatch.setattr(current_platform, "weight_sync_backend", "gloo")
        engines = [_GatedEngine(threading.Semaphore(0), threading.Event()) for _ in range(2)]
        for engine in engines:
            engine._release.set()
        with (
            patch(f"{_BROADCAST_MODULE}.ray") as ray_mock,
            patch(f"{_BROADCAST_MODULE}.init_process_group") as init_process_group,
        ):
            ray_mock._private.services.get_node_ip_address.return_value = "10.0.0.1"
            connect_rollout_engines_from_distributed("miles-pp_0", engines, engine_gpu_counts=[4, 4])

        assert [engine.calls[0][2] for engine in engines] == [{"backend": "gloo"}, {"backend": "gloo"}]
        assert init_process_group.call_args.kwargs["backend"] == "gloo"

    @pytest.mark.parametrize("transfer_mode", ["broadcast", "broadcast_packed"])
    def test_tensors_are_staged_on_the_platforms_weight_sync_device_before_any_engine_is_asked(
        self, monkeypatch, transfer_mode
    ) -> None:
        monkeypatch.setattr(current_platform, "weight_sync_device", "meta")
        engine = _GatedEngine(threading.Semaphore(0), threading.Event())
        engine._release.set()
        broadcast_tensors: list[torch.Tensor] = []

        def broadcast(tensor, src, group=None, async_op=False):
            broadcast_tensors.append(tensor)
            return _RecordingHandle()

        flatten = MagicMock(return_value=torch.zeros(12))
        with (
            patch(f"{_BROADCAST_MODULE}.dist") as dist_mock,
            patch(f"{_BROADCAST_MODULE}._flatten_weight_bucket", flatten),
        ):
            dist_mock.broadcast.side_effect = broadcast
            async_utils.wait_futures(
                update_weights_from_distributed(
                    "miles-pp_0", MagicMock(), [engine], _BASE_NAMED_TENSORS, transfer_mode=transfer_mode
                )
            )

        assert broadcast_tensors and {tensor.device.type for tensor in broadcast_tensors} == {"meta"}
        assert [tensor.shape for tensor in broadcast_tensors] == (
            [torch.Size([12])] if transfer_mode == "broadcast_packed" else [t.shape for _, t in _BASE_NAMED_TENSORS]
        )

    @pytest.mark.parametrize("device_type, backend", [("cuda", "nccl"), ("xpu", "xccl")])
    def test_the_group_keeps_the_training_worlds_backend_by_default(self, monkeypatch, device_type, backend) -> None:
        """A platform that names no weight-sync backend forms the group on its `dist_backend`."""
        monkeypatch.setattr(current_platform, "device_type", device_type)
        assert current_platform.weight_sync_backend is None and current_platform.dist_backend == backend
        engine = _GatedEngine(threading.Semaphore(0), threading.Event())
        engine._release.set()
        with (
            patch(f"{_BROADCAST_MODULE}.ray") as ray_mock,
            patch(f"{_BROADCAST_MODULE}.init_process_group") as init_process_group,
        ):
            ray_mock._private.services.get_node_ip_address.return_value = "10.0.0.1"
            connect_rollout_engines_from_distributed("miles-pp_0", [engine], engine_gpu_counts=[4])

        assert engine.calls[0][2] == {"backend": backend}
        assert init_process_group.call_args.kwargs["backend"] == backend

    @pytest.mark.parametrize("platform, backend", [(Platform, "nccl"), (XpuPlatform, "xccl")])
    def test_cuda_and_xpu_name_no_weight_sync_backend_or_device(self, platform, backend) -> None:
        """Their group stays on the training world's backend, and they broadcast from where the trainer holds the
        tensors."""
        assert (platform.weight_sync_backend, platform.weight_sync_device) == (None, None)
        assert platform().dist_backend == backend

    def test_neuron_broadcasts_host_tensors_over_gloo(self, monkeypatch) -> None:
        """A process holds one Neuron runtime world, so the trainer and the engines share no device group."""
        assert (NeuronPlatform.weight_sync_backend, NeuronPlatform.weight_sync_device) == ("gloo", "cpu")
        monkeypatch.setattr(current_platform, "weight_sync_backend", NeuronPlatform.weight_sync_backend)
        monkeypatch.setattr(current_platform, "weight_sync_device", NeuronPlatform.weight_sync_device)
        engine = _GatedEngine(threading.Semaphore(0), threading.Event())
        engine._release.set()
        broadcast_tensors: list[torch.Tensor] = []

        def broadcast(tensor, src, group=None, async_op=False):
            broadcast_tensors.append(tensor)
            return _RecordingHandle()

        with (
            patch(f"{_BROADCAST_MODULE}.ray") as ray_mock,
            patch(f"{_BROADCAST_MODULE}.init_process_group") as init_process_group,
            patch(f"{_BROADCAST_MODULE}.dist") as dist_mock,
        ):
            ray_mock._private.services.get_node_ip_address.return_value = "10.0.0.1"
            dist_mock.broadcast.side_effect = broadcast
            group = connect_rollout_engines_from_distributed("miles-pp_0", [engine], engine_gpu_counts=[4])
            async_utils.wait_futures(
                update_weights_from_distributed("miles-pp_0", group, [engine], _BASE_NAMED_TENSORS)
            )

        assert engine.calls[0][2] == {"backend": "gloo"}
        assert init_process_group.call_args.kwargs["backend"] == "gloo"
        assert [tensor.device.type for tensor in broadcast_tensors] == ["cpu"] * len(_BASE_NAMED_TENSORS)
        for sent, (_, held) in zip(broadcast_tensors, _BASE_NAMED_TENSORS, strict=True):
            assert torch.equal(sent, held)


class TestStagingFailureLeavesNoReceiverWaiting:
    """Staging copies run before any engine is asked to receive: a failed copy (the first or a later one) leaves no
    engine posted on the collective and nothing broadcast."""

    @pytest.mark.parametrize(
        "transfer_mode, failing_copy", [("broadcast", 1), ("broadcast", 2), ("broadcast_packed", 1)]
    )
    def test_a_failed_staging_copy_asks_no_engine_and_broadcasts_nothing(
        self, monkeypatch, transfer_mode, failing_copy
    ) -> None:
        monkeypatch.setattr(current_platform, "weight_sync_device", "meta")
        copies = []
        original_to = torch.Tensor.to
        flatten = MagicMock(return_value=torch.zeros(12))

        def to(self, *args, **kwargs):
            # count only the staging copies (to the platform's "meta" device), not a .to() another thread makes
            if args[:1] == ("meta",):
                copies.append(args)
                if len(copies) == failing_copy:
                    raise RuntimeError("staging copy failed")
            return original_to(self, *args, **kwargs)

        monkeypatch.setattr(torch.Tensor, "to", to)
        engine = _GatedEngine(threading.Semaphore(0), threading.Event())
        engine._release.set()
        submitted = []

        def submit(coro):
            submitted.append(coro)
            coro.close()  # never awaited: the request is recorded when it is submitted, not when it runs
            return MagicMock()

        with (
            patch(f"{_BROADCAST_MODULE}.dist") as dist_mock,
            patch(f"{_BROADCAST_MODULE}.async_utils.submit", side_effect=submit),
            patch(f"{_BROADCAST_MODULE}._flatten_weight_bucket", flatten),
            pytest.raises(RuntimeError, match="staging copy failed"),
        ):
            update_weights_from_distributed(
                "miles-pp_0", MagicMock(), [engine], _BASE_NAMED_TENSORS, transfer_mode=transfer_mode
            )
        assert submitted == []
        dist_mock.broadcast.assert_not_called()
