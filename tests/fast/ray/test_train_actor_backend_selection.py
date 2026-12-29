from types import SimpleNamespace

import pytest
from tests.fast.fixtures.args_fixtures import make_trainer_config
from tests.fast.ray.test_train_actor import _ActorWithoutReloadSupport

from miles.ray import train_actor
from miles.utils.init_once import InitOnce


class TestTrainProcessGroupBackendSelection:
    @pytest.mark.parametrize(
        "backend,offload,device_type,distributed_backend,expected",
        [
            ("megatron", False, "cuda", "nccl", "nccl"),
            ("fsdp", False, "cuda", "nccl", "nccl"),
            ("fsdp", True, "cuda", "nccl", "cpu:gloo,cuda:nccl"),
            ("torchtitan", True, "cuda", "nccl", "cpu:gloo,cuda:nccl"),
            ("torchtitan", True, "tpu", "tpu_dist", "cpu:gloo,tpu:tpu_dist"),
            ("fsdp", False, "xpu", None, "xccl"),
            ("fsdp", True, "xpu", None, "cpu:gloo,xpu:xccl"),
            ("fsdp", False, "xpu", "gloo", "gloo"),
        ],
    )
    def test_only_fsdp2_cpu_offload_selects_a_hybrid_process_group(
        self,
        monkeypatch: pytest.MonkeyPatch,
        backend: str,
        offload: bool,
        device_type: str,
        distributed_backend: str | None,
        expected: str,
    ) -> None:
        """Megatron initialization never reads FSDP2 settings while FSDP / torchtitan offload enables both transports."""
        overrides = (
            {"optimizer_cpu_offload": offload, "fsdp_cpu_backend": "gloo"} if backend in ("fsdp", "torchtitan") else {}
        )
        args = make_trainer_config(
            train_backend=backend,
            distributed_backend=distributed_backend,
            distributed_timeout_minutes=1,
            debug_deterministic_collective=False,
            **overrides,
        )
        actor = _ActorWithoutReloadSupport.__new__(_ActorWithoutReloadSupport)
        actor._init_once = InitOnce("TrainRayActor")
        actor._heartbeat = SimpleNamespace(bump=lambda: None)
        transports: list[str] = []
        monkeypatch.setattr(
            train_actor,
            "current_platform",
            SimpleNamespace(
                bind_device_before_process_group=lambda _rank: None,
                bind_device_after_process_group=lambda: None,
                nvml_numa_affinity=False,
                device_type=device_type,
                dist_backend={"cuda": "nccl", "tpu": "tpu_dist", "xpu": "xccl"}[device_type],
            ),
        )
        monkeypatch.setattr(
            train_actor.dist, "init_process_group", lambda **kwargs: transports.append(kwargs["backend"])
        )
        monkeypatch.setattr(train_actor.dist, "get_rank", lambda: 0)
        monkeypatch.setattr(train_actor.dist, "get_world_size", lambda: 1)
        monkeypatch.setattr(train_actor, "init_gloo_group", lambda **_kwargs: None)
        monkeypatch.setattr(train_actor, "rebind_env_reporting", lambda _args: None)

        actor._init_common(args=args, role="actor")

        assert transports == [expected]
        assert args.backend.rank == 0
        assert args.backend.world_size == 1
