import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from tests.fast.fixtures.args_fixtures import (
    make_trainer_config,
    parse_fsdp_test_config,
    parse_megatron_test_config,
    replace_config_values,
)
from tests.fast.ray.test_train_actor import _ActorWithoutReloadSupport, _FakeCuda, _FakeNvml

from miles.ray import train_actor
from miles.ray.specs.train import TrainerSpec
from miles.ray.train_actor import _available_host_cpus, _cgroup_cpu_quota, resolve_trainer_cpu_threads
from miles.utils import distributed_utils, logging_utils
from miles.utils.args.configs.train import parse_train_env_vars, validate_trainer_cpu_threads_args
from miles.utils.args.runtime import TrainerConfig
from miles.utils.args.trainer_utils import compute_trainer_config
from miles.utils.init_once import InitOnce
from miles.utils.workers.worker_spec import WorkerLaunchContext


def _make_actor() -> _ActorWithoutReloadSupport:
    actor = _ActorWithoutReloadSupport.__new__(_ActorWithoutReloadSupport)
    actor._init_once = InitOnce("TrainRayActor")
    actor._heartbeat = SimpleNamespace(bump=lambda: None)
    return actor


def _patch_common_init(
    monkeypatch: pytest.MonkeyPatch,
    *,
    rank: int = 0,
    world_size: int = 4,
    device_type: str = "cuda",
    nvml_numa_affinity: bool = False,
    current_threads: int = 1,
    cgroup_root: Path | None = None,
) -> list[int]:
    recorded_threads: list[int] = []
    monkeypatch.setattr(
        train_actor,
        "current_platform",
        SimpleNamespace(
            bind_device_before_process_group=lambda _rank: None,
            bind_device_after_process_group=lambda: None,
            nvml_numa_affinity=nvml_numa_affinity,
            device_type=device_type,
        ),
    )
    monkeypatch.setattr(train_actor.dist, "init_process_group", lambda **_kwargs: None)
    monkeypatch.setattr(train_actor.dist, "new_group", lambda **_kwargs: object())
    monkeypatch.setattr(train_actor.dist, "get_rank", lambda: rank)
    monkeypatch.setattr(train_actor.dist, "get_world_size", lambda: world_size)
    monkeypatch.setattr(train_actor.torch, "get_num_threads", lambda: current_threads)
    monkeypatch.setattr(train_actor.torch, "set_num_threads", recorded_threads.append)
    monkeypatch.setattr(
        train_actor,
        "_DEFAULT_CGROUP_ROOT",
        cgroup_root if cgroup_root is not None else Path("/nonexistent-cgroup-root"),
    )
    monkeypatch.setattr(distributed_utils, "GLOO_GROUP", None)
    monkeypatch.setattr(logging_utils, "_ENV_REPORTER", None)
    return recorded_threads


def _spec_and_launch_ctx(
    *, trainer_cpu_threads: int | None = None, train_env_vars: dict[str, str] | str | None = None
):
    args = replace_config_values(
        parse_fsdp_test_config("--actor-num-gpus-per-node", "4"),
        offload_train=False,
        trainer_cpu_threads=trainer_cpu_threads,
        train_env_vars={} if train_env_vars is None else train_env_vars,
    )
    (spec,) = [TrainerSpec.create(cfg) for cfg in TrainerSpec.slice_configs(args)]
    ctx = WorkerLaunchContext(
        args=spec.args,
        cell_index=0,
        worker_in_cell_index=0,
        num_workers_per_cell=4,
        gpu_ids=[0],
    )
    return spec, ctx


class TestCgroupAndHostCpuBudget:
    def test_cgroup_v2_cpu_max_limits_available_cpus(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        (tmp_path / "cpu.max").write_text("1600000 100000\n")
        monkeypatch.setattr(train_actor.os, "sched_getaffinity", lambda _pid: set(range(192)), raising=False)

        assert _cgroup_cpu_quota(tmp_path) == 16
        assert _available_host_cpus(tmp_path) == 16

    def test_cgroup_v2_unlimited_max_returns_affinity(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        (tmp_path / "cpu.max").write_text("max 100000\n")
        monkeypatch.setattr(train_actor.os, "sched_getaffinity", lambda _pid: set(range(192)), raising=False)

        assert _cgroup_cpu_quota(tmp_path) is None
        assert _available_host_cpus(tmp_path) == 192

    def test_cgroup_v1_cfs_quota_fallback(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        v1 = tmp_path / "cpu"
        v1.mkdir()
        (v1 / "cpu.cfs_quota_us").write_text("2400000\n")
        (v1 / "cpu.cfs_period_us").write_text("100000\n")
        monkeypatch.setattr(train_actor.os, "sched_getaffinity", lambda _pid: set(range(192)), raising=False)

        assert _cgroup_cpu_quota(tmp_path) == 24
        assert _available_host_cpus(tmp_path) == 24

        # Unlimited cgroup v1 (-1) falls back to affinity.
        (v1 / "cpu.cfs_quota_us").write_text("-1\n")
        assert _cgroup_cpu_quota(tmp_path) is None
        assert _available_host_cpus(tmp_path) == 192

    def test_cgroup_fractional_sub_cpu_quota_floors_to_one(self, tmp_path: Path) -> None:
        (tmp_path / "cpu.max").write_text("50000 100000\n")
        assert _cgroup_cpu_quota(tmp_path) == 1


class TestResolveTrainerCpuThreads:
    def test_default_without_cpu_offload_leaves_process_threads_untouched(self) -> None:
        """Colocated GPU runs rely on Ray's 1-thread actor default unless CPU offload or explicit threads are set."""
        assert (
            resolve_trainer_cpu_threads(
                trainer_cpu_threads=None,
                optimizer_cpu_offload=False,
                train_env_vars={},
                avail_cpus=128,
                devices_on_node=8,
            )
            is None
        )

    @pytest.mark.parametrize(
        ("avail_cpus", "devices_on_node", "numa_cpus", "expected"),
        [
            (180, 4, None, 45),
            (192, 4, None, 48),
            (256, 4, None, 48),
            (224, 8, None, 28),
            (128, 8, 64, 16),
            (128, 8, 12, 12),
            (2, 8, None, 1),
        ],
    )
    def test_optimizer_cpu_offload_auto_sizes_from_host_affinity_and_node_devices(
        self, avail_cpus: int, devices_on_node: int, numa_cpus: int | None, expected: int
    ) -> None:
        """CPU offload divides available host CPUs across the node's devices and clamps to [1, 48]."""
        assert (
            resolve_trainer_cpu_threads(
                trainer_cpu_threads=None,
                optimizer_cpu_offload=True,
                train_env_vars={},
                avail_cpus=avail_cpus,
                devices_on_node=devices_on_node,
                numa_cpus=numa_cpus,
                current_threads=1,
            )
            == expected
        )

    def test_explicit_trainer_cpu_threads_overrides_default_and_auto_sizing(self) -> None:
        """An explicit --trainer-cpu-threads value wins whether --optimizer-cpu-offload is enabled or not."""
        for offload in (False, True):
            assert (
                resolve_trainer_cpu_threads(
                    trainer_cpu_threads=12,
                    optimizer_cpu_offload=offload,
                    train_env_vars={},
                    avail_cpus=192,
                    devices_on_node=4,
                )
                == 12
            )

    @pytest.mark.parametrize("train_env_vars", [{"OMP_NUM_THREADS": "8"}, '{"OMP_NUM_THREADS": "8"}'])
    def test_user_omp_num_threads_in_train_env_vars_is_not_overridden_by_auto_sizing(
        self, train_env_vars: dict[str, str] | str
    ) -> None:
        """Explicit OMP_NUM_THREADS in --train-env-vars (dict or JSON string) suppresses auto-sizing."""
        assert (
            resolve_trainer_cpu_threads(
                trainer_cpu_threads=None,
                optimizer_cpu_offload=True,
                train_env_vars=train_env_vars,
                avail_cpus=192,
                devices_on_node=4,
            )
            is None
        )

    @pytest.mark.parametrize("train_env_vars", [{"OMP_NUM_THREADS": "32"}, '{"OMP_NUM_THREADS": "32"}'])
    def test_combining_trainer_cpu_threads_and_omp_num_threads_is_rejected(
        self, train_env_vars: dict[str, str] | str
    ) -> None:
        """Passing both --trainer-cpu-threads and OMP_NUM_THREADS in --train-env-vars fails loudly."""
        with pytest.raises(ValueError, match="Cannot set both --trainer-cpu-threads and OMP_NUM_THREADS"):
            resolve_trainer_cpu_threads(
                trainer_cpu_threads=8,
                optimizer_cpu_offload=True,
                train_env_vars=train_env_vars,
                avail_cpus=192,
                devices_on_node=4,
            )

    def test_single_worker_non_ray_pod_vs_ray_and_multi_rank_host(self) -> None:
        """Auto-sizing grows Ray 1-thread actors, shrinks oversubscribed multi-rank hosts, and does not lower non-Ray 1-worker pods."""
        # 1. Ray 1-worker actor starts at 1 thread -> grows to 48 on a 64-CPU host.
        assert (
            resolve_trainer_cpu_threads(
                trainer_cpu_threads=None,
                optimizer_cpu_offload=True,
                train_env_vars={},
                avail_cpus=64,
                devices_on_node=1,
                current_threads=1,
            )
            == 48
        )
        # 2. 8-rank 224-vCPU host starting at 48 threads/rank (oversubscribed) -> shrinks to 224 // 8 = 28.
        assert (
            resolve_trainer_cpu_threads(
                trainer_cpu_threads=None,
                optimizer_cpu_offload=True,
                train_env_vars={},
                avail_cpus=224,
                devices_on_node=8,
                current_threads=48,
            )
            == 28
        )
        # 3. Non-Ray single-worker Kubernetes pod with 64 host CPUs and torch already at 64 -> stays 64 (not lowered to 48).
        assert (
            resolve_trainer_cpu_threads(
                trainer_cpu_threads=None,
                optimizer_cpu_offload=True,
                train_env_vars={},
                avail_cpus=64,
                devices_on_node=1,
                current_threads=64,
            )
            is None
        )
        # 4. Single-worker pod whose torch pool exceeds its cgroup CPU quota (16) -> still clamps to 16.
        assert (
            resolve_trainer_cpu_threads(
                trainer_cpu_threads=None,
                optimizer_cpu_offload=True,
                train_env_vars={},
                avail_cpus=16,
                devices_on_node=1,
                current_threads=64,
            )
            == 16
        )


class TestTrainerCpuThreadsCliAndEnvVars:
    def test_trainer_config_exposes_num_gpus_per_node(self) -> None:
        """TrainRayActor divides host CPUs by args.num_gpus_per_node, which TrainerConfig must carry."""
        fields = TrainerConfig.model_fields
        assert "num_gpus_per_node" in fields
        assert "actor_num_gpus_per_node" not in fields

    def test_cli_parses_trainer_cpu_threads_and_propagates_to_trainer_config(self) -> None:
        """The CLI flag parses on both Megatron and FSDP backends and reaches the sliced TrainerConfig."""
        megatron_cfg = parse_megatron_test_config("--trainer-cpu-threads", "24")
        fsdp_cfg = parse_fsdp_test_config("--trainer-cpu-threads", "16")

        trainer_cfg = compute_trainer_config(megatron_cfg, megatron_cfg.raw_megatron.trainers[0])
        assert megatron_cfg.trainer_cpu_threads == 24
        assert trainer_cfg.trainer_cpu_threads == 24
        assert fsdp_cfg.trainer_cpu_threads == 16

    @pytest.mark.parametrize("bad_value", ["0", "-4"])
    def test_non_positive_trainer_cpu_threads_is_rejected(self, bad_value: str) -> None:
        """Zero or negative thread counts would break torch.set_num_threads at worker startup."""
        with pytest.raises(ValueError, match="--trainer-cpu-threads must be >= 1"):
            parse_fsdp_test_config("--trainer-cpu-threads", bad_value)

    def test_cli_rejects_trainer_cpu_threads_combined_with_omp_num_threads(self) -> None:
        """Combining --trainer-cpu-threads and OMP_NUM_THREADS in --train-env-vars is refused at validation."""
        with pytest.raises(ValueError, match="Cannot set both --trainer-cpu-threads and OMP_NUM_THREADS"):
            parse_fsdp_test_config(
                "--trainer-cpu-threads",
                "8",
                "--train-env-vars",
                '{"OMP_NUM_THREADS": "32"}',
            )

    def test_validate_and_parse_train_env_vars_handle_json_strings(self) -> None:
        """Passing train_env_vars as a JSON string still validates OMP_NUM_THREADS and rejects non-objects."""
        assert parse_train_env_vars('{"OMP_NUM_THREADS": "8"}') == {"OMP_NUM_THREADS": "8"}
        with pytest.raises(ValueError, match="Cannot set both --trainer-cpu-threads and OMP_NUM_THREADS"):
            validate_trainer_cpu_threads_args(
                SimpleNamespace(trainer_cpu_threads=8, train_env_vars='{"OMP_NUM_THREADS": "32"}')
            )
        with pytest.raises(ValueError, match="JSON object"):
            parse_train_env_vars('["not", "a", "mapping"]')

    def test_env_vars_omit_omp_num_threads_by_default(self) -> None:
        """Without --trainer-cpu-threads, driver-side env rendering does not inject a driver-sized OMP_NUM_THREADS."""
        spec, ctx = _spec_and_launch_ctx()
        assert "OMP_NUM_THREADS" not in spec.env_var(ctx)

    def test_env_vars_set_omp_num_threads_when_trainer_cpu_threads_is_set(self) -> None:
        """Explicit --trainer-cpu-threads also exports OMP_NUM_THREADS for OpenMP runtimes before worker import."""
        spec, ctx = _spec_and_launch_ctx(trainer_cpu_threads=20)
        assert spec.env_var(ctx)["OMP_NUM_THREADS"] == "20"

    def test_env_vars_reject_both_trainer_cpu_threads_and_omp_num_threads(self) -> None:
        """compute_trainer_env_vars also refuses conflicting --trainer-cpu-threads and OMP_NUM_THREADS."""
        spec, ctx = _spec_and_launch_ctx(trainer_cpu_threads=20, train_env_vars={"OMP_NUM_THREADS": "6"})
        with pytest.raises(ValueError, match="Cannot set both --trainer-cpu-threads and OMP_NUM_THREADS"):
            spec.env_var(ctx)


class TestTrainRayActorCpuThreadsInit:
    def test_init_common_leaves_threads_unchanged_without_cpu_offload(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Default non-offload trainer initialization never calls torch.set_num_threads."""
        args = make_trainer_config(
            train_backend="megatron",
            optimizer_cpu_offload=False,
            trainer_cpu_threads=None,
            train_env_vars={},
            num_gpus_per_node=8,
            distributed_backend="nccl",
            distributed_timeout_minutes=1,
            debug_deterministic_collective=False,
        )
        recorded = _patch_common_init(monkeypatch, world_size=8)
        monkeypatch.setattr(train_actor.os, "sched_getaffinity", lambda _pid: set(range(128)), raising=False)

        _make_actor()._init_common(args=args, role="actor")

        assert recorded == []

    @pytest.mark.parametrize(
        ("backend", "device_type", "distributed_backend"),
        [
            ("megatron", "cuda", "nccl"),
            ("fsdp", "cuda", "nccl"),
            ("torchtitan", "tpu", "tpu_dist"),
        ],
    )
    def test_init_common_auto_sizes_threads_across_all_backends_on_multi_node(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        backend: str,
        device_type: str,
        distributed_backend: str,
    ) -> None:
        """Multi-node CPU offload divides worker-host affinity by args.num_gpus_per_node, not global world_size."""
        extra = {"fsdp_cpu_backend": "gloo"} if backend in ("fsdp", "torchtitan") else {}
        args = make_trainer_config(
            train_backend=backend,
            optimizer_cpu_offload=True,
            trainer_cpu_threads=None,
            train_env_vars={},
            num_gpus_per_node=4,
            distributed_backend=distributed_backend,
            distributed_timeout_minutes=1,
            debug_deterministic_collective=False,
            **extra,
        )
        recorded = _patch_common_init(monkeypatch, rank=0, world_size=16, device_type=device_type)
        monkeypatch.setattr(train_actor.os, "sched_getaffinity", lambda _pid: set(range(180)), raising=False)

        with caplog.at_level(logging.INFO, logger=train_actor.__name__):
            _make_actor()._init_common(args=args, role="actor")

        assert recorded == [45]
        assert "Configured PyTorch intra-op CPU threads to 45" in caplog.text

    def test_init_common_actor_2x8_critic_2x4_never_exceeds_node_cpus(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Critic sharing actor's placement group divides by node devices (8), so 8 critic ranks on node 0 use <= 192 CPUs."""
        all_cfg = replace_config_values(
            parse_megatron_test_config(
                "--actor-num-nodes",
                "2",
                "--actor-num-gpus-per-node",
                "8",
                "--num-gpus-per-node",
                "8",
                "--advantage-estimator",
                "ppo",
                "--critic-num-nodes",
                "2",
                "--critic-num-gpus-per-node",
                "4",
            ),
            offload_train=False,
        )
        actor_spec, critic_spec = [TrainerSpec.create(cfg) for cfg in TrainerSpec.slice_configs(all_cfg)]
        assert actor_spec.args.num_gpus_per_node == 8
        assert critic_spec.args.num_gpus_per_node == 8

        host_cpus = 192
        monkeypatch.setattr(train_actor.os, "sched_getaffinity", lambda _pid: set(range(host_cpus)), raising=False)

        for role, spec, ranks_on_node0 in (("actor", actor_spec, 8), ("critic", critic_spec, 8)):
            args = make_trainer_config(
                train_backend="megatron",
                optimizer_cpu_offload=True,
                trainer_cpu_threads=None,
                train_env_vars={},
                num_gpus_per_node=spec.args.num_gpus_per_node,
                distributed_backend="nccl",
                distributed_timeout_minutes=1,
                debug_deterministic_collective=False,
            )
            recorded = _patch_common_init(monkeypatch, rank=0, world_size=ranks_on_node0)
            _make_actor()._init_common(args=args, role=role)
            assert recorded == [24]
            assert recorded[0] * ranks_on_node0 <= host_cpus

    def test_init_common_divides_by_ray_visible_num_gpus_per_node(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Auto-sizing divides host CPUs by Ray-visible --num-gpus-per-node (e.g. 192 // 8 = 24 when 8 devices are declared)."""
        args = make_trainer_config(
            train_backend="torchtitan",
            optimizer_cpu_offload=True,
            fsdp_cpu_backend="gloo",
            trainer_cpu_threads=None,
            train_env_vars={},
            num_gpus_per_node=8,
            distributed_backend="tpu_dist",
            distributed_timeout_minutes=1,
            debug_deterministic_collective=False,
        )
        recorded = _patch_common_init(monkeypatch, rank=0, world_size=4, device_type="tpu")
        monkeypatch.setattr(train_actor.os, "sched_getaffinity", lambda _pid: set(range(192)), raising=False)

        _make_actor()._init_common(args=args, role="actor")

        assert recorded == [24]
        assert (
            recorded[0] * 4 == 96
        )  # share scales per Ray-visible device; external engines outside Ray are not reserved for unless included in num_gpus_per_node or --trainer-cpu-threads

    def test_init_common_honours_cgroup_cpu_max_quota(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Inside a container with cpu.max=1600000 100000 (16 CPUs) on a 192-CPU host, auto-sizing uses min(192, 16)."""
        (tmp_path / "cpu.max").write_text("1600000 100000\n")
        args = make_trainer_config(
            train_backend="fsdp",
            optimizer_cpu_offload=True,
            fsdp_cpu_backend="gloo",
            trainer_cpu_threads=None,
            train_env_vars={},
            num_gpus_per_node=4,
            distributed_backend="nccl",
            distributed_timeout_minutes=1,
            debug_deterministic_collective=False,
        )
        recorded = _patch_common_init(monkeypatch, rank=0, world_size=4, cgroup_root=tmp_path)
        monkeypatch.setattr(train_actor.os, "sched_getaffinity", lambda _pid: set(range(192)), raising=False)

        _make_actor()._init_common(args=args, role="actor")

        assert recorded == [4]

    def test_init_common_samples_host_cpus_before_nvml_numa_pinning(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """On a 2-socket 128-CPU 8-GPU host, NVML pins each rank to 64 socket CPUs; auto-sizing still picks 128 // 8 = 16."""
        args = make_trainer_config(
            train_backend="megatron",
            optimizer_cpu_offload=True,
            trainer_cpu_threads=None,
            train_env_vars={},
            num_gpus_per_node=8,
            distributed_backend="nccl",
            distributed_timeout_minutes=1,
            debug_deterministic_collective=False,
        )
        recorded = _patch_common_init(monkeypatch, rank=1, world_size=8, device_type="cuda", nvml_numa_affinity=True)
        affinity = {"cpus": set(range(128))}
        cuda = _FakeCuda(visible_physical_gpus=list(range(8)))

        class _SocketPinningNvml(_FakeNvml):
            def nvmlDeviceSetCpuAffinity(self, handle: int) -> None:
                super().nvmlDeviceSetCpuAffinity(handle)
                affinity["cpus"] = set(range(64))

        monkeypatch.setenv("LOCAL_RANK", "1")
        monkeypatch.setitem(sys.modules, "pynvml", _SocketPinningNvml())
        monkeypatch.setattr(train_actor.torch.version, "hip", None)
        monkeypatch.setattr(train_actor.torch.cuda, "set_device", cuda.set_device)
        monkeypatch.setattr(train_actor.torch.cuda, "current_device", lambda: 1)
        monkeypatch.setattr(train_actor.torch.cuda, "get_device_properties", cuda.get_device_properties)
        monkeypatch.setattr(train_actor.os, "sched_getaffinity", lambda _pid: affinity["cpus"], raising=False)

        _make_actor()._init_common(args=args, role="actor")

        assert recorded == [16]

    def test_init_common_falls_back_to_cpu_count_without_sched_getaffinity(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Platforms without sched_getaffinity fall back cleanly to os.cpu_count()."""
        args = make_trainer_config(
            train_backend="fsdp",
            optimizer_cpu_offload=True,
            fsdp_cpu_backend="gloo",
            trainer_cpu_threads=None,
            train_env_vars={},
            num_gpus_per_node=4,
            distributed_backend="nccl",
            distributed_timeout_minutes=1,
            debug_deterministic_collective=False,
        )
        recorded = _patch_common_init(monkeypatch, rank=0, world_size=4)

        def _raise_os_error(_pid: int) -> set[int]:
            raise OSError("sched_getaffinity unsupported")

        monkeypatch.setattr(train_actor.os, "sched_getaffinity", _raise_os_error, raising=False)
        monkeypatch.setattr(train_actor.os, "cpu_count", lambda: 64)

        _make_actor()._init_common(args=args, role="actor")

        assert recorded == [16]

    def test_init_common_respects_user_omp_num_threads_in_train_env_vars(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Explicit OMP_NUM_THREADS in --train-env-vars suppresses worker auto-sizing."""
        args = make_trainer_config(
            train_backend="torchtitan",
            optimizer_cpu_offload=True,
            fsdp_cpu_backend="gloo",
            trainer_cpu_threads=None,
            train_env_vars={"OMP_NUM_THREADS": "6"},
            num_gpus_per_node=4,
            distributed_backend="tpu_dist",
            distributed_timeout_minutes=1,
            debug_deterministic_collective=False,
        )
        recorded = _patch_common_init(monkeypatch, rank=0, world_size=4, device_type="tpu")
        monkeypatch.setattr(train_actor.os, "sched_getaffinity", lambda _pid: set(range(192)), raising=False)

        _make_actor()._init_common(args=args, role="actor")

        assert recorded == []

    def test_init_common_does_not_lower_single_worker_non_ray_pod(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A single-worker non-Ray pod already running with 64 threads on 64 host CPUs is not lowered to 48."""
        args = make_trainer_config(
            train_backend="fsdp",
            optimizer_cpu_offload=True,
            fsdp_cpu_backend="gloo",
            trainer_cpu_threads=None,
            train_env_vars={},
            num_gpus_per_node=1,
            distributed_backend="nccl",
            distributed_timeout_minutes=1,
            debug_deterministic_collective=False,
        )
        recorded = _patch_common_init(monkeypatch, rank=0, world_size=1, current_threads=64)
        monkeypatch.setattr(train_actor.os, "sched_getaffinity", lambda _pid: set(range(64)), raising=False)

        _make_actor()._init_common(args=args, role="actor")

        assert recorded == []
