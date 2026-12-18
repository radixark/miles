import pytest

pytest.importorskip("monarch")

from miles.utils.misc import VISIBLE_DEVICES_ENV_VARS
from miles.utils.workers.monarch.runtime import MonarchWorkerRuntime, ProbedHost, _compute_env
from miles.utils.workers.worker_manager.runtime import GpuSlotRef, WorkerLaunchRequest


def _launch(*, env_vars: dict[str, str], gpu: bool, num_cpus: float = 1) -> WorkerLaunchRequest:
    return WorkerLaunchRequest(
        pool_id="actor",
        name="actor-0-0",
        actor_class=object,
        ctor_kwargs={},
        env_vars=env_vars,
        num_cpus=num_cpus,
        num_gpus=1 if gpu else 0,
        gpu_slots=GpuSlotRef(layout_name="actor", first_slot_index=0, num_slots=1) if gpu else None,
        pin_to_head=False,
    )


class TestTheRunEnvOfAWorker:
    def test_a_gpu_worker_keeps_the_gpus_of_its_host(self):
        """Its gpu_ids are physical ids, so a visibility mask set here would shift every one of them."""
        env = _compute_env(_launch(env_vars={"NCCL_DEBUG": "WARN"}, gpu=True), inherits_omp_num_threads=False)

        assert env["NCCL_DEBUG"] == "WARN"
        assert not set(VISIBLE_DEVICES_ENV_VARS) & set(env)

    def test_a_cpu_worker_still_sees_no_gpu(self):
        env = _compute_env(_launch(env_vars={}, gpu=False), inherits_omp_num_threads=False)

        assert env["CUDA_VISIBLE_DEVICES"] == ""


class TestOmpNumThreads:
    @pytest.mark.parametrize(("num_cpus", "omp_num_threads"), [(0.2, "1"), (1, "1"), (4.5, "4")])
    def test_a_worker_gets_rays_default(self, num_cpus: float, omp_num_threads: str):
        """Ray's: the whole cpus the worker asked for, at least one; without it, every torch process of a host
        takes all of the host's cores."""
        env = _compute_env(_launch(env_vars={}, gpu=True, num_cpus=num_cpus), inherits_omp_num_threads=False)

        assert env["OMP_NUM_THREADS"] == omp_num_threads

    def test_the_specs_own_value_wins(self):
        env = _compute_env(_launch(env_vars={"OMP_NUM_THREADS": "8"}, gpu=True), inherits_omp_num_threads=False)

        assert env["OMP_NUM_THREADS"] == "8"

    def test_a_value_the_worker_inherits_is_left_alone(self):
        """As Ray sets its default only where nothing has."""
        env = _compute_env(_launch(env_vars={}, gpu=True), inherits_omp_num_threads=True)

        assert "OMP_NUM_THREADS" not in env


class TestWhereAWorkerInheritsOmpNumThreads:
    def _runtime(self) -> MonarchWorkerRuntime:
        hosts = [
            ProbedHost(ip="10.0.0.0", gpu_ids=[0], inherits_omp_num_threads=False),
            ProbedHost(ip="10.0.0.1", gpu_ids=[0], inherits_omp_num_threads=True),
        ]
        return MonarchWorkerRuntime(
            head_host=None, worker_hosts=None, hosts=hosts, layout=None, manager=None, capability_factory=None
        )

    @pytest.mark.parametrize(("host_rank", "inherits"), [(0, False), (1, True)])
    def test_a_gpu_worker_inherits_what_its_host_reported(self, host_rank: int, inherits: bool):
        """A host's processes start in that host's environment, which can differ from the driver's, e.g. on the
        other nodes of a job."""
        launch = _launch(env_vars={}, gpu=True)

        assert self._runtime()._inherits_omp_num_threads(launch, host_rank=host_rank) is inherits

    @pytest.mark.parametrize("inherited", [False, True])
    def test_a_cpu_worker_inherits_what_the_driver_host_has(self, monkeypatch: pytest.MonkeyPatch, inherited: bool):
        """It starts on the head host, whose environment the manager inherits too."""
        if inherited:
            monkeypatch.setenv("OMP_NUM_THREADS", "8")
        else:
            monkeypatch.delenv("OMP_NUM_THREADS", raising=False)

        assert self._runtime()._inherits_omp_num_threads(_launch(env_vars={}, gpu=False), host_rank=0) is inherited
