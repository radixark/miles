from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from tests.fast.utils.workers.fake_specs import FakeCommandSpec

from miles.backends.sglang_utils.sglang_scaling_config import SglangScalingConfig
from miles.utils.args.configs.scaling import ScalingConfig
from miles.utils.workers.connection_config import WorkerPodMetadata
from miles.utils.workers.env_vars import (
    CELL_INDEX_ENV_VAR,
    HOSTED_LAYOUT_ENV_VAR,
    POD_INDEX_ENV_VAR,
    POD_IP_ENV_VAR,
    SUBPROCESS_INDEX_ENV_VAR,
    WORKER_METADATA_ENV_VAR,
)
from miles.utils.workers.hosted_layout import HOSTED_PORT_BASE, HostedLayout, HostedPool
from miles.utils.workers.serving import hosted_pod
from miles.utils.workers.serving.hosted_pod import HostedPodConfig
from miles.utils.workers.worker_spec import PortInfo, SchedulingSpec, StaticMeta

PORT_INFOS = [PortInfo(name="primary", static_port=8000), PortInfo(name="dist_init", static_port=9000, mode="master")]
ENGINE_METADATA = WorkerPodMetadata(
    category="inference_engine",
    workers_per_pod=1,
    pods_per_cell=2,
    gpu_slots_per_worker=2,
    dynamic_pool=True,
    worker_class=None,
    port_infos=PORT_INFOS,
    static_meta=StaticMeta(),
)
TRAINER_METADATA = ENGINE_METADATA.model_copy(update={"category": "trainer_engine", "workers_per_pod": 2})
LAYOUT = HostedLayout(
    gpus_per_trainer_pod=2,
    pods_per_trainer_cell=4,
    pools=[
        HostedPool(
            pool_id="engine",
            num_cells=2,
            num_workers_per_cell=2,
            gpus_per_worker=2,
            gpu_offset=0,
            worker_metadata=ENGINE_METADATA,
        )
    ],
)
SCALING = ScalingConfig(sglang_scaling=SglangScalingConfig(groups={}))
CONFIG = HostedPodConfig(
    all_args={"seed": 1},
    pool_addrs={},
    env_of_pool={"engine": {"OMP_NUM_THREADS": "4", "FROM_SPEC": "default"}},
    prepare_script="echo prepare",
)


def _environ(*, pod_index: int) -> dict[str, str]:
    return {
        HOSTED_LAYOUT_ENV_VAR: LAYOUT.model_dump_json(),
        WORKER_METADATA_ENV_VAR: TRAINER_METADATA.model_dump_json(),
        POD_INDEX_ENV_VAR: str(pod_index),
        POD_IP_ENV_VAR: "10.0.0.7",
        "LWS_LEADER_ADDRESS": "trainer-0.trainer.rl",
    }


@pytest.fixture(autouse=True)
def engine_spec(monkeypatch) -> FakeCommandSpec:
    spec = FakeCommandSpec(
        name="engine",
        port_infos=PORT_INFOS,
        fixed_scheduling=SchedulingSpec(num_cells=2, num_workers_per_cell=2, num_gpus_per_worker=0.2),
        env_vars=lambda ctx: {"FROM_SPEC": f"cell-{ctx.cell_index}"},
        command=lambda ctx: (
            f"engine --node-rank {ctx.worker_in_cell_index} --base-gpu-id {ctx.local_gpu_ids[0]} "
            f"--port {ctx.self_addrs['primary'].port} --host {ctx.self_addrs['primary'].host} "
            f"--dist-init-addr {ctx.self_addrs['dist_init'].host}:{ctx.self_addrs['dist_init'].port} "
            f"--reachable-host {ctx.reachable_host}"
        ),
    )
    monkeypatch.setattr(hosted_pod, "AllConfig", SimpleNamespace(model_validate=lambda payload: payload))
    monkeypatch.setattr(hosted_pod, "ScalingConfig", SimpleNamespace(slice_from=lambda args: SCALING))
    monkeypatch.setattr(hosted_pod, "InferenceEngineSpec", SimpleNamespace(create=lambda args: [spec]))
    return spec


class TestEngineProcesses:
    def test_a_pod_builds_its_own_engine_workers_from_where_it_really_is(self):
        """Cell, rank, card, ports and addresses are only all known inside the pod, so the command is built there."""
        (process,) = hosted_pod._engine_processes(CONFIG, environ=_environ(pod_index=3))

        assert process.name == "engine/1/1"
        assert process.argv == [
            "engine",
            "--node-rank",
            "1",
            "--base-gpu-id",
            "0",
            "--port",
            str(HOSTED_PORT_BASE + 3 * 2),
            "--host",
            "0.0.0.0",
            "--dist-init-addr",
            f"trainer-0-2.trainer.rl:{HOSTED_PORT_BASE + 2 * 2 + 1}",
            "--reachable-host",
            "10.0.0.7",
        ]

    def test_an_engine_worker_reports_its_own_pool_not_the_trainers(self):
        """It inherits the trainer container's environment, whose identity would make it answer as the trainer."""
        (process,) = hosted_pod._engine_processes(CONFIG, environ=_environ(pod_index=0))

        assert json.loads(process.env[WORKER_METADATA_ENV_VAR]) == ENGINE_METADATA.model_dump(mode="json")
        assert (process.env[CELL_INDEX_ENV_VAR], process.env[POD_INDEX_ENV_VAR]) == ("0", "0")
        assert process.env["FROM_SPEC"] == "cell-0"
        assert process.env["OMP_NUM_THREADS"] == "4"

    def test_the_first_pod_of_a_cell_is_reached_by_the_cells_own_name(self):
        """LeaderWorkerSet names pod zero after the cell alone and every later pod with its index."""
        assert hosted_pod._host_of_trainer_pod(0, leader_address="trainer-0.trainer.rl") == "trainer-0.trainer.rl"
        assert hosted_pod._host_of_trainer_pod(2, leader_address="trainer-0.trainer.rl") == "trainer-0-2.trainer.rl"


class TestMain:
    def test_supervises_the_trainer_ranks_and_the_engines_after_the_prepare_script(self, monkeypatch):
        """One supervisor owns them all, so any of them exiting takes the pod down as a whole."""
        supervised = {}
        monkeypatch.setattr(hosted_pod, "supervise_processes", lambda **kwargs: supervised.update(kwargs) or 7)
        for name, value in _environ(pod_index=1).items():
            monkeypatch.setenv(name, value)

        exit_code = hosted_pod.main(["--config", CONFIG.model_dump_json(), "--", "python", "-m", "serve"])

        assert exit_code == 7
        assert supervised["prepare_script"] == "echo prepare"
        assert [(process.name, process.argv[:1]) for process in supervised["processes"]] == [
            ("trainer/0", ["python"]),
            ("trainer/1", ["python"]),
            ("engine/0/1", ["engine"]),
        ]
        assert [process.env.get(SUBPROCESS_INDEX_ENV_VAR) for process in supervised["processes"]] == ["0", "1", None]
