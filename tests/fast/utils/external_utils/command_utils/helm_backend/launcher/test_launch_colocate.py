import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pydantic
import pytest
import yaml
from tests.fast.utils.external_utils.command_utils.helm_backend.launcher.utils import (
    LauncherArgs,
    launcher_args_orchestrator_command,
)
from tests.fast.utils.workers.fake_specs import FakeCommandSpec, FakeServeSpec

from miles.ray.specs.inference import POOL_CATEGORY_INFERENCE_ENGINE
from miles.ray.specs.train import POOL_CATEGORY_TRAINER_ENGINE
from miles.utils.args.runtime_base import BaseLeafConfig
from miles.utils.external_utils.command_utils.base_backend import ExecuteTrainConfig, ExecuteTrainRequest
from miles.utils.external_utils.command_utils.helm_backend.launcher import command_wrapper, entrypoint
from miles.utils.external_utils.command_utils.helm_backend.launcher.command_wrapper import Helm
from miles.utils.external_utils.command_utils.helm_backend.launcher.values.misc import MooncakeInfo
from miles.utils.external_utils.command_utils.helm_backend.naming import ReleaseName
from miles.utils.external_utils.command_utils.helm_backend.orchestrator import state as orchestrator_state
from miles.utils.workers.types import DeployComponent, KubernetesColocateMode
from miles.utils.workers.worker_spec import DEFAULT_RPC_PORT_INFO, PortInfo, SchedulingSpec

RUN_ID = "260101-000000-000"
NAMESPACE = "myns"
RELEASE = ReleaseName(run_id=RUN_ID, deploy_component=DeployComponent.ALL, deploy_instance_id=None).serialize()


def _engine(
    *,
    num_cells: int,
    gpus_per_worker_slot: int,
    workers_per_cell: int,
    name: str = "inference-engine-0-0",
    gpu_offset: int = 0,
) -> FakeCommandSpec:
    return FakeCommandSpec(
        name=name,
        category=POOL_CATEGORY_INFERENCE_ENGINE,
        port_infos=[PortInfo(name="primary", static_port=8000)],
        env_vars=lambda ctx: {},
        fixed_scheduling=SchedulingSpec(
            num_cells=num_cells,
            num_workers_per_cell=workers_per_cell,
            num_gpus_per_worker=0.2,
            num_gpu_slots_per_worker=gpus_per_worker_slot,
            num_gpus_per_node=8,
            pg_slot_offset=gpu_offset,
        ),
        command=lambda ctx: "python -m sglang.launch_server",
    )


def _trainer(*, num_cells: int, workers_per_cell: int) -> FakeServeSpec:
    return FakeServeSpec(
        name="trainer-engine-actor",
        category=POOL_CATEGORY_TRAINER_ENGINE,
        port_infos=[PortInfo(name="master", static_port=9000, mode="master"), DEFAULT_RPC_PORT_INFO],
        env_vars=lambda ctx: {},
        fixed_scheduling=SchedulingSpec(
            num_cells=num_cells,
            num_workers_per_cell=workers_per_cell,
            num_gpus_per_worker=0.4,
            num_gpu_slots_per_worker=1,
            num_gpus_per_node=8,
        ),
        args=BaseLeafConfig(),
        worker_class="miles.backends.megatron_utils.actor.MegatronTrainRayActor",
    )


def _request() -> ExecuteTrainRequest:
    return ExecuteTrainRequest(
        train_args="",
        num_gpus_per_node=8,
        megatron_model_type=None,
        train_script="/repo/train.py",
        train_backend_fsdp=False,
        extra_env_vars={},
        megatron_path="/root/Megatron-LM",
        before_ray_job_submit=None,
        prepare_cmd={},
        extra_manifests=[],
    )


def _infra_file(sandbox: Path) -> str:
    values_file = sandbox / "infra.yaml"
    values_file.write_text(
        yaml.safe_dump(
            {
                "infra": {
                    "image": {"repository": "myregistry.example/miles", "tag": "v1"},
                    "volumes": [
                        {
                            "name": "cluster-storage",
                            "hostPath": {"path": f"{sandbox}/cluster-storage"},
                            "mounts": [{"mountPath": f"{sandbox}/cluster-storage"}],
                        }
                    ],
                    "paths": {"runsRoot": f"{sandbox}/cluster-storage/miles_data"},
                }
            }
        )
    )
    return str(values_file)


def _stub_helm(monkeypatch, *, failing_command: str | None = None) -> list[list[str]]:
    issued: list[list[str]] = []

    def fake_run(command: list[str], **kwargs: Any) -> Any:
        issued.append([str(part) for part in command])
        if "--dry-run" in command:
            return subprocess.CompletedProcess(args=command, returncode=0, stdout='{"manifest": ""}', stderr="")
        if failing_command is not None and failing_command in " ".join(str(part) for part in command):
            raise subprocess.CalledProcessError(returncode=1, cmd=command)
        return subprocess.CompletedProcess(args=command, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(command_wrapper, "run_process", fake_run)
    monkeypatch.setattr(Helm, "get_manifest", staticmethod(lambda release, namespace: None))
    return issued


def _launch(
    monkeypatch,
    sandbox: Path,
    *,
    colocate_mode: KubernetesColocateMode | None,
    specs: list[Any],
    failing_command: str | None = None,
):
    _stub_helm(monkeypatch, failing_command=failing_command)
    _stub_launch_inputs(monkeypatch, specs=specs, colocate_mode=colocate_mode)

    return entrypoint.execute_train(
        request=_request(),
        config=ExecuteTrainConfig(namespace=NAMESPACE, run_id=RUN_ID, helm_values=(_infra_file(sandbox),)),
    )


def _written_values(sandbox: Path) -> dict[str, Any]:
    written = sorted(
        (sandbox / "cluster-storage" / "miles_data" / "miles-runs" / RUN_ID / "values").glob("values-*.yaml")
    )
    assert len(written) == 1, written
    return yaml.safe_load(written[0].read_text())


def _stub_launch_inputs(monkeypatch, *, specs, colocate_mode: KubernetesColocateMode | None = None) -> None:
    monkeypatch.setattr(entrypoint, "compute_specs", lambda args: specs)
    monkeypatch.setattr(
        entrypoint,
        "parse_args",
        lambda *, trainer_pod_env: LauncherArgs(
            kubernetes_colocate_mode=colocate_mode.value if colocate_mode is not None else None
        ),
    )
    monkeypatch.setattr(MooncakeInfo, "plan_of_args", staticmethod(lambda args: None))
    monkeypatch.setattr(entrypoint, "_compute_orchestrator_command", launcher_args_orchestrator_command)
    monkeypatch.setattr(entrypoint, "_dump_args_for_trainer_pod", lambda args: {"seed": 1234})
    monkeypatch.setattr(entrypoint, "_follow_until_finished", lambda **kwargs: None)


class TestSamePodModeReachesTheValues:
    def test_a_colocated_run_hosts_its_engines_in_the_trainer_pods(self, monkeypatch, tmp_path):
        """The engines share the trainer's gpus, which Kubernetes gives to one pod, so they get no pods of their own."""
        specs = [
            _engine(num_cells=4, gpus_per_worker_slot=8, workers_per_cell=1),
            _trainer(num_cells=1, workers_per_cell=32),
        ]

        _launch(monkeypatch, tmp_path, colocate_mode=KubernetesColocateMode.SAME_POD, specs=specs)

        run = _written_values(tmp_path)["run"]
        (trainer,) = run["trainerEngines"]
        layout = json.loads(trainer["hostedLayout"])
        assert not run.get("inferenceEngines")
        assert "colocate" not in run
        assert (layout["gpus_per_trainer_pod"], layout["pods_per_trainer_cell"]) == (8, 4)
        assert [pool["pool_id"] for pool in layout["pools"]] == ["inference-engine-0-0"]
        assert trainer["command"][:3] == [sys.executable, "-m", "miles.utils.workers.serving.hosted_pod"]

    def test_a_disaggregated_colocated_run_hosts_every_pool_at_its_own_offset(self, monkeypatch, tmp_path):
        """Prefill and decode both sit on the trainer's gpus, and only their offsets say which pods."""
        specs = [
            _engine(num_cells=2, gpus_per_worker_slot=8, workers_per_cell=1, name="inference-engine-0-0"),
            _engine(
                num_cells=2,
                gpus_per_worker_slot=8,
                workers_per_cell=1,
                name="inference-engine-0-1",
                gpu_offset=16,
            ),
            _trainer(num_cells=1, workers_per_cell=32),
        ]

        _launch(monkeypatch, tmp_path, colocate_mode=KubernetesColocateMode.SAME_POD, specs=specs)

        (trainer,) = _written_values(tmp_path)["run"]["trainerEngines"]
        assert [(pool["pool_id"], pool["gpu_offset"]) for pool in json.loads(trainer["hostedLayout"])["pools"]] == [
            ("inference-engine-0-0", 0),
            ("inference-engine-0-1", 16),
        ]

    def test_a_plain_run_keeps_its_engines_in_pods_of_their_own(self, monkeypatch, tmp_path):
        """A disaggregated run's engines hold their own gpus, so nothing may fold them into the trainer."""
        specs = [
            _engine(num_cells=4, gpus_per_worker_slot=8, workers_per_cell=1),
            _trainer(num_cells=2, workers_per_cell=16),
        ]

        _launch(monkeypatch, tmp_path, colocate_mode=None, specs=specs)

        run = _written_values(tmp_path)["run"]
        assert [engine["name"] for engine in run["inferenceEngines"]] == ["inference-engine-0-0"]
        assert "hostedLayout" not in run["trainerEngines"][0]

    def test_an_unsupported_layout_stops_the_launch(self, monkeypatch, tmp_path):
        """Engines die with the trainer pods that host them, so a second trainer cell must fail before installing."""
        specs = [
            _engine(num_cells=2, gpus_per_worker_slot=8, workers_per_cell=1),
            _trainer(num_cells=2, workers_per_cell=8),
        ]

        with pytest.raises(AssertionError, match="one trainer cell"):
            _launch(monkeypatch, tmp_path, colocate_mode=KubernetesColocateMode.SAME_POD, specs=specs)


class TestPairingModeReachesTheValues:
    def test_a_paired_run_writes_the_colocate_section_and_hosts_no_engine(self, monkeypatch, tmp_path):
        """Everything colocate does hangs off this section, so a launcher that omits it disables the feature."""
        specs = [
            _engine(num_cells=4, gpus_per_worker_slot=8, workers_per_cell=1),
            _trainer(num_cells=2, workers_per_cell=16),
        ]

        _launch(monkeypatch, tmp_path, colocate_mode=KubernetesColocateMode.PAIRING, specs=specs)

        run = _written_values(tmp_path)["run"]
        colocate = run["colocate"]

        assert colocate["namespace"] == NAMESPACE
        assert colocate["release"] == RELEASE
        assert colocate["trainer_pool_id"] == "trainer-engine-actor"
        assert [pool["pool_id"] for pool in colocate["inference_pools"]] == ["inference-engine-0-0"]
        assert [engine["name"] for engine in run["inferenceEngines"]] == ["inference-engine-0-0"]
        assert "hostedLayout" not in run["trainerEngines"][0]

    def test_a_disaggregated_colocated_run_writes_every_pool_with_its_own_offset(self, monkeypatch, tmp_path):
        """Prefill and decode both sit on the trainer's gpus, and only their offsets say which nodes."""
        specs = [
            _engine(num_cells=2, gpus_per_worker_slot=8, workers_per_cell=1, name="inference-engine-0-0"),
            _engine(
                num_cells=2,
                gpus_per_worker_slot=8,
                workers_per_cell=1,
                name="inference-engine-0-1",
                gpu_offset=16,
            ),
            _trainer(num_cells=2, workers_per_cell=16),
        ]

        _launch(monkeypatch, tmp_path, colocate_mode=KubernetesColocateMode.PAIRING, specs=specs)

        pools = _written_values(tmp_path)["run"]["colocate"]["inference_pools"]

        assert [(pool["pool_id"], pool["layout"]["gpu_offset"]) for pool in pools] == [
            ("inference-engine-0-0", 0),
            ("inference-engine-0-1", 16),
        ]

    def test_a_plain_run_writes_no_colocate_section(self, monkeypatch, tmp_path):
        """A disaggregated run must not gain a pairing controller with pod write rights."""
        specs = [
            _engine(num_cells=4, gpus_per_worker_slot=8, workers_per_cell=1),
            _trainer(num_cells=2, workers_per_cell=16),
        ]

        _launch(monkeypatch, tmp_path, colocate_mode=None, specs=specs)

        assert "colocate" not in _written_values(tmp_path)["run"]

    def test_an_unsupported_layout_stops_the_launch(self, monkeypatch, tmp_path):
        """An engine cell wider than its trainer cell has no rank mapping, so it must fail before installing."""
        specs = [
            _engine(num_cells=1, gpus_per_worker_slot=8, workers_per_cell=4),
            _trainer(num_cells=1, workers_per_cell=8),
        ]

        with pytest.raises(pydantic.ValidationError, match="colocate"):
            _launch(monkeypatch, tmp_path, colocate_mode=KubernetesColocateMode.PAIRING, specs=specs)


class TestFailedUpgradeKeepsThePreviousVerdict:
    def test_a_refused_upgrade_leaves_the_old_exit_code_in_place(self, monkeypatch, tmp_path):
        """A launch writes no state of its own, so a relaunch that never installed cannot erase a verdict."""
        state_dir = tmp_path / "cluster-storage" / "miles_data" / "miles-runs" / RUN_ID / "state"
        state_file = state_dir / "orchestrator-260101-000000-000001.state"
        orchestrator_state.OrchestratorState(status=orchestrator_state.OrchestratorStatus.EXITED, exit_code=7).write(
            state_file
        )
        specs = [_trainer(num_cells=1, workers_per_cell=8)]

        with pytest.raises(subprocess.CalledProcessError):
            _launch(monkeypatch, tmp_path, colocate_mode=None, specs=specs, failing_command="helm upgrade")

        state = orchestrator_state.OrchestratorState.read(state_file)
        assert (state.status, state.exit_code) == (orchestrator_state.OrchestratorStatus.EXITED, 7)
