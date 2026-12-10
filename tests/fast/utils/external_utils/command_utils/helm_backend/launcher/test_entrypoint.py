import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml
from tests.fast.utils.external_utils.command_utils.fake_launch_guard import RecordingLaunchGuard
from tests.fast.utils.external_utils.command_utils.helm_backend.launcher.utils import (
    LauncherArgs,
    launcher_args_orchestrator_command,
)

from miles.utils.external_utils.command_utils.base_backend import ExecuteTrainConfig, ExecuteTrainRequest
from miles.utils.external_utils.command_utils.helm_backend.launcher import command_wrapper, entrypoint
from miles.utils.external_utils.command_utils.helm_backend.launcher.command_wrapper import Helm
from miles.utils.external_utils.command_utils.helm_backend.launcher.values.misc import MooncakeInfo, MooncakePlan
from miles.utils.workers.connection_config import StaticConnConfig
from miles.utils.workers.serving.utils import parse_orchestrator_argv


def _infra_file(tmp_path: Path, name: str, values: dict[str, Any]) -> str:
    path = tmp_path / name
    path.write_text(yaml.safe_dump(values))
    return str(path)


def _stub_launch_inputs(monkeypatch, *, specs, colocate: bool = False) -> None:
    monkeypatch.setattr(entrypoint, "compute_specs", lambda args: specs)
    monkeypatch.setattr(
        entrypoint,
        "parse_args",
        lambda: LauncherArgs(colocate=colocate),
    )
    monkeypatch.setattr(MooncakeInfo, "plan_of_args", staticmethod(lambda args: None))
    monkeypatch.setattr(entrypoint, "_compute_orchestrator_command", launcher_args_orchestrator_command)
    monkeypatch.setattr(entrypoint, "_follow_until_finished", lambda **kwargs: None)


class TestWriteHelmValues:
    def test_orders_the_keys_so_a_relaunch_produces_the_same_file(self, tmp_path):
        """The file is compared against what helm already holds, and dict order is not part of the values."""
        path = tmp_path / "values.yaml"

        entrypoint._write_helm_values(path, {"run": {"id": "x", "inferenceEngines": [], "commandJob": False}})

        dumped = path.read_text()
        assert dumped.index("commandJob") < dumped.index("id") < dumped.index("inferenceEngines")

    def test_round_trips_through_yaml(self, tmp_path):
        """helm reads this file back, so anything yaml cannot express would be silently lost."""
        values = {"run": {"id": "260101-000000-000", "inferenceEngines": [{"name": "e", "replicas": 2}]}}
        path = tmp_path / "values.yaml"

        entrypoint._write_helm_values(path, values)

        assert yaml.safe_load(path.read_text()) == values

    def test_writes_a_block_style_document(self, tmp_path):
        """A run's values are read by humans diagnosing a launch, and inline flow style is unreadable."""
        path = tmp_path / "values.yaml"

        entrypoint._write_helm_values(path, {"run": {"orchestrator": {"command": ["python", "train.py"]}}})

        assert "{" not in path.read_text()

    def test_creates_the_run_directory_it_writes_into(self, tmp_path):
        """The launcher writes here before anything else has created the run's directory."""
        path = tmp_path / "miles-runs" / "260101-000000-000" / "values.yaml"

        entrypoint._write_helm_values(path, {"run": {"id": "260101-000000-000"}})

        assert yaml.safe_load(path.read_text()) == {"run": {"id": "260101-000000-000"}}


def _request(namespace: str, run_id: str) -> ExecuteTrainRequest:
    return ExecuteTrainRequest(
        train_args="--rollout-num-gpus 8",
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


class TestWandbRunIdReachesEveryPod:
    def test_a_wandb_run_gets_one_preallocated_id_every_pod_is_told(self, monkeypatch):
        """A pod that parses no run id joins no run, and the first metric it reports kills it mid-run."""
        monkeypatch.setattr(entrypoint, "_generate_wandb_run_id", lambda: "preallocated0")

        argv, args = _compute_train_argv(monkeypatch, "--use-wandb")

        assert args.wandb_run_id == "preallocated0"
        assert _orchestrator_payload_args(args)["wandb_run_id"] == "preallocated0"
        assert "--wandb-run-id" not in argv

    def test_a_run_that_names_its_own_id_keeps_it(self, monkeypatch):
        """Resuming a run means joining the id the operator named, not the one this launch would mint."""
        monkeypatch.setattr(entrypoint, "_generate_wandb_run_id", lambda: "preallocated0")

        argv, args = _compute_train_argv(monkeypatch, "--use-wandb --wandb-run-id chosen0")

        assert args.wandb_run_id == "chosen0"
        assert _orchestrator_payload_args(args)["wandb_run_id"] == "chosen0"
        assert argv.count("--wandb-run-id") == 1

    def test_a_relaunch_joins_the_id_the_installed_run_carries(self, monkeypatch):
        """A new id on an unchanged relaunch changes every payload, and the manifest diff refuses the upgrade."""
        monkeypatch.setattr(entrypoint, "_generate_wandb_run_id", lambda: "preallocated0")

        _, args = _compute_train_argv(
            monkeypatch, "--use-wandb", installed_payload={"args": {"wandb_run_id": "installed0"}}
        )

        assert args.wandb_run_id == "installed0"

    def test_a_run_without_wandb_is_told_no_run_id(self, monkeypatch):
        """Minting an id for a run that tracks nothing would make every pod resume a run nobody created."""
        monkeypatch.setattr(entrypoint, "_generate_wandb_run_id", lambda: "preallocated0")

        argv, args = _compute_train_argv(monkeypatch, "")

        assert args.wandb_run_id is None
        assert _orchestrator_payload_args(args)["wandb_run_id"] is None
        assert "--wandb-run-id" not in argv


class TestTheMooncakeMasterReachesEveryPayload:
    def test_the_parsed_args_carry_the_in_cluster_master(self, monkeypatch):
        """Every pod payload is sliced from these args, so a launcher-side address left here is what pods dial."""
        plan = MooncakePlan(
            init_kwargs={"master_server_address": "127.0.0.1:50051", "local_hostname": "x"}, port=50051
        )

        argv, args = _compute_train_argv(monkeypatch, "", mooncake_plan=plan)

        expected = MooncakeInfo.cluster_init_kwargs(plan, host=MooncakeInfo.master_service_host("r", "rl"))
        assert args.mooncake_store_init_kwargs == expected
        assert _orchestrator_payload_args(args)["mooncake_store_init_kwargs"] == expected
        assert "--mooncake-store-init-kwargs" not in argv


class TestTheRunsNodeIsTheCallsGpuCount:
    def test_a_launch_that_names_no_node_size_takes_the_calls(self, monkeypatch):
        """A 2-GPU test passes 2 to execute_train alone; the run would otherwise size an 8-GPU node."""
        _, args = _compute_train_argv(monkeypatch, "", num_gpus_per_node=2)

        assert args.num_gpus_per_node == 2

    def test_a_launch_that_names_one_keeps_it(self, monkeypatch):
        _, args = _compute_train_argv(monkeypatch, "--num-gpus-per-node 4", num_gpus_per_node=2)

        assert args.num_gpus_per_node == 4


def _compute_train_argv(
    monkeypatch: pytest.MonkeyPatch,
    train_args: str,
    *,
    installed_payload: dict[str, Any] | None = None,
    mooncake_plan: MooncakePlan | None = None,
    num_gpus_per_node: int = 8,
) -> tuple[list[str], Any]:
    monkeypatch.setattr(entrypoint, "_compute_mooncake_plan", lambda args: mooncake_plan)
    request = ExecuteTrainRequest(
        train_args=f"--train-backend fsdp --rollout-batch-size 8 --num-rollout 1 --rollout-num-gpus 8 {train_args}",
        num_gpus_per_node=num_gpus_per_node,
        megatron_model_type=None,
        train_script="/repo/train.py",
        train_backend_fsdp=False,
        extra_env_vars={},
        megatron_path="/root/Megatron-LM",
        before_ray_job_submit=None,
        prepare_cmd={},
        extra_manifests=[],
    )
    return entrypoint._compute_train_argv(
        request,
        run_uuid="0123456789abcdef",
        installed_payload=installed_payload,
        release="r",
        namespace="rl",
        env={},
    )


def _orchestrator_payload_args(args: Any) -> dict[str, Any]:
    command = entrypoint._compute_orchestrator_command(
        "/repo/train.py", args=args, static_connections=StaticConnConfig()
    )
    return parse_orchestrator_argv(command).args


def _record_launch(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, ci_runner: str) -> list[list[str]]:
    commands: list[list[str]] = []

    def fake_run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        argv = [str(part) for part in command]
        commands.append(argv)
        rendered = '{"manifest": ""}' if "--dry-run" in argv else ""
        return subprocess.CompletedProcess(args=command, returncode=0, stdout=rendered, stderr="")

    monkeypatch.setattr(command_wrapper, "run_process", fake_run)
    monkeypatch.setattr(Helm, "get_manifest", lambda release, namespace: None)
    infra = _infra_file(
        tmp_path,
        "infra.yaml",
        {
            "infra": {
                "volumes": [
                    {
                        "name": "cluster-storage",
                        "hostPath": {"path": str(tmp_path / "cluster-storage")},
                        "mounts": [{"mountPath": str(tmp_path / "cluster-storage")}],
                    }
                ],
                "paths": {"runsRoot": str(tmp_path / "cluster-storage")},
            }
        },
    )

    _stub_launch_inputs(monkeypatch, specs=[])

    entrypoint.execute_train(
        request=_request(namespace="rl", run_id="260101-000000-000"),
        config=ExecuteTrainConfig(
            namespace="rl", run_id="260101-000000-000", helm_values=(infra,), ci_runner=ci_runner
        ),
    )
    return [command for command in commands if command[0] == "helm"]


class TestCiRunCleanup:
    def test_removes_the_leftover_ci_releases_before_installing_this_one(self, monkeypatch, tmp_path):
        """A runner reuses one namespace, and installing first means the cleanup could uninstall the new run."""
        commands = _record_launch(monkeypatch, tmp_path, ci_runner="runner-a")
        verbs = [command[1] for command in commands]

        assert "list" in verbs
        assert verbs.index("list") < verbs.index("upgrade")

    def test_asks_only_for_the_ci_releases_of_this_namespace(self, monkeypatch, tmp_path):
        """The same namespace holds human runs, and a broader listing would uninstall someone's experiment."""
        listing = [
            command for command in _record_launch(monkeypatch, tmp_path, ci_runner="runner-a") if command[1] == "list"
        ]

        assert listing[0][:2] == ["helm", "list"]
        assert listing[0][listing[0].index("--namespace") + 1] == "rl"

    def test_a_normal_launch_cleans_up_nothing(self, monkeypatch, tmp_path):
        """Outside CI the neighbouring releases are other people's runs, and none of them is ours to delete."""
        verbs = [command[1] for command in _record_launch(monkeypatch, tmp_path, ci_runner="")]

        assert "list" not in verbs
        assert "uninstall" not in verbs

    def test_labels_the_release_it_installs_so_the_next_run_can_find_it(self, monkeypatch, tmp_path):
        """The cleanup selects on this label, and an unlabelled CI release is one nothing will ever remove."""
        commands = _record_launch(monkeypatch, tmp_path, ci_runner="runner-a")
        installed = [command for command in commands if command[1] == "upgrade" and "--dry-run" not in command]

        assert installed[0][installed[0].index("--labels") + 1] == f"{command_wrapper.CI_LABEL}=runner-a"


class _FakeObservability:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs

    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc_info: Any) -> bool:
        return False


def _follow(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, outcome: Any, diagnosed: list[str]) -> None:
    monkeypatch.setattr(entrypoint, "with_observability", _FakeObservability)
    monkeypatch.setattr(entrypoint, "farewell", lambda **kwargs: "farewell hint")
    monkeypatch.setattr(entrypoint, "_collect_diagnosis", lambda **kwargs: diagnosed.append(kwargs["release"]))

    def wait_for_run(**kwargs: Any) -> Any:
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    monkeypatch.setattr(entrypoint, "wait_for_run", wait_for_run)
    entrypoint._follow_until_finished(release="r", namespace="rl", state_file=tmp_path / "state.json")


class TestFollowUntilFinished:
    def test_prints_the_farewell_hint_when_ctrl_c_ends_the_watch(self, monkeypatch, tmp_path, caplog):
        """The message above the watch tells the user ctrl+c is for exactly this, and the hint went missing."""
        diagnosed: list[str] = []

        with caplog.at_level("INFO", logger=entrypoint.__name__):
            with pytest.raises(KeyboardInterrupt):
                _follow(monkeypatch, tmp_path, outcome=KeyboardInterrupt(), diagnosed=diagnosed)

        assert "farewell hint" in caplog.text

    def test_diagnoses_nothing_when_the_user_stopped_watching(self, monkeypatch, tmp_path):
        """Ctrl+c stops the watch, not the run, so there is no failure to collect evidence about."""
        diagnosed: list[str] = []

        with pytest.raises(KeyboardInterrupt):
            _follow(monkeypatch, tmp_path, outcome=KeyboardInterrupt(), diagnosed=diagnosed)

        assert diagnosed == []

    def test_prints_the_farewell_hint_after_a_run_that_finished(self, monkeypatch, tmp_path, caplog):
        """A finished run is still installed and still reconnectable, so its user needs the same commands."""
        diagnosed: list[str] = []

        with caplog.at_level("INFO", logger=entrypoint.__name__):
            _follow(monkeypatch, tmp_path, outcome=SimpleNamespace(exit_code=0), diagnosed=diagnosed)

        assert "farewell hint" in caplog.text
        assert diagnosed == []

    def test_prints_the_farewell_hint_after_a_run_that_failed(self, monkeypatch, tmp_path, caplog):
        """The failed run is what a user most needs the cleanup and reconnect commands for."""
        diagnosed: list[str] = []

        with caplog.at_level("INFO", logger=entrypoint.__name__):
            with pytest.raises(entrypoint.RunExitedError) as failure:
                _follow(monkeypatch, tmp_path, outcome=SimpleNamespace(exit_code=3), diagnosed=diagnosed)

        assert "farewell hint" in caplog.text
        assert failure.value.code == 3

    def test_still_collects_a_diagnosis_of_a_run_that_failed(self, monkeypatch, tmp_path):
        """Printing the hint from a finally block must not cost the evidence the failure is diagnosed from."""
        diagnosed: list[str] = []

        with pytest.raises(entrypoint.RunExitedError):
            _follow(monkeypatch, tmp_path, outcome=SimpleNamespace(exit_code=3), diagnosed=diagnosed)

        assert diagnosed == ["r"]


class TestTheLaunchRecordThePodsAreTold:
    def test_refuses_a_record_path_a_run_set_through_its_worker_environment(self, monkeypatch):
        """The serving entrypoint execs into this environment over the chart's value, so it wins."""
        with pytest.raises(AssertionError):
            _compute_train_argv(
                monkeypatch, f'--train-env-vars \'{{"{entrypoint.LAUNCHER_REPORT_ENV_VAR}": "/w/mine.json"}}\''
            )

    def test_leaves_an_ordinary_worker_environment_alone(self, monkeypatch):
        """--train-env-vars is how a run passes allocator settings, and none of that is a launch record."""
        _, args = _compute_train_argv(monkeypatch, '--train-env-vars \'{"PYTORCH_CUDA_ALLOC_CONF": "a:b"}\'')

        assert args.train_env_vars == {"PYTORCH_CUDA_ALLOC_CONF": "a:b"}

    def test_a_run_that_names_no_worker_environment_is_launched(self, monkeypatch):
        """Almost every launch names none, and the check may not stand in the way of those."""
        pod_argv, _ = _compute_train_argv(monkeypatch, "")

        assert "--train-env-vars" not in pod_argv


def _defuse(monkeypatch: pytest.MonkeyPatch, *, superseded_state_file: Path | None, state_file: Path) -> list[str]:
    deleted: list[str] = []
    monkeypatch.setattr(entrypoint.Kubectl, "delete_job", staticmethod(lambda name, **kwargs: deleted.append(name)))

    entrypoint._defuse_previous_generation(
        "r", namespace="rl", superseded_state_file=superseded_state_file, state_file=state_file
    )
    return deleted


class TestDefusingThePreviousGeneration:
    def test_marks_the_state_file_this_launch_supersedes(self, monkeypatch, tmp_path):
        """The orchestrator it replaces goes on to publish its verdict and re-create the uninstall job."""
        superseded = tmp_path / "state" / "orchestrator-old.state"
        state_file = tmp_path / "state" / "orchestrator-new.state"

        _defuse(monkeypatch, superseded_state_file=superseded, state_file=state_file)

        assert entrypoint.RunFiles.superseded_marker(state_file=superseded).read_text() == f"{state_file}\n"

    def test_writes_the_marker_before_it_defuses_the_job(self, monkeypatch, tmp_path):
        """Between the two the old orchestrator may wake up, and only the marker stops it then."""
        superseded = tmp_path / "state" / "orchestrator-old.state"
        marked: list[bool] = []
        monkeypatch.setattr(
            entrypoint.Kubectl,
            "delete_job",
            staticmethod(
                lambda name, **kwargs: marked.append(
                    entrypoint.RunFiles.superseded_marker(state_file=superseded).exists()
                )
            ),
        )

        entrypoint._defuse_previous_generation(
            "r", namespace="rl", superseded_state_file=superseded, state_file=tmp_path / "new.state"
        )

        assert marked == [True]

    def test_a_launch_that_supersedes_nobody_marks_nothing(self, monkeypatch, tmp_path):
        """A first install has no previous generation, and a marker with no owner would defuse a live run."""
        _defuse(monkeypatch, superseded_state_file=None, state_file=tmp_path / "state" / "orchestrator-new.state")

        assert list(tmp_path.glob("**/*.superseded")) == []

    def test_the_pending_uninstall_job_is_deleted_either_way(self, monkeypatch, tmp_path):
        """The job would uninstall the release this launch installs, marker or no marker."""
        deleted = _defuse(monkeypatch, superseded_state_file=None, state_file=tmp_path / "new.state")

        assert deleted == [entrypoint.RunNames.uninstall_job(release="r")]


class TestDefusingThroughAGuard:
    def test_the_uninstall_job_is_deleted_through_the_guard_and_never_directly(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """A direct kubectl delete would bypass the guard that checks the job still belongs to the observed run."""
        monkeypatch.setattr(
            entrypoint.Kubectl,
            "delete_job",
            staticmethod(lambda name, **kwargs: pytest.fail("the uninstall job was deleted around the guard")),
        )
        guard = RecordingLaunchGuard()

        entrypoint._defuse_previous_generation(
            "r", namespace="rl", superseded_state_file=None, state_file=tmp_path / "new.state", guard=guard
        )

        assert guard.calls == [
            (
                "delete_uninstall_job",
                {"name": entrypoint.RunNames.uninstall_job(release="r"), "namespace": "rl", "check": True},
            )
        ]

    def test_the_marker_is_already_written_when_the_guard_is_asked_to_delete(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """The guard stands where the old delete stood, so the old orchestrator is defused before it runs."""
        superseded = tmp_path / "state" / "orchestrator-old.state"
        marked: list[bool] = []

        class _MarkerProbe(RecordingLaunchGuard):
            def delete_uninstall_job(self, name: str, *, namespace: str, check: bool = False) -> None:
                marked.append(entrypoint.RunFiles.superseded_marker(state_file=superseded).exists())

        entrypoint._defuse_previous_generation(
            "r",
            namespace="rl",
            superseded_state_file=superseded,
            state_file=tmp_path / "new.state",
            guard=_MarkerProbe(),
        )

        assert marked == [True]
