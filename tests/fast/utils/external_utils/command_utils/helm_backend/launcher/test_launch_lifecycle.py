import json
import subprocess
from pathlib import Path
from typing import NamedTuple

import pytest
import yaml
from tests.fast.charts.utils import REPO_ROOT
from tests.fast.utils.external_utils.command_utils.fake_launch_guard import GuardRefusedError, RecordingLaunchGuard
from tests.fast.utils.external_utils.command_utils.helm_backend.launcher.utils import (
    LauncherArgs,
    launcher_args_orchestrator_command,
)

from miles.utils.external_utils.command_utils.base_backend import ExecuteTrainConfig, ExecuteTrainRequest
from miles.utils.external_utils.command_utils.helm_backend.launcher import command_wrapper, entrypoint
from miles.utils.external_utils.command_utils.helm_backend.launcher.command_wrapper import Helm, Kubectl
from miles.utils.external_utils.command_utils.helm_backend.launcher.manifest_types import (
    RESTART_AT_ANNOTATION,
    Manifest,
)
from miles.utils.external_utils.command_utils.helm_backend.launcher.observability import cluster_info, log_follower
from miles.utils.external_utils.command_utils.helm_backend.launcher.values.misc import MooncakeInfo
from miles.utils.external_utils.command_utils.helm_backend.naming import (
    ORCHESTRATOR_COMPONENT,
    ReleaseName,
    RunFiles,
    _orchestrator_state_path,
)
from miles.utils.external_utils.command_utils.helm_backend.orchestrator import observer
from miles.utils.external_utils.command_utils.helm_backend.orchestrator.observer import ObservedPod
from miles.utils.external_utils.command_utils.helm_backend.orchestrator.state import (
    STATE_FILE_FLAG,
    OrchestratorState,
    OrchestratorStatus,
)
from miles.utils.workers.argv_utils import ORCHESTRATOR_CONFIG_FLAG
from miles.utils.workers.k8s_types import ContainerState, ContainerStatus, Pod, PodMetadata, PodStatus
from miles.utils.workers.types import DeployComponent
from miles.utils.workers.worker_provider.kubernetes.helm.naming import component_name


def _write(path: Path, status: OrchestratorStatus, exit_code: int | None = None) -> None:
    OrchestratorState(status=status, exit_code=exit_code).write(path)


def _stub_launch_inputs(
    monkeypatch, *, specs, colocate_mode: str | None = None, deploy_component: str = "all"
) -> list[dict]:
    followed: list[dict] = []
    monkeypatch.setattr(entrypoint, "compute_specs", lambda args: specs)
    monkeypatch.setattr(
        entrypoint,
        "parse_args",
        lambda *, trainer_pod_env: LauncherArgs(
            kubernetes_colocate_mode=colocate_mode, deploy_component=deploy_component
        ),
    )
    monkeypatch.setattr(MooncakeInfo, "plan_of_args", staticmethod(lambda args: None))
    monkeypatch.setattr(entrypoint, "_compute_orchestrator_command", launcher_args_orchestrator_command)
    monkeypatch.setattr(entrypoint, "_follow_until_finished", lambda **kwargs: followed.append(kwargs))
    return followed


class TestPerLaunchExitFile:
    def test_every_launch_token_names_a_file_of_its_own(self):
        """A relaunch that reused the path could read the last words of the wrapper it just replaced."""
        first = RunFiles.new_state_file(run_directory="/runs/abc")
        second = RunFiles.new_state_file(run_directory="/runs/abc")

        assert first != second
        assert first.parent == second.parent == Path("/runs/abc/state")

    def test_the_verdict_of_another_launch_is_never_read(self, tmp_path):
        """The wrapper of the run being replaced writes its own file, which this launcher must not consult."""
        mine = _orchestrator_state_path(tmp_path, "a")
        theirs = _orchestrator_state_path(tmp_path, "b")
        _write(theirs, OrchestratorStatus.EXITED, exit_code=7)

        assert (
            observer._compute_run_outcome(
                state=OrchestratorState.read(mine),
                observed=ObservedPod(phase="Running"),
                missing_polls=0,
                dead_polls=0,
                failing_polls=0,
            )
            is None
        )

    def test_a_verdict_written_before_the_launcher_looked_is_returned_at_once(self, tmp_path):
        """Relaunching a finished run attaches to it, and its exit code is already sitting in the file."""
        state_file = _orchestrator_state_path(tmp_path, "a")
        _write(state_file, OrchestratorStatus.EXITED, exit_code=4)

        outcome = observer._compute_run_outcome(
            state=OrchestratorState.read(state_file),
            observed=ObservedPod(phase="Running"),
            missing_polls=0,
            dead_polls=0,
            failing_polls=0,
        )

        assert outcome.exit_code == 4


class TestBackgroundLogOrdering:
    def test_the_watcher_runs_while_the_logs_stream(self, monkeypatch, tmp_path):
        """kubectl logs --follow never returns on a keep-alive pod, so a serial launcher would never poll."""
        state_file = tmp_path / "orchestrator.state"
        _write(state_file, OrchestratorStatus.EXITED, exit_code=3)
        started: list[str] = []

        class FakeProcess:
            def __init__(self) -> None:
                self.terminated = False
                self.stdout = iter(())

            def wait(self, timeout: float | None = None) -> int:
                return 0

            def poll(self) -> int | None:
                return 0 if self.terminated else None

            def terminate(self) -> None:
                self.terminated = True

            def kill(self) -> None:
                self.terminated = True

        process = FakeProcess()

        def fake_popen(command, *args, **kwargs):
            started.append(command[0])
            return process

        pods = [_pod()]
        monkeypatch.setattr(subprocess, "Popen", fake_popen)
        monkeypatch.setattr(cluster_info, "selected_pods", lambda namespace, selector: pods)
        monkeypatch.setattr(log_follower, "selected_pods", lambda namespace, selector: pods)
        monkeypatch.setattr(cluster_info, "pod_events", lambda *, namespace, pods: [])
        monkeypatch.setattr(entrypoint, "observed_pod", lambda namespace, workload: ObservedPod(phase="Running"))
        monkeypatch.setattr(entrypoint, "_active_state_file", lambda *, release, namespace: state_file)
        with pytest.raises(entrypoint.RunExitedError) as raised:
            entrypoint._follow_until_finished(release="myrun", namespace="myns", state_file=state_file)

        assert raised.value.exit_code == 3
        assert started and set(started) == {"kubectl"}


def _pod() -> Pod:
    container = ContainerStatus(
        name="orchestrator", container_id="docker://a", restart_count=0, state=ContainerState(running={})
    )
    return Pod(
        metadata=PodMetadata(name="p", uid="p-uid"),
        status=PodStatus(phase="Running", container_statuses=[container]),
    )


class _Recorded(NamedTuple):
    kubectl: list[list[str]]
    upgraded: list[str]


class TestAutoUninstallValues:
    def test_the_launcher_leaves_the_self_uninstall_decision_to_the_chart(self, monkeypatch, tmp_path):
        """The chart default arms it and a user values file may override it, so the launcher writes nothing."""
        recorded = _Recorded(kubectl=[], upgraded=[])

        _launch(monkeypatch, tmp_path, recorded, installed=False)

        assert "autoUninstall" not in _written_values(tmp_path)["run"]


class TestADeploymentWithoutTheOrchestrationScript:
    def test_installs_a_release_of_its_own_so_the_parts_of_a_run_never_replace_each_other(self, monkeypatch, tmp_path):
        """Both launches carry the same run id, and one release name would make the second uninstall the first."""
        recorded = _Recorded(kubectl=[], upgraded=[])

        _launch(monkeypatch, tmp_path, recorded, installed=False, deploy_component="trainer")

        assert recorded.upgraded == [_TRAINER_RELEASE]

    def test_installs_no_orchestrator_and_waits_for_no_verdict(self, monkeypatch, tmp_path):
        """It carries no training to finish, so a launcher waiting for an exit file would hang forever."""
        recorded = _Recorded(kubectl=[], upgraded=[])

        followed = _launch(monkeypatch, tmp_path, recorded, installed=False, deploy_component="trainer")

        built = _written_values(tmp_path)["run"]
        assert followed == []
        assert built["orchestrator"] == {"command": []}
        assert "stateFile" not in built
        assert built["autoUninstall"] == {"enabled": False}


class TestDefusingAPendingUninstall:
    def test_a_first_install_deletes_a_job_an_earlier_run_of_this_id_left_behind(self, monkeypatch, tmp_path):
        """A relaunch of a run id whose uninstall is still sleeping would be uninstalled by that job."""
        recorded = _Recorded(kubectl=[], upgraded=[])

        _launch(monkeypatch, tmp_path, recorded, installed=False)

        assert _DELETE_UNINSTALL_JOB in recorded.kubectl
        assert recorded.upgraded == [_RELEASE]

    def test_a_relaunch_that_would_change_more_than_the_size_installs_nothing(self, monkeypatch, tmp_path):
        """A refused launch must leave the running one alone, including the job that would uninstall it."""
        recorded = _Recorded(kubectl=[], upgraded=[])

        with pytest.raises(SystemExit, match="more than its size"):
            _launch(monkeypatch, tmp_path, recorded, installed=True, proposed_differs=True)

        assert recorded.upgraded == []
        assert recorded.kubectl == []

    def test_attaching_to_the_orchestrator_already_installed_leaves_the_job_alone(self, monkeypatch, tmp_path):
        """No wrapper restarts here, so a deleted job is never recreated and the release would leak forever."""
        recorded = _Recorded(kubectl=[], upgraded=[])

        _launch(monkeypatch, tmp_path, recorded, installed=True)

        assert recorded.kubectl == []
        assert recorded.upgraded == [_RELEASE]

    def test_an_orchestrator_that_really_changes_deletes_the_job_because_its_new_wrapper_re_arms_it(
        self, monkeypatch, tmp_path
    ):
        """The orchestrator pod really rolls here, so its new wrapper recreates the job this delete removes."""
        recorded = _Recorded(kubectl=[], upgraded=[])

        _launch(
            monkeypatch,
            tmp_path,
            recorded,
            installed=True,
            rendered=_RENDERED_ORCHESTRATOR,
            proposed=_RENDERED_ORCHESTRATOR_REPLACED,
            skip_upgrade_check=True,
        )

        assert _DELETE_UNINSTALL_JOB in recorded.kubectl

    def test_a_delete_the_cluster_refused_stops_the_launch(self, monkeypatch, tmp_path):
        """Installing over a job that is still armed hands the new run's release to the old run's uninstall."""
        recorded = _Recorded(kubectl=[], upgraded=[])

        with pytest.raises(subprocess.CalledProcessError):
            _launch(monkeypatch, tmp_path, recorded, installed=False, delete_fails=True)

        assert recorded.upgraded == []


class TestAGuardedLaunch:
    def test_a_first_install_passes_every_cluster_side_effect_through_the_guard_in_order(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Reading, defusing and installing must all go through the guard, and the guard sees them in launch order."""
        recorded = _Recorded(kubectl=[], upgraded=[])
        guard = RecordingLaunchGuard()

        followed = _launch(monkeypatch, tmp_path, recorded, installed=False, guard=guard)

        assert guard.names == ["get_manifest", "before_defuse", "delete_uninstall_job", "upgrade"]
        assert guard.kwargs_of("get_manifest") == {"release": _RELEASE, "namespace": "rl"}
        assert guard.kwargs_of("before_defuse") == {
            "release": _RELEASE,
            "namespace": "rl",
            "superseded_state_file": None,
            "state_file": followed[0]["state_file"],
        }
        assert guard.kwargs_of("delete_uninstall_job") == {
            "name": f"{_RELEASE}-uninstall",
            "namespace": "rl",
            "check": True,
        }
        upgrade = guard.kwargs_of("upgrade")
        assert (upgrade["release"], upgrade["namespace"], upgrade["ci_runner"]) == (_RELEASE, "rl", "")
        assert Path(upgrade["values_files"][-1]) == _written_values_path(tmp_path)
        assert recorded.kubectl == []
        assert recorded.upgraded == []

    def test_the_manifest_the_guard_reports_is_the_one_the_launch_attaches_to(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """A launch reading the release around the guard would judge a cluster the guard never observed."""
        recorded = _Recorded(kubectl=[], upgraded=[])
        guard = RecordingLaunchGuard()

        followed = _launch(
            monkeypatch, tmp_path, recorded, installed=True, rendered=_RENDERED_ORCHESTRATOR, guard=guard
        )

        assert guard.names == ["get_manifest", "upgrade"]
        assert followed[0]["state_file"] == tmp_path / "attached.state"

    def test_a_hot_restart_tells_the_guard_which_generation_it_supersedes(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """The guard can only verify the observed generation if it is handed the carried and the new state file."""
        guard = RecordingLaunchGuard()

        followed = _guarded_hot_restart(monkeypatch, tmp_path, guard=guard)

        assert guard.names == ["get_manifest", "before_defuse", "delete_uninstall_job", "upgrade"]
        before_defuse = guard.kwargs_of("before_defuse")
        assert before_defuse["superseded_state_file"] == tmp_path / "attached.state"
        assert before_defuse["state_file"] == followed[0]["state_file"] != tmp_path / "attached.state"

    def test_a_refusal_before_defusing_leaves_the_running_generation_untouched(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """The check must run before the superseded marker, the job delete, the record and the upgrade."""
        guard = RecordingLaunchGuard(refuse=frozenset({"before_defuse"}))

        with pytest.raises(GuardRefusedError):
            _guarded_hot_restart(monkeypatch, tmp_path, guard=guard)

        assert guard.names == ["get_manifest", "before_defuse"]
        assert not RunFiles.superseded_marker(state_file=tmp_path / "attached.state").exists()
        assert _written_records(tmp_path) == []

    def test_a_refused_uninstall_job_delete_neither_records_nor_installs(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Installing after the guard refused the delete would hand the new release to a job it could not remove."""
        recorded = _Recorded(kubectl=[], upgraded=[])
        guard = RecordingLaunchGuard(refuse=frozenset({"delete_uninstall_job"}))

        with pytest.raises(GuardRefusedError):
            _launch(monkeypatch, tmp_path, recorded, installed=False, guard=guard)

        assert guard.names == ["get_manifest", "before_defuse", "delete_uninstall_job"]
        assert _written_records(tmp_path) == []

    def test_a_refused_upgrade_is_raised_after_this_launch_was_recorded(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """The record names what the launch attempted, so it is written before the install the guard may refuse."""
        recorded = _Recorded(kubectl=[], upgraded=[])
        guard = RecordingLaunchGuard(refuse=frozenset({"upgrade"}))

        with pytest.raises(GuardRefusedError):
            _launch(monkeypatch, tmp_path, recorded, installed=False, guard=guard)

        assert guard.names == ["get_manifest", "before_defuse", "delete_uninstall_job", "upgrade"]
        assert len(_written_records(tmp_path)) == 1

    def test_a_refused_manifest_read_writes_nothing_at_all(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Nothing may be decided, written or installed before the guard has observed the release."""
        recorded = _Recorded(kubectl=[], upgraded=[])
        guard = RecordingLaunchGuard(refuse=frozenset({"get_manifest"}))

        with pytest.raises(GuardRefusedError):
            _launch(monkeypatch, tmp_path, recorded, installed=False, guard=guard)

        assert guard.names == ["get_manifest"]
        assert not (tmp_path / "cluster-storage").exists()
        assert recorded.kubectl == []

    def test_a_relaunch_the_upgrade_gate_refuses_never_reaches_a_guarded_side_effect(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """The size-only gate must still refuse before defusing, with the guard seeing only the read."""
        recorded = _Recorded(kubectl=[], upgraded=[])
        guard = RecordingLaunchGuard()

        with pytest.raises(SystemExit, match="more than its size"):
            _launch(monkeypatch, tmp_path, recorded, installed=True, proposed_differs=True, guard=guard)

        assert guard.names == ["get_manifest"]
        assert _written_records(tmp_path) == []


def _guarded_hot_restart(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, guard: RecordingLaunchGuard
) -> list[dict]:
    return _launch(
        monkeypatch,
        tmp_path,
        _Recorded(kubectl=[], upgraded=[]),
        installed=True,
        rendered=_orchestrator_manifest(state_file=str(tmp_path / "attached.state"), restart_at=None),
        proposals=[],
        hot_restart="orchestration,rollout_executor",
        guard=guard,
    )


def _written_records(tmp_path: Path) -> list[Path]:
    return sorted((tmp_path / "cluster-storage" / "miles_data" / "miles-runs" / _RUN_ID / "launches").glob("*"))


def _written_values_path(tmp_path: Path) -> Path:
    (path,) = sorted(
        (tmp_path / "cluster-storage" / "miles_data" / "miles-runs" / _RUN_ID / "values").glob("values-*.yaml")
    )
    return path


_RUN_ID = "260101-000000-000"
_RELEASE = ReleaseName(run_id=_RUN_ID, deploy_component=DeployComponent.ALL, deploy_instance_id=None).serialize()
_TRAINER_RELEASE = ReleaseName(
    run_id=_RUN_ID, deploy_component=DeployComponent.TRAINER, deploy_instance_id=None
).serialize()
_DELETE_UNINSTALL_JOB = [
    "kubectl",
    "delete",
    "job",
    f"{_RELEASE}-uninstall",
    "--namespace",
    "rl",
    "--ignore-not-found",
    "--cascade",
    "foreground",
]


class TestChoosingTheStateFile:
    def test_a_relaunch_that_leaves_the_orchestrator_alone_keeps_watching_its_state_file(self, monkeypatch, tmp_path):
        """The wrapper it attaches to writes the file it already names, so a new one would never be written to."""
        followed = _launch(
            monkeypatch, tmp_path, _Recorded(kubectl=[], upgraded=[]), installed=True, rendered=_RENDERED_ORCHESTRATOR
        )

        assert followed[0]["state_file"] == tmp_path / "attached.state"

    def test_an_orchestrator_that_really_changes_gets_a_state_file_of_its_own(self, monkeypatch, tmp_path):
        """The replaced wrapper's file already holds a verdict, and reading it would end the relaunch at once."""
        followed = _launch(
            monkeypatch,
            tmp_path,
            _Recorded(kubectl=[], upgraded=[]),
            installed=True,
            rendered=_RENDERED_ORCHESTRATOR,
            proposed=_RENDERED_ORCHESTRATOR_REPLACED,
            skip_upgrade_check=True,
        )

        assert followed[0]["state_file"] != tmp_path / "attached.state"
        assert followed[0]["state_file"].parent.name == "state"


class TestTheCarriedStateFile:
    def test_a_release_that_is_not_installed_carries_no_state_file(self):
        """A first install carries nothing over, and a path nobody has written to is not a carried file."""
        assert entrypoint._carried_state_file(installed_manifest=None, release=_RELEASE) is None

    def test_an_installed_release_carries_the_state_file_its_orchestrator_names(self):
        """A relaunch that leaves the orchestrator alone keeps watching the file that wrapper writes its verdict to."""
        manifest = Manifest.parse(
            _orchestrator_manifest(state_file="/shared/attached.state", restart_at=None), namespace="rl"
        )

        carried = entrypoint._carried_state_file(installed_manifest=manifest, release=_RELEASE)

        assert carried == Path("/shared/attached.state")

    def test_an_installed_orchestrator_without_a_state_file_is_refused(self) -> None:
        """A relaunch cannot recover a verdict when the installed wrapper names no state file."""
        manifest = Manifest.parse(_RENDERED_ORCHESTRATOR, namespace="rl")

        with pytest.raises(AssertionError, match="uninstall it, or launch under a new run id"):
            entrypoint._carried_state_file(installed_manifest=manifest, release=_RELEASE)


class TestTheActiveStateFile:
    def test_reads_the_generation_from_the_live_statefulset(self, monkeypatch, tmp_path):
        """The live template changes before Kubernetes terminates the orchestrator it replaces."""
        state_file = tmp_path / "replacement.state"
        manifest = _orchestrator_manifest(state_file=str(state_file), restart_at=_STAMP)
        monkeypatch.setattr(
            Kubectl,
            "run_raw",
            staticmethod(lambda *arguments: subprocess.CompletedProcess(arguments, 0, stdout=manifest, stderr="")),
        )

        assert entrypoint._active_state_file(release=_RELEASE, namespace="rl") == state_file

    def test_a_deleted_release_has_no_active_generation(self, monkeypatch):
        """A finished auto-uninstalled release must still leave its state file as the final verdict."""
        monkeypatch.setattr(
            Kubectl,
            "run_raw",
            staticmethod(lambda *arguments: subprocess.CompletedProcess(arguments, 1, stdout="", stderr="NotFound")),
        )

        assert entrypoint._active_state_file(release=_RELEASE, namespace="rl") is None

    def test_a_failure_to_read_the_live_orchestrator_is_not_reported_as_deletion(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A forbidden API response is an observation failure, not evidence that the release was deleted."""
        monkeypatch.setattr(
            Kubectl,
            "run_raw",
            staticmethod(
                lambda *arguments: subprocess.CompletedProcess(
                    arguments,
                    1,
                    stdout="",
                    stderr="Error from server (Forbidden): statefulsets is forbidden",
                )
            ),
        )

        with pytest.raises(RuntimeError, match="Cannot read the active orchestrator generation.*Forbidden"):
            entrypoint._active_state_file(release=_RELEASE, namespace="rl")


class TestAHotRestartOfARunThatIsUp:
    @staticmethod
    def _hot_restart(monkeypatch, tmp_path, recorded: _Recorded, proposals: list[dict]) -> list[dict]:
        return _launch(
            monkeypatch,
            tmp_path,
            recorded,
            installed=True,
            rendered=_orchestrator_manifest(state_file=str(tmp_path / "attached.state"), restart_at=None),
            proposals=proposals,
            hot_restart="orchestration,rollout_executor",
        )

    def test_the_orchestrator_rolls_without_force_and_gets_a_state_file_of_its_own(self, monkeypatch, tmp_path):
        """This is the whole flag: the pod really changes, the gate lets it through, and its verdict file is new."""
        recorded = _Recorded(kubectl=[], upgraded=[])
        proposals: list[dict] = []

        followed = self._hot_restart(monkeypatch, tmp_path, recorded, proposals)

        assert recorded.upgraded == [_RELEASE]
        assert _DELETE_UNINSTALL_JOB in recorded.kubectl
        assert followed[0]["state_file"] != tmp_path / "attached.state"
        assert proposals[-1]["orchestrator"]["restartAt"]

    def test_the_manifest_the_gate_judged_is_the_one_this_launch_installs(self, monkeypatch, tmp_path):
        """The launch renders twice, and a gate judging the first render would approve values nobody installs."""
        recorded = _Recorded(kubectl=[], upgraded=[])
        proposals: list[dict] = []

        followed = self._hot_restart(monkeypatch, tmp_path, recorded, proposals)

        assert proposals[-1] == _written_values(tmp_path)["run"]
        assert proposals[-1]["stateFile"] == str(followed[0]["state_file"])


class TestAnOrdinaryRelaunchOfAHotRestartedRun:
    def test_it_changes_nothing_and_keeps_both_the_stamp_and_the_state_file(self, monkeypatch, tmp_path):
        """Dropping the stamp it finds would make every later relaunch a diff the gate refuses forever."""
        recorded = _Recorded(kubectl=[], upgraded=[])
        proposals: list[dict] = []

        followed = _launch(
            monkeypatch,
            tmp_path,
            recorded,
            installed=True,
            rendered=_orchestrator_manifest(state_file=str(tmp_path / "attached.state"), restart_at=_STAMP),
            proposals=proposals,
        )

        assert recorded.upgraded == [_RELEASE]
        assert recorded.kubectl == []
        assert followed[0]["state_file"] == tmp_path / "attached.state"
        assert proposals[-1]["orchestrator"]["restartAt"] == _STAMP

    def test_a_relaunch_that_changes_the_orchestration_arguments_is_refused_without_skip_upgrade_check(
        self, monkeypatch, tmp_path
    ):
        """Changing the arguments of a live run is what --hot-restart is for, and nothing else may do it."""
        recorded = _Recorded(kubectl=[], upgraded=[])

        with pytest.raises(SystemExit, match="more than its size"):
            _launch(
                monkeypatch,
                tmp_path,
                recorded,
                installed=True,
                rendered=_RENDERED_ORCHESTRATOR,
                proposed=_RENDERED_ORCHESTRATOR_REPLACED,
            )

        assert recorded.upgraded == []
        assert recorded.kubectl == []


class TestTheRelaunchKeepsThePodsItAttachesTo:
    def test_the_pods_keep_the_record_of_the_launch_that_installed_them(self, monkeypatch, tmp_path):
        """A new record in the pod template is a new pod template, so a resize would restart every worker."""
        recorded = _Recorded(kubectl=[], upgraded=[])

        _launch(monkeypatch, tmp_path, recorded, installed=True, rendered=_RENDERED_WITH_RECORD)

        assert _written_values(tmp_path)["run"]["launchRecord"] == _INSTALLED_RECORD

    def test_a_release_without_an_orchestrator_keeps_the_record_its_own_workers_carry(self, monkeypatch, tmp_path):
        """A trainer release has no orchestrator container, and a lost record makes a resize restart every pod."""
        recorded = _Recorded(kubectl=[], upgraded=[])

        _launch(
            monkeypatch,
            tmp_path,
            recorded,
            installed=True,
            rendered=_RENDERED_TRAINER_WITH_RECORD,
            deploy_component="trainer",
        )

        assert _written_values(tmp_path)["run"]["launchRecord"] == _INSTALLED_RECORD

    def test_a_first_install_points_the_pods_at_the_record_of_this_launch(self, monkeypatch, tmp_path):
        recorded = _Recorded(kubectl=[], upgraded=[])

        _launch(monkeypatch, tmp_path, recorded, installed=False)

        written = sorted((tmp_path / "cluster-storage" / "miles_data" / "miles-runs" / _RUN_ID / "launches").glob("*"))
        assert _written_values(tmp_path)["run"]["launchRecord"] == str(written[0])

    def test_this_launch_is_still_recorded_on_disk_when_the_pods_keep_an_older_one(self, monkeypatch, tmp_path):
        """The pods keeping their own record must not cost the run the record of this invocation."""
        recorded = _Recorded(kubectl=[], upgraded=[])

        _launch(monkeypatch, tmp_path, recorded, installed=True, rendered=_RENDERED_WITH_RECORD)

        written = sorted((tmp_path / "cluster-storage" / "miles_data" / "miles-runs" / _RUN_ID / "launches").glob("*"))
        assert len(written) == 1
        assert json.loads(written[0].read_text())["run_id"] == _RUN_ID


def _launch(
    monkeypatch,
    tmp_path,
    recorded: _Recorded,
    *,
    installed: bool,
    proposed_differs: bool = False,
    proposed: str | None = None,
    proposals: list[dict] | None = None,
    delete_fails: bool = False,
    skip_upgrade_check: bool = False,
    hot_restart: str = "",
    rendered: str | None = None,
    deploy_component: str = "all",
    guard: RecordingLaunchGuard | None = None,
) -> list[dict]:
    def fake_run_process(command, **kwargs):
        arguments = [str(part) for part in command]
        recorded.kubectl.append(arguments)
        result = subprocess.CompletedProcess(
            args=command, returncode=1 if delete_fails else 0, stdout="", stderr="the api server refused"
        )
        if kwargs.get("check") and result.returncode != 0:
            raise subprocess.CalledProcessError(result.returncode, command, stderr=result.stderr)
        return result

    monkeypatch.setattr(command_wrapper, "run_process", fake_run_process)
    monkeypatch.setattr(Helm, "build_dependencies", staticmethod(lambda chart: None))
    rendered = rendered if rendered is not None else _RENDERED
    monkeypatch.setattr(
        Helm,
        "get_manifest",
        staticmethod(lambda release, namespace: Manifest.parse(rendered, namespace=namespace) if installed else None),
    )
    proposed = proposed if proposed is not None else (_RENDERED_WITH_ANOTHER_KEY if proposed_differs else rendered)
    if proposals is None:
        monkeypatch.setattr(
            Helm,
            "render_upgrade",
            staticmethod(lambda **kwargs: Manifest.parse(proposed, namespace=kwargs["namespace"])),
        )
    else:
        monkeypatch.setattr(Helm, "render_upgrade", staticmethod(_render_from_values(proposals)))
    monkeypatch.setattr(Helm, "upgrade", staticmethod(lambda **kwargs: recorded.upgraded.append(kwargs["release"])))
    if guard is not None:
        guard.installed = Manifest.parse(rendered, namespace="rl") if installed else None
        monkeypatch.setattr(Helm, "get_manifest", staticmethod(_unguarded_call))
        monkeypatch.setattr(Helm, "upgrade", staticmethod(_unguarded_call))
    monkeypatch.setattr(Manifest, "state_file", lambda self, stateful_set, container: tmp_path / "attached.state")
    monkeypatch.setattr(entrypoint, "repo_base_dir", str(REPO_ROOT))
    monkeypatch.setattr(
        entrypoint, "_compute_trainer_controller_addrs", lambda args, *, release, namespace: _REACHABLE_AT
    )

    followed = _stub_launch_inputs(monkeypatch, specs=[], deploy_component=deploy_component)

    component = DeployComponent(deploy_component)
    entrypoint.execute_train(
        request=_train_request(),
        config=ExecuteTrainConfig(
            namespace="rl",
            run_id=_RUN_ID,
            helm_values=(str(_launchable_infra_file(tmp_path)),),
            deploy_component=component,
            run_uuid=_RUN_UUID if component.is_split() else None,
            skip_upgrade_check=skip_upgrade_check,
            hot_restart=hot_restart,
        ),
        guard=guard,
    )
    return followed


def _unguarded_call(*args: object, **kwargs: object) -> None:
    pytest.fail("a guarded launch reached helm without passing through its guard")


def _render_from_values(proposals: list[dict]):
    def render_upgrade(*, release: str, namespace: str, chart, values_files) -> Manifest:
        run = yaml.safe_load(Path(values_files[-1]).read_text())["run"]
        proposals.append(run)
        return Manifest.parse(
            _orchestrator_manifest(
                state_file=run.get("stateFile"), restart_at=run.get("orchestrator", {}).get("restartAt")
            ),
            namespace=namespace,
        )

    return render_upgrade


def _orchestrator_manifest(*, state_file: str | None, restart_at: str | None) -> str:
    template: dict = {
        "spec": {
            "containers": [
                {
                    "name": ORCHESTRATOR_COMPONENT,
                    "command": ["python", "-m", "wrapper", STATE_FILE_FLAG, state_file or "", "--", *_INSTALLED_ARGV],
                }
            ]
        }
    }
    if restart_at is not None:
        template["metadata"] = {"annotations": {RESTART_AT_ANNOTATION: restart_at}}
    return "---\n" + yaml.safe_dump(
        {
            "apiVersion": "apps/v1",
            "kind": "StatefulSet",
            "metadata": {"name": _ORCHESTRATOR_OBJECT},
            "spec": {"template": template},
        },
        sort_keys=True,
    )


def _written_values(tmp_path) -> dict:
    written = sorted(
        (tmp_path / "cluster-storage" / "miles_data" / "miles-runs" / _RUN_ID / "values").glob("values-*.yaml")
    )
    assert len(written) == 1, written
    return yaml.safe_load(written[0].read_text())


def _launchable_infra_file(tmp_path) -> Path:
    path = tmp_path / "launchable-infra.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "infra": {
                    "image": {"repository": "registry.local/miles", "tag": "v1"},
                    "volumes": [
                        {
                            "name": "cluster-storage",
                            "hostPath": {"path": str(tmp_path / "cluster-storage")},
                            "mounts": [{"mountPath": str(tmp_path / "cluster-storage")}],
                        }
                    ],
                    "paths": {"runsRoot": str(tmp_path / "cluster-storage" / "miles_data")},
                }
            }
        )
    )
    return path


_RENDERED = "---\napiVersion: v1\nkind: ConfigMap\nmetadata:\n  name: myrun-values\n"
_INSTALLED_RECORD = "/shared/miles-runs/the-launch-that-installed-these-pods/launches/launch-1.json"
_RENDERED_WITH_RECORD = f"""---
apiVersion: apps/v1
kind: StatefulSet
metadata:
  name: myrun-orchestrator
spec:
  template:
    spec:
      containers:
        - name: orchestrator
          command: [python]
          env:
            - name: MILES_SCRIPT_ENV_REPORT
              value: '{_INSTALLED_RECORD}'
"""
_RENDERED_TRAINER_WITH_RECORD = f"""---
apiVersion: apps/v1
kind: StatefulSet
metadata:
  name: myrun-trainer-trainer-controller-actor
spec:
  template:
    spec:
      containers:
        - name: worker
          command: [python]
          env:
            - name: MILES_SCRIPT_ENV_REPORT
              value: '{_INSTALLED_RECORD}'
"""
_RENDERED_WITH_ANOTHER_KEY = _RENDERED + "data:\n  extra: added\n"
_ORCHESTRATOR_OBJECT = component_name(_RELEASE, ORCHESTRATOR_COMPONENT)
_RUN_UUID = "0123456789abcdef"
_REACHABLE_AT = {"actor": f"{_RELEASE}-trainer-controller-actor-0.rl.svc.cluster.local:29500"}
_INSTALLED_ARGV = [
    "python",
    "/repo/train.py",
    ORCHESTRATOR_CONFIG_FLAG,
    json.dumps({"args": {"run_uuid": _RUN_UUID, "wandb_run_id": None}, "static_connections": {}}),
]
_RENDERED_ORCHESTRATOR = f"""---
apiVersion: apps/v1
kind: StatefulSet
metadata:
  name: {_ORCHESTRATOR_OBJECT}
spec:
  template:
    spec:
      containers:
        - name: orchestrator
          command: [python]
"""
_RENDERED_ORCHESTRATOR_REPLACED = _RENDERED_ORCHESTRATOR.replace("command: [python]", "command: [python, -u]")
_STAMP = "2026-08-12T09:00:00+00:00"


def _train_request() -> ExecuteTrainRequest:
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
