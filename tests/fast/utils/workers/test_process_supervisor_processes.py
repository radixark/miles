from __future__ import annotations

import ctypes
import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from tests.ci.ci_register import register_cpu_ci

from miles.utils.workers.process_supervisor import SupervisedProcess, supervise_processes

register_cpu_ci(est_time=15, suite="stage-a-cpu", labels=[])

REPO_ROOT = Path(__file__).resolve().parents[4]
DRIVER_SCRIPT = Path(__file__).resolve()
GRACE_PERIOD_SECONDS = 0.5
GRACE_PERIOD_UPPER_BOUND_SLACK_SECONDS = 10.0
EXIT_TIMEOUT_SECONDS = 30.0
_PR_SET_CHILD_SUBREAPER = 36
_SUPERVISOR_TAG_ENV_VAR = "MILES_TEST_SUPERVISOR_TAG"


class TestPrepareScript:
    def test_the_processes_start_only_after_the_script_finished(self, run_supervisor, tmp_path):
        """A trainer reads what prepare staged, so starting it early would run it against half-copied data."""
        staged = tmp_path / "staged"
        result = run_supervisor(
            prepare_script=f"sleep 0.3\ntouch {staged}",
            processes=[_bash("trainer", f"test -e {staged} && exit 7; exit 9")],
        )

        assert result.returncode == 7

    def test_a_failing_script_starts_nothing_and_decides_the_exit_code(self, run_supervisor, tmp_path):
        """A pod whose prepare failed must restart instead of serving from whatever the script left behind."""
        started = tmp_path / "started"
        result = run_supervisor(
            prepare_script="echo staging failed\nexit 3",
            processes=[_bash("trainer", f"touch {started}; sleep 60")],
        )

        assert result.returncode == 3
        assert "[prepare] staging failed" in result.stdout
        assert not started.exists()


class TestFirstExit:
    def test_a_clean_exit_of_one_process_stops_the_others_and_fails_the_pod(self, run_supervisor, tmp_path):
        """An engine that returns 0 has still stopped serving, and only a non-zero pod exit rebuilds the cell."""
        result = run_supervisor(
            processes=[
                _bash(
                    "trainer/0",
                    f"echo $MILES_TEST_ROLE; touch {tmp_path}/trainer-up; sleep 60",
                    env={"MILES_TEST_ROLE": "train"},
                ),
                _bash(
                    "engine/0",
                    f"echo ${{MILES_TEST_ROLE:-unset}}; while [ ! -e {tmp_path}/trainer-up ]; do sleep 0.05; done",
                ),
            ],
        )

        assert result.returncode == 1
        assert "[trainer/0] train" in result.stdout
        assert "[engine/0] unset" in result.stdout
        _wait_until(lambda: not _leftover_processes(tmp_path))

    def test_a_process_that_cannot_start_takes_the_started_ones_down(self, run_supervisor, tmp_path):
        """A pod left running with only some of its processes would look alive while serving nothing."""
        result = run_supervisor(
            processes=[
                _bash("trainer", "sleep 60"),
                SupervisedProcess(name="engine", argv=[str(tmp_path / "no-such-binary")]),
            ],
        )

        assert result.returncode != 0
        _wait_until(lambda: not _leftover_processes(tmp_path))


class TestSignals:
    def test_sigterm_reaches_every_process_and_one_ignoring_it_is_killed_after_the_grace_period(
        self, launch_supervisor, tmp_path
    ):
        """Kubernetes signals only PID 1, so each process learns of a pod deletion through the supervisor alone."""
        supervisor = launch_supervisor(
            processes=[
                _bash(
                    "polite",
                    f"trap 'touch {tmp_path}/got-term; exit 0' TERM; touch {tmp_path}/polite; sleep 60 & wait",
                ),
                _bash("stubborn", f"trap '' TERM; touch {tmp_path}/stubborn; while true; do sleep 1; done"),
            ],
        )
        _wait_until(lambda: (tmp_path / "polite").exists() and (tmp_path / "stubborn").exists())
        assert set(_leftover_processes(tmp_path)) - {supervisor.pid}, "the leftover scan cannot see the processes"
        signalled_at = time.monotonic()

        supervisor.send_signal(signal.SIGTERM)

        assert supervisor.wait(timeout=EXIT_TIMEOUT_SECONDS) == 128 + signal.SIGTERM
        elapsed = time.monotonic() - signalled_at
        assert GRACE_PERIOD_SECONDS <= elapsed <= GRACE_PERIOD_SECONDS + GRACE_PERIOD_UPPER_BOUND_SLACK_SECONDS
        assert (tmp_path / "got-term").exists()
        _wait_until(lambda: not _leftover_processes(tmp_path))


class TestOrphans:
    def test_an_orphan_handed_to_the_supervisor_is_reaped_without_ending_the_pod(self, launch_supervisor, tmp_path):
        """PID 1 inherits every orphan in the pod, and one it never waits on stays a zombie until the pod dies."""
        orphan_pid_file = tmp_path / "orphan.pid"
        supervisor = launch_supervisor(
            processes=[_bash("trainer", f"(setsid bash -c 'echo $$ > {orphan_pid_file}; sleep 0.2' &); sleep 60")],
            adopt_orphans=True,
        )
        _wait_until(lambda: orphan_pid_file.exists() and orphan_pid_file.read_text().endswith("\n"))
        orphan_pid = int(orphan_pid_file.read_text())

        _wait_until(lambda: not Path(f"/proc/{orphan_pid}").exists())
        # had the orphan's exit counted as a supervised process's, the supervisor would be exiting with 1 by now
        supervisor.send_signal(signal.SIGTERM)
        assert supervisor.wait(timeout=EXIT_TIMEOUT_SECONDS) == 128 + signal.SIGTERM


def _bash(name: str, script: str, *, env: dict[str, str] | None = None) -> SupervisedProcess:
    return SupervisedProcess(name=name, argv=["bash", "-c", script], env=env or {})


@pytest.fixture
def launch_supervisor(tmp_path: Path) -> Iterator[Callable[..., subprocess.Popen[str]]]:
    launched: list[subprocess.Popen[str]] = []

    def launch(
        *, processes: list[SupervisedProcess], prepare_script: str | None = None, adopt_orphans: bool = False
    ) -> subprocess.Popen[str]:
        request = {
            "processes": [{"name": p.name, "argv": p.argv, "env": p.env} for p in processes],
            "prepare_script": prepare_script,
            "adopt_orphans": adopt_orphans,
        }
        supervisor = subprocess.Popen(
            [sys.executable, str(DRIVER_SCRIPT), json.dumps(request)],
            cwd=REPO_ROOT,
            env={
                **os.environ,
                "PYTHONPATH": os.pathsep.join([str(REPO_ROOT), os.environ.get("PYTHONPATH", "")]),
                _SUPERVISOR_TAG_ENV_VAR: str(tmp_path),
            },
            stdout=subprocess.PIPE,
            text=True,
        )
        launched.append(supervisor)
        return supervisor

    yield launch

    for supervisor in launched:
        if supervisor.poll() is None:
            # SIGKILL would skip the supervisor's teardown and leave its processes running in their own sessions
            supervisor.terminate()
        try:
            supervisor.communicate(timeout=EXIT_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            supervisor.kill()
            supervisor.communicate()


@pytest.fixture
def run_supervisor(launch_supervisor) -> Callable[..., subprocess.CompletedProcess[str]]:
    def run(**request) -> subprocess.CompletedProcess[str]:
        supervisor = launch_supervisor(**request)
        stdout, _ = supervisor.communicate(timeout=EXIT_TIMEOUT_SECONDS)
        return subprocess.CompletedProcess(supervisor.args, supervisor.returncode, stdout=stdout)

    return run


def _wait_until(predicate: Callable[[], bool]) -> None:
    deadline = time.monotonic() + EXIT_TIMEOUT_SECONDS
    while not predicate():
        assert time.monotonic() < deadline, "timed out waiting for the supervised processes"
        time.sleep(0.02)


def _leftover_processes(tag: Path) -> list[int]:
    """Live processes that inherited `tag` from the supervisor a test launched; a zombie has no environment."""
    tagged = f"{_SUPERVISOR_TAG_ENV_VAR}={tag}".encode()
    pids = []
    for environ_file in Path("/proc").glob("[0-9]*/environ"):
        try:
            environ = environ_file.read_bytes()
        except OSError:  # exited since the listing, or owned by another user
            continue
        if tagged in environ.split(b"\0"):
            pids.append(int(environ_file.parent.name))
    return pids


def _driver_main() -> int:
    request = json.loads(sys.argv[1])
    if request["adopt_orphans"]:
        # stands in for being PID 1: orphans below this process are reparented to it
        ctypes.CDLL(None, use_errno=True).prctl(_PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0)
    return supervise_processes(
        processes=[SupervisedProcess(**process) for process in request["processes"]],
        prepare_script=request["prepare_script"],
        termination_grace_period_seconds=GRACE_PERIOD_SECONDS,
    )


if __name__ == "__main__":
    sys.exit(_driver_main())
