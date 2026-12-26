from __future__ import annotations

import argparse
import logging
import math
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from types import FrameType
from typing import IO

from torch.distributed.elastic.multiprocessing import DefaultLogsSpecs, Std, start_processes
from torch.distributed.elastic.multiprocessing.api import RunProcsResult, SignalException

from miles.utils.workers import process_utils
from miles.utils.workers.env_vars import SUBPROCESS_INDEX_ENV_VAR

logger = logging.getLogger(__name__)

_DEFAULT_TERMINATION_GRACE_PERIOD_SECONDS = 20.0
_FORWARDED_SIGNALS = (signal.SIGTERM, signal.SIGINT)
_SIGNALS_TO_HANDLE_ENV_VAR = "TORCHELASTIC_SIGNALS_TO_HANDLE"
_SUPERVISED_SUBPROCESS_NAME = "miles_supervised_subprocess"
_PREPARE_PROCESS_NAME = "prepare"
_EXIT_POLL_INTERVAL_SECONDS = 0.05
_OUTPUT_DRAIN_TIMEOUT_SECONDS = 5.0


@dataclass(frozen=True)
class SupervisedProcess:
    name: str
    argv: list[str]
    env: dict[str, str] = field(default_factory=dict)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    args, command = _parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] [process_supervisor] %(levelname)s %(message)s",
    )

    return supervise(
        command=command,
        num_subprocesses=args.num_subprocesses,
        termination_grace_period_seconds=args.termination_grace_period_seconds,
    )


def _parse_args(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    parser = _build_parser()
    if "--" not in argv:
        parser.parse_args(argv)
        parser.error("the supervised command must be given after '--'")

    separator_index = argv.index("--")
    args = parser.parse_args(argv[:separator_index])
    command = argv[separator_index + 1 :]
    if not command:
        parser.error("the supervised command after '--' must not be empty")
    if args.num_subprocesses < 1:
        parser.error("--num-subprocesses must be at least 1")
    if not math.isfinite(args.termination_grace_period_seconds) or args.termination_grace_period_seconds < 0:
        parser.error("--termination-grace-period-seconds must be finite and non-negative")

    return args, command


def _build_parser() -> argparse.ArgumentParser:
    spec = sys.modules[__name__].__spec__

    parser = argparse.ArgumentParser(
        prog=f"python -m {spec.name}" if spec is not None else None,
        description=(
            "Run several copies of one command as the PID 1 of a container and tie their lifetimes together. "
            f"Every copy runs in its own session and gets {SUBPROCESS_INDEX_ENV_VAR} set to its index. "
            "The first copy to fail takes down all the others, and the supervisor exits with its exit code. "
            "When the supervisor itself dies, the container's PID namespace takes every remaining process with it."
        ),
    )
    parser.add_argument("--num-subprocesses", type=int, required=True, help="How many copies of the command to run")
    parser.add_argument(
        "--termination-grace-period-seconds",
        type=float,
        default=_DEFAULT_TERMINATION_GRACE_PERIOD_SECONDS,
        help="How long subprocesses may take to exit after a forwarded signal before they are SIGKILLed",
    )
    return parser


def supervise(
    *,
    command: list[str],
    num_subprocesses: int,
    termination_grace_period_seconds: float = _DEFAULT_TERMINATION_GRACE_PERIOD_SECONDS,
) -> int:
    if num_subprocesses < 1:
        raise ValueError(f"num_subprocesses must be at least 1, got {num_subprocesses}")

    os.environ[_SIGNALS_TO_HANDLE_ENV_VAR] = ",".join(forwarded.name for forwarded in _FORWARDED_SIGNALS)

    indices = range(num_subprocesses)
    try:
        context = start_processes(
            name=_SUPERVISED_SUBPROCESS_NAME,
            entrypoint=command[0],
            args={index: tuple(command[1:]) for index in indices},
            envs={index: {SUBPROCESS_INDEX_ENV_VAR: str(index)} for index in indices},
            logs_specs=DefaultLogsSpecs(tee=Std.ALL),
            log_line_prefixes={index: f"[rank{index}] " for index in indices},
        )
    except SignalException as received:
        _stop_reacting_to_forwarded_signals()
        logger.info("Received %s while still spawning, leaving the rest to the pid namespace", received.sigval.name)
        return 128 + received.sigval

    try:
        for index, pid in context.pids().items():
            logger.info("Spawned subprocess index=%s pid=%s", index, pid)
        result = context.wait()
    except SignalException as received:
        _stop_reacting_to_forwarded_signals()
        logger.info("Received %s, forwarding it to every subprocess", received.sigval.name)
        context.close(death_sig=received.sigval, timeout=termination_grace_period_seconds)
        return 128 + received.sigval
    except BaseException:
        _stop_reacting_to_forwarded_signals()
        logger.exception("Tearing every subprocess down after an unexpected supervisor failure")
        context.close(death_sig=signal.SIGTERM, timeout=termination_grace_period_seconds)
        raise

    assert result is not None
    return _exit_code_from_result(result)


def supervise_processes(
    *,
    processes: list[SupervisedProcess],
    prepare_script: str | None = None,
    termination_grace_period_seconds: float = _DEFAULT_TERMINATION_GRACE_PERIOD_SECONDS,
) -> int:
    """Run different long-lived processes as the PID 1 of a container, where any exit ends them all.

    `supervise` runs copies of one command and treats a clean exit as success. Here every process is a server that
    is meant to outlive the pod, so the first one to exit, even with 0, takes the others down and the result is
    never 0. The caller must be the main thread of a process that owns no other children: every exited child of
    this process is reaped, including orphans the kernel hands to PID 1.

    Args:
        processes: Each runs in its own session, with `env` laid over this process's environment and both of its
            output streams copied to stdout behind a `[name] ` prefix.
        prepare_script: A bash script that must exit 0 before any process starts; its exit code is returned
            otherwise.
    """
    assert processes, "supervise_processes needs at least one process to supervise"

    received: list[int] = []
    previous_handlers = {
        forwarded: signal.signal(forwarded, lambda signum, frame: received.append(signum))
        for forwarded in _FORWARDED_SIGNALS
    }
    started = _StartedProcesses()
    try:
        return _run_until_first_exit(
            started,
            processes=processes,
            prepare_script=prepare_script,
            received=received,
            termination_grace_period_seconds=termination_grace_period_seconds,
        )
    except BaseException:
        logger.exception("Tearing every process down after an unexpected supervisor failure")
        started.stop(signal.SIGTERM, grace_period_seconds=termination_grace_period_seconds)
        raise
    finally:
        for forwarded, handler in previous_handlers.items():
            signal.signal(forwarded, handler)


def _run_until_first_exit(
    started: _StartedProcesses,
    *,
    processes: list[SupervisedProcess],
    prepare_script: str | None,
    received: list[int],
    termination_grace_period_seconds: float,
) -> int:
    first_exit = None
    if prepare_script is not None:
        first_exit = _run_prepare_script(started, prepare_script, received=received)
    if first_exit is None and not received:
        for process in processes:
            started.start(process)
        first_exit = started.wait_first_exit(received)

    if first_exit is None:
        logger.info("Received %s, forwarding it to every process", signal.Signals(received[0]).name)
        started.stop(received[0], grace_period_seconds=termination_grace_period_seconds)
        return 128 + received[0]

    name, wait_result = first_exit
    logger.warning("Process %s exited with %s, stopping every other process", name, wait_result)
    started.stop(signal.SIGTERM, grace_period_seconds=termination_grace_period_seconds)
    return _exit_code_from_wait_result(wait_result) or 1


def _run_prepare_script(
    started: _StartedProcesses, prepare_script: str, *, received: list[int]
) -> tuple[str, int] | None:
    # a file rather than `bash -c`, whose one argument is capped at the kernel's MAX_ARG_STRLEN
    with tempfile.NamedTemporaryFile("w", suffix=".sh") as script_file:
        script_file.write(prepare_script)
        script_file.flush()
        started.start(SupervisedProcess(name=_PREPARE_PROCESS_NAME, argv=["bash", script_file.name]))
        first_exit = started.wait_first_exit(received)
    if first_exit is not None and first_exit[1] == 0:
        return None
    return first_exit


class _StartedProcesses:
    def __init__(self) -> None:
        self._started: list[subprocess.Popen[bytes]] = []
        self._running: dict[int, tuple[str, subprocess.Popen[bytes]]] = {}
        self._output_threads: list[threading.Thread] = []

    def start(self, process: SupervisedProcess) -> None:
        popen = subprocess.Popen(
            process.argv,
            env={**os.environ, **process.env},
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        logger.info("Spawned process name=%s pid=%s", process.name, popen.pid)
        self._started.append(popen)
        self._running[popen.pid] = (process.name, popen)
        assert popen.stdout is not None
        output_thread = threading.Thread(target=_copy_with_prefix, args=(process.name, popen.stdout), daemon=True)
        output_thread.start()
        self._output_threads.append(output_thread)

    def wait_first_exit(self, received: list[int]) -> tuple[str, int] | None:
        while not received:
            exited = self._reap_exited()
            if exited:
                return exited[0]
            time.sleep(_EXIT_POLL_INTERVAL_SECONDS)
        return None

    def stop(self, death_signal: int, *, grace_period_seconds: float) -> None:
        self._signal_every_process_tree(death_signal)
        deadline = time.monotonic() + grace_period_seconds
        while True:
            self._reap_exited()
            if not self._running or time.monotonic() >= deadline:
                break
            time.sleep(_EXIT_POLL_INTERVAL_SECONDS)

        self._signal_every_process_tree(signal.SIGKILL)
        for _, popen in self._running.values():
            popen.wait()
        self._running.clear()

        drain_deadline = time.monotonic() + _OUTPUT_DRAIN_TIMEOUT_SECONDS
        for output_thread in self._output_threads:
            output_thread.join(timeout=max(0.0, drain_deadline - time.monotonic()))

    def _reap_exited(self) -> list[tuple[str, int]]:
        exited = []
        while (pid := _exited_child_pid()) is not None:
            if pid in self._running:
                name, popen = self._running.pop(pid)
                exited.append((name, popen.wait()))
            else:
                os.waitpid(pid, 0)
        return exited

    def _signal_every_process_tree(self, sent_signal: int) -> None:
        # also the ones that exited: their children may still be running in the process group
        for popen in self._started:
            process_utils.signal_process_tree(popen, signal.Signals(sent_signal))


def _exited_child_pid() -> int | None:
    try:
        # WNOWAIT leaves the status in place, so a Popen still collects its own child's
        exited = os.waitid(os.P_ALL, 0, os.WEXITED | os.WNOHANG | os.WNOWAIT)
    except ChildProcessError:
        return None
    return None if exited is None else exited.si_pid


def _copy_with_prefix(name: str, output: IO[bytes]) -> None:
    prefix = f"[{name}] ".encode()
    for line in output:
        sys.stdout.buffer.write(prefix + (line if line.endswith(b"\n") else line + b"\n"))
        sys.stdout.buffer.flush()


def _stop_reacting_to_forwarded_signals() -> None:
    for forwarded in _FORWARDED_SIGNALS:
        signal.signal(forwarded, _report_signal_received_during_teardown)


def _report_signal_received_during_teardown(signum: int, frame: FrameType | None) -> None:
    notice = f"[process_supervisor] Received {signal.Signals(signum).name} while already tearing down\n"
    os.write(sys.stderr.fileno(), notice.encode())


def _exit_code_from_result(result: RunProcsResult) -> int:
    if not result.is_failed():
        return 0

    for index, failure in sorted(result.failures.items()):
        logger.warning("Subprocess index=%s pid=%s exited with %s", index, failure.pid, failure.exitcode)

    first_failure = next(iter(result.failures.values()))
    return _exit_code_from_wait_result(first_failure.exitcode)


def _exit_code_from_wait_result(wait_result: int) -> int:
    return 128 - wait_result if wait_result < 0 else wait_result


if __name__ == "__main__":
    sys.exit(main())
