"""A ``subproc`` agent call runs in a child process yet behaves like the awaited coroutine."""

import asyncio
import contextlib
import errno
import gc
import itertools
import os
import signal
import subprocess
import sys
import textwrap
import threading
import time
import types
from collections.abc import Callable
from pathlib import Path

import pytest
from tests.ci.ci_register import register_cpu_ci

from miles.rollout.agentic import agent_function
from miles.rollout.agentic.agent_function import call_agent_function
from miles.rollout.agentic.rollout_limits import current_scope
from miles.utils.test_utils import agent_function_stubs as stubs

register_cpu_ci(est_time=60, suite="stage-b-cpu", labels=["rollout"])


def _wait_for(path: Path, timeout_s: float = 60.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while not path.exists() and time.monotonic() < deadline:
        time.sleep(0.1)
    return path.exists()


def _is_running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    if not sys.platform.startswith("linux"):
        return True
    # a killed process whose new parent has not reaped it yet still answers signal 0
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] not in ("Z", "X")
    # reaped before the open, or between the open and the read
    except (FileNotFoundError, ProcessLookupError):
        return False


async def _wait_until_gone(pid: int, timeout_s: float) -> bool:
    deadline = time.monotonic() + timeout_s
    while _is_running(pid) and time.monotonic() < deadline:
        await asyncio.sleep(0.1)
    return not _is_running(pid)


def _is_reaped(pid: int) -> bool:
    try:
        os.kill(pid, 0)  # a zombie still answers
    except ProcessLookupError:
        return True
    return False


@pytest.fixture
def without_pidfds(monkeypatch):
    """A system that refuses pidfds, as a sandbox can; macOS has none."""

    def refuse(pid: int, flags: int = 0) -> int:
        raise OSError(errno.ENOSYS, "Function not implemented")

    monkeypatch.setattr(os, "pidfd_open", refuse, raising=False)


@pytest.fixture
def without_pidfd_signals(monkeypatch) -> list[int]:
    """A sandbox that allows pidfd_open but refuses pidfd_send_signal; the list collects the signals it refused."""
    refused: list[int] = []

    def refuse(pidfd: int, sig: int, siginfo=None, flags: int = 0) -> None:
        refused.append(sig)
        raise PermissionError(errno.EPERM, "Operation not permitted")

    monkeypatch.setattr(signal, "pidfd_send_signal", refuse, raising=False)
    return refused


def test_inline_runs_on_the_calling_process(run):
    assert run(call_agent_function(stubs.report_pid, mode="inline"))["pid"] == os.getpid()


def test_subproc_runs_in_a_child_process(run):
    reported = run(call_agent_function(stubs.report_pid, mode="subproc"))
    assert reported["pid"] != os.getpid()
    assert reported["ppid"] == os.getpid()


class _LoopWithoutSubprocesses(asyncio.SelectorEventLoop):
    async def subprocess_exec(self, *args, **kwargs):
        raise AssertionError("the agent process was started through the event loop")


def test_subproc_does_not_start_its_process_through_the_event_loop():
    # uvloop's subprocess support forks the whole rollout process, in time that grows with its memory
    loop = _LoopWithoutSubprocesses()
    try:
        reported = loop.run_until_complete(call_agent_function(stubs.report_pid, mode="subproc"))
    finally:
        loop.close()
    assert reported["ppid"] == os.getpid()


def _open_fds() -> set[int]:
    return {int(fd) for fd in os.listdir("/dev/fd")}


async def _settled_fds(timeout_s: float = 10.0) -> set[int]:
    # a call returns on its outcome, and its stream closes once the process exits, a few loop iterations later
    deadline = time.monotonic() + timeout_s
    fds = _open_fds()
    while time.monotonic() < deadline:
        await asyncio.sleep(0.1)
        if (now := _open_fds()) == fds:
            break
        fds = now
    return fds


async def _wait_for_fds(expected: set[int], timeout_s: float = 10.0) -> set[int]:
    deadline = time.monotonic() + timeout_s
    while _open_fds() != expected and time.monotonic() < deadline:
        await asyncio.sleep(0.05)
    return _open_fds()


# a socket left for the garbage collector to close warns from its finalizer
@pytest.mark.filterwarnings("error::ResourceWarning", "error::pytest.PytestUnraisableExceptionWarning")
def test_a_call_cancelled_while_its_process_starts_leaves_nothing_behind(monkeypatch, run):
    started: list[subprocess.Popen] = []
    real_popen = subprocess.Popen

    def recording_popen(*args, **kwargs):
        started.append(real_popen(*args, **kwargs))
        return started[-1]

    monkeypatch.setattr(agent_function.subprocess, "Popen", recording_popen)

    async def cancel_after(loop_iterations: int) -> None:
        call = asyncio.ensure_future(call_agent_function(stubs.report_pid, mode="subproc"))
        for _ in range(loop_iterations):
            await asyncio.sleep(0)
        call.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await call
        # take the fd numbers the cancel freed: a transport closing its fd a second time would close one of these
        pipes = [os.pipe() for _ in range(4)]
        await asyncio.sleep(0.05)
        closed_twice = []
        for fd in itertools.chain.from_iterable(pipes):
            try:
                os.fstat(fd)
                os.close(fd)
            except OSError:
                closed_twice.append(fd)
        assert not closed_twice, f"cancelled after {loop_iterations} loop iterations"

    async def main() -> None:
        await call_agent_function(stubs.report_pid, mode="subproc")  # the loop makes its own fds on first use
        while started[0].poll() is None:
            await asyncio.sleep(0.01)
        before = await _settled_fds()
        # cancelled before the call starts, while each of its streams connects, and once it is running
        for loop_iterations in range(8):
            await cancel_after(loop_iterations)
        assert await _wait_for_fds(before) == before

    run(main())
    for process in started:
        assert process.wait(timeout=60) is not None


@pytest.mark.filterwarnings("error::ResourceWarning", "error::pytest.PytestUnraisableExceptionWarning")
def test_a_process_whose_exit_thread_cannot_start_is_killed_and_its_streams_closed(monkeypatch, run, without_pidfds):
    started: list[subprocess.Popen] = []
    real_popen = subprocess.Popen

    def recording_popen(*args, **kwargs):
        started.append(real_popen(*args, **kwargs))
        return started[-1]

    class Unstartable(threading.Thread):
        def start(self) -> None:
            raise RuntimeError("can't start new thread")  # as at the process's thread limit

    monkeypatch.setattr(agent_function.subprocess, "Popen", recording_popen)

    async def main() -> None:
        await call_agent_function(stubs.report_pid, mode="subproc")  # the loop makes its own fds on first use
        while started[0].poll() is None:
            await asyncio.sleep(0.01)
        before = await _settled_fds()
        # only the module's own name: asyncio starts threads too
        monkeypatch.setattr(agent_function, "threading", types.SimpleNamespace(Thread=Unstartable))
        with pytest.raises(RuntimeError, match="can't start new thread"):
            await call_agent_function(stubs.report_pid, mode="subproc")
        assert started[1].returncode is not None, "the process should be reaped"
        assert await _wait_for_fds(before) == before

    run(main())


def test_without_pidfds_a_thread_waits_for_each_process(without_pidfds, tmp_path, run):
    pid_file, cleaned_up = tmp_path / "agent_pid", tmp_path / "cleaned_up"

    async def calls() -> bool:
        assert (await call_agent_function(stubs.report_pid, mode="subproc"))["ppid"] == os.getpid()
        # signalled through Popen, as the cancel's SIGTERM is
        call = asyncio.create_task(
            call_agent_function(
                stubs.wait_until_cancelled, mode="subproc", pid_file=str(pid_file), cleaned_up=str(cleaned_up)
            )
        )
        while not pid_file.exists():
            await asyncio.sleep(0.1)
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call
        return await _wait_until_gone(int(pid_file.read_text()), timeout_s=30)

    assert run(asyncio.wait_for(calls(), timeout=120)), "the cancelled agent never exited"
    assert cleaned_up.exists(), "the cancelled agent never ran its cleanup"


@pytest.mark.skipif(not hasattr(os, "pidfd_open"), reason="pidfds exist only on Linux")
def test_running_agent_processes_hold_no_thread_each(tmp_path, run):
    async def calls() -> tuple[int, int]:
        await call_agent_function(stubs.report_pid, mode="subproc")  # starts what is started once
        before = threading.active_count()
        pid_files = [tmp_path / f"agent_pid_{i}" for i in range(2)]  # with a thread each, they would add 2
        running = [
            asyncio.create_task(
                call_agent_function(
                    stubs.wait_until_cancelled, mode="subproc", pid_file=str(pid_file), cleaned_up=str(tmp_path / "_")
                )
            )
            for pid_file in pid_files
        ]
        while not all(pid_file.exists() for pid_file in pid_files):
            await asyncio.sleep(0.1)
        during = threading.active_count()
        for call in running:
            call.cancel()
        await asyncio.gather(*running, return_exceptions=True)
        assert all([await _wait_until_gone(int(pid_file.read_text()), timeout_s=30) for pid_file in pid_files])
        return before, during

    before, during = run(asyncio.wait_for(calls(), timeout=120))
    assert during == before


@pytest.mark.parametrize("pidfds", [True, False], ids=["pidfd", "exit-thread"])
# dropped while it still runs its cleanup, a process's Popen says so
@pytest.mark.filterwarnings("ignore:subprocess .* is still running:ResourceWarning")
def test_a_process_still_running_when_its_loop_closes_leaves_no_fd_open_and_is_reaped(tmp_path, request, run, pidfds):
    if pidfds and not hasattr(os, "pidfd_open"):
        pytest.skip("pidfds exist only on Linux")
    if not pidfds:
        request.getfixturevalue("without_pidfds")
    deadline = time.monotonic() + 60

    def collected_until(done: Callable[[], bool]) -> bool:
        # once its loop has closed, what holds the call's process and pidfd goes with the garbage collector
        while not done() and time.monotonic() < deadline:
            gc.collect()
            time.sleep(0.05)
        return done()

    # starts what is started once; its loop closes before its process exits, too
    warm_up = run(call_agent_function(stubs.report_pid, mode="subproc"))["pid"]
    assert collected_until(lambda: not _is_running(warm_up))
    gc.collect()
    before = _open_fds()
    # the call returns before its process's leftover cleanup ends, and the loop closes with it
    pid = run(call_agent_function(stubs.leave_cleanup_thread, mode="subproc", marker=str(tmp_path / "m"), delay_s=1.0))
    assert collected_until(lambda: _open_fds() <= before), "its pidfd or streams stayed open"
    assert collected_until(lambda: not _is_running(pid)), "the process never finished its cleanup"

    # Without a pidfd its exit thread reaps it; with one, subprocess does when a process starts after it can be
    # reaped, which can come a moment after it shows as a zombie, while its other threads exit.
    def reaped_by_the_next_start() -> bool:
        subprocess.run([sys.executable, "-c", ""], check=True)
        return _is_reaped(pid)

    assert collected_until(reaped_by_the_next_start), "nothing reaped the process once its loop had closed"


def test_what_the_agent_prints_does_not_reach_the_result(run):
    assert run(call_agent_function(stubs.print_and_return, mode="subproc")) == "returned by the agent"


def test_subproc_raises_the_agent_error_with_its_traceback(run):
    with pytest.raises(ValueError, match="agent failed on purpose") as raised:
        run(call_agent_function(stubs.fail, mode="subproc"))
    assert "in fail" in str(raised.value.__cause__), "the agent process's traceback should be the cause"


def test_an_error_that_cannot_be_rebuilt_arrives_by_name(run):
    with pytest.raises(RuntimeError, match="NeedsKeywordError: agent failed on purpose"):
        run(call_agent_function(stubs.fail_unrebuildably, mode="subproc"))


def test_an_agent_process_that_exits_without_returning_fails_the_call(run):
    with pytest.raises(RuntimeError, match="exited with code 3"):
        run(call_agent_function(stubs.exit_without_returning, mode="subproc"))


def test_an_agent_that_exits_fails_only_its_own_call(run):
    """``sys.exit`` in an agent must not reach the rollout process as ``SystemExit``."""
    with pytest.raises(RuntimeError, match="SystemExit"):
        run(call_agent_function(stubs.call_sys_exit, mode="subproc"))


def test_the_agent_process_shares_the_callers_rollout_limits(run):
    assert run(call_agent_function(stubs.report_limits_scope, mode="subproc")) == current_scope()


def test_cancelling_the_caller_runs_the_agent_cleanup(tmp_path, run):
    """A cancelled episode still gets to close what it opened, such as its sandbox."""
    pid_file, cleaned_up = tmp_path / "agent_pid", tmp_path / "cleaned_up"

    async def cancel_and_watch() -> bool:
        call = asyncio.create_task(
            call_agent_function(
                stubs.wait_until_cancelled, mode="subproc", pid_file=str(pid_file), cleaned_up=str(cleaned_up)
            )
        )
        while not pid_file.exists():
            await asyncio.sleep(0.1)
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call
        return await _wait_until_gone(int(pid_file.read_text()), timeout_s=30)

    assert run(asyncio.wait_for(cancel_and_watch(), timeout=120)), "the cancelled agent never exited"
    assert cleaned_up.exists(), "the cancelled agent never ran its cleanup"


def test_an_agent_that_ignores_cancellation_is_killed_after_the_grace_period(tmp_path, monkeypatch, run):
    monkeypatch.setattr(agent_function, "_CANCEL_GRACE_S", 1.0)
    pid_file = tmp_path / "agent_pid"

    async def cancel_and_watch() -> bool:
        call = asyncio.create_task(
            call_agent_function(stubs.ignore_cancellation, mode="subproc", pid_file=str(pid_file))
        )
        while not pid_file.exists():
            await asyncio.sleep(0.1)
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call
        return await _wait_until_gone(int(pid_file.read_text()), timeout_s=30)

    assert run(asyncio.wait_for(cancel_and_watch(), timeout=120)), "the agent process outlived the grace"


@pytest.mark.skipif(not hasattr(os, "pidfd_open"), reason="pidfds exist only on Linux")
def test_where_pidfd_signals_are_refused_a_cancelled_agent_still_gets_sigterm_and_then_sigkill(
    without_pidfd_signals, tmp_path, monkeypatch, run
):
    test_cancelling_the_caller_runs_the_agent_cleanup(tmp_path, run)  # SIGTERM, on which the agent cleans up
    monkeypatch.setattr(agent_function, "_CANCEL_GRACE_S", 0.5)
    monkeypatch.setattr(agent_function, "_LEFTOVER_CLEANUP_S", 0.5)
    pid_file = tmp_path / "deaf_agent_pid"

    async def cancel_and_watch() -> bool:
        call = asyncio.create_task(call_agent_function(stubs.ignore_sigterm, mode="subproc", pid_file=str(pid_file)))
        while not pid_file.exists():
            await asyncio.sleep(0.1)
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call
        return await _wait_until_gone(int(pid_file.read_text()), timeout_s=30)

    assert run(asyncio.wait_for(cancel_and_watch(), timeout=60)), "the agent process outlived the SIGKILL backstop"
    assert set(without_pidfd_signals) == {signal.SIGTERM, signal.SIGKILL}, "both should have tried the pidfd first"


def test_a_cleanup_thread_finishes_after_the_call_returns(tmp_path, run):
    """The outcome must not wait for a thread the agent left closing a sandbox, nor may the process cut it short."""
    marker = tmp_path / "cleanup_done"

    async def call_and_watch() -> tuple[bool, bool]:
        pid = await call_agent_function(stubs.leave_cleanup_thread, mode="subproc", marker=str(marker), delay_s=2.0)
        returned_first = not marker.exists()
        return returned_first, await _wait_until_gone(pid, timeout_s=30)

    returned_first, exited = run(call_and_watch())
    assert returned_first, "the call waited for the agent's cleanup thread"
    assert exited and marker.exists(), "the agent process exited before its cleanup thread finished"


def test_leftover_cleanup_is_cut_at_its_deadline(monkeypatch, run):
    monkeypatch.setattr(agent_function, "_LEFTOVER_CLEANUP_S", 1.0)

    async def call_and_watch() -> bool:
        pid = await call_agent_function(stubs.leave_endless_thread, mode="subproc")
        return await _wait_until_gone(pid, timeout_s=30)

    assert run(call_and_watch()), "the agent process outlived its leftover-cleanup deadline"


def test_idle_module_pool_workers_do_not_hold_the_process(tmp_path, run):
    """A pool's queued work still runs, then its idle workers exit long before the leftover-cleanup deadline."""
    marker = tmp_path / "logged"

    async def call_and_watch() -> bool:
        pid = await call_agent_function(stubs.leave_module_pool_work, mode="subproc", marker=str(marker), delay_s=1.0)
        return await _wait_until_gone(pid, timeout_s=30)

    assert run(call_and_watch()), "idle pool workers held the agent process"
    assert marker.exists(), "the agent process exited before its pool's queued work ran"


def test_an_idle_module_process_pool_does_not_hold_the_process(run):
    async def call_and_watch() -> bool:
        pid = await call_agent_function(stubs.leave_module_process_pool, mode="subproc")
        return await _wait_until_gone(pid, timeout_s=30)

    assert run(call_and_watch()), "an idle process pool held the agent process"


def test_leftover_cleanup_can_still_use_a_pool(tmp_path, run):
    """Closing a sandbox can need a pool after the call (asyncio's DNS), even from a thread it starts."""
    marker = tmp_path / "used"

    async def call_and_watch() -> bool:
        pid = await call_agent_function(
            stubs.leave_cleanup_using_a_pool, mode="subproc", marker=str(marker), delay_s=1.0
        )
        return await _wait_until_gone(pid, timeout_s=30)

    assert run(call_and_watch()), "the agent process outlived its cleanup"
    assert marker.exists(), "the cleanup could not use a pool after the call"


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="PR_SET_PDEATHSIG exists only on Linux")
def test_the_agent_process_dies_with_the_rollout_process(tmp_path):
    pid_file = tmp_path / "agent_pid"
    rollout = subprocess.Popen(
        [
            sys.executable,
            "-c",
            textwrap.dedent(
                f"""
                import asyncio
                from miles.rollout.agentic.agent_function import call_agent_function
                from miles.utils.test_utils import agent_function_stubs as stubs
                asyncio.run(call_agent_function(stubs.ignore_cancellation, mode="subproc", pid_file={str(pid_file)!r}))
                """
            ),
        ]
    )
    try:
        assert _wait_for(pid_file), "the agent process never started"
    finally:
        rollout.kill()
        rollout.wait()
    assert asyncio.run(_wait_until_gone(int(pid_file.read_text()), timeout_s=10)), "the agent outlived its rollout"
