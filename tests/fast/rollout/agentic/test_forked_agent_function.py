"""A ``forkserver`` agent call forks from a server that preloaded its modules, yet behaves like a ``subproc`` one."""

import asyncio
import concurrent.futures
import contextlib
import errno
import itertools
import os
import resource
import signal
import socket
import subprocess
import sys
import textwrap
import threading
import time

import pytest
from tests.ci.ci_register import register_cpu_ci
from tests.fast.rollout.agentic import test_agent_function as subproc_tests

# subproc's contract tests, which run here with forkserver in place of subproc (see forkserver_in_place_of_subproc)
from tests.fast.rollout.agentic.test_agent_function import (  # noqa: F401
    test_a_cleanup_thread_finishes_after_the_call_returns,
    test_an_agent_process_that_exits_without_returning_fails_the_call,
    test_an_agent_that_exits_fails_only_its_own_call,
    test_an_agent_that_ignores_cancellation_is_killed_after_the_grace_period,
    test_an_error_that_cannot_be_rebuilt_arrives_by_name,
    test_an_idle_module_process_pool_does_not_hold_the_process,
    test_cancelling_the_caller_runs_the_agent_cleanup,
    test_idle_module_pool_workers_do_not_hold_the_process,
    test_leftover_cleanup_can_still_use_a_pool,
    test_leftover_cleanup_is_cut_at_its_deadline,
    test_subproc_raises_the_agent_error_with_its_traceback,
    test_the_agent_process_shares_the_callers_rollout_limits,
    test_what_the_agent_prints_does_not_reach_the_result,
)

from miles.rollout.agentic import forked_agent_function
from miles.rollout.agentic.agent_function import call_agent_function
from miles.utils.test_utils import agent_function_stubs as stubs
from miles.utils.test_utils import forked_agent_function_stubs as forked_stubs

register_cpu_ci(est_time=30, suite="stage-b-cpu", labels=["rollout"])

THREAD_AT_IMPORT = "miles.utils.test_utils.forked_agent_function_thread_at_import"
EXIT_AT_IMPORT = "miles.utils.test_utils.forked_agent_function_exit_at_import"
SLOW_IMPORT = "miles.utils.test_utils.forked_agent_function_slow_import"
CHILD_AT_IMPORT = "miles.utils.test_utils.forked_agent_function_child_at_import"
PRINT_AT_IMPORT = "miles.utils.test_utils.forked_agent_function_print_at_import"
GARBLED_REPORT_AT_IMPORT = "miles.utils.test_utils.forked_agent_function_garbled_report_at_import"


async def _call(module: str, **kwargs) -> dict:
    return await call_agent_function(forked_stubs.report_preloaded, mode="forkserver", preload=[module], **kwargs)


async def _wait_until_exited(module: str, timeout_s: float = 10.0) -> bool:
    # the forkserver is reaped, and so known to have exited, a moment after its pid is gone
    started = forked_agent_function._forkservers[(module, forked_stubs.__name__)]
    deadline = time.monotonic() + timeout_s
    while not forked_agent_function._has_exited(started) and time.monotonic() < deadline:
        await asyncio.sleep(0.05)
    return forked_agent_function._has_exited(started)


@pytest.fixture(autouse=True)
def forkserver_in_place_of_subproc(monkeypatch):
    """The subproc tests imported above make their calls under forkserver, which keeps subproc's contract."""

    async def call(fn, *, mode, **kwargs):
        return await call_agent_function(fn, mode="forkserver" if mode == "subproc" else mode, **kwargs)

    monkeypatch.setattr(subproc_tests, "call_agent_function", call)


def test_forkserver_forks_each_call_from_one_server_that_imported_the_agent_once():
    async def two_calls() -> list[dict]:
        return await asyncio.gather(
            *(call_agent_function(forked_stubs.report_import, mode="forkserver") for _ in range(2))
        )

    first, second = asyncio.run(two_calls())
    assert first["pid"] != second["pid"]
    assert first["ppid"] == second["ppid"] != os.getpid(), "both calls should be forked by one forkserver"
    assert first["imported_by"] == first["ppid"], "the agent's module should be imported in the forkserver"


def test_a_call_sent_while_the_forkserver_channel_is_full_goes_once_there_is_room():
    control, server_end = socket.socketpair()
    control.setblocking(False)
    server_end.setblocking(False)
    for size in (65536, 1):  # fill the buffer to the last byte
        with contextlib.suppress(BlockingIOError):
            while True:
                control.send(b"\0" * size)
    passed, passed_child = socket.socketpair()

    async def send_once_drained() -> None:
        sending = asyncio.ensure_future(forked_agent_function._send_fds(control, [passed_child.fileno()]))
        await asyncio.sleep(0.1)
        assert not sending.done(), "the send should wait while the channel is full"
        with contextlib.suppress(BlockingIOError):
            while True:
                server_end.recv(65536)
        await asyncio.wait_for(sending, 5)

    asyncio.run(send_once_drained())
    for sock in (control, server_end, passed, passed_child):
        sock.close()


def _open_fds() -> int:
    return len(os.listdir("/proc/self/fd"))


async def _settled_fds() -> int:
    # a call's connection stays open until the forkserver sends its process's exit code
    await asyncio.gather(*forked_agent_function._exit_readers)
    return _open_fds()


async def _wait_for_fds(count: int, timeout_s: float = 10.0) -> int:
    deadline = time.monotonic() + timeout_s
    while _open_fds() != count and time.monotonic() < deadline:
        await asyncio.sleep(0.05)
    return _open_fds()


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="counts the process's fds in /proc")
def test_forkserver_calls_leave_no_fd_open():
    async def calls() -> tuple[int, int]:
        await call_agent_function(stubs.report_pid, mode="forkserver")  # starts the forkserver
        before = await _settled_fds()
        await asyncio.gather(*(call_agent_function(stubs.report_pid, mode="forkserver") for _ in range(20)))
        return before, await _wait_for_fds(before)

    before, after = asyncio.run(calls())
    assert after == before


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="counts the process's fds in /proc")
# from cancelled before its streams open to cancelled once they are, through each connection in between
@pytest.mark.parametrize("loop_iterations", range(6))
# a socket left for the garbage collector to close warns from its finalizer
@pytest.mark.filterwarnings("error::ResourceWarning", "error::pytest.PytestUnraisableExceptionWarning")
def test_a_call_cancelled_while_its_streams_open_closes_what_it_opened(monkeypatch, loop_iterations):
    open_streams = forked_agent_function._open_streams

    async def cancelled_while_opening(*args):
        loop, call = asyncio.get_running_loop(), asyncio.current_task()

        def cancel_after(remaining: int) -> None:
            if remaining:
                loop.call_soon(cancel_after, remaining - 1)
            else:
                call.cancel()

        loop.call_soon(cancel_after, loop_iterations)
        return await open_streams(*args)

    async def cancel_while_opening() -> tuple[list[int], int, int]:
        await call_agent_function(stubs.report_pid, mode="forkserver")  # starts the forkserver
        monkeypatch.setattr(forked_agent_function, "_open_streams", cancelled_while_opening)
        before = await _settled_fds()
        with pytest.raises(asyncio.CancelledError):
            await call_agent_function(stubs.report_pid, mode="forkserver")
        # take the fd numbers the cancel freed: a transport closing its fd a second time would close one of these
        pipes = list(itertools.chain.from_iterable(os.pipe() for _ in range(4)))
        await asyncio.sleep(0.05)
        closed_twice = []
        for fd in pipes:
            try:
                os.fstat(fd)
                os.close(fd)
            except OSError:
                closed_twice.append(fd)
        return closed_twice, before, await _wait_for_fds(before)

    closed_twice, before, after = asyncio.run(cancel_while_opening())
    assert not closed_twice, "a socket the cancelled call opened was closed a second time"
    assert after == before, "the cancelled call's sockets should close once its forked process exits"


def test_each_fork_draws_its_own_numpy_random_numbers():
    pytest.importorskip("numpy")
    from miles.utils.test_utils import forked_agent_function_numpy_draw as numpy_draw

    async def draws() -> list[float]:
        return [await call_agent_function(numpy_draw.draw, mode="forkserver") for _ in range(3)]

    assert len(set(asyncio.run(draws()))) == 3, "forks of one server should not repeat numpy's random numbers"


def test_forkserver_preloads_what_the_agent_function_names_for_the_call():
    reported = asyncio.run(
        call_agent_function(
            forked_stubs.report_preloaded, mode="forkserver", preload=["json.tool"], names=["json.tool"]
        )
    )
    assert reported["loaded"] == {"json.tool": True}


def test_an_entry_point_preloads_the_module_it_is_in():
    reported = asyncio.run(
        call_agent_function(
            forked_stubs.report_preloaded, mode="forkserver", preload=["json.tool.main"], names=["json.tool"]
        )
    )
    assert reported["loaded"] == {"json.tool": True}


def test_calls_that_preload_different_modules_fork_from_different_servers():
    async def calls() -> list[dict]:
        return await asyncio.gather(
            *(
                call_agent_function(forked_stubs.report_preloaded, mode="forkserver", preload=[module])
                for module in ("json.tool", "csv", "json.tool")
            )
        )

    json_tool, csv, json_tool_again = asyncio.run(calls())
    assert json_tool["ppid"] == json_tool_again["ppid"] != csv["ppid"]


def test_a_preload_that_starts_a_thread_falls_back_to_subproc(caplog):
    reported = asyncio.run(
        call_agent_function(forked_stubs.report_preloaded, mode="forkserver", preload=[THREAD_AT_IMPORT])
    )
    assert reported["ppid"] == os.getpid(), "the call should fall back to subproc, a process the rollout started"
    assert f"importing {THREAD_AT_IMPORT} started a thread" in caplog.text


def test_a_preload_that_does_not_import_fails_the_call():
    with pytest.raises(RuntimeError, match="could not preload .*no_such_module_for_the_forkserver"):
        asyncio.run(
            call_agent_function(
                forked_stubs.report_preloaded,
                mode="forkserver",
                preload=["no_such_module_for_the_forkserver.Agent.build"],
            )
        )


def test_a_forkserver_that_exits_before_it_is_ready_is_started_again_by_the_next_call(tmp_path, monkeypatch):
    monkeypatch.setenv("MILES_TEST_EXIT_AT_IMPORT_MARKER", str(tmp_path / "exited"))
    with pytest.raises(OSError, match="exited with code 1 before it was ready"):
        asyncio.run(call_agent_function(forked_stubs.report_preloaded, mode="forkserver", preload=[EXIT_AT_IMPORT]))
    reported = asyncio.run(
        call_agent_function(forked_stubs.report_preloaded, mode="forkserver", preload=[EXIT_AT_IMPORT])
    )
    assert reported["ppid"] != os.getpid(), "the call should be forked by a new forkserver"


def test_a_forkserver_that_dies_before_it_forks_the_call_is_replaced(monkeypatch):
    control, server_end = socket.socketpair()
    control.setblocking(False)

    def receive_then_die() -> None:
        _, fds, _, _ = socket.recv_fds(server_end, 1, 3)  # the call; the server dies before it forks
        for fd in fds:
            os.close(fd)
        server_end.close()
        exited.set_result(-signal.SIGKILL)

    exited: concurrent.futures.Future = concurrent.futures.Future()
    threading.Thread(target=receive_then_die, daemon=True).start()
    dying: concurrent.futures.Future = concurrent.futures.Future()
    dying.set_result(forked_agent_function._ForkServer(control, exited))
    monkeypatch.setitem(forked_agent_function._forkservers, ("colorsys", forked_stubs.__name__), dying)

    def call() -> dict:
        return asyncio.run(call_agent_function(forked_stubs.report_preloaded, mode="forkserver", preload=["colorsys"]))

    with pytest.raises(OSError):
        call()
    assert call()["ppid"] != os.getpid(), "the next call should fork from a new forkserver"


def test_a_forkserver_the_rollout_lets_go_of_exits():
    async def call() -> dict:
        return await call_agent_function(forked_stubs.report_preloaded, mode="forkserver", preload=["calendar"])

    server = asyncio.run(call())["ppid"]
    # not monkeypatch.delitem, which would hold the forkserver to restore it
    del forked_agent_function._forkservers[("calendar", forked_stubs.__name__)]
    assert asyncio.run(subproc_tests._wait_until_gone(server, timeout_s=10)), "the forkserver outlived its last caller"


def test_a_call_that_fails_on_a_dead_forkserver_keeps_the_server_that_replaced_it(monkeypatch):
    send_fds = forked_agent_function._send_fds

    async def call() -> dict:
        return await call_agent_function(forked_stubs.report_preloaded, mode="forkserver", preload=["wave"])

    async def late_failure_then_call() -> tuple[int, int]:
        dead = (await call())["ppid"]
        sending, release = asyncio.Event(), asyncio.Event()

        async def held_send(control, fds):
            sending.set()
            await release.wait()
            return await send_fds(control, fds)

        monkeypatch.setattr(forked_agent_function, "_send_fds", held_send)
        late = asyncio.ensure_future(call())
        await sending.wait()
        monkeypatch.setattr(forked_agent_function, "_send_fds", send_fds)
        os.kill(dead, signal.SIGKILL)
        assert await _wait_until_exited("wave")
        replacement = (await call())["ppid"]
        release.set()
        with pytest.raises(OSError):
            await late
        return replacement, (await call())["ppid"]

    replacement, after = asyncio.run(late_failure_then_call())
    assert after == replacement, "the late failure should not drop the forkserver started after the dead one"


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="PR_SET_PDEATHSIG exists only on Linux")
def test_the_forked_agent_process_dies_with_the_rollout_process(tmp_path):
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
                asyncio.run(call_agent_function(stubs.ignore_cancellation, mode="forkserver", pid_file={str(pid_file)!r}))
                """
            ),
        ]
    )
    try:
        assert subproc_tests._wait_for(pid_file), "the agent process never started"
    finally:
        rollout.kill()
        rollout.wait()
    agent_pid = int(pid_file.read_text())
    assert asyncio.run(subproc_tests._wait_until_gone(agent_pid, timeout_s=10)), "the agent outlived its rollout"


def test_a_preload_whose_import_needs_a_missing_module_fails_the_call(tmp_path, monkeypatch):
    harness = tmp_path / "forkserver_test_harness"
    harness.mkdir()
    (harness / "__init__.py").write_text("")
    (harness / "agent.py").write_text("import no_such_dependency_for_the_forkserver\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    with pytest.raises(RuntimeError, match="(?s)could not preload .*no_such_dependency_for_the_forkserver"):
        asyncio.run(_call("forkserver_test_harness.agent.Agent.build"))


def test_a_call_cancelled_while_the_forkserver_starts_leaves_it_to_the_other_calls():
    async def calls() -> tuple[int, int]:
        cancelled = asyncio.ensure_future(_call(SLOW_IMPORT))
        waiting = asyncio.ensure_future(_call(SLOW_IMPORT))
        await asyncio.sleep(0.5)
        cancelled.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancelled
        return (await waiting)["ppid"], (await _call(SLOW_IMPORT))["ppid"]

    server, later = asyncio.run(calls())
    assert server == later != os.getpid(), "the other calls should fork from the server the cancelled call started"


def test_a_forkserver_started_while_the_rollout_holds_over_1024_fds_serves_calls():
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    needed = 1300
    if hard != resource.RLIM_INFINITY and hard < needed:
        pytest.skip(f"needs {needed} fds, the hard limit is {hard}")
    resource.setrlimit(resource.RLIMIT_NOFILE, (max(soft, needed), hard))
    held: list[int] = []
    try:
        while not held or held[-1] < 1100:  # the forkserver's channel then gets an fd number past select's 1024
            held.append(os.open(os.devnull, os.O_RDONLY))
        reported = asyncio.run(_call("quopri"))
    finally:
        for fd in held:
            os.close(fd)
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))
    assert reported["ppid"] != os.getpid()


def test_a_child_the_forkserver_started_itself_does_not_stop_it():
    async def calls() -> tuple[int, int]:
        # the module's helper exits while this call runs, and the forkserver reaps it with the call's process
        first = (await _call(CHILD_AT_IMPORT, sleep_s=1.5))["ppid"]
        return first, (await _call(CHILD_AT_IMPORT))["ppid"]

    first, second = asyncio.run(calls())
    assert first == second != os.getpid()


def test_what_a_preload_prints_is_written_once(capfd):
    from miles.utils.test_utils.forked_agent_function_print_at_import import PRINTED

    async def calls() -> None:
        await asyncio.gather(*(_call(PRINT_AT_IMPORT) for _ in range(3)))

    capfd.readouterr()
    asyncio.run(calls())
    out, err = capfd.readouterr()
    assert (out + err).count(PRINTED) == 1


def test_the_calls_after_a_forkserver_died_go_to_a_new_one():
    async def calls() -> tuple[int, set[int]]:
        dead = (await _call("sched"))["ppid"]
        os.kill(dead, signal.SIGKILL)
        assert await _wait_until_exited("sched")
        step = await asyncio.gather(*(_call("sched") for _ in range(8)))
        return dead, {reported["ppid"] for reported in step}

    dead, servers = asyncio.run(calls())
    assert len(servers) == 1 and dead not in servers, "every call of the step should fork from one new forkserver"


def test_a_call_that_cannot_open_its_sockets_keeps_the_forkserver(monkeypatch):
    socketpair = socket.socketpair

    def no_fd_left(*args, **kwargs):
        monkeypatch.setattr(socket, "socketpair", socketpair)
        raise OSError(errno.EMFILE, "Too many open files")

    async def calls() -> tuple[int, int]:
        server = (await _call("shlex"))["ppid"]
        monkeypatch.setattr(socket, "socketpair", no_fd_left)
        with pytest.raises(OSError, match="Too many open files"):
            await _call("shlex")
        return server, (await _call("shlex"))["ppid"]

    server, after = asyncio.run(calls())
    assert after == server, "a call that failed in the rollout process should leave the forkserver in place"


def test_a_call_the_forkserver_cannot_fork_fails_alone(monkeypatch):
    control, server_end = socket.socketpair()
    control.setblocking(False)

    def refuse_to_fork() -> None:
        _, fds, _, _ = socket.recv_fds(server_end, 1, 3)
        connection = socket.socket(fileno=fds[0])
        for fd in fds[1:]:
            os.close(fd)
        connection.sendall((-errno.EAGAIN).to_bytes(8, "big", signed=True))
        connection.close()

    threading.Thread(target=refuse_to_fork, daemon=True).start()
    running: concurrent.futures.Future = concurrent.futures.Future()  # never set: the forkserver still runs
    started: concurrent.futures.Future = concurrent.futures.Future()
    started.set_result(forked_agent_function._ForkServer(control, running))
    key = ("getopt", forked_stubs.__name__)
    monkeypatch.setitem(forked_agent_function._forkservers, key, started)
    with pytest.raises(BlockingIOError, match="could not fork the call"):
        asyncio.run(asyncio.wait_for(_call("getopt"), 30))
    assert forked_agent_function._forkservers[key] is started, "the forkserver should still take the other calls"
    server_end.close()


def test_the_forkserver_answers_a_call_it_cannot_fork_with_the_errno(monkeypatch):
    def no_process_left() -> int:
        raise OSError(errno.EAGAIN, "Resource temporarily unavailable")

    monkeypatch.setattr(os, "fork", no_process_left)
    assert forked_agent_function._fork_call(0, [5, 6], inherited=[], pipe=(7, 8)) == -errno.EAGAIN
    # a message cut short, without the call's stdin or stdout
    assert forked_agent_function._fork_call(0, [5], inherited=[], pipe=(7, 8)) == -errno.EMFILE


def test_a_forkserver_whose_report_is_cut_short_fails_the_call():
    with pytest.raises(ConnectionError, match="before it was ready"):
        asyncio.run(asyncio.wait_for(_call(GARBLED_REPORT_AT_IMPORT), 30))
