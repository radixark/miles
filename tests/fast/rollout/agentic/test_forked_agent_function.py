"""A ``forkserver`` agent call forks from a server that preloaded its modules, yet behaves like a ``subproc`` one."""

import asyncio
import concurrent.futures
import contextlib
import errno
import importlib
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
import uuid
from collections.abc import Callable

import pytest
from tests.ci.ci_register import register_cpu_ci
from tests.fast.rollout.agentic import test_agent_function as subproc_tests

# subproc's contract tests, which run here with forkserver in place of subproc (see forkserver_in_place_of_subproc).
# Not its module process pool test: that pool is made at import, so under forkserver every fork shares its pipes and
# locks, which the docs tell agents to avoid; test_an_idle_process_pool_made_on_first_use_does_not_hold_the_process
# stands in for it.
from tests.fast.rollout.agentic.test_agent_function import (  # noqa: F401
    test_a_cleanup_thread_finishes_after_the_call_returns,
    test_an_agent_process_that_exits_without_returning_fails_the_call,
    test_an_agent_that_exits_fails_only_its_own_call,
    test_an_agent_that_ignores_cancellation_is_killed_after_the_grace_period,
    test_an_error_that_cannot_be_rebuilt_arrives_by_name,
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

register_cpu_ci(est_time=50, suite="stage-b-cpu", labels=["rollout"])

# Each test that starts a forkserver costs that server's start-up, so tests share one where they leave it as they
# found it. Those that kill or drop their server, or need it fresh, preload modules of their own.
SHARED = "json.tool.main"
KILLED = "wave"  # preloaded by the tests that kill its forkserver, each starting from the one before's replacement


async def _call(module: str, **kwargs) -> dict:
    return await call_agent_function(forked_stubs.report_preloaded, mode="forkserver", preload=[module], **kwargs)


async def _wait_until_exited(module: str, timeout_s: float = 10.0) -> bool:
    # the forkserver is reaped, and so known to have exited, a moment after its pid is gone
    started = forked_agent_function._forkservers[(module, forked_stubs.__name__)]
    deadline = time.monotonic() + timeout_s
    while not forked_agent_function._has_exited(started) and time.monotonic() < deadline:
        await asyncio.sleep(0.05)
    return forked_agent_function._has_exited(started)


@pytest.fixture
def write_module(tmp_path, monkeypatch) -> Callable[[str], str]:
    """Write a module for a forkserver to preload, named so that no other test's forkserver has it."""
    monkeypatch.syspath_prepend(str(tmp_path))  # forkservers take the rollout's import path when they start

    def write(source: str) -> str:
        name = f"forkserver_test_{uuid.uuid4().hex}"
        (tmp_path / f"{name}.py").write_text(textwrap.dedent(source))
        importlib.invalidate_caches()
        return name

    return write


@pytest.fixture(autouse=True)
def forkserver_in_place_of_subproc(monkeypatch):
    """The subproc tests imported above make their calls under forkserver, which keeps subproc's contract."""

    async def call(fn, *, mode, **kwargs):
        return await call_agent_function(fn, mode="forkserver" if mode == "subproc" else mode, **kwargs)

    monkeypatch.setattr(subproc_tests, "call_agent_function", call)


def test_forkserver_forks_each_call_from_one_server_that_imported_the_agent_once(run):
    async def two_calls() -> list[dict]:
        return await asyncio.gather(
            *(call_agent_function(forked_stubs.report_import, mode="forkserver") for _ in range(2))
        )

    first, second = run(two_calls())
    assert first["pid"] != second["pid"]
    assert first["ppid"] == second["ppid"] != os.getpid(), "both calls should be forked by one forkserver"
    assert first["imported_by"] == first["ppid"], "the agent's module should be imported in the forkserver"


def test_a_call_sent_while_the_forkserver_channel_is_full_goes_once_there_is_room(run):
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

    run(send_once_drained())
    for sock in (control, server_end, passed, passed_child):
        sock.close()


async def _settled_fds() -> set[int]:
    # a call's connection stays open until the forkserver sends its process's exit code
    await asyncio.gather(*forked_agent_function._exit_readers)
    return subproc_tests._open_fds()


def test_forkserver_calls_leave_no_fd_open(run):
    async def calls() -> tuple[set[int], set[int]]:
        await call_agent_function(stubs.report_pid, mode="forkserver")  # starts the forkserver
        before = await _settled_fds()
        await asyncio.gather(*(call_agent_function(stubs.report_pid, mode="forkserver") for _ in range(20)))
        return before, await subproc_tests._wait_for_fds(before)

    before, after = run(calls())
    assert after == before


# from cancelled before its streams open to cancelled once they are, through each connection in between
@pytest.mark.parametrize("loop_iterations", range(6))
# a socket left for the garbage collector to close warns from its finalizer
@pytest.mark.filterwarnings("error::ResourceWarning", "error::pytest.PytestUnraisableExceptionWarning")
def test_a_call_cancelled_while_its_streams_open_closes_what_it_opened(monkeypatch, loop_iterations, run):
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

    async def cancel_while_opening() -> tuple[list[int], set[int], set[int]]:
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
        return closed_twice, before, await subproc_tests._wait_for_fds(before)

    closed_twice, before, after = run(cancel_while_opening())
    assert not closed_twice, "a socket the cancelled call opened was closed a second time"
    assert after == before, "the cancelled call's sockets should close once its forked process exits"


def test_each_fork_draws_its_own_numpy_random_numbers(write_module):
    pytest.importorskip("numpy")
    # imports numpy's global generator, as an agent stack would, before the forkserver forks
    numpy_draw = importlib.import_module(
        write_module(
            """
            import numpy.random

            async def draw(**kwargs) -> float:
                return float(numpy.random.random_sample())
            """
        )
    )

    async def draws() -> list[float]:
        return [await call_agent_function(numpy_draw.draw, mode="forkserver") for _ in range(3)]

    assert len(set(asyncio.run(draws()))) == 3, "forks of one server should not repeat numpy's random numbers"


def test_forkserver_preloads_the_module_of_the_entry_point_the_agent_function_names():
    reported = asyncio.run(_call(SHARED, names=["json.tool"]))
    assert reported["loaded"] == {"json.tool": True}


def test_a_preloaded_entry_point_that_is_not_in_its_module_fails_the_call():
    with pytest.raises(RuntimeError, match="(?s)could not preload .*no_such_entry_point_for_the_forkserver"):
        asyncio.run(_call("json.tool.no_such_entry_point_for_the_forkserver"))


def test_calls_that_preload_different_modules_fork_from_different_servers():
    async def calls() -> list[dict]:
        return await asyncio.gather(*(_call(module) for module in (SHARED, "csv", SHARED)))

    shared, csv, shared_again = asyncio.run(calls())
    assert shared["ppid"] == shared_again["ppid"] != csv["ppid"]


def test_a_preload_that_starts_a_thread_falls_back_to_subproc(caplog, write_module):
    module = write_module(
        """
        import threading, time

        threading.Thread(target=time.sleep, args=(3600,), daemon=True).start()
        """
    )
    reported = asyncio.run(_call(module))
    assert reported["ppid"] == os.getpid(), "the call should fall back to subproc, a process the rollout started"
    assert f"importing {module} started a thread" in caplog.text


def test_a_preload_that_does_not_import_fails_the_call():
    with pytest.raises(RuntimeError, match="could not preload .*no_such_module_for_the_forkserver"):
        asyncio.run(
            call_agent_function(
                forked_stubs.report_preloaded,
                mode="forkserver",
                preload=["no_such_module_for_the_forkserver.Agent.build"],
            )
        )


def test_a_forkserver_that_exits_before_it_is_ready_is_started_again_by_the_next_call(tmp_path, write_module):
    # exits the first process that imports it, as an out-of-memory kill would
    module = write_module(
        f"""
        import os
        from pathlib import Path

        if not (marker := Path({str(tmp_path / "exited")!r})).exists():
            marker.touch()
            os._exit(1)
        """
    )
    with pytest.raises(OSError, match="exited with code 1 before it was ready"):
        asyncio.run(_call(module))
    assert asyncio.run(_call(module))["ppid"] != os.getpid(), "the call should be forked by a new forkserver"


def test_a_forkserver_that_dies_before_it_forks_the_call_is_replaced(monkeypatch, run):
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
        return run(_call("colorsys"))

    with pytest.raises(OSError):
        call()
    assert call()["ppid"] != os.getpid(), "the next call should fork from a new forkserver"


def test_a_forkserver_the_rollout_lets_go_of_exits():
    server = asyncio.run(_call("calendar"))["ppid"]
    # not monkeypatch.delitem, which would hold the forkserver to restore it
    del forked_agent_function._forkservers[("calendar", forked_stubs.__name__)]
    assert asyncio.run(subproc_tests._wait_until_gone(server, timeout_s=10)), "the forkserver outlived its last caller"


def test_a_call_that_fails_on_a_dead_forkserver_keeps_the_server_that_replaced_it(monkeypatch, run):
    send_fds = forked_agent_function._send_fds

    async def call() -> dict:
        return await _call(KILLED)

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
        assert await _wait_until_exited(KILLED)
        replacement = (await call())["ppid"]
        release.set()
        with pytest.raises(OSError):
            await late
        return replacement, (await call())["ppid"]

    replacement, after = run(late_failure_then_call())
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


def test_a_call_cancelled_while_the_forkserver_starts_leaves_it_to_the_other_calls(write_module, run):
    slow_import = write_module("import time\n\ntime.sleep(2)\n")

    async def calls() -> tuple[int, int]:
        cancelled = asyncio.ensure_future(_call(slow_import))
        waiting = asyncio.ensure_future(_call(slow_import))
        await asyncio.sleep(0.5)
        cancelled.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancelled
        return (await waiting)["ppid"], (await _call(slow_import))["ppid"]

    server, later = run(calls())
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


def test_a_child_the_forkserver_started_itself_does_not_stop_it(write_module):
    # launches a short-lived helper at import
    module = write_module(
        """
        import subprocess, sys

        _HELPER = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(0.5)"])
        """
    )

    async def calls() -> tuple[int, int]:
        # the module's helper exits while this call runs, and the forkserver reaps it with the call's process
        first = (await _call(module, sleep_s=1.5))["ppid"]
        return first, (await _call(module))["ppid"]

    first, second = asyncio.run(calls())
    assert first == second != os.getpid()


def test_what_a_preload_prints_is_written_once(capfd, write_module):
    printed = "printed by a module the forkserver preloads"
    module = write_module(f"print({printed!r})\n")

    async def calls() -> None:
        await asyncio.gather(*(_call(module) for _ in range(3)))

    capfd.readouterr()
    asyncio.run(calls())
    out, err = capfd.readouterr()
    assert (out + err).count(printed) == 1


def test_the_calls_after_a_forkserver_died_go_to_a_new_one(run):
    async def calls() -> tuple[int, set[int]]:
        dead = (await _call(KILLED))["ppid"]
        os.kill(dead, signal.SIGKILL)
        assert await _wait_until_exited(KILLED)
        step = await asyncio.gather(*(_call(KILLED) for _ in range(8)))
        return dead, {reported["ppid"] for reported in step}

    dead, servers = run(calls())
    assert len(servers) == 1 and dead not in servers, "every call of the step should fork from one new forkserver"


def test_a_call_that_cannot_open_its_sockets_keeps_the_forkserver(monkeypatch, run):
    socketpair = socket.socketpair

    def no_fd_left(*args, **kwargs):
        monkeypatch.setattr(socket, "socketpair", socketpair)
        raise OSError(errno.EMFILE, "Too many open files")

    async def calls() -> tuple[int, int]:
        server = (await _call(SHARED))["ppid"]
        monkeypatch.setattr(socket, "socketpair", no_fd_left)
        with pytest.raises(OSError, match="Too many open files"):
            await _call(SHARED)
        return server, (await _call(SHARED))["ppid"]

    server, after = run(calls())
    assert after == server, "a call that failed in the rollout process should leave the forkserver in place"


def test_a_call_the_forkserver_cannot_fork_fails_alone(monkeypatch, run):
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
        run(asyncio.wait_for(_call("getopt"), 30))
    assert forked_agent_function._forkservers[key] is started, "the forkserver should still take the other calls"
    server_end.close()


@pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="Linux delivers a message whose fds find no free one without them; macOS fails the receive instead",
)
def test_a_call_that_finds_the_forkserver_without_a_free_fd_fails_rather_than_waits(run, write_module):
    # takes every fd left when the server starts polling, after it opened the last fd of its own
    module = write_module(
        """
        import os, resource, select

        _poll = select.poll

        def _take_every_fd_left_then_poll():
            select.poll = _poll
            _, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
            resource.setrlimit(resource.RLIMIT_NOFILE, (64, hard))
            try:
                while True:
                    os.open(os.devnull, os.O_RDONLY)
            except OSError:
                return _poll()

        select.poll = _take_every_fd_left_then_poll
        """
    )

    async def calls() -> None:
        for _ in range(2):  # the first call leaves the server able to answer the next
            with pytest.raises(OSError) as raised:
                await asyncio.wait_for(_call(module), 30)
            assert raised.value.errno == errno.EMFILE, "the call should fail at once, not wait for an answer"
            started = forked_agent_function._forkservers[(module, forked_stubs.__name__)]
            assert not forked_agent_function._has_exited(started), "the forkserver should stay for the other calls"

    run(calls())


def test_the_forkserver_answers_a_call_it_cannot_fork_with_the_errno(monkeypatch):
    def no_process_left() -> int:
        raise OSError(errno.EAGAIN, "Resource temporarily unavailable")

    monkeypatch.setattr(os, "fork", no_process_left)
    assert forked_agent_function._fork_call(0, [5, 6], inherited=[], own_fds=(7, 8, 9)) == -errno.EAGAIN
    # a message cut short, without the call's stdin or stdout
    assert forked_agent_function._fork_call(0, [5], inherited=[], own_fds=(7, 8, 9)) == -errno.EMFILE


def test_a_forkserver_whose_report_is_cut_short_fails_the_call(write_module):
    # writes the start of a pickle on the forkserver's channel, then exits
    module = write_module(
        r"""
        import os, sys

        os.write(int(sys.argv[2]), b"\x80\x04\x95")
        os._exit(1)
        """
    )
    with pytest.raises(ConnectionError, match="before it was ready"):
        asyncio.run(asyncio.wait_for(_call(module), 30))


def test_a_preload_that_closes_stdin_and_stdout_does_not_stop_the_calls(write_module):
    module = write_module("import os\n\nos.close(0)\nos.close(1)\n")
    assert asyncio.run(_call(module))["ppid"] != os.getpid()


# what a forked process does when a call's socket arrived on fd 1 (stdin) or fd 0 (stdout)
@pytest.mark.parametrize("taken", ["call_on_1", "result_on_0"])
def test_a_call_whose_sockets_arrive_on_fd_0_or_1_still_gets_them_as_stdin_and_stdout(taken):
    script = textwrap.dedent(
        f"""
        import os
        from miles.rollout.agentic.forked_agent_function import _make_stdio

        call_r, call_w = os.pipe()
        result_r, result_w = os.pipe()
        os.close(0)
        os.close(1)
        if {taken!r} == "call_on_1":
            call_r = os.dup2(call_r, 1)
        else:
            result_w = os.dup2(result_w, 0)
        _make_stdio(call_r, result_w)
        os.write(call_w, b"in")
        assert os.read(0, 2) == b"in"
        os.write(1, b"out")
        assert os.read(result_r, 3) == b"out"
        """
    )
    subprocess.run([sys.executable, "-c", script], check=True, timeout=30)


def test_an_idle_process_pool_made_on_first_use_does_not_hold_the_process(run):
    async def call_and_watch() -> bool:
        pid = await call_agent_function(forked_stubs.leave_process_pool_made_on_first_use, mode="forkserver")
        return await subproc_tests._wait_until_gone(pid, timeout_s=30)

    assert run(call_and_watch()), "an idle process pool held the agent process"


def test_a_call_whose_forkserver_dies_before_answering_stops_watching_the_socket_it_closes(monkeypatch, run):
    control, server_end = socket.socketpair()
    control.setblocking(False)
    held: list[int] = []

    def receive_then_die() -> None:
        # the call's fds stay open, as in the forked processes of a server that died: no EOF reaches the call
        _, fds, _, _ = socket.recv_fds(server_end, 1, 3)
        held.extend(fds)
        exited.set_result(-signal.SIGKILL)

    exited: concurrent.futures.Future = concurrent.futures.Future()
    threading.Thread(target=receive_then_die, daemon=True).start()
    dying: concurrent.futures.Future = concurrent.futures.Future()
    dying.set_result(forked_agent_function._ForkServer(control, exited))
    monkeypatch.setitem(forked_agent_function._forkservers, ("cmd", forked_stubs.__name__), dying)

    async def fail_then_watch() -> list[str]:
        with pytest.raises(OSError):
            await _call("cmd")
        # In the same loop iteration, so the fd numbers the failed call freed are taken again: one the loop still
        # watched for the call cannot be watched for its new socket.
        loop, failures = asyncio.get_running_loop(), []
        for sock in [sock for _ in range(4) for sock in socket.socketpair()]:
            try:
                loop.add_writer(sock.fileno(), lambda: None)
                loop.remove_writer(sock.fileno())
            except OSError as error:
                failures.append(f"fd {sock.fileno()}: {error!r}")
            sock.close()
        return failures

    try:
        assert run(fail_then_watch()) == [], "the loop still watched a socket the failed call had closed"
    finally:
        for fd in held:
            os.close(fd)
        control.close()
        server_end.close()


def test_a_forkserver_that_exits_before_it_is_ready_after_its_starter_was_cancelled_is_replaced(
    tmp_path, write_module
):
    # imports slowly, so the call that starts its server can be cancelled first, then exits the first process
    module = write_module(
        f"""
        import os, time
        from pathlib import Path

        time.sleep(1)
        if not (marker := Path({str(tmp_path / "exited")!r})).exists():
            marker.touch()
            os._exit(1)
        """
    )

    async def cancel_the_starter_then_call() -> set[int]:
        starter = asyncio.ensure_future(_call(module))
        await asyncio.sleep(0.3)
        starter.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await starter
        started = forked_agent_function._forkservers[(module, forked_stubs.__name__)]
        deadline = time.monotonic() + 30
        while not started.done() and time.monotonic() < deadline:
            await asyncio.sleep(0.05)
        assert isinstance(started.exception(), ConnectionError)
        step = await asyncio.gather(*(_call(module) for _ in range(4)))
        return {reported["ppid"] for reported in step}

    servers = asyncio.run(cancel_the_starter_then_call())
    assert len(servers) == 1 and os.getpid() not in servers, "the step should fork from one new forkserver"
