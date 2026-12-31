"""Call a custom agent function on the rollout loop or in a child process of its own.

Every sample's agent function runs concurrently in the rollout process. On one
event loop, a synchronous step in one episode (a large response to parse, a slow
file write) stalls every other episode, long enough under many episodes for their
sandbox SDK requests to time out. ``subproc`` gives each call a fresh child
process, so a slow step, a crash or leaked state stays inside its own episode.
It is a plain subprocess rather than a Ray task because
``--cluster-backend kubernetes`` runs the rollout without Ray. ``forkserver``
(``forked_agent_function``) forks the same process from a server that preloaded
the agent's modules.
"""

import asyncio
import contextlib
import ctypes
import errno
import logging
import os
import pickle
import signal
import socket
import subprocess
import sys
import threading
import traceback
import weakref
from collections.abc import Awaitable, Callable
from typing import Any, BinaryIO, NoReturn

from miles.rollout.agentic import rollout_limits
from miles.utils.logging_utils import configure_logger_raw

logger = logging.getLogger(__name__)

AGENT_FUNCTION_MODES = ("subproc", "inline", "forkserver")

# A cancelled agent gets this long to run its own cleanup (closing its sandbox) before its process exits.
_CANCEL_GRACE_S = 120.0
# Once the call is over, cleanup the agent left running (a thread closing a sandbox) gets this long.
_LEFTOVER_CLEANUP_S = 600.0

# the child takes the rollout's import path before it imports anything from miles
_CHILD_BOOTSTRAP = (
    "import pickle, sys; sys.path[:] = pickle.load(sys.stdin.buffer); "
    "from miles.rollout.agentic.agent_function import _child_main; _child_main(int(sys.argv[1]))"
)

_PR_SET_PDEATHSIG = 1

# frames on the child's stdout: a report sent while the call runs, or the call's outcome
_REPORT_FRAME, _OUTCOME_FRAME = b"r", b"o"
_FRAME_HEADER_BYTES = 9  # frame kind + 8-byte payload length


class _ResultPipe:
    """The child's stdout, a socket to the caller; agent threads may report concurrently."""

    def __init__(self, file: BinaryIO):
        self._file = file
        self._lock = threading.Lock()

    def send(self, kind: bytes, payload: bytes) -> None:
        with self._lock:
            if self._file.closed:
                return  # the call is over and the caller has stopped reading
            self._file.write(kind + len(payload).to_bytes(8, "big") + payload)
            self._file.flush()

    def close(self) -> None:
        with self._lock:
            self._file.close()


# set in an agent process only, under ``subproc`` or ``forkserver`` (see report_to_caller)
_result_pipe: _ResultPipe | None = None


class _RemoteTraceback(Exception):
    """The agent process's traceback, chained under the error it raised, as concurrent.futures does."""

    def __init__(self, tb: str):
        super().__init__(tb)
        self.tb = tb

    def __str__(self) -> str:
        return self.tb


def report_to_caller(item: Any) -> bool:
    """Send a picklable ``item`` to the process that made this agent call, under ``subproc`` or ``forkserver``.

    The caller gets it right away, while the call still runs, through ``on_child_reports``.
    Returns False, sending nothing, when not inside such an agent call."""
    if _result_pipe is None:
        return False
    _result_pipe.send(_REPORT_FRAME, pickle.dumps(item))
    return True


async def call_agent_function(
    fn: Callable[..., Awaitable[Any]],
    *,
    mode: str,
    on_child_reports: Callable[[list[Any]], None] | None = None,
    **kwargs: Any,
) -> Any:
    """Await ``fn(**kwargs)`` on this loop (``inline``) or in a child process of its own (``subproc``,
    ``forkserver``).

    Under ``subproc`` and ``forkserver``, ``on_child_reports`` receives each item the agent sends with
    ``report_to_caller``."""
    if mode == "inline":
        return await fn(**kwargs)
    # pickled before the process starts, so an unpicklable argument fails here
    call = pickle.dumps(sys.path) + pickle.dumps((fn, kwargs, _CANCEL_GRACE_S, _LEFTOVER_CLEANUP_S))
    env = {**os.environ, rollout_limits.SCOPE_ENV_VAR: rollout_limits.current_scope()}
    proc = None
    if mode == "forkserver":
        # imported here, since it imports this module for the processes it forks
        from miles.rollout.agentic import forked_agent_function

        proc = await forked_agent_function.fork_agent_process(fn, kwargs, env)
    if proc is None:  # subproc, or a forkserver that cannot fork safely
        proc = await _start_agent_process(env)
    try:
        await _send_call(proc, call)
        # not cancelled with the call, so reports from the agent's cancel cleanup (its teardown) still arrive
        output = await asyncio.shield(_read_results(proc, on_child_reports))
    except asyncio.CancelledError:
        _terminate(proc)
        raise
    if output is None:
        returncode = await proc.wait()
        raise RuntimeError(f"The agent process exited with code {returncode} before returning a result")
    return _unpack_outcome(output)


class _AgentProcess:
    """What ``call_agent_function`` needs of ``asyncio.subprocess.Process``, for a process ``Popen`` started."""

    def __init__(
        self,
        popen: subprocess.Popen,
        stdin: asyncio.StreamWriter,
        stdout: asyncio.StreamReader,
        exited: asyncio.Future[int],
        pidfd: "_Pidfd | None",
    ):
        self._popen = popen
        self.pid = popen.pid
        self.stdin = stdin
        self.stdout = stdout
        self._exited = exited
        self._pidfd = pidfd

    @property
    def returncode(self) -> int | None:
        return self._exited.result() if self._exited.done() else None

    async def wait(self) -> int:
        return await asyncio.shield(self._exited)

    def send_signal(self, sig: signal.Signals) -> None:
        # Through the pidfd until the process is reaped, so a process that took its pid cannot get the signal. The
        # loop reaps it and closes the pidfd on this thread, the loop's, so the pidfd cannot close in between.
        if self._pidfd is not None and self._pidfd.fd is not None:
            try:
                signal.pidfd_send_signal(self._pidfd.fd, sig)
                return
            except OSError as error:  # a sandbox can allow pidfd_open and still refuse this
                if error.errno not in _PIDFD_REFUSED:
                    raise
            # By pid instead: with its pidfd open the process is not reaped yet, so the pid is still its own, unless
            # other code in this process reaps children it did not start.
            os.kill(self.pid, sig)
            return
        # Popen skips a process it has already reaped. Without a pidfd, while the exit thread is still inside its
        # wait, Popen cannot check and signals anyway: a pid reused in the moment between the exit and the reap would
        # get it, as with asyncio's ThreadedChildWatcher.
        self._popen.send_signal(sig)


class _ClosingOnEof(asyncio.StreamReaderProtocol):
    def eof_received(self) -> bool:
        super().eof_received()
        return False  # the transport closes itself, since nothing is written back on it


async def _start_agent_process(env: dict[str, str]) -> _AgentProcess:
    """Start the agent process with ``Popen`` rather than the loop's subprocess support.

    Under Ray, the rollout loop runs on uvloop wherever uvloop is installed: Ray's worker process sets uvloop's event
    loop policy at startup unless ``RAY_USE_UVLOOP=0``. uvloop starts a subprocess by forking the whole rollout process, on the
    loop itself: each start takes time that grows with the rollout process's memory (about 20 ms per GB on a cloud
    VM), and a step starts its processes one after another before any of them has its call. ``Popen`` starts one
    with vfork, in milliseconds whatever the memory."""
    loop = asyncio.get_running_loop()
    # Socket pairs, not pipes: the loop takes a pipe as a file object, and uvloop closes the pipe's fd and then
    # that file object, closing again whatever took the fd's number in between.
    stdin, stdin_child = socket.socketpair()
    stdout, stdout_child = socket.socketpair()
    try:
        # connected before the process starts, so a call cancelled here leaves no process behind
        writer, reader, reading = await _open_streams(stdin, stdout)
        popen: subprocess.Popen | None = None
        pidfd: _Pidfd | None = None
        try:
            popen = subprocess.Popen(
                [sys.executable, "-c", _CHILD_BOOTSTRAP, str(os.getpid())],
                stdin=stdin_child.fileno(),
                stdout=stdout_child.fileno(),
                env=env,
            )
            exited: asyncio.Future[int] = loop.create_future()
            if (pidfd_number := _open_pidfd(popen.pid)) is not None:
                pidfd = _Pidfd(pidfd_number)
                # readable once the process exits, so the loop reaps it without a thread of its own
                loop.add_reader(pidfd_number, _reap, popen, pidfd, exited)
            else:
                # a thread per process waits for its exit, as asyncio's ThreadedChildWatcher does
                threading.Thread(target=_wait_for_exit, args=(popen, loop, exited), daemon=True).start()
        except BaseException:
            writer.close()
            reading.close()
            if pidfd is not None:
                pidfd.close()
            if popen is not None:  # nothing waits for it, as when the process is at its thread limit
                popen.kill()
                popen.wait()
            raise
    finally:
        stdin_child.close()
        stdout_child.close()
    return _AgentProcess(popen, writer, reader, exited, pidfd)


async def _open_streams(
    stdin: socket.socket, stdout: socket.socket
) -> tuple[asyncio.StreamWriter, asyncio.StreamReader, asyncio.BaseTransport]:
    """A writer on ``stdin`` and a reader of ``stdout``, this process's ends of a child's socket pairs.

    Also returns the reader's transport, for a caller that must close the streams before anything reads them."""
    loop = asyncio.get_running_loop()
    writer: asyncio.StreamWriter | None = None
    reading: asyncio.BaseTransport | None = None
    try:
        _, writer = await asyncio.open_connection(sock=stdin)
        reader = asyncio.StreamReader()
        reading, _ = await loop.create_connection(lambda: _ClosingOnEof(reader), sock=stdout)
    except BaseException:
        # a transport, once made, owns its socket
        (writer if writer is not None else stdin).close()
        (reading if reading is not None else stdout).close()
        raise
    return writer, reader, reading


# what a system without pidfds, or a sandbox that refuses them, fails a pidfd call with
_PIDFD_REFUSED = (errno.ENOSYS, errno.EPERM, errno.EACCES)


def _open_pidfd(pid: int) -> int | None:
    """A pidfd for ``pid``, or None where there is none: macOS, Linux before 5.3, a sandbox that refuses it."""
    pidfd_open = getattr(os, "pidfd_open", None)  # config-access-exempt: os.pidfd_open exists only on Linux
    if pidfd_open is None:
        return None
    try:
        return pidfd_open(pid)
    except OSError as error:
        if error.errno in _PIDFD_REFUSED:
            return None
        raise


class _Pidfd:
    """A process's pidfd: closed once the loop has reaped the process, or once dropped if the loop closed first.

    The rollout's loop runs until its process exits; a caller's own loop can close while an agent process still runs
    its leftover cleanup. The pidfd then closes with the process's last reference, and ``subprocess`` reaps the
    process when the next one starts."""

    def __init__(self, fd: int):
        self.fd: int | None = fd
        self._close = weakref.finalize(self, os.close, fd)

    def close(self) -> None:
        self._close()  # closes the fd at most once
        self.fd = None


def _reap(popen: subprocess.Popen, pidfd: _Pidfd, exited: asyncio.Future[int]) -> None:
    asyncio.get_running_loop().remove_reader(pidfd.fd)
    returncode = popen.wait()  # readable once the process has exited, so this only reaps it
    pidfd.close()
    _set_exit(exited, returncode)


def _wait_for_exit(popen: subprocess.Popen, loop: asyncio.AbstractEventLoop, exited: asyncio.Future[int]) -> None:
    returncode = popen.wait()
    with contextlib.suppress(RuntimeError):  # the loop closed first
        loop.call_soon_threadsafe(_set_exit, exited, returncode)


def _set_exit(exited: asyncio.Future[int], returncode: int) -> None:
    if not exited.done():
        exited.set_result(returncode)


async def _send_call(proc: _AgentProcess, call: bytes) -> None:
    try:
        proc.stdin.write(call)
        await proc.stdin.drain()
    except (BrokenPipeError, ConnectionResetError):
        pass  # the agent process died before reading its call; its exit code says why
    finally:
        proc.stdin.close()


async def _read_results(proc: _AgentProcess, on_child_reports: Callable[[list[Any]], None] | None) -> bytes | None:
    """Pass on reports as they arrive and return the pickled outcome, or None if none came.

    The outcome arrives before the process finishes its leftover cleanup."""
    while True:
        try:
            header = await proc.stdout.readexactly(_FRAME_HEADER_BYTES)
            payload = await proc.stdout.readexactly(int.from_bytes(header[1:], "big"))
        except asyncio.IncompleteReadError:
            return None
        if header[:1] == _OUTCOME_FRAME:
            return payload
        if on_child_reports is not None:
            try:
                on_child_reports([pickle.loads(payload)])
            except Exception:
                logger.exception("handling a report from the agent process failed")


def _terminate(proc: _AgentProcess) -> None:
    _send_signal(proc, signal.SIGTERM)  # the agent process cancels the agent and enforces both deadlines itself
    # a backstop for an agent process that cannot run Python to enforce them, such as one stuck holding the GIL
    asyncio.get_running_loop().call_later(_CANCEL_GRACE_S + _LEFTOVER_CLEANUP_S, _send_signal, proc, signal.SIGKILL)


def _send_signal(proc: _AgentProcess, sig: signal.Signals) -> None:
    if proc.returncode is None:
        with contextlib.suppress(ProcessLookupError):
            proc.send_signal(sig)


def _unpack_outcome(output: bytes) -> Any:
    outcome = pickle.loads(output)
    if outcome[0] == "ok":
        return outcome[1]
    _, error, child_traceback = outcome
    raise error from _RemoteTraceback(f'\n"""\n{child_traceback}"""')


def _child_main(parent_pid: int) -> None:
    global _result_pipe
    _die_with_parent(parent_pid)
    # Reports and the outcome go to the original stdout; what the agent prints goes to stderr instead.
    _result_pipe = result_pipe = _ResultPipe(os.fdopen(os.dup(1), "wb"))
    os.dup2(2, 1)
    configure_logger_raw(f"agent_function pid={os.getpid()}")
    try:
        fn, kwargs, cancel_grace_s, leftover_cleanup_s = pickle.load(sys.stdin.buffer)
    except Exception as error:
        _send_outcome(result_pipe, ("error", error, traceback.format_exc()))
        _exit(0)
    threads_before = set(threading.enumerate())
    try:
        asyncio.run(_run_and_report(fn, kwargs, result_pipe, cancel_grace_s, leftover_cleanup_s))
    except BaseException:
        traceback.print_exc()
        _exit(1)
    # the deadline armed once the call was over bounds what follows
    # cleanup the call left running (closing its sandbox) runs as in the rollout process, executors included
    while cleanup := _leftover_threads(threads_before) - _executor_threads():
        for thread in cleanup:
            thread.join()
    # then interpreter shutdown's thread step: the exit hooks stop the executors, so idle workers exit
    for hook in reversed(threading._threading_atexits):
        hook()
    while leftover := _leftover_threads(threads_before):
        for thread in leftover:
            thread.join()
    _exit(0)


def _leftover_threads(threads_before: set[threading.Thread]) -> set[threading.Thread]:
    return {thread for thread in threading.enumerate() if not thread.daemon and thread not in threads_before}


def _executor_threads() -> set[threading.Thread]:
    """Threads that wait for executor work, which only the concurrent.futures threading exit hooks end."""
    threads: set[threading.Thread] = set()
    if (futures_thread := sys.modules.get("concurrent.futures.thread")) is not None:
        # held while a thread pool registers a worker; cleanup may still be starting pools
        with futures_thread._global_shutdown_lock:
            threads |= set(futures_thread._threads_queues)
    if (futures_process := sys.modules.get("concurrent.futures.process")) is not None:
        # no module lock here: read as its own exit hook reads it
        threads |= set(futures_process._threads_wakeups)
    return threads


def _die_with_parent(parent_pid: int) -> None:
    """Have the kernel kill this process when the rollout process dies, so no agent outlives its rollout."""
    if not sys.platform.startswith("linux"):
        return
    if ctypes.CDLL(None, use_errno=True).prctl(_PR_SET_PDEATHSIG, signal.SIGKILL) != 0:
        raise OSError(ctypes.get_errno(), "prctl(PR_SET_PDEATHSIG) failed")
    if os.getppid() != parent_pid:
        os._exit(1)  # the rollout process died before the signal was armed


async def _run_and_report(
    fn: Callable[..., Awaitable[Any]],
    kwargs: dict[str, Any],
    result_pipe: _ResultPipe,
    cancel_grace_s: float,
    leftover_cleanup_s: float,
) -> None:
    loop, task = asyncio.get_running_loop(), asyncio.current_task()
    cancel_deadlines: list[threading.Timer] = []

    def cancel_on_sigterm() -> None:
        # the caller sends SIGTERM when it is cancelled: cancelling the agent runs its cleanup
        if not cancel_deadlines:
            task.cancel()
            cancel_deadlines.append(_exit_after(cancel_grace_s))

    loop.add_signal_handler(signal.SIGTERM, cancel_on_sigterm)
    try:
        outcome = ("ok", await fn(**kwargs))
    except asyncio.CancelledError:
        outcome = None  # the caller was cancelled and reads no outcome
    except Exception as error:
        outcome = ("error", error, traceback.format_exc())
    except BaseException as error:
        # an agent that exits or is interrupted ends only its own episode, not the rollout
        outcome = ("error", RuntimeError(f"The agent function raised {error!r}"), traceback.format_exc())
    for deadline in cancel_deadlines:
        deadline.cancel()
    # once the call is over, its leftover cleanup runs to its own deadline whatever the caller does
    loop.remove_signal_handler(signal.SIGTERM)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    # sent before the loop shuts down, which waits for the agent's leftover executor threads
    _send_outcome(result_pipe, outcome)
    _exit_after(leftover_cleanup_s)


def _exit_after(seconds: float) -> threading.Timer:
    timer = threading.Timer(seconds, _exit, args=(1,))
    timer.daemon = True
    timer.start()
    return timer


def _send_outcome(result_pipe: _ResultPipe, outcome: tuple | None) -> None:
    if outcome is not None:
        result_pipe.send(_OUTCOME_FRAME, _dump_outcome(outcome))
    result_pipe.close()  # the caller stops waiting here


def _exit(code: int) -> NoReturn:
    sys.stdout.flush()
    sys.stderr.flush()
    # skips interpreter shutdown, which would wait without limit for a thread still running
    os._exit(code)


def _dump_outcome(outcome: tuple) -> bytes:
    """Pickle the outcome, replacing what the caller could not rebuild."""
    if outcome[0] == "ok":
        try:
            return pickle.dumps(outcome)
        except Exception as e:
            error = TypeError(f"The agent function returned a value that cannot be pickled: {e}")
            outcome = ("error", error, traceback.format_exc())
    _, error, child_traceback = outcome
    try:
        data = pickle.dumps(outcome)
        # some errors pickle but cannot be rebuilt, such as one whose constructor takes keyword-only arguments
        pickle.loads(data)
        return data
    except Exception:
        return pickle.dumps(("error", RuntimeError(f"{type(error).__qualname__}: {error}"), child_traceback))
