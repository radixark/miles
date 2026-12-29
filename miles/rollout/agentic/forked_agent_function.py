"""``--custom-agent-function-mode forkserver``: fork each agent process from a server that preloaded its modules.

Under ``subproc`` each call's fresh interpreter imports the agent's whole stack
before its first LLM request, and a step starts all its calls at once.
``forkserver`` keeps ``subproc``'s process per call and its contract, and
changes only how the process starts: a rollout process starts one server per set
of preloaded modules, which forks a process per call that runs the same
``_child_main`` as a fresh interpreter. Forking is safe only while those imports
leave the server single-threaded; when they do not, the call falls back to
``subproc``.
"""

import asyncio
import concurrent.futures
import contextlib
import errno
import gc
import importlib
import logging
import os
import pickle
import select
import signal
import socket
import subprocess
import sys
import threading
import traceback
from collections.abc import Awaitable, Callable
from typing import Any, NoReturn

from miles.rollout.agentic.agent_function import _child_main, _die_with_parent, _exit, _open_streams

logger = logging.getLogger(__name__)

# The forkserver talks to the rollout process on the socket whose fd is its second argument: it reads the
# rollout's import path and the modules to preload, preloads them, reports, then takes calls. Nothing else
# arrives before it reports, so the buffered read takes only the start-up data.
_FORKSERVER_BOOTSTRAP = (
    "import pickle, socket, sys; control = socket.socket(fileno=int(sys.argv[2])); "
    "startup = control.makefile('rb'); sys.path[:], modules = pickle.load(startup); startup.close(); "
    "from miles.rollout.agentic.forked_agent_function import _forkserver_main; "
    "_forkserver_main(int(sys.argv[1]), control, modules)"
)

_SEND_RETRY_S = 0.01
# how often a call waiting for its forked process checks that the forkserver still runs
_EXIT_CHECK_S = 0.5


async def fork_agent_process(
    fn: Callable[..., Awaitable[Any]], kwargs: dict[str, Any], env: dict[str, str]
) -> "_ForkedProcess | None":
    """Fork the process for the call ``fn(**kwargs)`` from the forkserver that preloaded its modules.

    The modules are ``fn``'s own and what ``fn.preload_modules(**kwargs)`` returns, if ``fn`` has that hook:
    modules, or entry points within one (``my_harness.Agent.from_config``), such as the agent harness the
    call runs. Each set gets a server of its own, started on first use with ``env``, which its forks inherit,
    and kept for the run; the same modules in another order are another set, preloaded in that order.
    Returns None when importing them starts a thread, so the call runs as under ``subproc`` instead."""
    preload_modules = getattr(fn, "preload_modules", None)  # config-access-exempt: optional agent function hook
    preload = preload_modules(**kwargs) if preload_modules else ()
    modules = tuple(dict.fromkeys((*preload, fn.__module__)))
    started = _forkservers.get(modules)
    if started is None or _has_exited(started):
        # A server that died while no call used it is replaced before this call sends to it, so the calls of a step
        # that starts after it died all go to the new one.
        started = _forkservers[modules] = _start_forkserver(modules, env)
    try:
        server = await asyncio.wrap_future(started)
        return None if server is None else await server.fork()
    except ConnectionError:
        # the forkserver is gone (killed, out of memory): the next call starts another, unless one has already
        if _forkservers.get(modules) is started:
            del _forkservers[modules]
        raise


def _has_exited(started: "concurrent.futures.Future[_ForkServer | None]") -> bool:
    if not started.done():
        return False
    if (error := started.exception()) is not None:
        # One that exited before it was ready is replaced too: the calls waiting for it drop it, but when the only
        # one was cancelled, nothing else would. A preload that failed to import stays, failing every call.
        return isinstance(error, ConnectionError)
    server = started.result()
    return server is not None and server.exited


# One forkserver per set of preloaded modules, None where those imports start threads (subproc then)
_forkservers: dict[tuple[str, ...], "concurrent.futures.Future[_ForkServer | None]"] = {}
# exit-code readers of forked processes still running, held so they are not collected
_exit_readers: set[asyncio.Task] = set()


def _start_forkserver(
    modules: tuple[str, ...], env: dict[str, str]
) -> "concurrent.futures.Future[_ForkServer | None]":
    # only the rollout process holds the other end of this pair, so no other process can make the forkserver fork
    control, control_child = socket.socketpair()
    # Started from the calling thread, as fresh interpreters are: PR_SET_PDEATHSIG ends the forkserver with the
    # thread that started it.
    try:
        server = subprocess.Popen(
            [sys.executable, "-c", _FORKSERVER_BOOTSTRAP, str(os.getpid()), str(control_child.fileno())],
            stdin=subprocess.DEVNULL,
            env=env,
            pass_fds=[control_child.fileno()],
        )
    except BaseException:
        control.close()
        raise
    finally:
        control_child.close()
    started: concurrent.futures.Future[_ForkServer | None] = concurrent.futures.Future()
    # Running, so it cannot be cancelled: every call for these modules awaits it, and a call cancelled while the
    # server starts would otherwise cancel it for all of them.
    started.set_running_or_notify_cancel()
    # sending the start-up data and waiting for the imports, which take seconds, must not block the rollout loop
    threading.Thread(target=_await_forkserver, args=(server, control, modules, started), daemon=True).start()
    return started


def _await_forkserver(
    server: subprocess.Popen, control: socket.socket, modules: tuple[str, ...], started: concurrent.futures.Future
) -> None:
    try:
        control.sendall(pickle.dumps((sys.path, list(modules))))
        with control.makefile("rb") as report:
            status, detail = pickle.load(report)
    except Exception:  # EOF, or a report cut short (UnpicklingError): the server is gone or going
        control.close()  # a server still running sees EOF on it and exits
        started.set_exception(
            ConnectionError(
                f"The agent forkserver for {list(modules)} exited with code {server.wait()} before it was ready"
            )
        )
        return
    if status == "ready":
        control.setblocking(False)  # from here calls send on it from the rollout loop
        exited: concurrent.futures.Future[int] = concurrent.futures.Future()
        started.set_result(_ForkServer(control, exited))
        # Reaps the forkserver when it exits, which would otherwise stay a zombie of the rollout process. A thread
        # of its own, holding nothing of the _ForkServer, which closes the forkserver's socket once it is dropped.
        threading.Thread(target=_reap, args=(server, exited), daemon=True).start()
        return
    server.wait()
    control.close()
    if status == "threads":
        logger.warning("The agent forkserver cannot fork safely, so each call runs as under subproc: %s", detail)
        started.set_result(None)
    else:
        started.set_exception(RuntimeError(f"The agent forkserver could not preload {list(modules)}: {detail}"))


def _reap(server: subprocess.Popen, exited: concurrent.futures.Future) -> None:
    exited.set_result(server.wait())


class _ForkServer:
    def __init__(self, control: socket.socket, exited: "concurrent.futures.Future[int]"):
        self._control = control
        self._exited = exited

    def __del__(self) -> None:
        # once nothing can call it any more: the forkserver finishes the calls it forked, then exits
        self._control.close()

    @property
    def exited(self) -> bool:
        return self._exited.done()

    async def fork(self) -> "_ForkedProcess":
        # Sockets, not pipes: uvloop closes a pipe's fd itself and then closes the file object it came from
        # again, which closes whatever fd took the number in between. A socket it detaches instead.
        call, call_child = socket.socketpair()
        result, result_child = socket.socketpair()
        # the forkserver sends the forked process's pid on it, then its exit code
        connection, connection_child = socket.socketpair()
        connection.setblocking(False)
        try:
            # the connection first: of a message cut short (no fd left in the forkserver), the first fds arrive
            await _send_fds(self._control, [connection_child.fileno(), call_child.fileno(), result_child.fileno()])
            pid = await self._receive_pid(connection)
            if pid is None:
                # a ConnectionError, as for any other sign that the forkserver is gone, so the next call replaces it
                raise ConnectionResetError("The agent forkserver exited without forking the call")
            if pid < 0:  # the forkserver runs, but could not fork the call
                raise OSError(-pid, f"The agent forkserver could not fork the call: {os.strerror(-pid)}")
        except BaseException:
            for sock in (connection, call, result):
                sock.close()
            raise
        finally:
            # Kept until the forkserver has them: on macOS, closing them in flight sometimes left the forked
            # process's stdin at EOF.
            for sock in (call_child, result_child, connection_child):
                sock.close()
        try:
            stdin, stdout, _ = await _open_streams(call, result)
        except BaseException:
            # the call's stdin, closed with it, ends the forked process at EOF
            connection.close()
            raise
        return _ForkedProcess(pid, connection, stdin, stdout)

    async def _receive_pid(self, connection: socket.socket) -> int | None:
        # This process holds the call's sockets until the pid arrives, so a forkserver that dies first leaves no
        # EOF on them: check that it still runs while waiting.
        receiving = asyncio.ensure_future(_recv_exactly(connection, 8))
        try:
            while not self._exited.done():
                done, _ = await asyncio.wait({receiving}, timeout=_EXIT_CHECK_S)
                if done:
                    received = receiving.result()
                    return None if received is None else int.from_bytes(received, "big", signed=True)
            return None
        finally:
            if not receiving.done():
                receiving.cancel()
                # Waited for, as the caller closes the connection next and asyncio's loop stops watching it only
                # an iteration after the cancel: a socket that took its fd number in between could not be watched.
                # Not awaited directly, which would take a cancel of this call for the receive's own.
                await asyncio.wait({receiving})
            if not receiving.cancelled():
                receiving.exception()  # retrieved, so an error the receive ended with is not logged as never retrieved


async def _send_fds(control: socket.socket, fds: list[int]) -> None:
    # A step starts all its calls at once, and every call goes to the forkserver on this one socket, so they can
    # fill its buffer before the forkserver reads them.
    # Each call is one byte carrying its fds, so a send either goes whole or fails, with EAGAIN, or EMSGSIZE on
    # macOS for a message that carries fds. Retried rather than waited for with add_writer, which keeps one
    # waiter per fd.
    while True:
        try:
            socket.send_fds(control, [b"f"], fds)
            return
        except OSError as error:
            if error.errno not in (errno.EAGAIN, errno.EMSGSIZE):
                raise
            await asyncio.sleep(_SEND_RETRY_S)


class _ForkedProcess:
    """A process the forkserver forked, with what a call uses of ``asyncio.subprocess.Process``."""

    def __init__(self, pid: int, connection: socket.socket, stdin: asyncio.StreamWriter, stdout: asyncio.StreamReader):
        self.pid, self.stdin, self.stdout = pid, stdin, stdout
        # the forkserver, its parent, sends its exit code on the call's connection
        self._exit_code = asyncio.ensure_future(_read_exit_code(connection))
        _exit_readers.add(self._exit_code)
        self._exit_code.add_done_callback(_exit_readers.discard)

    @property
    def returncode(self) -> int | None:
        return self._exit_code.result() if self._exit_code.done() else None

    async def wait(self) -> int:
        return await asyncio.shield(self._exit_code)

    def send_signal(self, sig: signal.Signals) -> None:
        # The forkserver reaps the process, and its exit code reaches here a moment later: a signal sent in between
        # could reach a process that took its pid. subproc has the same window between its exit thread's reap and
        # Popen recording it, only shorter. Closing it needs a pidfd.
        os.kill(self.pid, sig)


async def _read_exit_code(connection: socket.socket) -> int:
    try:
        exit_code = await _recv_exactly(connection, 4)
    finally:
        connection.close()
    # no exit code: the forkserver died, and PR_SET_PDEATHSIG killed the processes it forked
    return -signal.SIGKILL if exit_code is None else int.from_bytes(exit_code, "big", signed=True)


async def _recv_exactly(connection: socket.socket, size: int) -> bytes | None:
    loop, data = asyncio.get_running_loop(), b""
    while len(data) < size:
        if not (chunk := await loop.sock_recv(connection, size - len(data))):
            return None
        data += chunk
    return data


def _forkserver_main(parent_pid: int, control: socket.socket, modules: list[str]) -> None:
    _die_with_parent(parent_pid)
    for module in modules:
        try:
            _import_entry_point(module)
        except BaseException:
            control.sendall(pickle.dumps(("error", traceback.format_exc())))
            _exit(1)
        # A process forked while another thread holds a lock can deadlock on it. Only Python's threads count:
        # native pools such as numpy's BLAS threads prepare for fork themselves, and nearly every agent stack
        # imports numpy.
        if threading.active_count() > 1:
            control.sendall(pickle.dumps(("threads", f"importing {module} started a thread")))
            _exit(0)
    # what the imports printed would otherwise stay buffered, and every fork would write it again
    sys.stdout.flush()
    sys.stderr.flush()
    # the forks share the imported objects' pages until they write to them, and a full collection in a fork
    # writes to every object it scans
    gc.freeze()
    control.sendall(pickle.dumps(("ready", None)))
    _serve_forks(control)


def _import_entry_point(path: str) -> None:
    # an entry point names a module, then attributes within it: import the longest prefix that is a module
    parts = path.split(".")
    for end in range(len(parts), 0, -1):
        prefix = ".".join(parts[:end])
        try:
            entry = importlib.import_module(prefix)
        except ModuleNotFoundError as error:
            # only the prefix not being a module; a module that its import needs and cannot find is the preload's error
            if end == 1 or error.name is None or not (prefix == error.name or prefix.startswith(f"{error.name}.")):
                raise
            continue
        # then the attributes, so a misspelt one fails here rather than passing as a module that imported
        for name in parts[end:]:
            entry = getattr(entry, name)  # config-access-exempt: an entry point's attributes
        return


def _serve_forks(control: socket.socket) -> NoReturn:
    wakeup_r, wakeup_w = os.pipe()
    os.set_blocking(wakeup_w, False)
    signal.set_wakeup_fd(wakeup_w)
    signal.signal(signal.SIGCHLD, lambda *_: None)  # a handler, so a child's exit wakes poll through the pipe
    calls: dict[int, socket.socket] = {}  # forked pid -> the connection of the call it runs
    server_pid = os.getpid()
    # Held for the next call, and closed just before each receive: a message whose fds find no free one here arrives
    # without them, so this keeps one free for the call's connection, which goes first, and its answer.
    spare = _open_spare()
    # poll, not select: the control socket keeps the rollout process's fd number, which can be past select's 1024
    poller = select.poll()
    poller.register(control, select.POLLIN)
    poller.register(wakeup_r, select.POLLIN)
    serving = True
    while serving or calls:
        ready = {fd for fd, _ in poller.poll()}
        if wakeup_r in ready:
            os.read(wakeup_r, 4096)
            _report_exits(calls)
        if serving and control.fileno() in ready:
            if spare is not None:
                os.close(spare)
            message, fds, _, _ = socket.recv_fds(control, 1, 3)
            if not message:  # the rollout process let go of this forkserver: finish the calls, then exit
                serving = False
                poller.unregister(control)
                continue
            if not fds:  # a native thread of a preloaded module took the spare's fd first: nowhere to answer
                spare = _open_spare()
                continue
            connection, fds = socket.socket(fileno=fds[0]), fds[1:]
            if (spare := _open_spare()) is None:
                # the connection took the last free fd, and keeping the call would leave none for the next one
                pid = -errno.EMFILE
            else:
                pid = _fork_call(
                    server_pid,
                    fds,
                    inherited=[control, connection, *calls.values()],
                    own_fds=(wakeup_r, wakeup_w, spare),
                )
            for fd in fds:
                os.close(fd)
            with contextlib.suppress(OSError):  # the caller gave up on the call
                connection.sendall(pid.to_bytes(8, "big", signed=True))
            if pid > 0:
                calls[pid] = connection
            else:
                connection.close()
            if spare is None:  # the call's fds are closed, so there is room for it again
                spare = _open_spare()
    _exit(0)


def _open_spare() -> int | None:
    try:
        return os.open(os.devnull, os.O_RDONLY)
    except OSError:  # no fd left
        return None


def _fork_call(server_pid: int, fds: list[int], inherited: list[socket.socket], own_fds: tuple[int, ...]) -> int:
    """Fork the call's process and return its pid, or minus the errno that kept it from starting."""
    if len(fds) != 2:  # a message cut short: this process had no fd left for the call's stdin or stdout
        return -errno.EMFILE
    try:
        pid = os.fork()
    except OSError as error:  # out of processes or memory: this call fails, the others go on
        return -(error.errno or errno.EAGAIN)
    if pid == 0:
        _forked_main(server_pid, fds, inherited=inherited, own_fds=own_fds)
    return pid


def _report_exits(calls: dict[int, socket.socket]) -> None:
    while calls:
        pid, status = os.waitpid(-1, os.WNOHANG)
        if pid == 0:
            return
        # a child of the forkserver's own, which a preloaded module started, has no call to answer
        if (connection := calls.pop(pid, None)) is None:
            continue
        with contextlib.suppress(OSError):
            connection.sendall(os.waitstatus_to_exitcode(status).to_bytes(4, "big", signed=True))
        connection.close()


def _make_stdio(call_r: int, result_w: int) -> None:
    """Make the call's sockets this process's stdin and stdout, whichever fd numbers they arrived on.

    A call's fds are past 0 and 1 while the forkserver's wakeup pipe holds any of those a preloaded module closed;
    this does not rely on it."""
    if result_w == 0:  # moved first, or making fd 0 the call's stdin would close it
        result_w = os.dup(result_w)
    os.dup2(call_r, 0)
    os.dup2(result_w, 1)
    for fd in {call_r, result_w} - {0, 1}:  # an fd already in place stays open
        os.close(fd)


def _forked_main(
    server_pid: int, fds: list[int], inherited: list[socket.socket], own_fds: tuple[int, ...]
) -> NoReturn:
    try:
        signal.set_wakeup_fd(-1)
        signal.signal(signal.SIGCHLD, signal.SIG_DFL)
        for sock in inherited:
            sock.close()
        for fd in own_fds:  # the forkserver's wakeup pipe and spare fd
            os.close(fd)
        _make_stdio(*fds)
        # numpy's global generator, unlike Python's random, does not reseed itself in a forked process, so every
        # fork of this server would draw the same numbers from it
        if (numpy_random := sys.modules.get("numpy.random")) is not None:
            numpy_random.seed()
        # the caller sends its import path for a fresh interpreter; the forkserver has it already
        pickle.load(sys.stdin.buffer)
        _child_main(server_pid)
    finally:
        _exit(1)
