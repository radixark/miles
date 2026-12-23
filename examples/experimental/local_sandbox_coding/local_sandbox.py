"""A per-episode process sandbox on the rollout host: no container runtime, no sandbox service.

One ``Sandbox`` is one temp directory and the only way commands run in it. Every command gets a session of its
own, a wall-clock timeout that kills its process group, rlimits and a scrubbed environment. What else separates it
from the host is the isolation mode (``ISOLATION_MODES``), chosen by ``CODING_SANDBOX_ISOLATION``.

This contains a model's mistakes. It is not a security boundary: see the README's "Isolation and its limits".

Env vars:
  CODING_SANDBOX_ISOLATION              auto (default) or one of ISOLATION_MODES
  CODING_SANDBOX_WORK_ROOT              where the episode directories go (default: the system temp directory)
  CODING_SANDBOX_UID_BASE               first of the 4096 uids the uid modes hand out (default: 200000)
  CODING_SANDBOX_COMMAND_TIMEOUT_S      wall-clock cap of one command (default: 20)
  CODING_SANDBOX_TEST_TIMEOUT_S         wall-clock cap of one test run (default: 30)
  CODING_SANDBOX_MAX_PARALLEL_COMMANDS  commands running at once across the rollout's episodes (default: CPU count)
"""

import asyncio
import contextlib
import fcntl
import json
import logging
import os
import random
import secrets
import signal
import stat
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from miles.rollout.agentic.rollout_limits import rollout_semaphore

logger = logging.getLogger(__name__)

ISOLATION_ENV = "CODING_SANDBOX_ISOLATION"
# strongest first; the value says what a command can still reach
ISOLATION_MODES = {
    "uid+netns": "commands run as an unprivileged uid of the episode's own, without network",
    "uid": "commands run as an unprivileged uid of the episode's own; the network is NOT isolated",
    "userns": "commands run without network, with the file access of the agent's own user",
    "none": "rlimits and timeouts only: commands run as the agent's own user, with network",
}
# what `auto` may pick; `none`, and `userns` as root (it keeps root's file access), have to be asked for by name
_AUTO_MODES_ROOT = ("uid+netns", "uid")
_AUTO_MODES_USER = ("userns",)

_USERNS_PREFIX = ("unshare", "--user", "--map-root-user", "--net", "--pid", "--fork", "--kill-child", "--")
_CLONE_NEWNET = 0x40000000
_UID_SLOTS = 4096
_MAX_OUTPUT_BYTES = 1 << 20
_MAX_FILE_BYTES = 1 << 20
_RLIMITS = {"RLIMIT_AS": 2 << 30, "RLIMIT_FSIZE": 16 << 20, "RLIMIT_NOFILE": 256, "RLIMIT_CORE": 0}
_RLIMIT_NPROC = 128  # uid modes only: the limit counts every process of the uid

# Applies the limits and a umask that keeps what the command creates (anywhere: the system temp directory is shared)
# to its own user, leaves the network, drops the uid and becomes the command. A process of its own rather than
# a preexec_fn, which is unsafe in a parent with threads.
_LAUNCHER = """
import ctypes, json, os, resource, sys
spec = json.loads(sys.argv[1])
os.umask(0o077)
for name, value in spec["rlimits"].items():
    resource.setrlimit(getattr(resource, name), (value, value))
if spec["unshare"]:
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.unshare(spec["unshare"]) != 0:
        raise OSError(ctypes.get_errno(), "unshare failed")
if spec["uid"] is not None:
    os.setgroups([])
    os.setgid(spec["uid"])
    os.setuid(spec["uid"])
# after the uid change, which clears it: the command dies with the agent process (PR_SET_PDEATHSIG, SIGKILL)
ctypes.CDLL(None).prctl(1, 9)
os.execvp(sys.argv[2], sys.argv[2:])
"""

# Runs unittest files and reports on one line tagged with a nonce read from stdin. The code under test shares
# this process, so the tag stops an accidental look-alike line, not a deliberate forgery.
_TEST_RUNNER = """
import io, json, sys, unittest
def main():
    nonce = sys.stdin.readline().strip()
    sys.path.insert(0, ".")
    loader = unittest.TestLoader()
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream).run(loader.discover(".", pattern=sys.argv[1]))
    not_passed = len(result.failures) + len(result.errors) + len(result.skipped)
    sys.stdout.flush()
    print(stream.getvalue()[-4000:])
    report = {"total": result.testsRun, "passed": max(result.testsRun - not_passed, 0), "load_errors": len(loader.errors)}
    print(nonce + json.dumps(report))
main()
"""

_PROBE = (
    "import os; print(os.getuid(), *sorted(line.split(':')[0].strip() for line in list(open('/proc/net/dev'))[2:]))"
)


@dataclass(frozen=True)
class CommandResult:
    exit_code: int
    output: str
    timed_out: bool


@dataclass(frozen=True)
class UnittestReport:
    passed: int
    total: int
    timed_out: bool
    output: str


async def resolve_isolation() -> tuple[str, dict[str, str]]:
    """The isolation mode of this process's sandboxes, and why each stronger mode `auto` tried does not work here.

    A mode named in CODING_SANDBOX_ISOLATION is returned as is, unprobed."""
    requested = os.environ.get(ISOLATION_ENV, "auto")
    if requested != "auto":
        if requested not in ISOLATION_MODES:
            raise ValueError(f"{ISOLATION_ENV}={requested!r}: expected auto or one of {', '.join(ISOLATION_MODES)}")
        return requested, {}
    failures: dict[str, str] = {}
    for mode in _AUTO_MODES_ROOT if os.geteuid() == 0 else _AUTO_MODES_USER:
        why_not = await probe_isolation(mode)
        if why_not is None:
            return mode, failures
        failures[mode] = why_not
    raise RuntimeError(
        f"no isolation mode works on this host ({failures}). To run commands with rlimits and timeouts only, "
        f"as the agent's own user, set {ISOLATION_ENV}=none"
    )


async def probe_isolation(mode: str) -> str | None:
    """Run a Python process as a sandbox command would run in `mode`; None if it is isolated as named, else why not."""
    try:
        sandbox = Sandbox(mode)
    except (OSError, RuntimeError) as exc:
        return f"{type(exc).__name__}: {exc}"
    try:
        result = await sandbox.run([sys.executable, "-I", "-c", _PROBE], timeout_s=30)
    finally:
        sandbox.close()
    if result.exit_code != 0:
        return f"exit {result.exit_code}: {result.output.strip()[-300:]}"
    uid, *interfaces = result.output.split()
    if sandbox.uid is not None and uid != str(sandbox.uid):
        return f"the command ran as uid {uid}, not {sandbox.uid}"
    if mode in ("uid+netns", "userns") and interfaces != ["lo"]:
        return f"the command sees the network interfaces {interfaces}"
    return None


class Sandbox:
    """One episode's directories and the only way commands and file tools reach them."""

    def __init__(self, isolation: str):
        self.isolation = isolation
        self.command_timeout_s = int(os.environ.get("CODING_SANDBOX_COMMAND_TIMEOUT_S", 20))
        self.test_timeout_s = int(os.environ.get("CODING_SANDBOX_TEST_TIMEOUT_S", 30))
        self._max_parallel_commands = int(os.environ.get("CODING_SANDBOX_MAX_PARALLEL_COMMANDS", os.cpu_count() or 1))
        self.exec_time = 0.0
        self.uid: int | None = None
        self._uid_lock: int | None = None
        if self.isolation in ("uid+netns", "uid") and os.geteuid() != 0:
            raise RuntimeError(f"{ISOLATION_ENV}={self.isolation} needs the agent to run as root")
        work_root = os.environ.get("CODING_SANDBOX_WORK_ROOT") or tempfile.gettempdir()
        # Other users can pass through the parent of the episode directories (0711) but not list it, and enter no
        # episode directory but their own: the agent's (0700), or in the uid modes the agent's with the episode's
        # group (0750). What is inside, the hidden tests staged for grading included, is the episode's alone.
        episodes = _own_directory(Path(work_root) / f"coding-sandboxes-{os.geteuid()}", 0o711)
        self.base = Path(tempfile.mkdtemp(prefix="episode-", dir=episodes))
        self.workspace = self.base / "project"
        self._home = self.base / "home"  # HOME and TMPDIR of the commands
        try:
            self.workspace.mkdir(mode=0o700)
            self._home.mkdir(mode=0o700)
            if self.isolation in ("uid+netns", "uid"):
                self.uid, self._uid_lock = _acquire_uid()
                os.chown(self.base, -1, self.uid)
                os.chmod(self.base, 0o750)
                for directory in (self.workspace, self._home):
                    os.chown(directory, self.uid, self.uid)
        except BaseException:
            self.close()
            raise

    # -- files: opened by the agent process itself, component by component, never through a symlink

    def read_text(self, rel: str, *, root: Path | None = None) -> str:
        fd = _open_beneath(root or self.workspace, rel, os.O_RDONLY)
        with os.fdopen(fd, "rb") as f:
            _require_plain_file(f.fileno(), rel)
            if os.fstat(f.fileno()).st_size > _MAX_FILE_BYTES:
                raise ValueError(f"{rel!r} is larger than {_MAX_FILE_BYTES} bytes")
            return f.read().decode(errors="replace")

    def write_text(self, rel: str, content: str, *, root: Path | None = None) -> None:
        """Create or overwrite a file. In the workspace (the default root) it belongs to the sandbox uid; under
        another root it stays the agent's, so a command cannot change it in the uid modes."""
        owner = self.uid if root is None else None
        fd = _open_beneath(root or self.workspace, rel, os.O_WRONLY | os.O_CREAT, parents_owner=owner, parents=True)
        with os.fdopen(fd, "wb") as f:
            _require_plain_file(f.fileno(), rel)
            if owner is not None:
                os.fchown(f.fileno(), owner, owner)
            f.truncate(0)
            f.write(content.encode())

    def make_dir(self) -> Path:
        """A directory beside the workspace that belongs to the agent: this episode's commands can read it, and in
        the uid modes cannot change it."""
        directory = Path(tempfile.mkdtemp(prefix="dir-", dir=self.base))
        os.chmod(directory, 0o755)
        return directory

    # -- commands

    async def run_shell(self, command: str, *, timeout_s: int) -> CommandResult:
        """Run a bash command. bash reads it from a descriptor: the arguments of a process are readable by every
        user of the host, another episode's commands included."""
        fd = os.memfd_create("command")
        try:
            with open(fd, "wb", closefd=False) as f:
                f.write(command.encode())
            return await self.run(["bash", f"/dev/fd/{fd}"], timeout_s=timeout_s, pass_fds=(fd,))
        finally:
            os.close(fd)

    async def run(
        self,
        argv: list[str],
        *,
        timeout_s: int,
        cwd: Path | None = None,
        stdin: bytes = b"",
        pass_fds: tuple[int, ...] = (),
    ) -> CommandResult:
        """Run argv in the sandbox. A command that fails, cannot start or times out is a result, not an exception."""
        spec = {
            "rlimits": {**_RLIMITS, "RLIMIT_CPU": timeout_s + 5},
            "unshare": _CLONE_NEWNET if self.isolation == "uid+netns" else 0,
            "uid": self.uid,
        }
        if self.uid is not None:
            spec["rlimits"]["RLIMIT_NPROC"] = _RLIMIT_NPROC
        if self.isolation == "userns":
            argv = [*_USERNS_PREFIX, *argv]
        chunks: list[bytes] = []
        timed_out = False
        async with rollout_semaphore("coding-sandbox-command", self._max_parallel_commands):
            t0 = time.monotonic()
            try:
                proc = await asyncio.create_subprocess_exec(
                    *(sys.executable, "-I", "-S", "-c", _LAUNCHER, json.dumps(spec), *argv),
                    cwd=cwd or self.workspace,
                    env=self._env(),
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.STDOUT,
                    start_new_session=True,
                    pass_fds=pass_fds,
                )
            except OSError as exc:
                return CommandResult(exit_code=127, output=f"could not start the command: {exc}", timed_out=False)
            try:
                with contextlib.suppress(OSError):
                    proc.stdin.write(stdin)
                    proc.stdin.close()
                async with asyncio.timeout(timeout_s):
                    await _read_capped(proc.stdout, chunks)
                    await proc.wait()
            except TimeoutError:
                timed_out = True
            finally:
                # the session: the command and what it started, unless that left the session (see close)
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
                await proc.wait()
                self.exec_time += time.monotonic() - t0
        return CommandResult(
            exit_code=proc.returncode, output=b"".join(chunks).decode(errors="replace"), timed_out=timed_out
        )

    async def run_tests(self, cwd: Path, pattern: str) -> UnittestReport:
        """Run the unittest files matching pattern in cwd."""
        nonce = secrets.token_hex(16)
        result = await self.run(
            # -B: -I ignores PYTHONDONTWRITEBYTECODE, and a cached .pyc hides an edit of the same size made within
            # the second of the file it replaces
            [sys.executable, "-I", "-B", "-c", _TEST_RUNNER, pattern],
            timeout_s=self.test_timeout_s,
            cwd=cwd,
            stdin=f"{nonce}\n".encode(),
        )
        output, tagged, tail = result.output.rpartition(nonce)
        counts = {"total": 0, "passed": 0, "load_errors": 0}
        if tagged:
            with contextlib.suppress(ValueError, IndexError):
                counts.update(json.loads(tail.strip().splitlines()[0]))
        return UnittestReport(
            # a test file that does not import ran none of its cases
            passed=0 if counts["load_errors"] else counts["passed"],
            total=counts["total"],
            timed_out=result.timed_out,
            output=output if tagged else result.output,
        )

    def _env(self) -> dict[str, str]:
        # nothing of the agent's environment: no credentials, proxies or library paths
        return {
            "PATH": f"{os.path.dirname(sys.executable)}:/usr/local/bin:/usr/bin:/bin",
            "HOME": str(self._home),
            # the episode's own scratch space; the system one is shared with every other episode of the host
            **dict.fromkeys(("TMPDIR", "TMP", "TEMP", "TEMPDIR"), str(self._home)),
            "LANG": "C.UTF-8",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUNBUFFERED": "1",
            "PYTHONNOUSERSITE": "1",
        }

    def end_commands(self) -> bool:
        """Kill what the commands left running, where the mode can find it; False if something survived.

        A process that left its command's session dies with the command under `userns` (pid namespace) and here
        under the uid modes; under `none` it is not found."""
        return self.uid is None or _kill_uid(self.uid)

    def close(self) -> None:
        """End the episode: kill what its commands left running and remove its files."""
        if self._uid_lock is not None:
            if not self.end_commands():
                logger.warning(
                    f"processes of sandbox uid {self.uid} survived SIGKILL; the uid is skipped until they end"
                )
            os.close(self._uid_lock)
            self._uid_lock = None
        try:
            _remove_tree(self.base)
        except (OSError, RecursionError) as exc:
            logger.warning(f"could not remove the sandbox directory {self.base}: {exc!r}")


async def _read_capped(stream: asyncio.StreamReader, chunks: list[bytes]) -> None:
    """Drain the stream, keeping its first _MAX_OUTPUT_BYTES: a flood of output must not fill the agent's memory."""
    size = 0
    while chunk := await stream.read(65536):
        if size < _MAX_OUTPUT_BYTES:
            chunks.append(chunk[: _MAX_OUTPUT_BYTES - size])
        size += len(chunk)


def _open_beneath(root: Path, rel: str, flags: int, *, parents: bool = False, parents_owner: int | None = None) -> int:
    """Open root/rel without following a symlink in any component, so a path cannot leave root, not even through
    a link a command swaps in between a check and the open."""
    parts = Path(rel).parts if isinstance(rel, str) else ()
    if not parts or "\x00" in rel or os.path.isabs(rel) or ".." in parts:
        raise ValueError(f"path {rel!r} must be a relative path inside the project directory")
    walk = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    dir_fd = os.open(root, walk)
    try:
        for part in parts[:-1]:
            if parents:
                with contextlib.suppress(FileExistsError):
                    os.mkdir(part, 0o755, dir_fd=dir_fd)
                    if parents_owner is not None:
                        os.chown(part, parents_owner, parents_owner, dir_fd=dir_fd, follow_symlinks=False)
            next_fd = os.open(part, walk, dir_fd=dir_fd)
            os.close(dir_fd)
            dir_fd = next_fd
        # O_NONBLOCK: opening a FIFO a command left there must not block the agent
        return os.open(parts[-1], flags | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, 0o644, dir_fd=dir_fd)
    finally:
        os.close(dir_fd)


def _require_plain_file(fd: int, rel: str) -> None:
    status = os.fstat(fd)
    # a second link could be a file outside the workspace that the agent, unlike the command, may write
    if not stat.S_ISREG(status.st_mode) or status.st_nlink != 1:
        raise ValueError(f"{rel!r} is not a regular file with a single link")


def _own_directory(directory: Path, mode: int) -> Path:
    """Create a directory of the agent's with this mode, or check that an existing one is that."""
    directory.mkdir(mode=mode, parents=True, exist_ok=True)
    status = os.lstat(directory)
    if not stat.S_ISDIR(status.st_mode) or status.st_uid != os.geteuid():
        raise RuntimeError(f"{directory} is not a directory of uid {os.geteuid()}")
    os.chmod(directory, mode)
    return directory


def _acquire_uid() -> tuple[int, int]:
    """A uid no live sandbox on this host holds and no process runs under, with the lock descriptor that holds it.

    The kernel drops the lock when its holder exits, so a killed agent frees its uid."""
    base = int(os.environ.get("CODING_SANDBOX_UID_BASE", 200000))
    lock_dir = _own_directory(Path(tempfile.gettempdir()) / "coding-sandbox-uids", 0o700)
    for uid in random.sample(range(base, base + _UID_SLOTS), _UID_SLOTS):
        fd = os.open(lock_dir / str(uid), os.O_CREAT | os.O_RDWR | os.O_CLOEXEC, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            # Skipped, never killed: a process already there is not this sandbox's. It is another user of the uid
            # range, or what an earlier sandbox could not kill, which still counts against RLIMIT_NPROC.
            if not _pids_of_uid(uid):
                return uid, fd
        except BlockingIOError:
            pass
        except BaseException:
            os.close(fd)
            raise
        os.close(fd)
    raise RuntimeError(f"no free sandbox uid in [{base}, {base + _UID_SLOTS}); see CODING_SANDBOX_UID_BASE")


def _kill_uid(uid: int) -> bool:
    """SIGKILL every process of uid, including those that left their command's session; True once none is left."""
    for _ in range(20):
        pids = _pids_of_uid(uid)
        if not pids:
            return True
        for pid in pids:
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)
        time.sleep(0.05)
    return False


def _pids_of_uid(uid: int) -> list[int]:
    return [int(entry) for entry in os.listdir("/proc") if entry.isdigit() and _real_uid(entry) == uid]


def _real_uid(pid: str) -> int | None:
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("Uid:"):
                    return int(line.split()[1])
    except OSError:
        pass  # the process ended
    return None


def _remove_tree(directory: str | Path) -> None:
    """Remove a directory whose commands have all ended, including one they took the permissions off."""
    os.chmod(directory, 0o700)
    with os.scandir(directory) as entries:
        children = list(entries)
    for child in children:
        if child.is_dir(follow_symlinks=False):
            _remove_tree(child.path)
        else:
            os.unlink(child.path)
    os.rmdir(directory)
