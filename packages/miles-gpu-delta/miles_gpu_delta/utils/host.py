"""Verified engine-host encoded cache and persistent pinned input arenas.

Each engine host shares a prepared tmpfs image built by its persistent CPU child.
CUDA decoders consume it directly; DE decoders stage only their local spans into
rank-private hardware-decompression-capable input storage.
"""

import contextlib
import fcntl
import hashlib
import mmap
import os
import shutil
import socket
import stat
import subprocess
import sys
import time
import uuid
from functools import cached_property
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np
import orjson

from miles_gpu_delta.utils import profiling
from miles_gpu_delta.utils.host_worker import (
    _map_cache,
    _metadata_views,
    _MetadataMapping,
    arena_layout,
    configured_cpu_workers,
    copy_bytes,
    grown_capacity,
    new_metrics,
    next_low_streak,
    publication_token,
    shrunk_capacity,
)
from miles_gpu_delta.utils.memory import HostAllocation, HostMapping


def _cache_base():
    root = Path(os.environ.get("GPU_DELTA_HOST_CACHE_DIR", f"/dev/shm/sglang-gpu-delta-{os.getuid()}"))
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    root = root.resolve(strict=True)
    info = root.stat()
    if info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) & 0o077:
        raise ValueError("GPU-delta host cache must be private to the current user")
    mounts = []
    with open("/proc/self/mountinfo") as source:
        for line in source:
            left, right = line.rstrip().split(" - ", 1)
            mount = left.split()[4]
            for escaped, value in ((r"\040", " "), (r"\011", "\t"), (r"\134", "\\")):
                mount = mount.replace(escaped, value)
            mount = Path(mount)
            if root.is_relative_to(mount):
                mounts.append((len(mount.parts), right.split()[0]))
    # Also load-bearing for cohort reclamation: _is_live needs native per-description flock, which NFS,
    # CIFS and FUSE emulate with POSIX locks that an owner's own probe would take and drop.
    if not mounts or max(mounts)[1] not in ("tmpfs", "ext4", "xfs"):
        raise ValueError("GPU_DELTA_HOST_CACHE_DIR must be on host-shared tmpfs or a local ext4/xfs disk")
    return root


def _cache_root(engine_id):
    root = _cache_base() / hashlib.sha256(engine_id.encode()).hexdigest()
    root.mkdir(mode=0o700, exist_ok=True)
    return root


def host_cache_id(engine_id):
    """An engine-scoped tmpfs root, not hostname, defines the sharing domain."""
    root = _cache_root(engine_id)
    with (root / ".lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = root / ".host-id"
        if not path.exists():
            path.write_text(uuid.uuid4().hex)
            path.chmod(0o400)
        value = path.read_text()
        if len(value) != 32 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError("invalid GPU-delta host cache identity")
        return value


def _attach_namespace(root, directory, reclaim):
    """Create ``directory`` and return its ``.live`` file, share-locked for the arena's lifetime.

    Every rank attaches under the root lock, so no namespace is seen between its creation and its
    lock. With ``reclaim``, the owner then removes every namespace no live arena locks: it renames
    them under the lock and deletes them after releasing it. Process death releases the lock;
    directories without ``.live`` predate this rule and count as dead.
    """
    dead = []
    with (root / ".lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        directory.mkdir(mode=0o700, exist_ok=True)
        live = (directory / ".live").open("a+b")
        fcntl.flock(live, fcntl.LOCK_SH)
        if reclaim:
            for namespace in root.iterdir():
                if namespace.is_dir() and not _is_live(namespace):
                    # A failed rename leaks the namespace; it never fails this attach.
                    with contextlib.suppress(OSError):
                        dead.append(namespace.rename(root / f".dead-{uuid.uuid4().hex}"))
    for namespace in dead:
        # tmpfs frees the pages a dying process still maps at its last munmap.
        shutil.rmtree(namespace, ignore_errors=True)
    return live


def _is_live(namespace):
    try:
        with (namespace / ".live").open("rb") as live:
            fcntl.flock(live, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    except FileNotFoundError:
        pass
    return False


@contextlib.contextmanager
def _exclusive_lock(path, cancelled=None):
    with path.open("a+b") as lock:
        if cancelled is None:
            fcntl.flock(lock, fcntl.LOCK_EX)
        else:
            while True:
                if cancelled.is_set():
                    raise RuntimeError("GPU-delta host preparation aborted")
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    pass
                else:
                    break
                cancelled.wait(0.001)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def _byte_tensor(mapping):
    import torch

    return torch.frombuffer(mapping, dtype=torch.uint8) if mapping is not None else torch.empty(0, dtype=torch.uint8)


class CpuWorker:
    """One clean interpreter per owner, with descriptor-only request/reply IPC."""

    def __init__(self, directory):
        configuration = orjson.dumps({"directory": str(directory), "workers": configured_cpu_workers()})
        local, child = socket.socketpair()
        self.connection = Connection(local.detach())
        parent_fd = None
        started = time.perf_counter()
        try:
            # The child reads its fixed configuration before any request.
            self.connection.send_bytes(configuration)
            parent_fd = os.pidfd_open(os.getpid())
            self.process = subprocess.Popen(
                [
                    sys.executable,
                    "-I",
                    "-B",
                    str(Path(__file__).with_name("host_worker.py")),
                    "--socket-fd",
                    str(child.fileno()),
                    "--parent-fd",
                    str(parent_fd),
                ],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                pass_fds=(child.fileno(), parent_fd),
                start_new_session=True,
                env=os.environ
                | {
                    "SGLANG_ENABLE_NVTX_OPERATIONS": "1" if profiling.ENABLED else "0",
                    # Array construction/copies need no BLAS pool in this CPU child.
                    "OPENBLAS_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1",
                    "OMP_NUM_THREADS": "1",
                },
            )
        except BaseException:
            self.connection.close()
            raise
        finally:
            child.close()
            if parent_fd is not None:
                os.close(parent_fd)
        self.spawn_s = time.perf_counter() - started

    def _request(self, request, cancelled=None):
        if self.connection is None:
            raise RuntimeError("GPU-delta CPU worker is closed; preparation cannot restart")
        try:
            if cancelled is not None and cancelled.is_set():
                raise RuntimeError("GPU-delta host preparation aborted")
            self.connection.send_bytes(orjson.dumps(request))
            while not self.connection.poll(0.05):
                if cancelled is not None and cancelled.is_set():
                    raise RuntimeError("GPU-delta host preparation aborted")
            response = orjson.loads(self.connection.recv_bytes(1 << 20))
            if cancelled is not None and cancelled.is_set():
                raise RuntimeError("GPU-delta host preparation aborted")
            if response["status"] != "OK":
                if response["errno"] is not None:
                    raise OSError(response["errno"], response["error"])
                error = ValueError if response["error_type"] == "ValueError" else RuntimeError
                raise error(response["error"])
            return response
        except (EOFError, BrokenPipeError) as error:
            self.close(terminate=True)
            raise RuntimeError("GPU-delta CPU worker exited during preparation") from error
        except BaseException:
            self.close(terminate=True)
            raise

    @profiling.annotate("gpu_delta.host.cpu_worker_wait")
    def prepare(self, expected, namespace, metrics, cancelled):
        started = time.perf_counter()
        response = self._request({"command": "prepare", "expected": expected, "namespace": namespace}, cancelled)
        metrics.update(response["metrics"])
        metrics["host_cpu_worker_spawn_s"] = self.spawn_s
        metrics["host_cpu_worker_wait_s"] = time.perf_counter() - started
        self.spawn_s = 0.0
        return response["index"]

    def release(self, token):
        if self.connection is not None:
            self._request({"command": "release", "token": token})

    def close(self, terminate=False):
        if self.connection is None:
            return
        try:
            if terminate:
                self.process.kill()
            else:
                self.connection.send_bytes(b"null")
        except OSError:
            self.process.kill()
        finally:
            # Both paths reap before releasing the publication lock or mappings.
            self.process.wait()
            self.connection.close()
            self.connection = None


class HostArena(_MetadataMapping):
    """Persistent input storage with an engine-host encoded cache.

    The original engine cohort shares encoded files under each publication's hash
    policy. Successful all-rank apply/resume permits the next publication to
    overwrite encoded and prepared bytes; failed preparation never grants release.
    Its cohort directory stays live until close; the owner reclaims dead ones.
    """

    def __init__(self, engine_id, device, identity):
        self.engine_id, self.device = engine_id, device
        self.identity = identity
        self.allocation = self.mapping = self.tensor = None
        self.capacity = None
        self._rank_low_streak = 0
        self.hardware = None
        self.shared_allocation = self.shared_capacity = None
        self._pin_lease = None
        self.directory = None
        self._namespace = self._live = None
        self.owner = False
        self._metadata_mapping = self._metadata_capacity = None
        self._worker = None

    @cached_property
    def root(self):
        return _cache_root(self.engine_id)

    def _reserve_rank_arena(self, size, metrics):
        previous = self.capacity if self.hardware else None
        grown = grown_capacity(previous, size)
        if grown is None:
            self._rank_low_streak = next_low_streak(previous, size, self._rank_low_streak)
            grown = shrunk_capacity(previous, size, self._rank_low_streak)
            if grown is None:
                metrics["host_rank_mapping_reused"] = 1
                return
        capacity, generation = grown
        started = time.perf_counter()
        # Release the previous rank-private pinned VMM mapping before reserving its replacement
        # so growth never peaks at old_capacity + new_capacity.
        self._close_private()
        allocation = HostAllocation(capacity, self.device) if capacity else None
        self.allocation = allocation
        self.hardware = True
        self.mapping = allocation.view if allocation is not None else None
        self.tensor = _byte_tensor(self.mapping)
        self.capacity = {"generation": generation, "capacity": allocation.capacity if allocation is not None else 0}
        metrics["host_rank_allocation_s"] = time.perf_counter() - started
        metrics["host_rank_allocation_calls"] = int(allocation is not None)
        metrics["host_rank_allocation_bytes"] = self.capacity["capacity"]

    def _map_and_pin_shared(self, prepared, replace):
        import torch

        if replace:
            self.shared_allocation = HostMapping(
                _map_cache(self.directory, prepared, flags=mmap.MAP_SHARED | mmap.MAP_POPULATE)
            )
            self.shared_capacity = prepared
        # A fresh preparation thread may have no current CUDA context.
        torch.cuda.set_device(self.device)
        self.shared_allocation.pin()

    def _attach_shared_arena(self, prepared, metrics, hardware, cancelled=None):
        replace = self.shared_capacity != prepared or (
            hardware and self.shared_allocation is not None and self.shared_allocation.registered
        )
        started = time.perf_counter()
        if hardware:
            if replace:
                self._close_shared()
                if prepared["capacity"]:
                    self.shared_allocation = HostMapping(
                        _map_cache(self.directory, prepared, flags=mmap.MAP_SHARED | mmap.MAP_POPULATE)
                    )
                self.shared_capacity = prepared
            return
        if not replace and (
            self.shared_allocation is None or self.shared_allocation.registered or self.shared_allocation.pin_attempted
        ):
            metrics["host_rank_mapping_reused"] = 1
            return
        if replace:
            self._close_shared()
        if not prepared["capacity"]:
            self.shared_capacity = prepared
            metrics["host_rank_mapping_reused"] = 1
            return

        # tmpfs allocates shmem folios with GFP_HIGHUSER_MOVABLE, so cold pages of prepared-N.bin
        # can land in MIGRATE_CMA or ZONE_MOVABLE. NVIDIA's cuMemHostRegister pins with
        # FOLL_LONGTERM and migrates unpinnable folios into ZONE_NORMAL; if two local ranks hold
        # FOLL_PIN on the same shared inode concurrently before migration finishes, migrate_pages
        # fails with -ENOMEM -> NV_ERR_INVALID_ADDRESS -> CUDA_ERROR_INVALID_VALUE.
        #
        # Only the first live rank for a generation pins alone under .pin.lock to migrate every
        # folio into ZONE_NORMAL. Once it holds FOLL_PIN and downgrades .pinned-<gen> to LOCK_SH,
        # no folio can move back, so remaining local ranks release .pin.lock and pin in parallel.
        lease_path = self.directory / f".pinned-{prepared['generation']}"
        lease = None
        migrated = False
        try:
            with _exclusive_lock(self.directory / ".pin.lock", cancelled):
                lease = lease_path.open("a+b")
                try:
                    fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    migrated = True
                else:
                    try:
                        self._map_and_pin_shared(prepared, replace)
                    finally:
                        if self.shared_allocation is not None and self.shared_allocation.registered:
                            fcntl.flock(lease, fcntl.LOCK_SH)
                            self._pin_lease = lease
                            lease = None
                        else:
                            fcntl.flock(lease, fcntl.LOCK_UN)
                            lease.close()
                            lease = None
            if migrated:
                self._map_and_pin_shared(prepared, replace)
                if self.shared_allocation.registered:
                    fcntl.flock(lease, fcntl.LOCK_SH)
                    self._pin_lease = lease
                    lease = None
        finally:
            if lease is not None:
                fcntl.flock(lease, fcntl.LOCK_UN)
                lease.close()
        metrics["host_rank_allocation_calls"] = 1
        metrics["host_rank_allocation_bytes"] = prepared["capacity"]
        metrics["host_rank_allocation_s"] += time.perf_counter() - started

    @profiling.annotate("gpu_delta.host.prepare_encoded")
    def prepare_publication(self, request, timings, cancelled=None):
        """The original owner authenticates and prepares one shared publication."""
        started = time.perf_counter()
        participants = sorted(request["participants"], key=lambda value: value["rank_id"])
        namespace = {"participants": participants}
        if self._namespace is None:
            owner = min(
                (
                    p
                    for p in participants
                    if p["engine_id"] == self.engine_id and p["host_cache_id"] == self.identity["host_cache_id"]
                ),
                key=lambda p: (p["tp_rank"], p["dp_rank"], p["pid"], p["rank_id"]),
            )
            self.owner = self.identity == owner
            self.directory = self.root / publication_token(namespace)
            self._live = _attach_namespace(self.root, self.directory, reclaim=self.owner)
            self._namespace = namespace
        elif namespace != self._namespace:
            raise ValueError("host cache original cohort changed")
        publication = Path(request["manifest_path"]).resolve(strict=True)
        expected = {
            "manifest_path": str(publication),
            "manifest_sha256": request["manifest_sha256"],
            **{
                key: request[key]
                for key in (
                    "session_id",
                    "stream_id",
                    "base_stream_id",
                    "base_version",
                    "target_version",
                    "plan_digest",
                )
            },
            "skip_payload_hash": not request["validate_payload_hash"],
        }
        metrics = new_metrics()
        if self.owner:
            if self._worker is None:
                self._worker = CpuWorker(self.directory)
            index = self._worker.prepare(expected, namespace, metrics, cancelled)
        else:
            token = publication_token(expected)
            waiting = time.perf_counter()
            with (self.directory / ".lock").open("a+b") as lock:
                while True:
                    if cancelled is not None and cancelled.is_set():
                        raise RuntimeError("GPU-delta host preparation aborted")
                    try:
                        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
                    except BlockingIOError:
                        pass
                    else:
                        state_path = self.directory / "state.json"
                        state = orjson.loads(state_path.read_bytes()) if state_path.exists() else None
                        if state is not None and state["token"] == token:
                            if state["state"] == "FAILED":
                                raise OSError(state["errno"], "engine-host publication preparation failed")
                            if state["state"] != "READY":
                                raise ValueError("encoded publication is failed or already released")
                            index = orjson.loads((self.directory / "index.json").read_bytes())
                            if index["namespace"] != namespace or index["token"] != token:
                                raise ValueError("encoded cache publication differs")
                            break
                        fcntl.flock(lock, fcntl.LOCK_UN)
                    if cancelled is None:
                        time.sleep(0.001)
                    else:
                        cancelled.wait(0.001)
            metrics.update(host_encoded_cache_wait_s=time.perf_counter() - waiting, host_encoded_cache_reused=1)
        # The prepared image is created, awaited and reused together with its encoded cache.
        for name in ("created", "reused", "wait_s"):
            metrics["host_prepared_cache_" + name] = metrics["host_encoded_cache_" + name]
        self._attach_metadata(index["metadata"])
        result = HostPublication(self, index)
        metrics["host_encoded_cache_access_s"] = time.perf_counter() - started
        metrics.update(
            host_encoded_cache_capacity_bytes=index["encoded"]["capacity"],
            host_encoded_cache_capacity_generation=index["encoded"]["generation"],
            host_encoded_cache_build_s=index["build_s"],
            host_encoded_cache_skip_payload_hash=int(expected["skip_payload_hash"]),
            host_prepared_cache_capacity_bytes=index["prepared"]["capacity"],
            host_prepared_cache_capacity_generation=index["prepared"]["generation"],
            host_prepared_cache_arena_bytes=index["prepared_size"],
            host_prepared_cache_build_s=index["prepared_build_s"],
            host_metadata_cache_capacity_bytes=index["metadata"]["capacity"],
            host_metadata_cache_arena_bytes=index["metadata_size"],
            host_cpu_worker_pid=index["cpu_worker"]["pid"],
            host_cpu_worker_start_ticks=index["cpu_worker"]["start_ticks"],
            host_rank_cpu_workers=index["cpu_worker"]["workers"] if self.owner else 0,
        )
        timings.update(metrics)
        return result

    @profiling.annotate("gpu_delta.host.prepare_local")
    def prepare_local(self, publication, tensor_ids, timings, hardware=True, cancelled=None):
        """Bind rank inputs using canonical ordinals, with DE-local rebasing."""
        index, tensors = publication.index, publication.tensors
        self._attach_shared_arena(index["prepared"], timings, hardware, cancelled)
        layout_started = time.perf_counter()
        selected = np.asarray(tensor_ids, dtype=np.int64)
        staging_bytes = 0
        offsets = tensors["prepared_offset"]
        if hardware:
            selected = selected[tensors["prepared_nbytes"][selected] != 0]
            selected = selected[np.argsort(offsets[selected], kind="stable")]
            s_off = offsets[selected]
            lens = tensors["prepared_nbytes"][selected]
            d_off, size = arena_layout(lens)
            offsets = np.zeros(len(tensors), dtype=np.int64)
            offsets[selected] = d_off
        else:
            size = int(tensors["prepared_nbytes"][selected].sum())
        timings["host_rank_layout_s"] = time.perf_counter() - layout_started
        if hardware:
            self._reserve_rank_arena(size, timings)
            prepare_started = time.perf_counter()
            if size:
                src_view = self.shared_allocation.view
                dst_view = self.mapping
                # Coalesce adjacent runs whose source and destination gaps match (e.g. contiguous 16B-padded tensors).
                contiguous = (s_off[1:] - s_off[:-1]) == (d_off[1:] - d_off[:-1])
                contiguous &= (s_off[1:] - (s_off[:-1] + lens[:-1])) <= 15
                breaks = np.flatnonzero(~contiguous)
                starts = np.r_[0, breaks + 1]
                ends = np.r_[breaks, len(s_off) - 1]
                for run_start, run_end in zip(starts.tolist(), ends.tolist(), strict=True):
                    src_begin = int(s_off[run_start])
                    dst_begin = int(d_off[run_start])
                    span = int(s_off[run_end] + lens[run_end]) - src_begin
                    copy_bytes(dst_view[dst_begin : dst_begin + span], src_view[src_begin : src_begin + span])
                staging_bytes = int(lens.sum())
            staging_s = time.perf_counter() - prepare_started
        else:
            prepare_started = time.perf_counter()
            if self.hardware is not False or self.capacity != index["prepared"]:
                self._close_private()
                self.mapping = self.shared_allocation.view if self.shared_allocation is not None else None
                self.tensor = _byte_tensor(self.mapping)
                self.hardware, self.capacity = False, index["prepared"]
            staging_s = 0.0
        timings["host_rank_prepare_call_s"] = time.perf_counter() - prepare_started
        timings.update(
            host_rank_arena_bytes=size,
            host_rank_capacity_bytes=self.capacity["capacity"],
            host_rank_capacity_generation=self.capacity["generation"],
            host_rank_private_capacity_bytes=self.capacity["capacity"] if hardware else 0,
            host_rank_staging_copy_s=staging_s,
            host_rank_staging_copy_bytes=staging_bytes,
        )
        return HostPreparedSnapshot(self, publication, offsets)

    def _close_private(self):
        if self.hardware:
            self.tensor = self.mapping = self.capacity = None
        self._rank_low_streak = 0
        if self.allocation is not None:
            self.allocation.close()
            self.allocation = None

    def _close_shared(self):
        if self.hardware is False:
            self.tensor = self.mapping = self.capacity = None
        if self._pin_lease is not None:
            # Drop the lease before unpinning so peers never see a live lease without FOLL_PIN.
            fcntl.flock(self._pin_lease, fcntl.LOCK_UN)
            self._pin_lease.close()
            self._pin_lease = None
        if self.shared_allocation is not None:
            self.shared_allocation.close()
            self.shared_allocation = None
        self.shared_capacity = None

    def close(self):
        if self._worker is not None:
            # Retain the closed client so a poisoned backend cannot respawn it.
            self._worker.close()
        self._close_private()
        self._close_shared()
        if isinstance(self._metadata_mapping, mmap.mmap):
            with contextlib.suppress(BufferError):
                self._metadata_mapping.close()
        self._metadata_mapping = self._metadata_capacity = None
        if self._live is not None:
            # Only after the CPU child is reaped: the owner of a later cohort may now reclaim it.
            # Unlock first: a fork()ed descendant sharing this open file description would keep the lock.
            fcntl.flock(self._live, fcntl.LOCK_UN)
            self._live.close()
            self._live = None


class HostPublication:
    """Immutable numeric views, protected by the payload's READY/release lease."""

    def __init__(self, arena, index):
        self.directory, self.index = arena.directory, index
        self.header = index["publication"]
        self.tensors, self.frames, self.gaps = _metadata_views(arena._metadata_mapping, index["metadata_counts"])
        for array in (self.tensors, self.frames, self.gaps):
            array.flags.writeable = False

    def read_catalog(self):
        """Cold local admission only; never retain the parsed static graph."""
        descriptor = self.index["catalog"]
        raw = (self.directory / descriptor["file"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != descriptor["sha256"]:
            raise ValueError("shared canonical catalog changed")
        return orjson.loads(raw)


class HostPreparedSnapshot:
    """One publication's local views into backend-retained pinned host storage."""

    def __init__(self, arena, publication, offsets):
        self.arena, self.publication, self.offsets = arena, publication, offsets

    def get(self, ordinal):
        start = int(self.offsets[ordinal])
        count = int(self.publication.tensors["prepared_nbytes"][ordinal])
        return self.arena.mapping[start : start + count]

    def close(self, reuse_host=False):
        # Only successful all-rank apply/resume permits the owner to overwrite
        # this publication. Failure cleanup drops the lease without releasing it.
        try:
            if reuse_host and self.arena is not None and self.arena.owner:
                self.arena._worker.release(self.publication.index["token"])
        finally:
            # Backend retains its mapping after all DE or H2D readers drain.
            self.arena = None
            self.publication = self.offsets = None
