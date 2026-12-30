"""Engine-host sharing, DE-local preparation, and failure lifetimes."""

import ctypes
import errno
import fcntl
import hashlib
import json
import os
import resource
import select
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
import zstandard as zstd
from miles_gpu_delta.utils import host as host
from miles_gpu_delta.utils import host_worker as worker
from miles_gpu_delta.utils.host_worker import HostPayloadPool
from miles_gpu_delta.utils.publication import PublicationWriter, seal_publication
from safetensors.numpy import load as load_columns

TENSOR_IDS = {name: i for i, name in enumerate(("dense", "expert", "foreign", "raw"))}
DENSE = bytes(range(251)) * 100
FOREIGN = b"foreign-inner-frame"


def matrix(data, nbytes=None, wrapped=True, write_content_size=True):
    """An identity inner frame in outer Zstd chunks, shaped like GpuBatchEncoder.finish_device output."""
    frames = [dict(encoded_offset=0, encoded_bytes=len(data), decoded_offset=0, decoded_bytes=len(data))]
    payload, outer, step = bytearray(), [], 1 << 20
    for offset in range(0, len(data), step) if wrapped else ():
        payload.extend(bytes(-len(payload) % 16))
        chunk = data[offset : offset + step]
        encoded = zstd.ZstdCompressor(write_checksum=True, write_content_size=write_content_size).compress(chunk)
        outer.append(
            dict(
                encoded_offset=len(payload),
                encoded_bytes=len(encoded),
                decoded_offset=offset,
                decoded_bytes=len(chunk),
            )
        )
        payload.extend(encoded)
    payload = bytes(payload) if wrapped else data
    return dict(
        frames=frames,
        payload=payload,
        outer=dict(encoded_bytes=len(payload), decoded_bytes=len(data), frames=outer),
        changed_bytes=len(data),
        nbytes=nbytes or len(data),
    )


def write_publication(directory, owners, version=1, codec="snappy-zstd", payload_hash=True):
    """Seal one publication with the production writer, one payload file per owner.

    Owners map names to raw XOR masks (bytes) or matrix() records. The writer
    creates every file exclusively, so each publication needs a fresh directory.
    """
    # The producer reads its payload hash policy when the writer is constructed.
    with patch.dict(os.environ, {"GPU_DELTA_SKIP_PAYLOAD_HASH": str(int(not payload_hash))}):
        writers = [
            PublicationWriter(
                directory, "stream", version - 1, version, "fixture-plan", codec, owner=owner, publication_id="fixture"
            )
            for owner in range(len(owners))
        ]
    for writer, tensors in zip(writers, owners, strict=True):
        for name, tensor in tensors.items():
            if isinstance(tensor, bytes):
                writer.add_raw_xor_tensor(name, tensor, dict(dtype="U8", shape=[len(tensor)]))
            else:
                writer.add_encoded_tensor(
                    name,
                    tensor["frames"],
                    tensor["payload"],
                    tensor["outer"],
                    tensor["changed_bytes"],
                    dict(dtype="U8", shape=[1, tensor["nbytes"]]),
                )
    descriptor = seal_publication(directory, [writer.finish_shard() for writer in writers])
    return Path(descriptor["manifest_path"]), descriptor["manifest_sha256"]


def fixture(directory, version=1, codec="snappy-zstd", dense=DENSE, foreign=None, payload_hash=True):
    """Owner 0 writes dense (a 1 MiB row with a trailing gap), expert and raw; owner 1 writes foreign.

    The returned bytes cover the tensors a rank selects by default; the shared image also prepares foreign.
    """
    expected = {"dense": dense, "expert": b"snappy-bytes" * 50, "raw": b"abcd"}
    owners = [
        {"dense": matrix(dense, nbytes=1 << 20), "expert": matrix(expected["expert"]), "raw": expected["raw"]},
        {"foreign": foreign or matrix(FOREIGN)},
    ]
    path, digest = write_publication(directory, owners, version, codec, payload_hash)
    return path, digest, expected


def arena_inputs(path):
    """Catalog names, raw mask, payload backing, file spans and columns as the CPU child maps them."""
    manifest = json.loads(path.read_bytes())
    catalog = json.loads((path.parent / "catalog.json").read_bytes())["tensors"]
    payloads = [(path.parent / record["name"]).read_bytes() for record in manifest["files"]]
    sizes = np.array([len(payload) for payload in payloads], dtype=np.int64)
    return (
        [entry["name"] for entry in catalog],
        np.array([entry["encoding"] == "xor_raw_bytes" for entry in catalog]),
        memoryview(b"".join(payloads)),
        np.column_stack((np.cumsum(sizes) - sizes, sizes)),
        load_columns((path.parent / "metadata.safetensors").read_bytes()),
    )


def prepare_snapshot(arena, path, digest, names, timings, metadata, cancelled=None):
    publication = arena.prepare_publication(
        metadata | dict(manifest_path=str(path), manifest_sha256=digest),
        timings,
        cancelled,
    )
    return arena.prepare_local(publication, [TENSOR_IDS[name] for name in names], timings)


def one_poll():
    """A cancellation event that aborts a follower after its first state poll."""
    polled = threading.Event()
    return SimpleNamespace(is_set=polled.is_set, wait=lambda timeout: polled.set())


def fake_fallocate(fd, offset, length):
    os.ftruncate(fd, offset + length)


class FakeHostAllocation:
    """Rank-private CPU backing; CUDA allocator admission is tested separately."""

    def __init__(self, capacity, device):
        self.capacity = capacity
        self.view = memoryview(bytearray(capacity))

    def close(self):
        self.view.release()


class FakeHostMapping:
    """Keep real shared mmap semantics without registering it with CUDA."""

    def __init__(self, mapping):
        self.registered = False
        self.pin_attempted = False
        self.mapping = mapping
        self.capacity = len(mapping)
        self.view = memoryview(mapping)

    def pin(self):
        self.pin_attempted = True
        self.registered = True

    def close(self):
        self.view.release()
        self.mapping = None


class InlineCpuWorker:
    """Use the real CPU builder for deterministic unit fault injection."""

    def __init__(self, directory, pool):
        with patch.object(worker, "HostPayloadPool", return_value=pool):
            self.builder = worker.HostBuilder(directory, pool.workers)

    def prepare(self, expected, namespace, metrics, cancelled):
        result = self.builder.prepare(expected, namespace)
        metrics.update(result["metrics"])
        return result["index"]

    def release(self, token):
        return self.builder.release(token)

    def close(self):
        self.builder.close()


def shared_participants(engine="a"):
    return [
        dict(
            engine_id=engine,
            rank_id=f"{engine}-original-{rank}",
            host_cache_id="shared-host-" + engine,
            pid=100 + rank,
            tp_rank=rank,
            dp_rank=0,
            pp_rank=0,
        )
        for rank in range(2)
    ]


def metadata(version=1, engine="a", validate_payload_hash=True):
    return dict(
        stream_id="stream",
        session_id=f"session-{version}",
        base_stream_id=None if version == 1 else "stream",
        base_version=version - 1,
        target_version=version,
        plan_digest="fixture-plan",
        validate_payload_hash=validate_payload_hash,
        participants=shared_participants(engine),
    )


class TestHostSnapshot(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.cache = self.root / "cache"
        self.cache.mkdir()
        self.pool = HostPayloadPool(2)
        self.addCleanup(self.pool.close)
        for replacement in (
            patch.object(host, "_cache_base", return_value=self.cache),
            patch.object(worker, "_CAPACITY_ALIGNMENT", 1024),
            patch.object(host, "CpuWorker", side_effect=lambda directory: InlineCpuWorker(directory, self.pool)),
            patch.object(host, "HostAllocation", FakeHostAllocation),
            patch.object(host, "HostMapping", FakeHostMapping),
            patch("torch.cuda.set_device"),
            patch.object(os, "posix_fallocate", side_effect=fake_fallocate, create=True),
        ):
            replacement.start()
            self.addCleanup(replacement.stop)

    def arena(self, engine="a", rank=0):
        arena = host.HostArena(engine, 0, shared_participants(engine)[rank])
        self.addCleanup(arena.close)
        return arena

    def held_build(self, build, while_held=lambda: None, *, after_read=False):
        """Run build() while one payload read is held.

        Default: owner 1's read waits before its I/O; owner 0's read has finished by while_held().
        after_read: owner 0's read holds its pool worker after its I/O; owner 1's read starts only
        then and must finish meanwhile, so the two owner-file reads must run in parallel.
        """
        held, release, first_read, outcome = threading.Event(), threading.Event(), threading.Event(), []
        original_read = worker._read_verify_payload
        held_name = "owner-00000.bin" if after_read else "owner-00001.bin"

        def gated_read(source, destination, record, skip_payload_hash):
            if source.name == held_name:
                result = original_read(source, destination, record, skip_payload_hash) if after_read else None
                held.set()
                assert release.wait(5)
                return result if after_read else original_read(source, destination, record, skip_payload_hash)
            if after_read:
                assert held.wait(5)
            try:
                return original_read(source, destination, record, skip_payload_hash)
            finally:
                first_read.set()

        def run():
            try:
                outcome.append(build())
            except BaseException as error:
                outcome.append(error)

        thread = threading.Thread(target=run)
        with (
            patch.object(worker, "_read_verify_payload", side_effect=gated_read),
            patch.object(self.pool, "decode_zstd", wraps=self.pool.decode_zstd) as decode,
        ):
            thread.start()
            try:
                self.assertTrue(held.wait(5) and first_read.wait(5))
                # Shared decode starts only after every payload read drains, including after a failure.
                self.assertTrue(thread.is_alive())
                decode.assert_not_called()
                while_held()
            finally:
                release.set()
                thread.join(5)
        self.assertFalse(thread.is_alive())
        return outcome

    def test_empty_publication_authenticates_sidecars_without_allocating_payload(self):
        path, digest = write_publication(self.root / "empty", [{}], codec="bitcomp-zstd")
        wire = json.loads(path.read_bytes())
        for kind in ("catalog", "metadata"):
            sidecar = path.parent / wire[kind]["file"]
            original = sidecar.read_bytes()
            sidecar.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
            with self.assertRaisesRegex(ValueError, "metadata changed or SHA256"):
                self.arena(kind).prepare_publication(
                    metadata(engine=kind) | dict(manifest_path=str(path), manifest_sha256=digest),
                    {},
                )
            sidecar.write_bytes(original)
        for engine, hardware in (("shared", False), ("private", True)):
            arena, timings = self.arena(engine), {}
            publication = arena.prepare_publication(
                metadata(engine=engine) | dict(manifest_path=str(path), manifest_sha256=digest), timings
            )
            snapshot = arena.prepare_local(publication, [], timings, hardware=hardware)
            self.assertEqual(publication.index["metadata_counts"], (0, 0, 0))
            self.assertEqual(timings["host_rank_arena_bytes"], 0)
            self.assertEqual(timings["host_rank_outer_zstd_frames"], 0)
            self.assertEqual(timings["host_prepared_cache_capacity_bytes"], 0)
            snapshot.close(True)
            self.assertEqual(
                json.loads((arena.directory / "state.json").read_bytes())["state"],
                "REUSABLE",
            )

    def test_first_nonempty_after_empty_in_place_growth_statvfs_clamp_and_hysteresis_shrink(self):
        expert = b"snappy-bytes" * 50

        def make_pub(name, version, dense_bytes):
            if not dense_bytes:
                owners = [
                    {
                        "dense": dict(frames=[], payload=b"", outer=None, changed_bytes=0, nbytes=1 << 20),
                        "expert": dict(frames=[], payload=b"", outer=None, changed_bytes=0, nbytes=len(expert)),
                        "raw": b"",
                    },
                    {"foreign": dict(frames=[], payload=b"", outer=None, changed_bytes=0, nbytes=len(FOREIGN))},
                ]
            else:
                owners = [
                    {"dense": matrix(dense_bytes, nbytes=1 << 20), "expert": matrix(expert), "raw": b""},
                    {"foreign": matrix(FOREIGN)},
                ]
            path, digest = write_publication(self.root / name, owners, version, codec="bitcomp-zstd")
            return path, digest

        empty_path, empty_digest = make_pub("p-empty", 1, b"")
        # Cold ~64 KiB prepared payload, then +6% drift (reused in place), then overflow (extended in place).
        cold_dense = b"a" * (64 << 10)
        drift_dense = b"b" * (68 << 10)
        grown_dense = b"c" * (160 << 10)
        small_dense = b"s" * (8 << 10)
        cold_path, cold_digest = make_pub("p-cold", 2, cold_dense)
        drift_path, drift_digest = make_pub("p-drift", 3, drift_dense)
        grown_path, grown_digest = make_pub("p-grow", 4, grown_dense)

        for engine, hardware in (("shared-policy", False), ("private-policy", True)):
            arena = self.arena(engine)
            ids = [TENSOR_IDS["dense"], TENSOR_IDS["raw"]]

            # Step 1: empty publication creates 0-capacity allocation (gen 1).
            t1 = {}
            pub1 = arena.prepare_publication(
                metadata(1, engine) | dict(manifest_path=str(empty_path), manifest_sha256=empty_digest), t1
            )
            snap1 = arena.prepare_local(pub1, ids, t1, hardware=hardware)
            self.assertEqual(t1["host_prepared_cache_capacity_bytes"], 0)
            self.assertEqual(t1["host_prepared_cache_capacity_generation"], 1)
            snap1.close(True)

            # Step 2: first non-empty after empty uses cold 1/8 headroom (gen 2), not 2x.
            t2 = {}
            pub2 = arena.prepare_publication(
                metadata(2, engine) | dict(manifest_path=str(cold_path), manifest_sha256=cold_digest), t2
            )
            snap2 = arena.prepare_local(pub2, ids, t2, hardware=hardware)
            self.assertEqual(bytes(snap2.get(TENSOR_IDS["dense"])), cold_dense)
            expected_cold, _ = worker.grown_capacity(None, t2["host_prepared_cache_arena_bytes"])
            self.assertEqual(t2["host_prepared_cache_capacity_bytes"], expected_cold)
            self.assertEqual(t2["host_prepared_cache_capacity_generation"], 2)
            cold_file = pub2.index["prepared"]["file"]
            cold_ino = pub2.index["prepared"]["identity"][1]
            snap2.close(True)

            # Step 3: <12.5% drift reuses the cold arena without reallocating.
            t3 = {}
            pub3 = arena.prepare_publication(
                metadata(3, engine) | dict(manifest_path=str(drift_path), manifest_sha256=drift_digest), t3
            )
            snap3 = arena.prepare_local(pub3, ids, t3, hardware=hardware)
            self.assertEqual(bytes(snap3.get(TENSOR_IDS["dense"])), drift_dense)
            self.assertEqual(t3["host_prepared_cache_capacity_generation"], 2)
            self.assertEqual(t3["host_prepared_cache_allocation_calls"], 0)
            self.assertEqual(t3["host_rank_mapping_reused"], 1)
            snap3.close(True)

            # Step 4: overflow extends the existing tmpfs inode in place (only allocating incremental delta).
            t4 = {}
            pub4 = arena.prepare_publication(
                metadata(4, engine) | dict(manifest_path=str(grown_path), manifest_sha256=grown_digest), t4
            )
            snap4 = arena.prepare_local(pub4, ids, t4, hardware=hardware)
            self.assertEqual(bytes(snap4.get(TENSOR_IDS["dense"])), grown_dense)
            self.assertEqual(t4["host_prepared_cache_capacity_generation"], 3)
            self.assertEqual(pub4.index["prepared"]["file"], cold_file)
            self.assertEqual(pub4.index["prepared"]["identity"][1], cold_ino)
            expected_grow, _ = worker.grown_capacity(
                {"capacity": expected_cold, "generation": 2}, t4["host_prepared_cache_arena_bytes"]
            )
            self.assertEqual(t4["host_prepared_cache_capacity_bytes"], expected_grow)
            self.assertEqual(t4["host_prepared_cache_allocation_bytes"], expected_grow - expected_cold)
            snap4.close(True)

            # Steps 5..8: 4 consecutive small publications (<= capacity // 4) shrink to a fresh inode on the 4th.
            for idx in range(worker._SHRINK_HYSTERESIS):
                ver = 5 + idx
                sp, sd = make_pub(f"p-small-{engine}-{ver}", ver, small_dense)
                ts = {}
                pubs = arena.prepare_publication(
                    metadata(ver, engine) | dict(manifest_path=str(sp), manifest_sha256=sd), ts
                )
                snaps = arena.prepare_local(pubs, ids, ts, hardware=hardware)
                self.assertEqual(bytes(snaps.get(TENSOR_IDS["dense"])), small_dense)
                if idx < worker._SHRINK_HYSTERESIS - 1:
                    self.assertEqual(ts["host_prepared_cache_capacity_generation"], 3)
                    self.assertEqual(ts["host_prepared_cache_capacity_bytes"], expected_grow)
                else:
                    self.assertEqual(ts["host_prepared_cache_capacity_generation"], 4)
                    self.assertLess(ts["host_prepared_cache_capacity_bytes"], expected_grow)
                    self.assertNotEqual(pubs.index["prepared"]["file"], cold_file)
                    self.assertFalse((arena.directory / cold_file).exists())
                    if hardware:
                        self.assertEqual(ts["host_rank_capacity_generation"], 4)
                        self.assertLess(ts["host_rank_private_capacity_bytes"], expected_grow)
                snaps.close(True)

    def test_reserve_cache_clamps_to_available_tmpfs_and_rolls_back_failed_extend(self):
        cache_dir = self.root / "clamp-cache"
        cache_dir.mkdir()
        metrics = worker.new_metrics()
        # Speculative 12.5% headroom would be 10240, but only 9216 bytes are available: clamp instead of ENOSPC.
        with patch.object(worker, "_available_cache_bytes", return_value=9216):
            first, streak = worker._reserve_cache(cache_dir, None, 8192, metrics, "prepared", 0)
        self.assertEqual((first["capacity"], first["generation"], streak), (9216, 1, 0))
        self.assertEqual((cache_dir / first["file"]).stat().st_size, 9216)

        # Failed in-place extension must roll back file size to previous capacity.
        def fail_enospc(fd, offset, length):
            os.ftruncate(fd, offset + length // 2)
            raise OSError(errno.ENOSPC, "no space left on device")

        with (
            patch.object(worker, "_available_cache_bytes", return_value=1 << 20),
            patch.object(os, "posix_fallocate", side_effect=fail_enospc, create=True),
            self.assertRaises(OSError),
        ):
            worker._reserve_cache(cache_dir, first, 12288, metrics, "prepared", 0)
        self.assertEqual((cache_dir / first["file"]).stat().st_size, 9216)

        # Optional shrink must be skipped rather than failing when available space cannot fit the target file.
        with patch.object(worker, "_available_cache_bytes", return_value=512):
            kept, kept_streak = worker._reserve_cache(
                cache_dir, first, 1024, metrics, "prepared", worker._SHRINK_HYSTERESIS - 1
            )
        self.assertEqual(kept, first)
        self.assertEqual(kept_streak, worker._SHRINK_HYSTERESIS)

    def test_verified_cache_precedes_shared_decode_and_failures_never_release(self):
        path, digest, expected = fixture(self.root / "verified")
        arena, metrics = self.arena("verified"), {}

        def while_held():
            self.assertIsNone(arena.allocation)
            self.assertEqual(json.loads((arena.directory / "state.json").read_bytes())["state"], "BUILDING")
            (path.parent / "owner-00000.bin").write_bytes(b"changed after retained read")

        (snapshot,) = self.held_build(
            lambda: prepare_snapshot(arena, path, digest, expected, metrics, metadata(engine="verified")),
            while_held,
            after_read=True,
        )
        self.assertGreaterEqual(metrics["host_prepared_cache_build_s"], metrics["host_rank_outer_zstd_decode_s"])
        self.assertGreaterEqual(metrics["host_encoded_cache_access_s"], metrics["host_encoded_cache_wait_s"])
        self.assertIs(snapshot.get(TENSOR_IDS["dense"]).obj, arena.mapping.obj)
        self.assertEqual({name: bytes(snapshot.get(TENSOR_IDS[name])) for name in expected}, expected)
        publication = snapshot.publication
        snapshot.close()
        catalog = publication.directory / publication.index["catalog"]["file"]
        catalog.write_bytes(b"changed catalog")
        with self.assertRaisesRegex(ValueError, "shared canonical catalog changed"):
            publication.read_catalog()

        path, digest, expected = fixture(self.root / "corrupt")
        payload = path.parent / "owner-00000.bin"
        corrupted = bytearray(payload.read_bytes())
        corrupted[-1] ^= 1
        payload.write_bytes(corrupted)
        arena = self.arena("corrupt")
        outcome = self.held_build(
            lambda: prepare_snapshot(arena, path, digest, expected, {}, metadata(engine="corrupt"))
        )
        self.assertEqual([str(error) for error in outcome], ["delta payload SHA256 mismatch"])
        # The child never retries a publication that failed before READY.
        with self.assertRaisesRegex(ValueError, "failed or already released"):
            prepare_snapshot(arena, path, digest, expected, {}, metadata(engine="corrupt"))

    def test_payload_hash_policy_follows_publication_and_requires_peer_agreement(self):
        strict, peer = self.arena("strict"), self.arena("strict", rank=1)
        for version, validate in enumerate((True, False, True), 1):
            path, digest, expected = fixture(self.root / f"strict-{version}", version)
            metrics = {}
            # A legacy inherited environment cannot override the request policy.
            with patch.dict(os.environ, {"GPU_DELTA_SKIP_PAYLOAD_HASH": str(int(validate))}):
                snapshot = prepare_snapshot(
                    strict,
                    path,
                    digest,
                    expected,
                    metrics,
                    metadata(version, "strict", validate),
                )
            self.assertEqual(metrics["host_encoded_cache_created"], 1)
            self.assertEqual(metrics["host_encoded_cache_skip_payload_hash"], int(not validate))
            self.assertEqual(metrics["host_encoded_cache_hash_files"], 2 if validate else 0)
            self.assertEqual(
                {name: bytes(snapshot.get(TENSOR_IDS[name])) for name in expected},
                expected,
            )
            # A peer requesting the other policy polls for its own token, never adopting this one.
            with self.assertRaisesRegex(RuntimeError, "aborted"):
                prepare_snapshot(
                    peer, path, digest, expected, {}, metadata(version, "strict", not validate), one_poll()
                )
            snapshot.close(True)

        # The manifest itself still has an exact digest; only payload SHA is skipped.
        path, digest, expected = fixture(self.root / "unchecked", payload_hash=False)
        for arena, created in ((self.arena(), 1), (self.arena(rank=1), 0)):
            metrics = {}
            snapshot = prepare_snapshot(
                arena,
                path,
                digest,
                expected,
                metrics,
                metadata(validate_payload_hash=False),
            )
            self.assertEqual(
                {name: bytes(snapshot.get(TENSOR_IDS[name])) for name in expected},
                expected,
            )
            self.assertEqual(metrics["host_encoded_cache_skip_payload_hash"], 1)
            self.assertEqual(metrics["host_encoded_cache_created"], created)
            for field in ("hash_files", "hash_bytes", "sha256_worker_sum_s"):
                self.assertEqual(metrics["host_encoded_cache_" + field], 0)
            snapshot.close()
        with self.assertRaisesRegex(ValueError, "payload checksum omitted"):
            prepare_snapshot(
                self.arena("require-checksum"),
                path,
                digest,
                expected,
                {},
                metadata(engine="require-checksum"),
            )

    def test_shared_preparation_has_one_owner_and_reuses_or_grows_one_inode(self):
        variants = {
            # Owner 1 keeps foreign's outer payload but omits its inner frames, so nothing is prepared.
            2: dict(foreign=dict(matrix(FOREIGN), frames=[], changed_bytes=0)),
            3: dict(dense=DENSE + b"d" * 80000),
            4: dict(codec="snappy-zstd"),
        }
        arenas = {"dense raw": self.arena(), "dense expert": self.arena(rank=1)}
        reads, read_bytes, pins, shared = [], Path.read_bytes, {}, []
        with patch.object(Path, "read_bytes", new=lambda path: reads.append(path.name) or read_bytes(path)):
            for version in range(1, 6):
                options = {"codec": "bitcomp-zstd"} | variants.get(version, {})
                path, digest, expected = fixture(self.root / f"version-{version}", version, **options)
                hardware, rows, snapshots = version == 4, [], []
                for names, arena in arenas.items():
                    reads.clear()
                    metrics, set_device = {}, torch.cuda.set_device.call_count
                    request = metadata(version) | dict(manifest_path=str(path), manifest_sha256=digest)
                    publication = arena.prepare_publication(request, metrics)
                    self.assertFalse(
                        any(a.flags.writeable for a in (publication.tensors, publication.frames, publication.gaps))
                    )
                    if version == 1:
                        self.assertEqual([e["name"] for e in publication.read_catalog()["tensors"]], list(TENSOR_IDS))
                    snapshot = arena.prepare_local(
                        publication, [TENSOR_IDS[n] for n in names.split()], metrics, hardware
                    )
                    self.assertEqual(
                        {n: bytes(snapshot.get(TENSOR_IDS[n])) for n in names.split()},
                        {n: expected[n] for n in names.split()},
                    )
                    self.assertIs(arena.shared_allocation.registered, not hardware)
                    usage = (metrics[f"host_rank_{key}"] for key in ("mapping_reused", "allocation_calls"))
                    pins.setdefault(names, []).append((torch.cuda.set_device.call_count - set_device, *usage))
                    rows.append((metrics, reads.count(path.name), reads.count("catalog.json") - (version == 1)))
                    snapshots.append(snapshot)
                (owner, owner_reads, owner_catalog), (peer, peer_reads, peer_catalog) = rows
                owner_arena, peer_arena = arenas.values()
                self.assertEqual((owner_reads, peer_reads, owner_catalog, peer_catalog), (1, 0, 0, 0))
                self.assertEqual(owner_arena.shared_capacity, peer_arena.shared_capacity)
                owner_view, peer_view = (snapshot.publication for snapshot in snapshots)
                self.assertEqual(owner_view.index["metadata"], peer_view.index["metadata"])
                for key in ("tensors", "frames", "gaps"):
                    np.testing.assert_array_equal(getattr(owner_view, key), getattr(peer_view, key))
                for key, owner_value, peer_value in (
                    ("host_prepared_cache_created", 1, 0),
                    ("host_prepared_cache_reused", 0, 1),
                    ("host_rank_outer_zstd_tensors", 2 if version == 2 else 3, 0),
                    ("host_encoded_cache_hash_files", 2, 0),
                    ("host_rank_cpu_workers", 2, 0),
                ):
                    self.assertEqual((owner[key], peer[key]), (owner_value, peer_value), key)
                for names, metrics in zip(arenas, (owner, peer), strict=True):
                    staged = sum(len(expected[n]) for n in names.split()) if hardware else 0
                    self.assertEqual(metrics["host_rank_staging_copy_bytes"], staged)
                    self.assertEqual(metrics["host_rank_private_capacity_bytes"] > 0, hardware)
                if not hardware:
                    self.assertEqual(owner_arena.capacity, peer_arena.capacity)
                self.assertEqual(peer_view.tensors[TENSOR_IDS["foreign"]]["prepared_nbytes"] == 0, version == 2)
                shared.append((owner_arena.shared_capacity, owner_arena._worker))
                for snapshot in snapshots:
                    snapshot.close(True)
        # Per version: CUDA registrations, warm mapping reuse and allocations of each arena.
        self.assertEqual(list(pins.values()), [[(1, 0, 1), (0, 1, 0), (1, 0, 1), (0, 0, 1), (1, 0, 1)]] * 2)
        (first, worker), (warm, _), (grown, _), (de, _), (restored, _) = shared
        self.assertTrue(worker is not None and all(row[1] is worker for row in shared))
        self.assertIsNone(peer_arena._worker)
        self.assertEqual(first, warm)
        self.assertNotEqual(first["identity"], grown["identity"])
        self.assertEqual(grown["generation"], 2)
        self.assertGreater(grown["capacity"], first["capacity"])
        self.assertEqual(grown, de)
        self.assertEqual(grown, restored)

    def test_failed_shared_creator_cannot_publish_or_release_prepared_bytes(self):
        path, digest, _ = fixture(self.root / "v1", codec="bitcomp-zstd")
        participants = shared_participants()
        owner, peer = [host.HostArena("a", 0, identity) for identity in participants]
        self.addCleanup(owner.close)
        self.addCleanup(peer.close)
        request = metadata() | dict(participants=participants)
        prior_metrics = {}
        prior_publication = owner.prepare_publication(
            request | dict(manifest_path=str(path), manifest_sha256=digest),
            prior_metrics,
        )
        prior = owner.prepare_local(prior_publication, [TENSOR_IDS["dense"]], prior_metrics, False)
        prior.close(True)
        path, digest, _ = fixture(self.root / "v2", 2, "bitcomp-zstd")
        # A transient error publishing READY must reach a follower that gets the lock before
        # the owner can return its own RPC error. BUILDING alone would look like a permanent failure.
        write_record = worker._write_record

        def fail_ready(directory, name, record):
            if name == "state" and record["state"] == "READY":
                raise OSError(errno.EIO, "failed to publish READY")
            return write_record(directory, name, record)

        recovery = metadata(2, "b") | dict(manifest_path=str(path), manifest_sha256=digest)
        with patch.object(worker, "_write_record", side_effect=fail_ready):
            for rank in (0, 1):
                with self.assertRaises(OSError) as failed:
                    self.arena("b", rank).prepare_publication(recovery, {})
                self.assertEqual(failed.exception.errno, errno.EIO)

        request = metadata(2) | dict(participants=participants)
        with patch.object(worker, "_prepare_arena", side_effect=RuntimeError("decode failed")):
            with self.assertRaisesRegex(RuntimeError, "decode failed"):
                owner.prepare_publication(request | dict(manifest_path=str(path), manifest_sha256=digest), {})
        state = json.loads((owner.directory / "state.json").read_text())
        self.assertEqual(state["state"], "BUILDING")
        prior.close(True)
        self.assertEqual(json.loads((owner.directory / "state.json").read_text()), state)
        prepared_path = owner.directory / owner.shared_capacity["file"]
        owner.close()
        self.assertTrue(prepared_path.exists())
        with self.assertRaisesRegex(ValueError, "failed or already released"):
            peer.prepare_publication(request | dict(manifest_path=str(path), manifest_sha256=digest), {})
        self.assertIsNone(peer.allocation)
        self.assertIsNone(peer._worker)
        with self.assertRaisesRegex(ValueError, "engine APPLIED release"):
            owner.prepare_publication(
                metadata(3)
                | dict(
                    participants=participants,
                    manifest_path=str(path),
                    manifest_sha256=digest,
                ),
                {},
            )

    def test_payload_reader_handles_short_reads_and_failure(self):
        path = self.root / "payload.bin"

        class ShortReader:
            def __init__(self, stream):
                self.stream = stream

            def __enter__(self):
                return self

            def __exit__(self, *args):
                self.stream.close()

            def fileno(self):
                return self.stream.fileno()

            def readinto(self, destination):
                with destination[:64] as part:
                    return self.stream.readinto(part)

            def read(self, count):
                return self.stream.read(count)

        for data in (b"", bytes(range(251)) * 9, b"x" * 256):
            with self.subTest(bytes=len(data)):
                path.write_bytes(data)
                reader = ShortReader(path.open("rb", buffering=0))
                with (
                    patch.object(Path, "open", return_value=reader),
                    memoryview(bytearray(len(data))) as destination,
                ):
                    times = worker._read_verify_payload(
                        path,
                        destination,
                        {
                            "nbytes": len(data),
                            "sha256": hashlib.sha256(data).hexdigest(),
                        },
                        False,
                    )
                    self.assertEqual(destination, data)
                    self.assertTrue(all(value >= 0 for value in times))
                self.assertTrue(reader.stream.closed)
        path.write_bytes(b"a" * 80)
        with memoryview(bytearray(100)) as destination:
            with self.assertRaisesRegex(ValueError, "truncated delta payload"):
                worker._read_verify_payload(path, destination, {"nbytes": 80, "sha256": "0" * 64}, True)
        with memoryview(bytearray(80)) as destination:
            with self.assertRaisesRegex(ValueError, "payload size mismatch"):
                worker._read_verify_payload(path, destination, {"nbytes": 79, "sha256": "0" * 64}, True)

    def test_followers_wait_for_shared_ready_without_blocking_other_engines(self):
        path, digest, _ = fixture(self.root / "v1")
        first, follower, other = self.arena(), self.arena(rank=1), self.arena("b")
        previous = prepare_snapshot(first, path, digest, ["dense"], {}, metadata())
        previous.close(True)
        path, digest, expected = fixture(self.root / "v2", 2)
        slow_pool = first._worker.builder.pool = HostPayloadPool(2)
        self.addCleanup(slow_pool.close)
        entered, release, follower_started, follower_finished = [threading.Event() for _ in range(4)]
        snapshots, errors, metrics = [], [], {}
        decode = slow_pool.decode_zstd
        stale_checked, cancelled = threading.Event(), threading.Event()
        reads, locks = [], []
        read_bytes, flock = Path.read_bytes, host.fcntl.flock

        def observed_read(path):
            current = threading.current_thread()
            if current in threads:
                reads.append((current, path.name))
                if reads.count((threads[1], "state.json")) >= 3:
                    stale_checked.set()
            return read_bytes(path)

        def observed_lock(file, mode):
            current = threading.current_thread()
            # Only the publication lock; the follower's first preparation also attaches to the cohort.
            if current in threads and mode != host.fcntl.LOCK_UN and file.name == str(first.directory / ".lock"):
                locks.append((current, mode))
            return flock(file, mode)

        def blocked_decode(*args):
            entered.set()
            assert release.wait(5)
            return decode(*args)

        def build(arena, selected, finished=None):
            try:
                if finished is not None:
                    follower_started.set()
                snapshots.append(
                    prepare_snapshot(
                        arena,
                        path,
                        digest,
                        selected,
                        metrics if finished is not None else {},
                        metadata(2),
                        cancelled,
                    )
                )
            except BaseException as error:
                errors.append(error)
            finally:
                if finished is not None:
                    finished.set()

        threads = [
            threading.Thread(target=build, args=(first, ["dense"])),
            threading.Thread(
                target=build,
                args=(follower, ["expert"], follower_finished),
            ),
        ]
        with (
            patch.object(slow_pool, "decode_zstd", side_effect=blocked_decode),
            patch.object(Path, "read_bytes", new=observed_read),
            patch.object(host.fcntl, "flock", new=observed_lock),
        ):
            threads[1].start()
            try:
                self.assertTrue(follower_started.wait(5))
                self.assertTrue(stale_checked.wait(5))
                self.assertNotIn((threads[1], "index.json"), reads)
                threads[0].start()
                self.assertTrue(entered.wait(5))
                third = prepare_snapshot(other, path, digest, ["expert"], {}, metadata(2, engine="b"))
                self.assertEqual(bytes(third.get(TENSOR_IDS["expert"])), expected["expert"])
                self.assertFalse(release.is_set())
                self.assertFalse(follower_finished.is_set())
                self.assertNotEqual(first.directory, other.directory)
                third.close()
            finally:
                release.set()
                for thread in threads:
                    if thread.ident is not None:
                        thread.join(5)
                if any(thread.is_alive() for thread in threads):
                    cancelled.set()
                    for thread in threads:
                        if thread.ident is not None:
                            thread.join(5)
        self.assertTrue(all(not thread.is_alive() for thread in threads))
        self.assertEqual(errors, [])
        self.assertEqual(metrics["host_prepared_cache_reused"], 1)
        self.assertEqual(metrics["host_rank_outer_zstd_tensors"], 0)
        self.assertEqual(metrics["host_rank_cpu_workers"], 0)
        self.assertEqual(reads.count((threads[1], "index.json")), 1)
        self.assertNotIn((threads[0], "index.json"), reads)
        self.assertEqual({thread for thread, _ in locks}, set(threads))
        for thread, mode in locks:
            self.assertEqual(
                mode,
                host.fcntl.LOCK_EX if thread is threads[0] else host.fcntl.LOCK_SH | host.fcntl.LOCK_NB,
            )
        for snapshot in snapshots:
            snapshot.close()

    def test_unreleased_ready_reuse_release_rejection_and_dup_fd_unlock(self):
        path, digest, expected = fixture(self.root / "v1")
        arena, first_metrics = self.arena(), {}
        first = prepare_snapshot(arena, path, digest, expected, first_metrics, metadata())
        request = metadata() | dict(manifest_path=str(path), manifest_sha256=digest)
        # The child returns its own unreleased READY image again; nothing is rebuilt.
        reused = {}
        with patch.object(Path, "read_bytes", autospec=True, side_effect=Path.read_bytes) as read:
            again = arena.prepare_publication(request, reused)
        self.assertEqual(again.index, first.publication.index)
        self.assertEqual([call.args[0] for call in read.call_args_list], [arena.directory / "state.json"])
        for kind in ("encoded", "prepared"):
            self.assertEqual((reused[f"host_{kind}_cache_reused"], reused[f"host_{kind}_cache_created"]), (1, 0))
        first.close(True)
        # A released publication is never rebuilt, so its applied XOR mask cannot be served again.
        with self.assertRaisesRegex(ValueError, "failed or already released"):
            arena.prepare_publication(request, {})
        # A fork()ed descendant shares the .live open file description, as this dup does; close still unlocks it.
        self.addCleanup(os.close, os.dup(arena._live.fileno()))
        arena.close()
        self.assertIsNone(arena.mapping)
        # Close releases the cohort: the next owner reclaims it, files the CPU child mapped included.
        host._attach_namespace(arena.root, arena.root / "next", reclaim=True).close()
        self.assertFalse(arena.directory.exists())

    def test_shared_pin_serializes_first_rank_parallelizes_peers_and_skips_warm_reuse(self):
        participants = [
            dict(
                engine_id="a",
                rank_id=f"a-original-{rank}",
                host_cache_id="shared-host-a",
                pid=100 + rank,
                tp_rank=rank,
                dp_rank=0,
                pp_rank=0,
            )
            for rank in range(3)
        ]
        arenas = [host.HostArena("a", 0, p) for p in participants]
        for arena in arenas:
            self.addCleanup(arena.close)
        owner, follower1, follower2 = arenas

        path, digest, expected = fixture(self.root / "v1")
        request = metadata() | dict(participants=participants) | dict(manifest_path=str(path), manifest_sha256=digest)
        m_owner, m_f1, m_f2 = {}, {}, {}
        owner_pub = owner.prepare_publication(request, m_owner)
        f1_pub = follower1.prepare_publication(request, m_f1)
        f2_pub = follower2.prepare_publication(request, m_f2)

        pin_entered, release_pin = threading.Event(), threading.Event()
        waiters_ready = threading.Barrier(3)
        peer_parallel = threading.Barrier(2)
        state_lock = threading.Lock()
        active_pins = [0]
        owner_max_concurrent = [0]
        real_flock = host.fcntl.flock
        pin_lock_path = str(owner.directory / ".pin.lock")
        lease_path = str(owner.directory / ".pinned-1")
        pin_locks = []
        notified_waiters = {threading.get_ident()}

        def tracked_pin(mapping):
            with state_lock:
                active_pins[0] += 1
                is_first = not pin_entered.is_set()
                if is_first:
                    pin_entered.set()
                if not release_pin.is_set():
                    owner_max_concurrent[0] = max(owner_max_concurrent[0], active_pins[0])
            try:
                if is_first:
                    assert release_pin.wait(5)
                else:
                    # Followers must be able to execute pin() concurrently after the first rank finishes.
                    peer_parallel.wait(5)
                mapping.registered = True
            finally:
                with state_lock:
                    active_pins[0] -= 1

        def observed_flock(file, mode):
            if file.name in (pin_lock_path, lease_path) and mode != host.fcntl.LOCK_UN:
                pin_locks.append((Path(file.name).name, mode))
                try:
                    return real_flock(file, mode)
                except BlockingIOError:
                    if file.name == pin_lock_path:
                        tid = threading.get_ident()
                        with state_lock:
                            first_block = tid not in notified_waiters
                            if first_block:
                                notified_waiters.add(tid)
                        if first_block:
                            waiters_ready.wait(5)
                    raise
            return real_flock(file, mode)

        results, errors = {}, []

        def run(name, arena, pub, metrics, cancelled=None):
            try:
                snap = arena.prepare_local(pub, [TENSOR_IDS["dense"]], metrics, False, cancelled)
                results[name] = (snap, metrics)
            except BaseException as error:
                errors.append((name, error))

        f1_cancel, f2_cancel = threading.Event(), threading.Event()
        with (
            patch.object(FakeHostMapping, "pin", new=tracked_pin),
            patch.object(host.fcntl, "flock", new=observed_flock),
        ):
            t_owner = threading.Thread(target=run, args=("owner", owner, owner_pub, m_owner))
            t_f1 = threading.Thread(target=run, args=("f1", follower1, f1_pub, m_f1, f1_cancel))
            t_f2 = threading.Thread(target=run, args=("f2", follower2, f2_pub, m_f2, f2_cancel))
            t_owner.start()
            try:
                self.assertTrue(pin_entered.wait(5))
                t_f1.start()
                t_f2.start()
                waiters_ready.wait(5)
                # Both followers must still be blocked while the first rank migrates alone.
                self.assertEqual(owner_max_concurrent[0], 1)
                # A waiter that cancels while .pin.lock is held aborts promptly without leaking state.
                aborted_arena, aborted_metrics = host.HostArena("a", 0, participants[1]), {}
                self.addCleanup(aborted_arena.close)
                aborted_pub = aborted_arena.prepare_publication(request, aborted_metrics)
                with self.assertRaisesRegex(RuntimeError, "host preparation aborted"):
                    aborted_arena.prepare_local(aborted_pub, [TENSOR_IDS["dense"]], aborted_metrics, False, one_poll())
                self.assertIsNone(aborted_arena.shared_allocation)
                self.assertIsNone(aborted_arena._pin_lease)
            finally:
                release_pin.set()
                t_owner.join(5)
                for thread in (t_f1, t_f2):
                    if thread.ident is not None:
                        thread.join(5)

        self.assertEqual(errors, [])
        self.assertEqual(owner_max_concurrent[0], 1)
        for name in ("owner", "f1", "f2"):
            self.assertEqual(results[name][1]["host_rank_allocation_calls"], 1)
            self.assertEqual(bytes(results[name][0].get(TENSOR_IDS["dense"])), expected["dense"])
        results["f2"][0].close()
        results["f1"][0].close()
        results["owner"][0].close(True)

        # Warm reuse on the same capacity generation must skip .pin.lock and .pinned-<gen> completely.
        path2, digest2, expected2 = fixture(self.root / "v2", 2)
        request2 = (
            metadata(2) | dict(participants=participants) | dict(manifest_path=str(path2), manifest_sha256=digest2)
        )
        warm_owner, warm_f1 = {}, {}
        owner_pub2 = owner.prepare_publication(request2, warm_owner)
        f1_pub2 = follower1.prepare_publication(request2, warm_f1)
        pin_locks.clear()
        with patch.object(host.fcntl, "flock", new=observed_flock):
            s_owner = owner.prepare_local(owner_pub2, [TENSOR_IDS["dense"]], warm_owner, False)
            s_f1 = follower1.prepare_local(f1_pub2, [TENSOR_IDS["dense"]], warm_f1, False)
        self.assertEqual(pin_locks, [])
        self.assertEqual(warm_owner["host_rank_mapping_reused"], 1)
        self.assertEqual(warm_f1["host_rank_mapping_reused"], 1)
        self.assertEqual(bytes(s_owner.get(TENSOR_IDS["dense"])), expected2["dense"])
        self.assertEqual(bytes(s_f1.get(TENSOR_IDS["dense"])), expected2["dense"])
        s_f1.close()
        s_owner.close(True)

        # Closing all arenas releases every .pinned-1 lease.
        for arena in arenas:
            arena.close()
        with Path(lease_path).open("a+b") as probe:
            fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(probe, fcntl.LOCK_UN)


@pytest.mark.parametrize(
    "fstype,admitted",
    [("tmpfs", True), ("ext4", True), ("xfs", True), ("nfs4", False), ("fuse.sshfs", False), ("cifs", False)],
)
def test_host_cache_admits_tmpfs_or_local_disk_and_rejects_emulated_flock(tmp_path, monkeypatch, fstype, admitted):
    # The innermost mount decides; NFS, CIFS and FUSE emulate flock with POSIX locks cohort reclamation cannot use.
    root = tmp_path / "cache"
    mountinfo = tmp_path / "mountinfo"
    mountinfo.write_text(
        "22 1 0:21 / / rw - overlay overlay rw\n"
        f"23 22 0:22 / {str(tmp_path.resolve()).replace(' ', chr(92) + '040')} rw - {fstype} {fstype} rw\n"
    )
    real_open = open

    def fake_open(path, *args, **kwargs):
        return real_open(mountinfo if path == "/proc/self/mountinfo" else path, *args, **kwargs)

    monkeypatch.setattr("builtins.open", fake_open)
    monkeypatch.setenv("GPU_DELTA_HOST_CACHE_DIR", str(root))
    if admitted:
        assert host._cache_base() == root.resolve()
    else:
        with pytest.raises(ValueError, match="tmpfs or a local ext4/xfs disk"):
            host._cache_base()


@pytest.mark.parametrize("pause", ["after-mkdir", "before-live-lock"])
def test_owner_reclaims_only_unlocked_cohorts_under_the_root_lock(tmp_path, pause):
    live = host._attach_namespace(tmp_path, tmp_path / "live", reclaim=False)
    host._attach_namespace(tmp_path, tmp_path / "dead", reclaim=False).close()
    (tmp_path / "legacy").mkdir()  # Written before cohorts held liveness locks.
    entered, proceed = threading.Event(), threading.Event()
    mkdir, flock, rmtree = Path.mkdir, fcntl.flock, shutil.rmtree

    def hold(reached):
        if reached:
            entered.set()
            assert proceed.wait(5)

    def paused_mkdir(path, *args, **kwargs):
        mkdir(path, *args, **kwargs)
        hold(pause == "after-mkdir" and path.name == "new")

    def paused_flock(target, operation):
        hold(pause == "before-live-lock" and operation == fcntl.LOCK_SH and Path(target.name).parent.name == "new")
        return flock(target, operation)

    def unlocked_rmtree(path, **kwargs):
        with (tmp_path / ".lock").open("a+b") as probe:
            flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)  # Dead cohorts are deleted after the root lock's release.
        rmtree(path, **kwargs)

    with (
        patch.object(Path, "mkdir", paused_mkdir),
        patch.object(host.fcntl, "flock", paused_flock),
        patch.object(host.shutil, "rmtree", unlocked_rmtree),
        ThreadPoolExecutor(2) as pool,
    ):
        new = pool.submit(host._attach_namespace, tmp_path, tmp_path / "new", False)
        assert entered.wait(5)
        owner = pool.submit(host._attach_namespace, tmp_path, tmp_path / "own", True)
        # A cohort created but not yet share-locked still holds the root lock, so the owner cannot judge it.
        with pytest.raises(TimeoutError):
            owner.result(timeout=0.2)
        proceed.set()
        locks = [live, new.result(5), owner.result(5)]
    assert sorted(path.name for path in tmp_path.iterdir() if path.is_dir()) == ["live", "new", "own"]
    for lock in locks:
        lock.close()


def test_a_failed_reclaim_leaks_the_dead_cohort_and_never_fails_the_attach(tmp_path):
    host._attach_namespace(tmp_path, tmp_path / "dead", reclaim=False).close()
    with patch.object(Path, "rename", side_effect=OSError("busy")):
        host._attach_namespace(tmp_path, tmp_path / "own", reclaim=True).close()
    assert sorted(path.name for path in tmp_path.iterdir() if path.is_dir()) == ["dead", "own"]


@pytest.mark.parametrize("codec", ["snappy-zstd", "lz4-zstd", "lz4", "gap", "gap-zstd"])
def test_bounded_jobs_decode_raw_and_compressed_bytes_exactly(codec, tmp_path):
    expected = {f"t{i}": bytes([i % 251]) * (31 + i * 31) for i in range(97)}
    # Both owners get a two-chunk tensor, with and without a Zstd content size.
    expected["t33"] = bytes(range(256)) * 4096 + bytes(range(19))
    expected["t34"] = expected["t33"][::-1]
    wrapped = codec.endswith("-zstd")
    owners = [{}, {}]
    for i, (name, value) in enumerate(expected.items()):
        owners[int(i % 3 == 0)][name] = matrix(value, wrapped=wrapped, write_content_size=i != 33)
    expected |= {"raw": b"raw-target-value", "raw-large": bytes(range(256)) * 256}
    owners[0]["raw"], owners[1]["raw-large"] = expected["raw"], expected["raw-large"]
    path, _ = write_publication(tmp_path / "publication", owners, codec=codec)
    names, raw, encoded, file_spans, columns = arena_inputs(path)
    tensors = np.zeros(len(names), dtype=worker.TENSOR_DTYPE)
    tensors["prepared_nbytes"] = [len(expected[name]) for name in names]
    aligned = (tensors["prepared_nbytes"] + 15) // 16 * 16
    tensors["prepared_offset"] = np.cumsum(aligned) - aligned
    backing = bytearray(
        b"left" + bytes(int(np.max(tensors["prepared_offset"] + tensors["prepared_nbytes"]))) + b"right"
    )
    destination = memoryview(backing)[4:-5]
    jobs = worker._arena_jobs(tensors, raw, np.arange(len(names)))
    metrics = {name: 0 for name in worker._PREPARE_METRICS}
    pool = HostPayloadPool(2)
    try:
        with (
            patch.object(pool.executor, "submit", wraps=pool.executor.submit) as submit,
            patch.object(pool, "decode_zstd", wraps=pool.decode_zstd) as decode,
        ):
            worker._prepare_arena(
                memoryview(destination), tensors, jobs, encoded, file_spans, columns, pool, metrics, codec
            )
        assert submit.call_count == 4 * pool.workers
        assert metrics["host_rank_outer_zstd_tensors"] == (97 if wrapped else 0)
        assert metrics["host_rank_encoded_copy_tensors"] == (0 if wrapped else 97)
        if not wrapped:
            decode.assert_not_called()
            assert metrics["host_rank_encoded_copy_bytes"] == sum(
                len(v) for k, v in expected.items() if not k.startswith("raw")
            )
        else:
            assert decode.call_count == submit.call_count
        for ordinal, name in enumerate(names):
            row = tensors[ordinal]
            start, count = int(row["prepared_offset"]), int(row["prepared_nbytes"])
            assert destination[start : start + count] == expected[name]
        assert backing[:4] == b"left" and backing[-5:] == b"right"
        # A span cannot read the following logical file in the shared backing. The production
        # writer never emits such an offset, so a copy of its columns is mutated by hand.
        for name in ("t1", "raw"):
            ordinal = names.index(name)
            offsets = columns["tensors.payload_offset"].copy()
            offsets[ordinal] = file_spans[columns["tensors.payload_file"][ordinal], 1]
            escaped = columns | {"tensors.payload_offset": offsets}
            with pytest.raises(ValueError, match="span escapes declared file"):
                worker._prepare_arena(destination, tensors, jobs, encoded, file_spans, escaped, pool, metrics, codec)
    finally:
        pool.close()


@pytest.mark.parametrize("codec", ["snappy-zstd", "lz4"])
def test_failed_tensor_drains_other_groups_before_releasing_views(codec, tmp_path):
    entered, release, finished = threading.Event(), threading.Event(), threading.Event()
    attempted, errors = [], []

    def decode_one(payload, destination):
        index = payload[0]
        attempted.append(index)
        if index == 0:
            raise ValueError("intentional bad frame")
        if index == 19:
            entered.set()
            assert release.wait(5)
        destination[:] = payload

    def decode(payloads, sizes, offsets, destination):
        for payload, size, offset in zip(payloads, sizes, offsets, strict=True):
            decode_one(memoryview(payload), destination[offset : offset + size])
        return 0.0

    frame = dict(encoded_offset=0, encoded_bytes=1, decoded_offset=0, decoded_bytes=1)
    outer = dict(encoded_bytes=1, decoded_bytes=1, frames=[frame] if codec.endswith("-zstd") else [])
    # One-byte payloads name their tensor; zero padding keeps sorted ordinals in that order.
    owner = {
        f"{i:02d}": dict(frames=[frame], payload=bytes([i]), outer=outer, changed_bytes=1, nbytes=1) for i in range(20)
    }
    path, _ = write_publication(tmp_path / "publication", [owner], codec=codec)
    _, raw, encoded, file_spans, columns = arena_inputs(path)
    tensors = np.zeros(20, dtype=worker.TENSOR_DTYPE)
    tensors["prepared_offset"] = np.arange(20)
    tensors["prepared_nbytes"] = 1
    pool = SimpleNamespace(workers=2, executor=ThreadPoolExecutor(max_workers=2), decode_zstd=decode)

    def run():
        try:
            worker._prepare_arena(
                memoryview(bytearray(20)),
                tensors,
                worker._arena_jobs(tensors, raw, np.arange(20)),
                encoded,
                file_spans,
                columns,
                pool,
                {name: 0 for name in worker._PREPARE_METRICS},
                codec,
            )
        except ValueError as error:
            errors.append(str(error))
        finally:
            finished.set()

    def copy(destination, source):
        decode_one(memoryview(source), memoryview(destination))

    thread = threading.Thread(target=run)
    with patch.object(worker, "copy_bytes", side_effect=copy):
        thread.start()
        try:
            assert entered.wait(5)
            assert not finished.is_set()
        finally:
            release.set()
            thread.join(5)
            pool.executor.shutdown(wait=True)
    assert finished.is_set() and errors == ["intentional bad frame"]
    assert sorted(attempted) == [i for i in range(20) if i not in {8, 16}]


@pytest.mark.parametrize("finish", ["close", "failure", "missing", "corrupt-zstd"])
def test_cpu_process_reuses_exact_publications_without_torch(tmp_path, monkeypatch, finish):
    direct = finish == "corrupt-zstd"
    if direct and sys.platform != "linux":
        pytest.skip("direct libzstd pool requires Linux")
    monkeypatch.setattr(host, "configured_cpu_workers", lambda: 2)
    cache = tmp_path / "cache"
    cache.mkdir()
    guard = tmp_path / "import-guard"
    launches, popen = [], subprocess.Popen

    def launch(command, **kwargs):
        # Bootstrap the actual isolated entry file; do not import this test module.
        code = f"""
import runpy, sys
from pathlib import Path
def guard_import(event, args):
    if event == 'import' and args[0].split('.')[0] in {{'torch', 'miles', 'sglang', 'flashinfer'}}:
        raise ImportError('GPU/model imports are forbidden in the CPU worker')
sys.addaudithook(guard_import)
Path({str(guard)!r}).touch()
entry = sys.argv.pop(1)
sys.argv[0] = entry
runpy.run_path(entry, run_name='__main__')
"""
        entry = command.index(str(Path(host.__file__).with_name("host_worker.py")))
        process = popen(command[:entry] + ["-c", code] + command[entry:], **kwargs)
        launches.append(process)
        return process

    monkeypatch.setattr(host.subprocess, "Popen", launch)
    namespace = {"participants": shared_participants()}
    client = host.CpuWorker(cache)
    previous, identities, metrics_by_version = None, [], []
    try:
        for version in (1, 2):
            # Cross the 1 MiB direct-decode threshold on one variant. Vary the bytes
            # between publications so a stale cache cannot pass the warm check.
            dense = bytes([version]) * (600 << 10) if direct else DENSE
            foreign = bytes([version + 2]) * (600 << 10) if direct else FOREIGN
            path, digest, expected = fixture(tmp_path / str(version), version, "bitcomp-zstd", dense, matrix(foreign))
            expected["foreign"] = foreign
            expected_publication = {
                "manifest_path": str(path),
                "manifest_sha256": digest,
                "session_id": f"publication-{version}",
                "base_stream_id": None if version == 1 else "stream",
                "stream_id": "stream",
                "base_version": version - 1,
                "target_version": version,
                "plan_digest": "fixture-plan",
                "skip_payload_hash": False,
            }
            metrics = {}
            current = client.prepare(expected_publication, namespace, metrics, None)
            assert current["cpu_worker"]["pid"] == client.process.pid != os.getpid()
            identities.append(current["cpu_worker"])
            catalog = json.loads((cache / current["catalog"]["file"]).read_bytes())
            numeric = (cache / current["metadata"]["file"]).read_bytes()
            tensors, frames, gaps = worker._metadata_views(numeric, current["metadata_counts"])
            prepared = (cache / current["prepared"]["file"]).read_bytes()
            for ordinal, entry in enumerate(catalog["tensors"]):
                row = tensors[ordinal]
                start, size = int(row["prepared_offset"]), int(row["prepared_nbytes"])
                assert prepared[start : start + size] == expected[entry["name"]]
            assert frames.shape[0] == 4 and gaps.shape[1] == 2
            assert metrics["host_rank_outer_zstd_frames"] == 3
            assert metrics["host_rank_outer_zstd_decoded_bytes"] == sum(
                len(expected[k]) for k in ("dense", "expert", "foreign")
            )
            if previous is not None:
                assert all(current[k] == previous[k] for k in ("encoded", "prepared", "metadata"))
                assert all(
                    metrics[k] == 0
                    for k in (
                        "host_encoded_cache_allocation_calls",
                        "host_prepared_cache_allocation_calls",
                        "host_metadata_cache_allocation_calls",
                        "host_cpu_worker_spawn_s",
                    )
                )
            metrics_by_version.append(metrics)
            assert json.loads((cache / "state.json").read_text()) == {"token": current["token"], "state": "READY"}
            client.release(current["token"])
            assert json.loads((cache / "state.json").read_text()) == {"token": current["token"], "state": "REUSABLE"}
            previous = current
        assert identities[0] == identities[1] and guard.exists()
        assert metrics_by_version[0]["host_cpu_worker_spawn_s"] > 0
        if finish != "close":
            bad = expected_publication | {
                "session_id": "bad-publication",
                "manifest_sha256": "0" * 64,
                "base_version": 2,
                "target_version": 3,
            }
            if direct:
                # Seal the corrupted Zstd checksum under a valid publication SHA.
                corrupt = matrix(foreign)
                payload = bytearray(corrupt["payload"])
                payload[-1] ^= 1
                corrupt["payload"] = payload
                path, digest, _ = fixture(tmp_path / "3", 3, "bitcomp-zstd", dense, corrupt)
                bad.update(manifest_path=str(path), manifest_sha256=digest)
                with pytest.raises(ValueError, match="Zstd"):
                    client.prepare(bad, namespace, {}, None)
            elif finish == "missing":
                bad["manifest_path"] = str(tmp_path / "unavailable" / "manifest.json")
                with pytest.raises(FileNotFoundError):
                    client.prepare(bad, namespace, {}, None)
                state = json.loads((cache / "state.json").read_bytes())
                assert state == {"token": host.publication_token(bad), "state": "FAILED", "errno": errno.ENOENT}
            else:
                with pytest.raises(ValueError, match="manifest SHA256 mismatch"):
                    client.prepare(bad, namespace, {}, None)
            with pytest.raises(RuntimeError, match="cannot restart"):
                client.prepare(expected_publication, namespace, {}, None)
        client.close()
        assert client.process.poll() is not None and len(launches) == 1
        with pytest.raises(ChildProcessError):
            os.waitpid(client.process.pid, os.WNOHANG)
    finally:
        if client.process.poll() is None:
            client.close(terminate=True)
        client.close()


@pytest.mark.parametrize("abort", ["cancel", "child-exit"])
def test_cpu_process_failure_stops_writer_and_never_releases_publication(tmp_path, monkeypatch, abort):
    cache = tmp_path / "cache"
    cache.mkdir()
    monkeypatch.setattr(host, "_cache_base", lambda: cache)
    monkeypatch.setattr(host, "configured_cpu_workers", lambda: 2)
    ready_r, ready_w = os.pipe()
    release_r, release_w = os.pipe()
    cancelled, finished = threading.Event(), threading.Event()
    launches, errors, popen = [], [], subprocess.Popen

    def launch(command, **kwargs):
        code = f"""
import fcntl, json, os, sys
from multiprocessing.connection import Connection
from pathlib import Path
fd = int(sys.argv[sys.argv.index('--socket-fd') + 1])
connection = Connection(fd)
directory = Path(json.loads(connection.recv_bytes())['directory'])
# Like the real child, consume the prepare request before building.
assert json.loads(connection.recv_bytes())['command'] == 'prepare'
with (directory / '.lock').open('a+b') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    (directory / 'state.json').write_text(json.dumps({{'state': 'BUILDING'}}))
    with (directory / 'inflight.bin').open('wb') as pending:
        pending.write(b'started')
        pending.flush()
        os.write({ready_w}, b'1')
        os.read({release_r}, 1)
        pending.write(b'finished')
        pending.flush()
    os._exit(7)
"""
        entry = command.index(str(Path(host.__file__).with_name("host_worker.py")))
        kwargs["pass_fds"] += (ready_w, release_r)
        process = popen(command[:entry] + ["-c", code] + command[entry:], **kwargs)
        launches.append(process)
        return process

    monkeypatch.setattr(host.subprocess, "Popen", launch)
    path, digest, _ = fixture(tmp_path / "publication", codec="bitcomp-zstd")
    arena = host.HostArena("a", 0, shared_participants()[0])

    def build():
        try:
            arena.prepare_publication(
                metadata() | dict(manifest_path=str(path), manifest_sha256=digest),
                {},
                cancelled,
            )
        except RuntimeError as error:
            errors.append(error)
        finally:
            finished.set()

    thread = threading.Thread(target=build)
    thread.start()
    try:
        assert select.select([ready_r], [], [], 10)[0] and os.read(ready_r, 1) == b"1"
        assert not finished.is_set()
        with (arena.directory / ".lock").open("a+b") as lock:
            with pytest.raises(BlockingIOError):
                host.fcntl.flock(lock, host.fcntl.LOCK_EX | host.fcntl.LOCK_NB)
            assert json.loads((arena.directory / "state.json").read_text())["state"] == "BUILDING"
            if abort == "cancel":
                cancelled.set()
            else:
                os.write(release_w, b"1")
            thread.join(10)
            assert not thread.is_alive() and len(errors) == 1
            host.fcntl.flock(lock, host.fcntl.LOCK_EX | host.fcntl.LOCK_NB)
            host.fcntl.flock(lock, host.fcntl.LOCK_UN)
            assert json.loads((arena.directory / "state.json").read_text())["state"] == "BUILDING"
        assert launches[0].poll() is not None
        assert (arena.directory / "inflight.bin").read_bytes() == (
            b"started" if abort == "cancel" else b"startedfinished"
        )
        with pytest.raises(ChildProcessError):
            os.waitpid(launches[0].pid, os.WNOHANG)
        client = arena._worker
        arena.close()
        assert arena._worker is client
        with pytest.raises(RuntimeError, match="cannot restart"):
            client.prepare({}, {}, {}, None)
        assert len(launches) == 1
    finally:
        cancelled.set()
        thread.join(10)
        arena.close()
        for fd in (ready_r, ready_w, release_r, release_w):
            os.close(fd)


@pytest.mark.parametrize("reason", ["eof", "parent-death"])
def test_cpu_process_stops_on_eof_or_exact_parent_death(reason):
    # Keep the socket peer alive for parent-death, so EOF cannot explain exit.
    parent = subprocess.Popen(
        [sys.executable, "-I", "-c", "import sys; sys.stdin.buffer.read()"],
        stdin=subprocess.PIPE,
    )
    local, child = socket.socketpair()
    # The child watches the scheduler's own pidfd number; select() rejects numbers >= FD_SETSIZE (1024).
    limits = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (max(limits[0], 1025), limits[1]))
    pidfd = os.pidfd_open(parent.pid)
    parent_fd = fcntl.fcntl(pidfd, fcntl.F_DUPFD_CLOEXEC, 1024)
    os.close(pidfd)
    process = subprocess.Popen(
        [
            sys.executable,
            "-I",
            "-B",
            worker.__file__,
            "--socket-fd",
            str(child.fileno()),
            "--parent-fd",
            str(parent_fd),
        ],
        pass_fds=(child.fileno(), parent_fd),
    )
    child.close()
    child_fd = os.pidfd_open(process.pid)
    try:
        if reason == "eof":
            local.close()
        else:
            parent.terminate()
            parent.wait(timeout=10)
            assert local.fileno() >= 0
        assert select.select([child_fd], [], [], 10)[0]
        assert process.wait(timeout=10) == (0 if reason == "eof" else 1)
    finally:
        local.close()
        if process.poll() is None:
            process.kill()
        process.wait(timeout=10)
        if parent.poll() is None:
            parent.terminate()
        parent.wait(timeout=10)
        parent.stdin.close()
        os.close(parent_fd)
        os.close(child_fd)
        resource.setrlimit(resource.RLIMIT_NOFILE, limits)


def test_load_columns_zero_copy_and_validation():
    from safetensors.numpy import load as st_load
    from safetensors.numpy import save as st_save

    arrays = {
        "empty": np.empty(0, dtype=np.int64),
        "vec": np.arange(17, dtype=np.int64),
        "mat": np.arange(12, dtype=np.uint32).reshape(3, 4),
        "flag": np.array([True, False, True], dtype=np.bool_),
    }
    raw = st_save(arrays, metadata={"note": "ignored"})
    loaded = worker.load_columns(raw)
    reference = st_load(raw)
    assert set(loaded) == set(reference)
    for name, ref in reference.items():
        np.testing.assert_array_equal(loaded[name], ref)
        assert loaded[name].dtype == ref.dtype
        assert loaded[name].shape == ref.shape
        assert not loaded[name].flags.writeable
    with pytest.raises(ValueError, match="truncated"):
        worker.load_columns(b"123")
    with pytest.raises(ValueError, match="exceeds"):
        worker.load_columns(raw[:12])
    with pytest.raises(ValueError, match="span mismatch"):
        bad = st_save({"x": np.arange(4, dtype=np.int64)})[:-4]
        worker.load_columns(bad)


def test_pipelined_read_verify_payloads_checks_bytes_and_hash(tmp_path):
    """Pipelined read+SHA256 matches backing bytes, rejects corrupt digests, and preserves metrics."""
    payload = bytes(range(251)) * ((5 << 20) // 251)
    file_path = tmp_path / "shard.bin"
    file_path.write_bytes(payload)
    manifest = tmp_path / "manifest.json"
    manifest.write_bytes(b"{}")
    good_sha = hashlib.sha256(payload).hexdigest()
    definitions = {"shard.bin": {"name": "shard.bin", "nbytes": len(payload), "sha256": good_sha}}
    spans = np.array([[0, len(payload)]], dtype=np.int64)
    backing = bytearray(len(payload))
    pool = HostPayloadPool(workers=4)
    try:
        metrics = worker.new_metrics()
        worker._read_verify_payloads(manifest, memoryview(backing), spans, definitions, pool, metrics, False)
        assert bytes(backing) == payload
        assert metrics["host_encoded_cache_read_worker_sum_s"] > 0
        assert metrics["host_encoded_cache_sha256_worker_sum_s"] > 0

        bad_defs = {"shard.bin": {"name": "shard.bin", "nbytes": len(payload), "sha256": "0" * 64}}
        with pytest.raises(ValueError, match="SHA256 mismatch"):
            worker._read_verify_payloads(
                manifest, memoryview(backing), spans, bad_defs, pool, worker.new_metrics(), False
            )
    finally:
        pool.close()


def test_configured_cpu_workers_autoscales_and_validates_bounds(monkeypatch):
    monkeypatch.delenv("GPU_DELTA_CPU_WORKERS", raising=False)
    for cpus, expected in ((16, 32), (64, 32), (128, 64), (256, 128), (512, 128)):
        monkeypatch.setattr(os, "cpu_count", lambda n=cpus: n)
        assert worker.configured_cpu_workers() == expected
    monkeypatch.setenv("GPU_DELTA_CPU_WORKERS", "128")
    assert worker.configured_cpu_workers() == 128
    monkeypatch.setenv("GPU_DELTA_CPU_WORKERS", "129")
    with pytest.raises(ValueError, match="between 1 and 128"):
        worker.configured_cpu_workers()
    monkeypatch.setenv("GPU_DELTA_CPU_WORKERS", "0")
    with pytest.raises(ValueError, match="between 1 and 128"):
        worker.configured_cpu_workers()


def test_reset_host_affinity_widens_narrowed_mask(monkeypatch):
    applied = []
    monkeypatch.setattr(worker.sys, "platform", "linux")
    monkeypatch.setattr(worker, "_SET_MEMPOLICY_SYSCALL", {})
    monkeypatch.setattr(worker.os, "sched_getaffinity", lambda pid: {0, 2}, raising=False)
    monkeypatch.setattr(worker.os, "sched_setaffinity", lambda pid, cpus: applied.append(set(cpus)), raising=False)
    # The helper can widen to the intersection of PID 1 and the cgroup CPU list.
    with (
        patch.object(Path, "exists", return_value=True),
        patch.object(Path, "read_text", side_effect=["Cpus_allowed_list: 0,2-3,5", "0-3"]),
    ):
        worker._reset_host_affinity()
    assert applied == [{0, 2, 3}]

    # Already equal or disjoint masks are not widened.
    applied.clear()
    monkeypatch.setattr(worker, "_container_allowed_cpus", lambda: {0, 2, 3})
    for allowed in ({0, 2, 3}, {1}):
        monkeypatch.setattr(worker.os, "sched_getaffinity", lambda pid, cpus=allowed: cpus, raising=False)
        worker._reset_host_affinity()
    assert applied == []


def test_allowed_numa_nodes_intersects_online_with_mems_allowed(monkeypatch):
    def fake_read_text(self):
        if str(self) == "/sys/devices/system/node/online":
            return "0-3\n"
        if str(self) == "/proc/self/status":
            return "Name:\tpython\nMems_allowed_list:\t0,2-5\n"
        raise FileNotFoundError(self)

    monkeypatch.setattr(Path, "read_text", fake_read_text)
    assert worker._allowed_numa_nodes() == [0, 2, 3]


def test_numa_interleave_saves_and_restores_previous_policy(monkeypatch):
    calls = []
    set_sysno, get_sysno = 238, 239
    mask = worker._nodemask((0, 1, 2, 3), 1)
    maxnode = ctypes.sizeof(ctypes.c_ulong) * 8

    class FakeLibc:
        def syscall(self, sysno, *args):
            if sysno == get_sysno:
                mode_ptr, mask_ptr = args[0], args[1]
                ctypes.cast(mode_ptr, ctypes.POINTER(ctypes.c_int))[0] = 2  # MPOL_BIND
                ctypes.cast(mask_ptr, ctypes.POINTER(ctypes.c_ulong))[0] = 0b0001  # node 0
                calls.append(("get",))
                return 0
            if sysno == set_sysno:
                mode = args[0]
                bits = ctypes.cast(args[1], ctypes.POINTER(ctypes.c_ulong))[0] if args[1] is not None else 0
                calls.append(("set", mode, bits))
                return 0
            raise AssertionError(f"unexpected syscall {sysno}")

    monkeypatch.setattr(
        worker,
        "_numa_interleave_config",
        lambda: (FakeLibc(), set_sysno, get_sysno, mask, maxnode),
    )
    with worker._numa_interleave():
        assert calls == [("get",), ("set", worker._MPOL_INTERLEAVE, 0b1111)]
    assert calls == [
        ("get",),
        ("set", worker._MPOL_INTERLEAVE, 0b1111),
        ("set", 2, 0b0001),
    ]


def test_grown_and_shrunk_capacity_are_scale_invariant_and_bounded():
    align = worker._CAPACITY_ALIGNMENT

    def align_up(n):
        return (n + align - 1) // align * align

    assert worker.grown_capacity(None, 0) == (0, 1)
    assert worker.grown_capacity({"capacity": 0, "generation": 1}, 0) is None

    # Cold allocation (including from zero capacity) reserves 1/8 (12.5%) headroom without size breakpoints.
    step0 = 118 << 30
    expected_cold = align_up(step0 + (step0 >> 3))
    assert worker.grown_capacity(None, step0) == (expected_cold, 1)
    assert worker.grown_capacity({"capacity": 0, "generation": 1}, step0) == (expected_cold, 2)
    # Small cumulative drift (< 12.5%) reuses cold capacity in place.
    step20 = 127_689_053_872  # 118.92 GiB
    assert worker.grown_capacity({"capacity": expected_cold, "generation": 1}, step20) is None

    # Slow overflow on a large arena adapts to the 1/4 headroom floor instead of doubling (2x).
    slow_prev = {"capacity": step0, "generation": 1}
    assert worker.grown_capacity(slow_prev, step20) == (align_up(step20 + (step20 >> 2)), 2)

    # Moderate step jump adapts to the observed delta inside [1/4, 1/2] of size.
    jump_prev = {"capacity": 10 << 30, "generation": 1}
    jump_size = 15 << 30
    assert worker.grown_capacity(jump_prev, jump_size) == (align_up(jump_size + (jump_size - (10 << 30))), 2)

    # Rapid ramp-up caps growth headroom at 1/2 (1.5x total, never 2x).
    ramp_prev = {"capacity": align, "generation": 1}
    ramp_size = 8 * align
    assert worker.grown_capacity(ramp_prev, ramp_size) == (align_up(ramp_size + (ramp_size >> 1)), 2)

    # Small arenas get generous relative headroom purely from _CAPACITY_ALIGNMENT, with no 256 MiB cliff.
    assert worker.grown_capacity({"capacity": align, "generation": 1}, align + 1) == (2 * align, 2)
    assert worker.grown_capacity({"capacity": 2 * align, "generation": 1}, 2 * align + 1) == (3 * align, 2)

    # Live max_capacity clamps speculative headroom down so a fitting publication avoids ENOSPC.
    tight_max = step20 + (2 << 30)
    clamped, gen = worker.grown_capacity(slow_prev, step20, max_capacity=tight_max)
    assert step20 <= clamped <= tight_max and gen == 2
    exact_clamped, _ = worker.grown_capacity(slow_prev, step20, max_capacity=step20 + 4096)
    assert step20 <= exact_clamped <= step20 + 4096

    # Hysteresis shrink requires _SHRINK_HYSTERESIS consecutive updates <= capacity // 4.
    big_prev = {"capacity": 64 * align, "generation": 3}
    small_size = 4 * align
    assert worker.shrunk_capacity(big_prev, small_size, worker._SHRINK_HYSTERESIS - 1) is None
    assert worker.shrunk_capacity(big_prev, small_size, worker._SHRINK_HYSTERESIS) == (
        align_up(small_size + (small_size >> 3)),
        4,
    )
    assert worker.shrunk_capacity(big_prev, small_size, worker._SHRINK_HYSTERESIS, max_capacity=align) is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))


def test_failed_pin_releases_lease_for_peers_and_does_not_retry_on_reattach(tmp_path, monkeypatch):
    """A failed cuMemHostRegister must neither hold the shared pin lease nor retry when reattaching."""
    import torch
    from miles_gpu_delta.utils import host_worker, memory

    backing = tmp_path / "prepared-1.bin"
    backing.write_bytes(b"\x00" * 4096)
    prepared = {
        "generation": 1,
        "capacity": 4096,
        "file": "prepared-1.bin",
        "identity": host_worker._identity(os.stat(backing)),
    }
    pin_calls = []

    class FakeDriver:
        def cuCtxGetCurrent(self):
            return (0, 11)

        def cuMemHostRegister(self, address, size, flags):
            pin_calls.append((address, size, flags))
            return (1,)  # CUDA_ERROR_INVALID_VALUE

    monkeypatch.setattr(memory, "_driver", lambda: FakeDriver())
    monkeypatch.setattr(torch.cuda, "set_device", lambda _dev: None)

    def make_cache():
        cache = host.HostArena.__new__(host.HostArena)
        cache.directory = tmp_path
        cache.device = 0
        cache.shared_allocation = None
        cache.shared_capacity = None
        cache._pin_lease = None
        cache.hardware = None
        return cache

    rank0 = make_cache()
    rank1 = make_cache()
    try:
        m0 = {"host_rank_allocation_s": 0.0}
        rank0._attach_shared_arena(prepared, m0, hardware=False)
        assert not rank0.shared_allocation.registered
        assert rank0.shared_allocation.pin_attempted
        assert rank0._pin_lease is None
        assert len(pin_calls) == 1

        # Reattaching the same generation on rank0 reuses the pageable mapping without retrying registration.
        m0_again = {"host_rank_allocation_s": 0.0}
        rank0._attach_shared_arena(prepared, m0_again, hardware=False)
        assert m0_again["host_rank_mapping_reused"] == 1
        assert len(pin_calls) == 1

        # A peer must still be able to take LOCK_EX on .pinned-1 (i.e. migration serialization is not skipped).
        lease_probe = (tmp_path / ".pinned-1").open("a+b")
        try:
            fcntl.flock(lease_probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(lease_probe, fcntl.LOCK_UN)
        finally:
            lease_probe.close()

        m1 = {"host_rank_allocation_s": 0.0}
        rank1._attach_shared_arena(prepared, m1, hardware=False)
        assert not rank1.shared_allocation.registered
        assert rank1._pin_lease is None
        assert len(pin_calls) == 2
    finally:
        rank0._close_shared()
        rank1._close_shared()


def test_failed_pin_releases_lease_inside_pin_lock_serializing_peers(tmp_path, monkeypatch):
    """After a failed cuMemHostRegister, .pinned-<gen> must be unlocked before .pin.lock is released."""
    import contextlib

    import torch
    from miles_gpu_delta.utils import host_worker, memory

    backing = tmp_path / "prepared-1.bin"
    backing.write_bytes(b"\x00" * 4096)
    prepared = {
        "generation": 1,
        "capacity": 4096,
        "file": "prepared-1.bin",
        "identity": host_worker._identity(os.stat(backing)),
    }

    rank_a_paused = threading.Event()
    resume_rank_a = threading.Event()
    rank_b_in_pin = threading.Event()
    release_rank_b = threading.Event()
    rank_c_started = threading.Event()
    state_lock = threading.Lock()
    active_pins = [0]
    max_concurrent_pins = [0]
    call_order = []

    rank_tag = threading.local()

    class FakeDriver:
        def cuCtxGetCurrent(self):
            return (0, 11)

        def cuMemHostRegister(self, address, size, flags):
            tag = getattr(rank_tag, "name", "?")
            with state_lock:
                active_pins[0] += 1
                max_concurrent_pins[0] = max(max_concurrent_pins[0], active_pins[0])
                call_order.append(("enter", tag))
            try:
                if tag == "B":
                    rank_b_in_pin.set()
                    assert release_rank_b.wait(5)
                return (1,)  # CUDA_ERROR_INVALID_VALUE
            finally:
                with state_lock:
                    call_order.append(("exit", tag))
                    active_pins[0] -= 1

    orig_exclusive_lock = host._exclusive_lock

    @contextlib.contextmanager
    def paused_exclusive_lock(path, cancelled=None):
        with orig_exclusive_lock(path, cancelled):
            yield
        if getattr(rank_tag, "name", None) == "A":
            # Pause rank A immediately after releasing .pin.lock, before outer finally runs.
            rank_a_paused.set()
            assert resume_rank_a.wait(5)

    monkeypatch.setattr(memory, "_driver", lambda: FakeDriver())
    monkeypatch.setattr(torch.cuda, "set_device", lambda _dev: None)
    monkeypatch.setattr(host, "_exclusive_lock", paused_exclusive_lock)

    def make_cache():
        cache = host.HostArena.__new__(host.HostArena)
        cache.directory = tmp_path
        cache.device = 0
        cache.shared_allocation = None
        cache.shared_capacity = None
        cache._pin_lease = None
        cache.hardware = None
        return cache

    caches = {name: make_cache() for name in ("A", "B", "C")}
    errors = []

    def run_rank(name):
        rank_tag.name = name
        try:
            if name == "C":
                rank_c_started.set()
            caches[name]._attach_shared_arena(prepared, {"host_rank_allocation_s": 0.0}, hardware=False)
        except BaseException as exc:
            errors.append((name, exc))

    t_a = threading.Thread(target=run_rank, args=("A",))
    t_b = threading.Thread(target=run_rank, args=("B",))
    t_c = threading.Thread(target=run_rank, args=("C",))
    try:
        t_a.start()
        assert rank_a_paused.wait(5)
        # While A is paused after releasing .pin.lock, B must still serialize under .pin.lock.
        t_b.start()
        assert rank_b_in_pin.wait(5)
        t_c.start()
        assert rank_c_started.wait(5)
        # Give C time to reach .pin.lock and verify it does not enter registration concurrently with B.
        time.sleep(0.05)
        assert max_concurrent_pins[0] == 1
        resume_rank_a.set()
        time.sleep(0.05)
        assert max_concurrent_pins[0] == 1
        release_rank_b.set()
        for t in (t_a, t_b, t_c):
            t.join(5)
            assert not t.is_alive()
        assert not errors
        assert max_concurrent_pins[0] == 1
        assert call_order == [
            ("enter", "A"),
            ("exit", "A"),
            ("enter", "B"),
            ("exit", "B"),
            ("enter", "C"),
            ("exit", "C"),
        ]
    finally:
        resume_rank_a.set()
        release_rank_b.set()
        for cache in caches.values():
            cache._close_shared()
