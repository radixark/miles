from __future__ import annotations

import dataclasses
import json
import logging
import os
import queue
import shutil
import uuid
from argparse import Namespace
from collections import defaultdict, deque
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import safetensors.numpy
import torch
import torch.distributed as dist
import zstandard

from miles.backends.sglang_utils.sglang_api_client import SGLangApiClient
from miles.backends.training_utils.parallel import ParallelState
from miles.backends.training_utils.weight_update.hf_weight_iterator import WeightUpdatePlacement
from miles.backends.training_utils.weight_update.protocol import WeightTransferProtocol
from miles.backends.training_utils.weight_update.protocols.utils.data_replica import get_data_replica_rank_and_size
from miles.backends.training_utils.weight_update.rollout_cell_updater import create_rollout_cell_updaters
from miles.backends.training_utils.weight_update.session import check_weight_sync_results
from miles.utils import async_utils
from miles.utils.args.custom_view import compute_custom_function_config
from miles.utils.disk_delta import NUM_WORKERS, CheckpointIndex, checksum, overwrite_encode
from miles.utils.distributed_utils import get_gloo_group

logger = logging.getLogger(__name__)

_PINNED_BUDGET_BYTES = 32 << 30

# Safetensors stores its own dtype codes in the file header but does not expose a
# public torch-dtype encoder. Disk-delta needs the exact code because it patches
# raw bytes without rewriting that header.
_SAFETENSORS_DTYPE_BY_TORCH_DTYPE = {
    torch.float64: "F64",
    torch.float32: "F32",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.int64: "I64",
    torch.int32: "I32",
    torch.int16: "I16",
    torch.int8: "I8",
    torch.uint8: "U8",
    torch.bool: "BOOL",
    torch.complex64: "C64",
    **{
        getattr(
            torch, torch_dtype_name
        ): safetensors_dtype  # config-access-exempt: attribute selected at runtime from torch_dtype_name
        for torch_dtype_name, safetensors_dtype in (
            ("float8_e4m3fn", "F8_E4M3"),
            ("float8_e4m3fnuz", "F8_E4M3FNUZ"),
            ("float8_e5m2", "F8_E5M2"),
            ("float8_e5m2fnuz", "F8_E5M2FNUZ"),
            ("uint64", "U64"),
            ("uint32", "U32"),
            ("uint16", "U16"),
        )
        if hasattr(
            torch, torch_dtype_name
        )  # config-access-exempt: attribute selected at runtime from torch_dtype_name
    },
}


def _safetensors_dtype(dtype: torch.dtype) -> str:
    try:
        return _SAFETENSORS_DTYPE_BY_TORCH_DTYPE[dtype]
    except KeyError:
        raise ValueError(f"Disk-delta does not support trainer tensor dtype {dtype}") from None


class UpdateWeightFromDiskDelta(WeightTransferProtocol):
    """
    Delta weight sync over a shared filesystem. Every rank diffs its share of the gathered HF tensors
    (all of them on one rank per data replica set where the iterator cannot spread them) and the routed
    experts it holds against a CPU snapshot of the previous sync;
    together they publish the changes as a canonical HF checkpoint dir;
    each engine's /pull_weights fans the apply out to every host it spans, then the engine reloads
    the patched local checkpoint via the ordinary update_weights_from_disk path. miles only ever
    talks to one endpoint per engine, so multi-node serving needs nothing extra.
    """

    # The transport is asynchronous by design: the engine-side apply is serialized by a
    # per-host flock behind /pull_weights and the reload pauses each engine itself, so
    # the sync never runs inside the pause/begin session frame.
    use_weight_update_session = False
    # Each tensor is diffed and written on its own, so an expert never has to leave the rank that holds it, and
    # the gathered tensors can be divided among the ranks that hold them.
    required_placement = WeightUpdatePlacement(gather_pp=False, gather_ep=False, spread_across_replicas=True)

    def __init__(self, args: Namespace) -> None:
        super().__init__(args)
        self._pool: ThreadPoolExecutor | None = None
        self.delta_dir = args.update_weight_disk_dir
        os.makedirs(self.delta_dir, exist_ok=True)
        self.delta_encoding = args.update_weight_delta_encoding
        self.checksum_algorithm = args.update_weight_delta_checksum
        self._snapshot: dict[str, np.ndarray] = {}
        self._checkpoint_index: CheckpointIndex | None = None
        self._replicated_ranks: dict[str, list[int]] = {}
        self._baseline_captured = False
        self._snapshot_file_version = 0
        self._stream_id: str | None = None  # set on rank 0, the only rank that asks engines to pull
        self._max_bytes = -1
        self._free_q: queue.Queue = queue.Queue()
        self._pool_size = 0
        self._use_pinned = False
        # Post-write hook: object-store-backed shared filesystems lack cross-host
        # read-after-write consistency, so written files need an explicit step
        # (e.g. uploading them to the backing object store) before the engines can see them.
        self._post_write_hook: Callable | None = None
        if args.custom_update_weight_post_write_path:
            from miles.utils.function_registry import load_function

            self._post_write_hook = load_function(args.custom_update_weight_post_write_path)

    def connect(
        self,
        rollout_engines: Sequence[SGLangApiClient],
        engine_gpu_counts: Sequence[int] | None,
        engine_gpu_offsets: Sequence[int] | None,
        engine_cell_ids: Sequence[str],
        parallel_state: ParallelState,
        placement: WeightUpdatePlacement,
        selector: str,
    ) -> None:
        # No NCCL groups: the transport is the shared filesystem. The engine lock the NCCL path
        # uses isn't needed either — the engine-side apply is serialized by a per-host flock
        # behind /pull_weights.
        self.rollout_engines = rollout_engines
        self.cell_updaters_of_cell_id = create_rollout_cell_updaters(self.args, self.rollout_engines, engine_cell_ids)
        self.group_name = "miles-disk-delta"
        if placement.spread_across_replicas:
            # every rank takes the share of the gathered tensors the iterator gives it
            self.is_sender = True
        else:
            # The gathered tensors are identical across a data replica set whether or not the experts are gathered.
            replica_rank, _ = get_data_replica_rank_and_size(
                parallel_state, dataclasses.replace(placement, gather_ep=True)
            )
            self.is_sender = replica_rank == 0
        self._publishes = self.is_sender or not placement.gather_ep

    def begin_sync(self, weight_version: int, iter_buckets) -> bool:
        # Capture the HF baseline before the first publication.
        if not self._baseline_captured:
            self._capture_baseline(iter_buckets)
            self._baseline_captured = True
        self._snapshot_file_version += 1
        self._begin_encode()
        return True

    def send_bucket(self, bucket: list[tuple[str, torch.Tensor]]) -> None:
        """Submit each tensor of the bucket to the diff/compress pool (pipelined with the gather)."""
        if self._encode_error is not None:
            return
        for name, tensor in bucket:
            try:
                self._validate_tensor(name, tensor)
                if name not in self._snapshot:
                    raise ValueError(f"Trainer emitted {name!r}, but it is absent from the baseline snapshot")
                if name in self._emitted:
                    raise ValueError(f"Trainer emitted {name!r} twice in one update")
                self._emitted.add(name)
            except ValueError as error:
                self._encode_error = error  # defer until iterator collectives finish
                return
            # reshape first: 0-D scalar tensors cannot view as uint8
            flat = tensor.detach().contiguous().reshape(-1).view(torch.uint8)
            nbytes = int(flat.numel())
            if self._use_pinned and nbytes <= self._max_bytes:
                buf = self._free_q.get()  # blocks when all buffers are in flight -> backpressures the gather
                buf[:nbytes].copy_(flat, non_blocking=True)
                torch.accelerator.current_stream().synchronize()
                payload, pinned = buf, True
            else:
                payload, pinned = flat.cpu().numpy(), False
            self.total_bytes += nbytes
            self._inflight.append(self._pool.submit(self._diff_and_compress, name, payload, nbytes, pinned))
            if len(self._inflight) >= 2 * NUM_WORKERS:
                self._collect(self._inflight.popleft())

    def after_base_weights(self) -> None:
        """Drain the in-flight diff/compress work and shut the pool down."""
        if self._encode_error is None:
            while self._inflight:
                self._collect(self._inflight.popleft())
        self._inflight.clear()
        self._pool.shutdown()
        self._pool = None
        if self._encode_error is None and (omitted := self._snapshot.keys() - self._emitted):
            self._encode_error = ValueError(
                f"Trainer omitted {len(omitted)} baseline tensors from this update: {sorted(omitted)[:8]}"
            )
        _raise_if_validation_failed(self._encode_error, phase="update")

    def finalize(self, weight_version: int) -> None:
        """Write this version as a canonical HF dir, have the engines pull and reload it."""
        self._write_delta_files()
        self._reload_engines(weight_version=weight_version)
        self._record_metrics(weight_version=weight_version)

    def _capture_baseline(self, iter_buckets) -> None:
        """Capture the baseline snapshot the first delta diffs against (no publish), and clear any
        stale stream from a prior run. Seeds from hf_checkpoint — what each host materializes its
        base from — so the invariant ``snapshot == engine base`` holds even where the megatron->HF
        round-trip trims vocab-padding rows (embed/lm_head). Every emitted tensor must have the same
        layout as that canonical checkpoint because deltas operate on raw bytes. pull_weights(0)
        makes each host materialize its local base now, overlapped with the snapshot gather.
        The same sync then publishes the loaded trainer weights and reloads the engines."""
        # a prior run's versions would apply against the wrong base; start the dir clean
        pulls = []
        if dist.get_rank() == 0:
            # Version numbers restart here, so hosts must not compare them with a previous stream's.
            self._stream_id = uuid.uuid4().hex
            shutil.rmtree(self.delta_dir, ignore_errors=True)
            os.makedirs(self.delta_dir, exist_ok=True)
            if self._post_write_hook is not None:
                fn_args = compute_custom_function_config(self.args, self.args.custom_update_weight_post_write_path)
                self._post_write_hook(fn_args, self.delta_dir, list(self.rollout_engines))
            pulls = [
                async_utils.submit(
                    client.pull_weights(
                        target_version=0,
                        local_checkpoint_dir=self.args.update_weight_local_checkpoint_dir,
                        source_dir=self.args.update_weight_disk_dir,
                        stream_id=self._stream_id,
                    )
                )
                for client in self.rollout_engines
            ]
        dist.barrier(group=get_gloo_group())

        local_error: ValueError | None = None
        if self._publishes:
            try:
                self._checkpoint_index = CheckpointIndex(self.args.hf_checkpoint)
            except ValueError as error:
                local_error = error

        for bucket in iter_buckets(materialize=self.is_sender):
            if not self._publishes or local_error is not None:
                continue
            assert self._checkpoint_index is not None
            try:
                for name, tensor in bucket:
                    self._validate_tensor(name, tensor)
                    if name in self._snapshot:
                        raise ValueError(f"Trainer emitted {name!r} twice in baseline")
                    self._snapshot[name] = self._checkpoint_index.read(name)
            except ValueError as error:
                # Publishing ranks read the checkpoint, but every rank drives the bucket iterator's
                # collectives. Defer the error until iteration finishes, then make every rank fail.
                local_error = error

        _raise_if_validation_failed(local_error, phase="baseline")
        # Every update must emit exactly the baseline names on each rank. Discover
        # replicas once, including those that will produce no delta on a given step.
        names_by_rank: list[list[str]] = [[] for _ in range(dist.get_world_size())]
        dist.all_gather_object(names_by_rank, list(self._snapshot), group=get_gloo_group())
        ranks_by_name: dict[str, list[int]] = defaultdict(list)
        for rank, names in enumerate(names_by_rank):
            for name in names:
                ranks_by_name[name].append(rank)
        self._replicated_ranks = {name: ranks for name, ranks in ranks_by_name.items() if len(ranks) > 1}

        # Only ranks whose iterator actually yielded tensors need pinned staging.
        num_publishing = sum(bool(names) for names in names_by_rank)
        self._pinned_budget = _PINNED_BUDGET_BYTES // max(1, num_publishing)

        if dist.get_rank() == 0:
            check_weight_sync_results(async_utils.wait_futures(pulls), is_lora=False)
            logger.info(
                "[disk delta] captured baseline snapshot of %d tensors from %s",
                len(self._snapshot),
                self.args.hf_checkpoint,
            )
        dist.barrier(group=get_gloo_group())

    def _validate_tensor(self, name: str, tensor: torch.Tensor) -> None:
        assert self._checkpoint_index is not None
        self._checkpoint_index.validate(
            name,
            dtype=_safetensors_dtype(tensor.dtype),
            shape=tuple(tensor.shape),
            nbytes=tensor.numel() * tensor.element_size(),
        )

    def _begin_encode(self) -> None:
        """Set up this version's diff/compress pipeline: each ``send_bucket`` copies one tensor at
        a time to a pinned buffer and submits it; pool workers diff against the snapshot and
        compress in parallel (each is a few big GIL-releasing numpy/zstd calls)."""
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)
        self._version_dir = os.path.join(self.delta_dir, f"weight_v{self._snapshot_file_version:06d}")
        if self._publishes:
            os.makedirs(self._version_dir, exist_ok=True)
        self._delta: dict[str, np.ndarray] = {}  # changed tensor name -> compressed diff
        self._checksums: dict[str, str] = {}  # changed tensor name -> new-state checksum
        self.changed_bytes = self.total_bytes = 0
        self._encode_error: ValueError | None = None
        self._emitted: set[str] = set()

        # pinned non_blocking D2H beats .cpu(); kept across syncs, as freed pinned memory never goes back to the OS,
        # unless the largest tensor changed or an aborted sync left buffers out of the queue
        max_bytes = max((int(v.nbytes) for v in self._snapshot.values()), default=0)
        if max_bytes != self._max_bytes or self._free_q.qsize() < self._pool_size:
            self._max_bytes = max_bytes
            self._free_q = queue.Queue()
            self._use_pinned = True
            try:
                self._pool_size = max(4, min(2 * NUM_WORKERS, self._pinned_budget // max(max_bytes, 1)))
                for _ in range(self._pool_size):
                    self._free_q.put(torch.empty(max_bytes, dtype=torch.uint8, pin_memory=True))
            except RuntimeError as e:  # low memlock limit
                logger.warning("pinned host buffers unavailable (%s); using pageable .cpu()", e)
                self._use_pinned = False
                self._pool_size = 0

        self._pool = ThreadPoolExecutor(max_workers=NUM_WORKERS)
        self._inflight: deque = deque()

    def _diff_and_compress(self, name, buf, nbytes, pinned):
        if pinned:  # copy out and free the pinned buffer before the heavy diff/compress
            new = np.empty(nbytes, dtype=np.uint8)
            np.copyto(new, buf.numpy()[:nbytes])
            self._free_q.put(buf)
        else:
            new = buf
        old = self._snapshot[name]
        if self.delta_encoding == "xor":
            diff = new ^ old
            changed = int(np.count_nonzero(diff))
        elif self.delta_encoding == "overwrite":
            mask = new != old
            changed = int(np.count_nonzero(mask))
            diff = overwrite_encode(new, mask)
        else:
            raise ValueError(f"unknown delta encoding {self.delta_encoding!r}")
        if not changed:
            return name, new, None, None, 0
        compressed = np.frombuffer(zstandard.ZstdCompressor(level=1).compress(diff), dtype=np.uint8)
        return name, new, compressed, checksum(self.checksum_algorithm, new), changed

    def _collect(self, fut):
        name, new, compressed, digest, changed = fut.result()
        self._snapshot[name] = new  # becomes the next sync's base
        if changed:
            self.changed_bytes += changed
            self._delta[name] = compressed
            self._checksums[name] = digest

    def _drop_duplicate_names(self, group, world: int, rank: int) -> None:
        """A parameter Megatron replicates across PP stages — the word embedding on the last stage
        when it hosts an MTP block, or tied embeddings — is gathered and diffed by one source rank
        per stage, so the same HF tensor lands in several ranks' shards. The published artifact
        must hold each tensor exactly once (the XOR apply is an involution: applied twice it
        reverts), so keep the lowest-rank copy and drop the rest. The replicas are gradient-synced
        and byte-identical; a checksum divergence means the sync is broken — never publish it."""
        if not self._replicated_ranks:
            return

        # Only changed tensors have checksums. Among known replicas, a missing
        # checksum means unchanged. Every rank must agree before the file-count gather.
        local = {name: self._checksums[name] for name in self._replicated_ranks if name in self._checksums}
        all_checksums: list = [None] * world
        dist.all_gather_object(all_checksums, local, group=group)
        for name, ranks in self._replicated_ranks.items():
            owner = ranks[0]
            for other in ranks[1:]:
                if all_checksums[owner].get(name) != all_checksums[other].get(name):
                    raise RuntimeError(
                        f"{name!r} differs between rank {owner} and rank {other}; "
                        "PP-replicated parameters must stay identical across stages."
                    )
            if rank != owner:
                self._delta.pop(name, None)
                self._checksums.pop(name, None)

    def _write_delta_files(self) -> None:
        """Write this rank's changed tensors as one canonical model-NNNNN.safetensors, and on rank
        0 the HF index. The sequential file numbers and the index are coordinated over gloo (small
        object gathers), not the filesystem — a non-POSIX shared filesystem may not surface one
        rank's writes to another until commit."""
        group = get_gloo_group()
        world, rank = dist.get_world_size(), dist.get_rank()

        self._drop_duplicate_names(group, world, rank)

        # number the files sequentially across only the ranks that have one (no gaps)
        counts: list = [None] * world
        dist.all_gather_object(counts, int(bool(self._delta)), group=group)
        offset, total = sum(counts[:rank]), sum(counts)

        fname = None
        self.wire_bytes = 0
        if self._delta:
            fname = f"model-{offset:05d}-of-{total:05d}.safetensors"
            blob = safetensors.numpy.save(self._delta, metadata=self._checksums)
            self.wire_bytes = len(blob)
            _atomic_write(os.path.join(self._version_dir, fname), blob)

        maps: list = [None] * world
        dist.all_gather_object(maps, {name: fname for name in self._delta}, group=group)
        if rank == 0:
            index = {
                "metadata": {
                    "version": f"{self._snapshot_file_version:06d}",
                    "base_version": f"{self._snapshot_file_version - 1:06d}",
                    "delta_encoding": self.delta_encoding,
                    "compression_format": "zstd",
                    "checksum_format": self.checksum_algorithm,
                },
                "weight_map": {name: f for m in maps for name, f in m.items()},
            }
            _atomic_write(os.path.join(self._version_dir, "model.safetensors.index.json"), json.dumps(index).encode())
        dist.barrier(group=group)

    def _reload_engines(self, *, weight_version: int) -> None:
        """Commit the published files, have each engine pull the delta onto every host it spans
        (checksum-verified), then reload the engines. The pull is disk-only, so it runs before
        pause and overlaps generation."""
        if self._post_write_hook is not None:
            fn_args = compute_custom_function_config(self.args, self.args.custom_update_weight_post_write_path)
            self._post_write_hook(fn_args, self._version_dir, list(self.rollout_engines))
        dist.barrier(group=get_gloo_group())
        if dist.get_rank() == 0:
            pulls = async_utils.wait_futures(
                [
                    async_utils.submit(
                        client.pull_weights(
                            target_version=self._snapshot_file_version,
                            local_checkpoint_dir=self.args.update_weight_local_checkpoint_dir,
                            source_dir=self.args.update_weight_disk_dir,
                            stream_id=self._stream_id,
                        )
                    )
                    for client in self.rollout_engines
                ]
            )
            check_weight_sync_results(pulls, is_lora=False)
            mode = self.args.pause_generation_mode
            async_utils.wait_futures(
                [async_utils.submit(client.pause_generation(mode=mode)) for client in self.rollout_engines]
            )
            if mode != "in_place":
                async_utils.wait_futures([async_utils.submit(client.flush_cache()) for client in self.rollout_engines])
            wave = self.args.update_weight_disk_reload_wave or max(1, len(self.rollout_engines))
            results = []
            for start in range(0, len(self.rollout_engines), wave):
                results += async_utils.wait_futures(
                    [
                        async_utils.submit(
                            client.update_weights_from_disk(
                                model_path=self.args.update_weight_local_checkpoint_dir,
                                weight_version=str(weight_version),
                            )
                        )
                        for client in self.rollout_engines[start : start + wave]
                    ]
                )
            check_weight_sync_results(results, is_lora=False)
            async_utils.wait_futures(
                [async_utils.submit(client.continue_generation()) for client in self.rollout_engines]
            )
        dist.barrier(group=get_gloo_group())

    def _record_metrics(self, *, weight_version: int) -> None:
        """All-reduce the byte counts and record changed-fraction / wire size; the actor drains
        update_weight_metrics onto the step log."""
        # byte counts pass 2**31, which some device collectives (neuron) saturate to int32
        counts = torch.tensor([self.changed_bytes, self.total_bytes, self.wire_bytes], dtype=torch.int64)
        dist.all_reduce(counts, group=get_gloo_group())
        changed, total, wire = counts.tolist()
        self.update_weight_metrics = {
            "perf/update_weights_density": changed / max(total, 1),
            "perf/update_weights_wire_bytes": wire,
        }
        if dist.get_rank() == 0:
            logger.info(
                "[disk delta v=%s] density=%.2f%% wire=%.2f GB",
                weight_version,
                100.0 * changed / max(total, 1),
                wire / 1e9,
            )


def _raise_if_validation_failed(local_error: ValueError | None, *, phase: str) -> None:
    group = get_gloo_group()
    failed = torch.tensor(int(local_error is not None), dtype=torch.int32, device="cpu")
    dist.all_reduce(failed, op=dist.ReduceOp.MAX, group=group)
    if not failed.item():
        return
    error_messages: list[str | None] = [None] * dist.get_world_size(group=group)
    dist.all_gather_object(error_messages, str(local_error) if local_error is not None else None, group=group)
    failed_rank, message = next((rank, message) for rank, message in enumerate(error_messages) if message is not None)
    raise RuntimeError(f"Disk-delta {phase} validation failed on rank {failed_rank}: {message}") from local_error


def _atomic_write(path: str, data: bytes) -> None:
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
