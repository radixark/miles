import errno
import functools
import os
from datetime import timedelta
from pathlib import Path

import pytest
import safetensors.torch
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from tests.ci.ci_register import register_cpu_ci
from tests.fast.dist_utils import init_gloo, run_multiprocess
from torch.distributed.checkpoint import CheckpointException, DefaultLoadPlanner, HuggingFaceStorageReader
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Replicate, Shard, distribute_tensor

from miles.backends.torchtitan_utils import hf_checkpoint_load
from miles.backends.torchtitan_utils.hf_checkpoint_load import PreadHuggingFaceStorageReader, load_hf_checkpoint
from miles.utils.distributed_utils import RanksFailedError, init_gloo_group

register_cpu_ci(est_time=20, suite="stage-a-cpu", labels=[])

_WORLD = 4
_TIMEOUT = timedelta(seconds=60)


def _tensors() -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(0)
    return {
        "embed": torch.randn(37, 24, generator=gen).to(torch.bfloat16),
        "experts": torch.randn(6, 10, 7, generator=gen),
        "fp8": torch.randn(16, 12, generator=gen).to(torch.float8_e4m3fn),
        "scale": torch.tensor(3.5),
        "norm": torch.randn(13, generator=gen).to(torch.bfloat16),
        "ids": torch.arange(30, dtype=torch.int64).reshape(5, 6),
    }


def _write_checkpoint(path: Path) -> None:
    tensors = _tensors()
    names = sorted(tensors)
    path.mkdir(parents=True, exist_ok=True)
    for index, part in enumerate((names[::2], names[1::2])):
        safetensors.torch.save_file(
            {n: tensors[n] for n in part}, str(path / f"model-{index:05d}-of-00002.safetensors")
        )


def _state(mesh, tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    placements = {
        "embed": [Shard(0), Shard(1)],
        "experts": [Shard(0), Shard(2)],
        "fp8": [Shard(1), Replicate()],
        "scale": [Replicate(), Replicate()],
        "norm": [Shard(0), Replicate()],
        "ids": [Replicate(), Shard(1)],
    }
    # src_data_rank=None: every rank cuts its shard locally, no collective (gloo has no float8)
    return {name: distribute_tensor(t, mesh, placements[name], src_data_rank=None) for name, t in tensors.items()}


def _empty_state(mesh) -> dict[str, torch.Tensor]:
    return _state(mesh, {name: torch.zeros_like(t) for name, t in _tensors().items()})


def _local_bytes(state: dict) -> dict[str, torch.Tensor]:
    return {name: t.to_local().contiguous().view(-1).view(torch.uint8) for name, t in state.items()}


def _worker_identical_loads(rank: int, world_size: int, port: int, path: str) -> None:
    init_gloo(rank, world_size, port=port)
    init_gloo_group()
    # small pieces and batches so a rank's load spans several of each
    hf_checkpoint_load._CHUNK_BYTES = 64
    hf_checkpoint_load._BATCH_BYTES = 256
    mesh = init_device_mesh("cpu", (2, 2))

    central = _empty_state(mesh)
    dcp.load(central, storage_reader=HuggingFaceStorageReader(path))
    expected = _local_bytes(central)
    for name, shard in _local_bytes(_state(mesh, _tensors())).items():
        assert torch.equal(expected[name], shard), name

    for pread in (False, True):
        local = _empty_state(mesh)
        load_hf_checkpoint(local, lambda: HuggingFaceStorageReader(path), pread=pread, timeout=_TIMEOUT)
        for name, got in _local_bytes(local).items():
            assert torch.equal(got, expected[name]), (pread, name)

    # a failure on one rank, in the read or in building the reader, raises on every rank
    def broken_read(plan, planner):
        raise OSError("disk went away")

    def make_reader() -> HuggingFaceStorageReader:
        if rank == 2:
            raise FileNotFoundError("no index")
        reader = HuggingFaceStorageReader(path)
        if rank == 1:
            reader.read_data = broken_read
        return reader

    with pytest.raises(RanksFailedError, match=r"rank 1: OSError: disk went away; rank 2: FileNotFoundError"):
        load_hf_checkpoint(_empty_state(mesh), make_reader, pread=False, timeout=_TIMEOUT)
    dist.destroy_process_group()


def test_local_plans_and_pread_load_the_central_plans_bytes_and_fail_together(tmp_path):
    _write_checkpoint(tmp_path)
    run_multiprocess(functools.partial(_worker_identical_loads, path=str(tmp_path)), world_size=_WORLD)


def test_pread_refuses_a_reader_it_would_replace_silently(tmp_path):
    class QuantizedReader(HuggingFaceStorageReader):
        pass

    with pytest.raises(RanksFailedError, match="QuantizedReader"):
        load_hf_checkpoint({}, lambda: QuantizedReader(str(tmp_path)), pread=True, timeout=_TIMEOUT)


def test_pread_reader_rejects_a_header_that_disagrees_with_the_dtype(tmp_path):
    safetensors.torch.save_file({"w": torch.zeros(4, 4, dtype=torch.bfloat16)}, str(tmp_path / "m.safetensors"))
    state = {"w": torch.zeros(4, 4, dtype=torch.bfloat16)}
    reader = PreadHuggingFaceStorageReader(str(tmp_path))
    metadata = reader.read_metadata()
    for info in metadata.storage_data.values():
        object.__setattr__(info, "dtype", torch.float32)
    reader.read_metadata = lambda: metadata
    with pytest.raises(RanksFailedError, match="do not match"):
        load_hf_checkpoint(state, lambda: reader, pread=False, timeout=_TIMEOUT)


def test_a_batch_holds_at_most_the_budget_in_read_buffers(tmp_path, monkeypatch):
    _write_checkpoint(tmp_path)
    monkeypatch.setattr(hf_checkpoint_load, "_BATCH_BYTES", 300)
    batches = []
    read_batch = PreadHuggingFaceStorageReader._read_batch

    def recording(self, batch, planner, pool):
        batches.append([block.num_bytes for _, block in batch])
        return read_batch(self, batch, planner, pool)

    monkeypatch.setattr(PreadHuggingFaceStorageReader, "_read_batch", recording)
    state = {name: torch.zeros_like(t) for name, t in _tensors().items()}
    load_hf_checkpoint(state, lambda: HuggingFaceStorageReader(str(tmp_path)), pread=True, timeout=_TIMEOUT)
    assert len(batches) > 1
    assert all(sum(sizes) <= 300 or len(sizes) == 1 for sizes in batches), batches
    for name, full in _tensors().items():
        assert torch.equal(state[name].view(-1).view(torch.uint8), full.view(-1).view(torch.uint8)), name


def _write_one_tensor_per_file(path: Path) -> None:
    for index, (name, tensor) in enumerate(sorted(_tensors().items())):
        safetensors.torch.save_file({name: tensor}, str(path / f"model-{index:05d}.safetensors"))


def _track_shard_opens(monkeypatch, fail_at: int | None = None):
    opened, live = [], set()
    real_open, real_close = os.open, os.close

    def tracking_open(path, *args, **kwargs):
        if not str(path).endswith(".safetensors"):
            return real_open(path, *args, **kwargs)
        if len(opened) == fail_at:
            raise OSError(errno.EMFILE, "Too many open files")
        fd = real_open(path, *args, **kwargs)
        opened.append(fd)
        live.add(fd)
        tracking_open.peak = max(tracking_open.peak, len(live))
        return fd

    def tracking_close(fd):
        live.discard(fd)
        return real_close(fd)

    tracking_open.peak = 0
    monkeypatch.setattr(hf_checkpoint_load.os, "open", tracking_open)
    monkeypatch.setattr(hf_checkpoint_load.os, "close", tracking_close)
    return opened, live, tracking_open


def test_a_batch_keeps_at_most_the_file_cap_open(tmp_path, monkeypatch):
    _write_one_tensor_per_file(tmp_path)
    monkeypatch.setattr(hf_checkpoint_load, "_MAX_OPEN_FILES", 2)
    opened, live, tracking_open = _track_shard_opens(monkeypatch)
    state = {name: torch.zeros_like(t) for name, t in _tensors().items()}
    load_hf_checkpoint(state, lambda: HuggingFaceStorageReader(str(tmp_path)), pread=True, timeout=_TIMEOUT)
    assert len(opened) == len(_tensors()) and tracking_open.peak == 2 and not live
    for name, full in _tensors().items():
        assert torch.equal(state[name].view(-1).view(torch.uint8), full.view(-1).view(torch.uint8)), name


def test_a_failed_open_closes_the_files_already_open(tmp_path, monkeypatch):
    _write_one_tensor_per_file(tmp_path)
    opened, live, _ = _track_shard_opens(monkeypatch, fail_at=3)
    state = {name: torch.zeros_like(t) for name, t in _tensors().items()}
    with pytest.raises(RanksFailedError, match="Too many open files"):
        load_hf_checkpoint(state, lambda: HuggingFaceStorageReader(str(tmp_path)), pread=True, timeout=_TIMEOUT)
    assert len(opened) == 3 and not live


def test_two_ranks_local_plans_are_already_their_central_plans(tmp_path):
    """What makes local plans equal to the central ones; a torch change to the global step fails here."""
    _write_checkpoint(tmp_path)
    tensors = _tensors()
    wanted = (["embed", "scale", "ids"], ["experts", "fp8", "norm", "scale"])
    reader = HuggingFaceStorageReader(str(tmp_path))
    metadata = reader.read_metadata()
    plans = []
    for rank, names in enumerate(wanted):
        planner = DefaultLoadPlanner()
        planner.set_up_planner({n: torch.zeros_like(tensors[n]) for n in names}, metadata, rank == 0)
        plans.append(planner.create_local_plan())
    assert all(plan.items for plan in plans)
    assert DefaultLoadPlanner().create_global_plan(list(plans)) == plans
    assert reader.prepare_global_plan(list(plans)) == plans


def test_a_reader_with_its_own_global_plan_step_keeps_the_central_plan(tmp_path, monkeypatch):
    class CentralReader(HuggingFaceStorageReader):
        def prepare_global_plan(self, plans):
            return plans

    calls = []
    monkeypatch.setattr(hf_checkpoint_load.dcp, "load", lambda state, **kwargs: calls.append(kwargs))
    for make_reader in (lambda: CentralReader(str(tmp_path)), lambda: HuggingFaceStorageReader(str(tmp_path))):
        load_hf_checkpoint({}, make_reader, pread=False, timeout=_TIMEOUT)
    assert [call.get("no_dist", False) for call in calls] == [False, True]


def test_a_base_exception_in_the_read_is_not_turned_into_an_agreement(tmp_path):
    reader = HuggingFaceStorageReader(str(tmp_path))
    safetensors.torch.save_file({"w": torch.zeros(2)}, str(tmp_path / "m.safetensors"))

    class Teardown(BaseException):
        pass

    def interrupted(plan, planner):
        raise Teardown

    reader.read_data = interrupted
    with pytest.raises(CheckpointException):
        load_hf_checkpoint({"w": torch.zeros(2)}, lambda: reader, pread=False, timeout=_TIMEOUT)


@pytest.mark.parametrize("seed", range(40))
def test_plan_runs_matches_slicing(seed):
    import random

    import numpy as np

    rng = random.Random(seed)
    shape = [rng.randint(1, 7) for _ in range(rng.randint(1, 4))]
    array = np.arange(int(np.prod(shape)), dtype=np.int32).reshape(shape)
    raw = array.tobytes()
    for _ in range(30):
        offsets, lengths = [], []
        for size in shape:
            if rng.random() < 0.4:
                offsets.append(0), lengths.append(size)
            else:
                offset = rng.randint(0, size)
                offsets.append(offset), lengths.append(rng.randint(0, size - offset))
        want = array[tuple(slice(o, o + n) for o, n in zip(offsets, lengths, strict=True))]
        for max_runs in (1, 3, 4096):
            split, runs, buf_shape = hf_checkpoint_load._plan_runs(shape, offsets, lengths, 4, max_runs=max_runs)
            assert len(runs) <= max(max_runs, 1) or split == 0
            got = np.frombuffer(b"".join(raw[s : s + n] for s, n in runs), dtype=np.int32).reshape(buf_shape)
            for dim in range(split + 1, len(shape)):
                got = got[(slice(None),) * dim + (slice(offsets[dim], offsets[dim] + lengths[dim]),)]
            assert np.array_equal(got, want), (shape, offsets, lengths, max_runs)
            # no run reaches past the last byte the slice needs, and runs never overlap
            assert all(a + n <= b for (a, n), (b, _) in zip(runs, runs[1:], strict=False))


def test_plan_runs_of_a_scalar_and_of_a_dim0_shard_are_one_run():
    assert hf_checkpoint_load._plan_runs([], [], [], 2, max_runs=1) == (0, [(0, 2)], [])
    assert hf_checkpoint_load._plan_runs([8, 3, 5], [2, 0, 0], [4, 3, 5], 2, max_runs=1) == (0, [(60, 120)], [4, 3, 5])


def test_the_run_cap_is_inclusive_and_falls_back_to_the_previous_dim():
    # 8 experts, a column slice of each: 8 runs fit a cap of 8; a cap of 7 reads the 8 experts as one run
    split, runs, buf_shape = hf_checkpoint_load._plan_runs([8, 12, 5], [0, 3, 0], [8, 2, 5], 2, max_runs=8)
    assert (split, len(runs), buf_shape) == (1, 8, [8, 2, 5]) and runs[0] == (30, 20)
    split, runs, buf_shape = hf_checkpoint_load._plan_runs([8, 12, 5], [0, 3, 0], [8, 2, 5], 2, max_runs=7)
    assert (split, runs, buf_shape) == (0, [(0, 8 * 12 * 5 * 2)], [8, 12, 5])


def test_runs_shorter_than_the_minimum_merge_into_the_previous_dim():
    # a TP-style column shard of a dense [4096, 5120] bf16 weight: 4096 runs of 160 bytes, or one 40 MiB read
    shape, offsets, lengths = [4096, 5120], [0, 80], [4096, 80]
    split, runs, _ = hf_checkpoint_load._plan_runs(shape, offsets, lengths, 2, max_runs=4096)
    assert (split, len(runs), runs[0]) == (1, 4096, (160, 160))
    split, runs, buf_shape = hf_checkpoint_load._plan_runs(
        shape, offsets, lengths, 2, max_runs=4096, min_run_bytes=256 << 10
    )
    assert (split, runs, buf_shape) == (0, [(0, 4096 * 5120 * 2)], [4096, 5120])
    # the expert row shard (384 KiB a run) keeps one run per expert
    split, runs, _ = hf_checkpoint_load._plan_runs(
        [512, 2048, 6144], [0, 0, 0], [32, 96, 6144], 2, max_runs=4096, min_run_bytes=256 << 10
    )
    assert (split, len(runs), runs[0][1]) == (1, 32, 96 * 6144 * 2)


def test_a_shard_on_a_later_dim_reads_only_its_own_bytes(tmp_path, monkeypatch):
    """Grouped expert weights [E, F, D] sharded on F: one run per expert, not the experts' whole block."""
    experts = torch.randn(8, 12, 5, generator=torch.Generator().manual_seed(0)).to(torch.bfloat16)
    safetensors.torch.save_file({"experts": experts}, str(tmp_path / "m.safetensors"))
    monkeypatch.setattr(hf_checkpoint_load, "_MIN_RUN_BYTES", 0)  # toy-sized experts: keep one run per expert
    read = []
    pread_into = PreadHuggingFaceStorageReader._pread_into
    monkeypatch.setattr(
        PreadHuggingFaceStorageReader,
        "_pread_into",
        staticmethod(lambda fd, buf, offset: (read.append(len(buf)), pread_into(fd, buf, offset))[1]),
    )
    reader = PreadHuggingFaceStorageReader(str(tmp_path))
    reader.storage_data = reader.read_metadata().storage_data
    (index,) = reader.storage_data

    class Request:
        # rows 3..4 of every expert, as one rank of a mesh larger than the expert count requests them
        storage_index, storage_offsets, lengths = index, [0, 3, 0], [8, 2, 5]

    class Plan:
        items = [Request]

    target = torch.zeros(8, 2, 5, dtype=torch.bfloat16)

    class Planner:
        resolve_tensor = staticmethod(lambda req: target)
        commit_tensor = staticmethod(lambda req, tensor: None)

    block = reader._slice_runs(Request)
    assert len(block.runs) == 8 and block.num_bytes == 8 * 2 * 5 * 2 and block.buf_shape == [8, 2, 5]
    reader.read_data(Plan, Planner)
    assert torch.equal(target, experts[:, 3:5]) and sum(read) == target.numel() * 2


def test_an_empty_slice_and_a_run_limit_below_the_expert_count_still_load(tmp_path, monkeypatch):
    experts = torch.randn(8, 12, 5, generator=torch.Generator().manual_seed(1)).to(torch.bfloat16)
    safetensors.torch.save_file({"experts": experts}, str(tmp_path / "m.safetensors"))
    monkeypatch.setattr(hf_checkpoint_load, "_MAX_RUNS", 3)  # 8 experts: the split falls back to dim 0
    monkeypatch.setattr(hf_checkpoint_load, "_CHUNK_BYTES", 16)
    reader = PreadHuggingFaceStorageReader(str(tmp_path))
    reader.storage_data = reader.read_metadata().storage_data
    (index,) = reader.storage_data
    for offsets, lengths in (([0, 3, 0], [8, 2, 5]), ([2, 0, 1], [3, 12, 0]), ([0, 12, 0], [8, 0, 5])):

        class Request:
            storage_index, storage_offsets = index, offsets

        Request.lengths = lengths
        target = torch.full(lengths, float("nan"), dtype=torch.bfloat16)

        class Plan:
            items = [Request]

        class Planner:
            resolve_tensor = staticmethod(lambda req, target=target: target)
            commit_tensor = staticmethod(lambda req, tensor: None)

        reader.read_data(Plan, Planner)
        want = experts[tuple(slice(o, o + n) for o, n in zip(offsets, lengths, strict=True))]
        assert torch.equal(target, want), (offsets, lengths)
    assert len(reader._slice_runs(Request).runs) == 0 and reader._slice_runs(Request).num_bytes == 0
