"""Checkpoint filesystem errors propagate to the trainer cell."""

import multiprocessing
import os
from pathlib import Path

import pytest

from miles.backends.training_utils.checkpoint import io
from miles.backends.training_utils.checkpoint.io import write_checkpoint_dir


@pytest.mark.parametrize("error", [OSError("disk full"), RuntimeError("directory creation failed")])
def test_directory_errors_propagate(error, tmp_path, monkeypatch):
    def make_dir(*args, **kwargs):
        raise error

    monkeypatch.setattr(Path, "mkdir", make_dir)
    with pytest.raises(type(error), match=str(error)) as caught:
        write_checkpoint_dir(tmp_path / "checkpoint", lambda _: None)
    assert caught.value is error


@pytest.mark.parametrize("crash_after_write", [True, False])
def test_a_crashed_overwrite_leaves_nothing_behind(tmp_path, crash_after_write):
    checkpoint = tmp_path / "checkpoint"
    write_checkpoint_dir(checkpoint, lambda directory: (directory / "old").write_text("old"))

    def overwrite_and_crash():
        def write_shards(directory):
            if crash_after_write:
                (directory / "value").write_text("partial")
            os._exit(73)

        write_checkpoint_dir(checkpoint, write_shards)

    child = multiprocessing.get_context("fork").Process(target=overwrite_and_crash)
    child.start()
    child.join(timeout=10)
    assert child.exitcode == 73
    assert not (checkpoint / "old").exists()

    write_checkpoint_dir(checkpoint, lambda directory: (directory / "value").write_text("retry"))
    assert (checkpoint / "value").read_text() == "retry"
    assert list(tmp_path.iterdir()) == [checkpoint]


def test_a_rank_that_does_not_see_rank_0s_directory_creates_its_own(tmp_path, monkeypatch):
    """On node-local disks rank 0's mkdir is invisible to the other nodes; their first write found no directory."""
    monkeypatch.setattr(io.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(io.dist, "get_rank", lambda: 1)
    monkeypatch.setattr(io.dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(io.dist, "broadcast_object_list", lambda objects, src, group: None)
    monkeypatch.setattr(io.dist, "all_gather_object", lambda gathered, obj, group: gathered.__setitem__(1, obj))
    monkeypatch.setattr(io, "get_gloo_group", lambda: None)
    checkpoint = tmp_path / "node1" / "iter_0000019"

    write_checkpoint_dir(checkpoint, lambda directory: (directory / "shard_1").write_text("rank 1"))

    assert (checkpoint / "shard_1").read_text() == "rank 1"


def test_dcp_failure_removes_unpublished_shards(tmp_path):
    from torch.distributed.checkpoint.api import CheckpointException

    def fail(directory):
        raise CheckpointException("shard failed", {})

    with pytest.raises(CheckpointException):
        write_checkpoint_dir(tmp_path / "ckpt", fail)
    assert not (tmp_path / "ckpt").exists()


@pytest.fixture
def marker_writer(monkeypatch):
    monkeypatch.setattr(io.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(io.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(io.dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(io, "get_gloo_group", lambda: None)
    monkeypatch.setattr(io.dist, "all_gather_object", lambda gathered, obj, group: None)


@pytest.mark.parametrize("error", [OSError("marker failed"), RuntimeError("marker failed")])
def test_marker_error_reaches_a_non_writer(tmp_path, monkeypatch, marker_writer, error):
    def fail_touch(path):
        raise error

    broadcasts = []
    monkeypatch.setattr(Path, "touch", fail_touch)
    monkeypatch.setattr(io.dist, "broadcast_object_list", lambda values, src, group: broadcasts.append(values[0]))

    with pytest.raises(type(error), match="marker failed"):
        write_checkpoint_dir(tmp_path / "ckpt", lambda _: None, completion_marker="DONE")
    assert not (tmp_path / "ckpt").exists()

    # Replay the writer's actual broadcasts on rank 1.
    monkeypatch.setattr(io.dist, "get_rank", lambda: 1)
    errors = iter(broadcasts)
    monkeypatch.setattr(
        io.dist, "broadcast_object_list", lambda values, src, group: values.__setitem__(0, next(errors))
    )
    with pytest.raises(type(error), match="marker failed"):
        write_checkpoint_dir(tmp_path / "ckpt", lambda _: None, completion_marker="DONE")


def test_marker_broadcast_failure_preserves_published_checkpoint(tmp_path, monkeypatch, marker_writer):
    step = tmp_path / "ckpt"

    def broadcast(values, src, group):
        if (step / "DONE").exists():
            raise RuntimeError("broadcast failed")

    monkeypatch.setattr(io.dist, "broadcast_object_list", broadcast)

    with pytest.raises(RuntimeError, match="broadcast failed"):
        write_checkpoint_dir(step, lambda path: (path / "shard").write_text("weights"), completion_marker="DONE")

    assert (step / "DONE").exists()
    assert (step / "shard").read_text() == "weights"
