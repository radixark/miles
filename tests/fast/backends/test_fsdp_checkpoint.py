"""FSDP checkpoint saves publish the tracker only after a complete checkpoint."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from torch.distributed.checkpoint.api import CheckpointException

from miles.backends.fsdp_utils import checkpoint
from miles.utils import distributed_utils


@pytest.fixture
def single_rank_gloo(tmp_path, monkeypatch):
    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'store'}", rank=0, world_size=1)
    monkeypatch.setattr(distributed_utils, "GLOO_GROUP", dist.new_group(backend="gloo"))
    yield
    dist.destroy_process_group()


def _actor(save_dir: Path):
    args = SimpleNamespace(backend=SimpleNamespace(save=str(save_dir), no_save_optim=False, no_load_rng=False))
    return SimpleNamespace(args=args, model=None, optimizer=None, lr_scheduler=None, global_step=5, micro_step=9)


def _without_cuda(monkeypatch):
    monkeypatch.setattr(checkpoint.torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(checkpoint.torch.cuda, "get_rng_state_all", lambda: [])


def _fake_dcp_save(monkeypatch, error: BaseException | None = None):
    def save(state_dict, checkpoint_id):
        if error is not None:
            raise error
        Path(checkpoint_id).mkdir(parents=True, exist_ok=True)
        (Path(checkpoint_id) / ".metadata").write_text("shards")

    monkeypatch.setattr(checkpoint.dcp, "save", save)
    _without_cuda(monkeypatch)


def test_save_writes_checkpoint_then_tracker(tmp_path, monkeypatch, single_rank_gloo):
    _fake_dcp_save(monkeypatch)

    checkpoint.save(_actor(tmp_path / "save"), iteration=2, save_root=tmp_path / "save")

    iter_dir = tmp_path / "save" / "iter_0000003"
    assert (iter_dir / "model" / ".metadata").exists()
    assert torch.load(iter_dir / "rng_rank00000.pt")["cuda"] == []
    assert json.loads((iter_dir / "meta.json").read_text())["next_rollout_id"] == 3
    assert (tmp_path / "save" / "latest_checkpointed_iteration.txt").read_text() == "3"
    assert not list((tmp_path / "save").glob("*.tmp"))


@pytest.mark.parametrize(
    "error, reported",
    [
        (OSError("disk full"), "OSError: disk full"),
        # dcp.save reports write failures as CheckpointException, a BaseException
        (CheckpointException("optimizer shards failed", {}), "CheckpointException"),
    ],
)
def test_failed_save_keeps_previous_tracker_and_removes_partial_checkpoint(
    tmp_path, monkeypatch, single_rank_gloo, error, reported
):
    save_dir = tmp_path / "save"
    save_dir.mkdir()
    (save_dir / "latest_checkpointed_iteration.txt").write_text("2")
    _fake_dcp_save(monkeypatch, error)

    with pytest.raises(distributed_utils.RanksFailedError, match=f"rank 0: {reported}"):
        checkpoint.save(_actor(save_dir), iteration=2, save_root=tmp_path / "save")

    assert not (save_dir / "iter_0000003").exists()
    assert (save_dir / "latest_checkpointed_iteration.txt").read_text() == "2"


@pytest.mark.parametrize("latest", [3, 4])
def test_save_refuses_to_overwrite_a_published_checkpoint(tmp_path, monkeypatch, single_rank_gloo, latest):
    actor = _actor(tmp_path)
    _fake_dcp_save(monkeypatch)
    checkpoint.save(actor, iteration=2, save_root=tmp_path)
    if latest == 4:
        checkpoint.save(actor, iteration=3, save_root=tmp_path)

    with pytest.raises(distributed_utils.RanksFailedError, match="FileExistsError"):
        checkpoint.save(actor, iteration=2, save_root=tmp_path)

    assert (tmp_path / "iter_0000003/model/.metadata").read_text() == "shards"
    assert (tmp_path / checkpoint.CHECKPOINT_TRACKER_FILENAME).read_text() == str(latest)


@pytest.mark.parametrize("latest", [None, 2])
def test_save_retries_an_interrupted_step(tmp_path, monkeypatch, single_rank_gloo, latest):
    actor = _actor(tmp_path)
    _fake_dcp_save(monkeypatch)
    if latest is not None:
        checkpoint.save(actor, iteration=latest - 1, save_root=tmp_path)
    step = tmp_path / "iter_0000003"
    (step / "optimizer").mkdir(parents=True)
    (step / "optimizer/.metadata").write_text("stale")

    checkpoint.save(actor, iteration=2, save_root=tmp_path)

    assert not (step / "optimizer").exists()
    (interrupted,) = tmp_path.glob(".iter_0000003.interrupted-*")
    assert (interrupted / "optimizer/.metadata").read_text() == "stale"
    assert (step / "model/.metadata").read_text() == "shards"
    assert (tmp_path / checkpoint.CHECKPOINT_TRACKER_FILENAME).read_text() == "3"


def test_retries_keep_only_the_latest_interrupted_checkpoint(tmp_path, monkeypatch, single_rank_gloo):
    actor = _actor(tmp_path)
    _fake_dcp_save(monkeypatch)
    checkpoint.save(actor, iteration=1, save_root=tmp_path)
    published = tmp_path / "iter_0000002"
    (tmp_path / ".iter_0000002.interrupted-1").mkdir()
    link = tmp_path / ".iter_0000002.interrupted-2"
    link.symlink_to(published, target_is_directory=True)
    notes = tmp_path / ".iter_0000003.interrupted-notes"
    notes.mkdir()

    _fake_dcp_save(monkeypatch, OSError("disk full"))
    step = tmp_path / "iter_0000003"
    for attempt in ("first", "second"):
        step.mkdir()
        (step / "shard").write_text(attempt)
        with pytest.raises(distributed_utils.RanksFailedError, match="disk full"):
            checkpoint.save(actor, iteration=2, save_root=tmp_path)

        (interrupted,) = (p for p in tmp_path.glob(".iter_*.interrupted-[0-9]*") if not p.is_symlink())
        assert (interrupted / "shard").read_text() == attempt
        assert (published / "model/.metadata").read_text() == "shards"
        assert (tmp_path / checkpoint.CHECKPOINT_TRACKER_FILENAME).read_text() == "2"
        assert link.is_symlink()
        assert notes.is_dir()


@pytest.mark.parametrize("target, method", [(Path, "iterdir"), (checkpoint.shutil, "rmtree")])
def test_prune_failure_warns_and_still_publishes(tmp_path, monkeypatch, single_rank_gloo, caplog, target, method):
    _fake_dcp_save(monkeypatch)
    old = tmp_path / ".iter_0000002.interrupted-1"
    old.mkdir()
    step = tmp_path / "iter_0000003"
    step.mkdir()
    (step / "partial").touch()

    with patch.object(target, method, side_effect=PermissionError("cleanup denied")):
        checkpoint.save(_actor(tmp_path), iteration=2, save_root=tmp_path)

    assert any(r.levelname == "WARNING" and "cleanup denied" in r.getMessage() for r in caplog.records)
    assert old.is_dir()
    assert not (step / "partial").exists()
    assert (step / "model/.metadata").read_text() == "shards"
    assert (tmp_path / checkpoint.CHECKPOINT_TRACKER_FILENAME).read_text() == "3"


def test_load_skips_empty_optimizer_dirs_left_by_older_no_save_optim_saves(tmp_path, monkeypatch, single_rank_gloo):
    _without_cuda(monkeypatch)
    torch.manual_seed(0)
    saved = torch.nn.Linear(4, 3)
    save_dir = tmp_path / "save"
    actor = _actor(save_dir)
    actor.model = saved
    checkpoint.save(actor, iteration=2, save_root=tmp_path / "save")
    # older saves created these dirs even when --no-save-optim skipped writing them
    (save_dir / "iter_0000003" / "optimizer").mkdir()
    (save_dir / "iter_0000003" / "lr_scheduler").mkdir()

    model = torch.nn.Linear(4, 3)
    optimizer = torch.optim.Adam(model.parameters())
    resumed = _actor(save_dir)
    resumed.args.backend.load, resumed.args.backend.ckpt_step, resumed.args.backend.no_load_optim = (
        str(save_dir),
        None,
        False,
    )
    resumed.model, resumed.optimizer = model, optimizer
    resumed.lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)

    payload = checkpoint.load(resumed)

    assert payload["iteration"] == 3
    assert torch.equal(model.weight, saved.weight)
