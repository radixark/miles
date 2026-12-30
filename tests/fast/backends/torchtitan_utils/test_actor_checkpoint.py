import json
import os
from concurrent.futures import Future
from datetime import timedelta
from functools import partial
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch.distributed as dist
from tests.fast.backends.torchtitan_utils.conftest import load_titan_actor_module
from tests.fast.dist_utils import run_multiprocess

from miles.backends.torchtitan_utils.checkpoint_paths import latest_torchtitan_step_dir
from miles.backends.training_utils.checkpoint.adapter.adapter_dir import TRAINING_STATE_FILENAME
from miles.backends.training_utils.torch_native import actor as torch_native_actor
from miles.utils import distributed_utils


class _Checkpointer:
    """torchtitan's checkpointer as the actor drives it: ``folder`` is read when a save starts; an async save leaves
    ``save_future`` set."""

    def __init__(self, folder: str, *, async_save: bool) -> None:
        self.folder = folder
        self.async_save = async_save
        self.save_future: Future | None = None
        self.futures: list[Future] = []
        self.saves: list[tuple[str, bool]] = []

    def save(self, *, last_step: bool) -> bool:
        self.maybe_wait_for_saving()  # torchtitan waits for (and re-raises) its previous async write first
        self.saves.append((self.folder, last_step))
        if self.async_save:
            self.save_future = Future()
            self.futures.append(self.save_future)
        return True

    def maybe_wait_for_saving(self) -> None:
        if self.save_future is not None:
            future, self.save_future = self.save_future, None
            future.result()


def _actor(titan_actor_module: ModuleType, save: Path, *, async_save: bool):
    actor_type = titan_actor_module.TorchtitanTrainRayActor
    actor = actor_type.__new__(actor_type)
    actor.args = SimpleNamespace(
        debug_rollout_only=False,
        lora_rank=0,
        lora_adapter_path=None,
        backend=SimpleNamespace(save=str(save), async_save=async_save),
    )
    checkpointer = _Checkpointer(str(save / "torchtitan" / "actor" / "checkpoint"), async_save=async_save)
    actor.trainer = SimpleNamespace(
        engine=SimpleNamespace(
            checkpointer=checkpointer, save_checkpoint=lambda *, last_step: checkpointer.save(last_step=last_step)
        )
    )
    return actor, checkpointer


@pytest.fixture
def single_rank(monkeypatch):
    monkeypatch.setattr(torch_native_actor, "_true_on_every_rank", lambda flag: flag)
    # rank 0 also writes the published weight version, which these tests do not cover
    monkeypatch.setattr(torch_native_actor.dist, "get_rank", lambda: 1)


def test_a_save_into_a_subdirectory_leaves_the_checkpointer_folder_alone(titan_actor_module, tmp_path):
    actor, checkpointer = _actor(titan_actor_module, tmp_path, async_save=False)
    folder = checkpointer.folder

    pending = actor._save_checkpoint(7, save_root=str(tmp_path / "step_000000007" / "run-ab"))

    assert pending is None
    assert checkpointer.saves == [
        (str(tmp_path / "step_000000007" / "run-ab" / "torchtitan" / "actor" / "checkpoint"), True)
    ]
    assert checkpointer.folder == folder


def test_a_save_into_the_save_root_writes_where_the_checkpointer_points(titan_actor_module, tmp_path):
    actor, checkpointer = _actor(titan_actor_module, tmp_path, async_save=False)

    actor._save_checkpoint(7, save_root=actor.args.backend.save)

    assert checkpointer.saves == [(checkpointer.folder, True)]


def test_an_async_save_is_finalized_only_once_torchtitan_finished_writing(titan_actor_module, tmp_path, single_rank):
    actor, checkpointer = _actor(titan_actor_module, tmp_path, async_save=True)

    actor.save_model(7, save_subdir="step_000000007/run-ab")

    [(_, last_step)] = checkpointer.saves
    # torchtitan writes a last-step save synchronously
    assert last_step is False
    assert actor.finalize_save() is False
    checkpointer.futures[-1].set_result(None)
    assert actor.finalize_save() is True


def test_a_failed_async_write_is_lost_once_and_the_next_save_still_works(titan_actor_module, tmp_path, single_rank):
    actor, checkpointer = _actor(titan_actor_module, tmp_path, async_save=True)
    actor.save_model(7, save_subdir="step_000000007/run-ab")
    checkpointer.futures[-1].set_exception(OSError("disk full"))

    with pytest.raises(RuntimeError, match="async checkpoint write failed"):
        actor.finalize_save()

    actor.save_model(8, save_subdir="step_000000008/run-cd")
    checkpointer.futures[-1].set_result(None)
    assert actor.finalize_save() is True


def test_a_load_hides_the_save_folder_so_the_step_load_names_wins(titan_actor_module, tmp_path):
    checkpointer = _Checkpointer(str(tmp_path / "torchtitan" / "actor" / "checkpoint"), async_save=False)
    folder = checkpointer.folder
    seen_folders = []
    engine = SimpleNamespace(
        checkpointer=checkpointer, load_checkpoint=lambda: seen_folders.append(checkpointer.folder)
    )

    titan_actor_module._load_initial_checkpoint(engine, load=str(tmp_path / "load"))
    titan_actor_module._load_initial_checkpoint(engine, load=None)

    assert seen_folders[0] != folder and not Path(seen_folders[0]).exists()
    assert seen_folders[1] == folder
    assert checkpointer.folder == folder


def test_latest_torchtitan_step_dir_picks_highest_completed_numeric_step(tmp_path: Path, monkeypatch):
    assert latest_torchtitan_step_dir(None) is None
    assert latest_torchtitan_step_dir("") is None
    assert latest_torchtitan_step_dir(tmp_path) is None

    ckpt_dir = tmp_path / "torchtitan" / "actor" / "checkpoint"
    for name, with_metadata in (
        ("step-0", True),
        ("step-2", True),
        ("step-10", True),
        ("step-25", False),  # half-written save without .metadata
        ("step-tmp", True),  # non-numeric suffix
    ):
        (ckpt_dir / name).mkdir(parents=True)
        if with_metadata:
            (ckpt_dir / name / ".metadata").touch()

    assert latest_torchtitan_step_dir(tmp_path) == str(ckpt_dir / "step-10")
    monkeypatch.chdir(tmp_path)
    assert latest_torchtitan_step_dir("") is None
    assert latest_torchtitan_step_dir(tmp_path, dump_subdir="ref") is None


def _restore_lora_version_worker(rank: int, world_size: int, port: int, cases: list[dict]) -> None:
    os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "localhost", str(port)
    # a short timeout turns a rank left in a collective into a failure instead of a hung test
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size, timeout=timedelta(seconds=10))
    distributed_utils.GLOO_GROUP = None
    distributed_utils.init_gloo_group()
    try:
        actor_type = load_titan_actor_module().TorchtitanTrainRayActor
        for case in cases:
            actor = actor_type.__new__(actor_type)
            actor.args = SimpleNamespace(
                lora_adapter_path=case["adapter_paths"][rank],
                backend=SimpleNamespace(load=case["load"]),
            )
            if case["expect_json_error"]:
                with pytest.raises(json.JSONDecodeError):
                    actor._restore_published_weight_version(case["start_rollout_id"])
            else:
                actor._restore_published_weight_version(case["start_rollout_id"])
                assert actor._published_weight_version == case["expected"]
    finally:
        dist.destroy_process_group()


def test_lora_published_weight_version_restore_is_collective_under_asymmetric_metadata(tmp_path: Path) -> None:
    """Only rank 0 decides the restored version, so asymmetric adapter metadata visibility cannot split collectives."""
    # Case 1: rank 0 has matching adapter metadata, rank 1 lacks it, and --load is set.
    c1_load = tmp_path / "c1_load"
    (c1_load / "published_weight_version").mkdir(parents=True)
    (c1_load / "published_weight_version" / "9").write_text("4")
    c1_r0, c1_r1 = tmp_path / "c1_r0", tmp_path / "c1_r1"
    c1_r0.mkdir()
    c1_r1.mkdir()
    (c1_r0 / TRAINING_STATE_FILENAME).write_text(json.dumps({"iteration": 9, "weight_version": 10}))

    # Case 2: rank 0 lacks adapter metadata (falls back to --load), while rank 1 has stale matching metadata.
    c2_load = tmp_path / "c2_load"
    (c2_load / "published_weight_version").mkdir(parents=True)
    (c2_load / "published_weight_version" / "9").write_text("7")
    c2_r0, c2_r1 = tmp_path / "c2_r0", tmp_path / "c2_r1"
    c2_r0.mkdir()
    c2_r1.mkdir()
    (c2_r1 / TRAINING_STATE_FILENAME).write_text(json.dumps({"iteration": 9, "weight_version": 99}))

    # Case 3: rank 0 has matching adapter metadata, rank 1 lacks it, and --load is unset.
    c3_r0, c3_r1 = tmp_path / "c3_r0", tmp_path / "c3_r1"
    c3_r0.mkdir()
    c3_r1.mkdir()
    (c3_r0 / TRAINING_STATE_FILENAME).write_text(json.dumps({"iteration": 9, "weight_version": 12}))

    # Case 4: rank 0 fails parsing adapter metadata while rank 1 lacks it and --load is set.
    c4_load = tmp_path / "c4_load"
    c4_load.mkdir()
    c4_r0, c4_r1 = tmp_path / "c4_r0", tmp_path / "c4_r1"
    c4_r0.mkdir()
    c4_r1.mkdir()
    (c4_r0 / TRAINING_STATE_FILENAME).write_text("{corrupt")

    cases = [
        {
            "adapter_paths": [str(c1_r0), str(c1_r1)],
            "load": str(c1_load),
            "start_rollout_id": 10,
            "expected": 10,
            "expect_json_error": False,
        },
        {
            "adapter_paths": [str(c2_r0), str(c2_r1)],
            "load": str(c2_load),
            "start_rollout_id": 10,
            "expected": 7,
            "expect_json_error": False,
        },
        {
            "adapter_paths": [str(c3_r0), str(c3_r1)],
            "load": None,
            "start_rollout_id": 10,
            "expected": 12,
            "expect_json_error": False,
        },
        {
            "adapter_paths": [str(c4_r0), str(c4_r1)],
            "load": str(c4_load),
            "start_rollout_id": 10,
            "expected": None,
            "expect_json_error": True,
        },
    ]
    run_multiprocess(partial(_restore_lora_version_worker, cases=cases), world_size=2)
