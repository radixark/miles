from concurrent.futures import Future
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from miles.backends.torchtitan_utils.checkpoint_paths import latest_torchtitan_step_dir
from miles.backends.training_utils.torch_native import actor as torch_native_actor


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
        save_hf=None,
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


@pytest.mark.parametrize("cache", ["empty", "config_only", "offline"])
def test_hub_checkpoint_populates_worker_cache_before_titan_init(titan_actor_module, tmp_path, monkeypatch, cache):
    titan = titan_actor_module
    revision = "a" * 40
    snapshot = tmp_path / revision
    if cache != "empty":
        snapshot.mkdir()
        (snapshot / "config.json").write_text("{}")

    def download(repo, *, revision, local_files_only=False):
        assert repo == "example/tiny" and revision == snapshot.name
        if not local_files_only and cache != "offline":
            snapshot.mkdir(exist_ok=True)
            for name in ("config.json", "tokenizer.json", "model.safetensors"):
                (snapshot / name).touch()
        return str(snapshot)

    monkeypatch.setattr(titan, "snapshot_download", download)
    monkeypatch.setattr(titan.compat, "install", lambda: None)
    args = SimpleNamespace(
        backend=titan.TorchtitanArgsNamespace(load=None), hf_checkpoint="example/tiny", hf_checkpoint_revision=revision
    )
    args.model_copy = lambda *, update: SimpleNamespace(**(vars(args) | update))

    class AssetsReady(Exception):
        pass

    def inspect_assets(self, resolved, *a, **kwargs):
        assert resolved.hf_checkpoint == str(snapshot)
        assert resolved.hf_checkpoint_revision is None
        assert (snapshot / "tokenizer.json").is_file()
        assert (snapshot / "model.safetensors").is_file()
        raise AssetsReady

    monkeypatch.setattr(titan.TorchNativeTrainRayActor, "_init_common", inspect_assets)
    actor = object.__new__(titan.TorchtitanTrainRayActor)
    with pytest.raises(FileNotFoundError if cache == "offline" else AssetsReady):
        actor.init(args, "actor", indep_dp_info=None, indep_dp_store_addr=None)
