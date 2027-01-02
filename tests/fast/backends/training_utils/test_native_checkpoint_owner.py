from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch.distributed as dist

from miles.backends.training_utils.torch_native import actor as base_module
from miles.backends.training_utils.torch_native.actor import TorchNativeTrainRayActor


def _make_actor(*, save: str | None = None, load: str | None = None) -> TorchNativeTrainRayActor:
    actor = object.__new__(TorchNativeTrainRayActor)
    actor.args = SimpleNamespace(
        debug_rollout_only=False,
        debug_train_only=False,
        ci_test=False,
        colocate=False,
        backend=SimpleNamespace(save=save, load=load, async_save=False),
    )
    actor._published_weight_version = 0
    actor._save_checkpoint = lambda rollout_id, *, save_root: None
    return actor


class TestNativeCheckpointOwner:
    @pytest.mark.parametrize("debug,save_set,expected", [(False, True, [7]), (False, False, []), (True, True, [])])
    def test_save_uses_backend_options_without_flat_duplicates(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, debug: bool, save_set: bool, expected: list[int]
    ) -> None:
        """Only enabled native checkpoint saves reach the backend writer with the rollout identifier."""
        monkeypatch.setattr(dist, "get_rank", lambda: 0)
        saved: list[int] = []
        actor = _make_actor(save=str(tmp_path) if save_set else None)
        actor.args.debug_rollout_only = debug
        actor._save_checkpoint = lambda rollout_id, *, save_root: saved.append(rollout_id)

        actor.save_model(rollout_id=7)

        assert saved == expected


class TestPublishedWeightVersionResume:
    def test_resumed_actor_continues_the_saved_version(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        """The rollout side resumes samples tagged with the saved versions, so the next publish must exceed them."""
        monkeypatch.setattr(dist, "get_rank", lambda: 0)
        monkeypatch.setattr(base_module, "print_memory", lambda message: None)
        monkeypatch.setattr(base_module, "clear_memory", lambda: None)
        saving = _make_actor(save=str(tmp_path))
        saving._published_weight_version = 10
        saving.save_model(rollout_id=9)

        resumed = _make_actor(load=str(tmp_path))
        resumed._restore_published_weight_version(start_rollout_id=10)
        resumed.weight_updater = MagicMock()
        resumed.weight_updater.has_pending_sync = False
        resumed.weight_updater.update_weights.return_value = True
        output = TorchNativeTrainRayActor.update_weights.__wrapped__(
            resumed,
            SimpleNamespace(
                rollout_engines=[],
                kv_offloaded_cell_ids=frozenset({"cell-0"}),
                snapshot_cell_id_to_hashes={},
                published_protocol_receipt=None,
            ),
            debug_weight_update_id="update-1",
            rollout_id=None,
        )

        assert output.weight_version == 11
        resumed.weight_updater.update_weights.assert_called_once_with(
            weight_version=11, export_dir=None, kv_offloaded_cell_ids=frozenset({"cell-0"})
        )

    @pytest.mark.parametrize("load_set,start_rollout_id", [(False, 10), (True, 0), (True, 10)])
    def test_fresh_start_or_unversioned_checkpoint_starts_at_zero(
        self, tmp_path: Path, load_set: bool, start_rollout_id: int
    ) -> None:
        """No load, a step-0 start, or a checkpoint saved without the version keeps the counter at 0."""
        actor = _make_actor(load=str(tmp_path) if load_set else None)
        actor._published_weight_version = 5

        actor._restore_published_weight_version(start_rollout_id=start_rollout_id)

        assert actor._published_weight_version == 0

    def test_versioned_checkpoint_without_the_resumed_rollout_is_refused(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """A checkpoint that persisted versions but lacks the resumed rollout's must not restart the counter."""
        monkeypatch.setattr(dist, "get_rank", lambda: 0)
        saving = _make_actor(save=str(tmp_path))
        saving.save_model(rollout_id=3)

        with pytest.raises(AssertionError, match="published_weight_version"):
            _make_actor(load=str(tmp_path))._restore_published_weight_version(start_rollout_id=10)

    def test_version_is_on_disk_before_the_checkpoint_commits(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """A save killed after the checkpoint commits must still leave the version that checkpoint resumes with."""
        monkeypatch.setattr(dist, "get_rank", lambda: 0)
        actor = _make_actor(save=str(tmp_path))
        actor._published_weight_version = 4
        seen: list[str] = []
        actor._save_checkpoint = lambda rollout_id, *, save_root: seen.append(
            (tmp_path / "published_weight_version" / str(rollout_id)).read_text()
        )

        actor.save_model(rollout_id=9)

        assert seen == ["4"]

    def test_non_zero_rank_on_node_local_storage_receives_rank0_version(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Only rank 0 writes published_weight_version; ranks on other nodes receive it via Gloo broadcast."""
        monkeypatch.setattr(dist, "is_available", lambda: True)
        monkeypatch.setattr(dist, "is_initialized", lambda: True)
        monkeypatch.setattr(dist, "get_rank", lambda: 8)
        monkeypatch.setattr(base_module, "get_gloo_group", lambda: "gloo")

        def fake_broadcast(obj_list: list, *, src: int, group: object) -> None:
            assert src == 0 and group == "gloo"
            obj_list[0] = (6, None)

        monkeypatch.setattr(dist, "broadcast_object_list", fake_broadcast)

        actor = _make_actor(load=str(tmp_path))
        actor._restore_published_weight_version(start_rollout_id=4)

        assert actor._published_weight_version == 6

    def test_rank0_restore_error_broadcasts_before_raising(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """A rank-0 restore failure must still enter the collective so peer ranks fail together instead of hanging."""
        monkeypatch.setattr(dist, "is_available", lambda: True)
        monkeypatch.setattr(dist, "is_initialized", lambda: True)
        monkeypatch.setattr(dist, "get_rank", lambda: 0)
        monkeypatch.setattr(base_module, "get_gloo_group", lambda: "gloo")
        saving = _make_actor(save=str(tmp_path))
        saving.save_model(rollout_id=3)

        broadcasted: list[tuple[int, Exception | None]] = []

        def record_broadcast(obj_list: list, *, src: int, group: object) -> None:
            assert src == 0 and group == "gloo"
            broadcasted.append(obj_list[0])

        monkeypatch.setattr(dist, "broadcast_object_list", record_broadcast)

        with pytest.raises(AssertionError, match="published_weight_version"):
            _make_actor(load=str(tmp_path))._restore_published_weight_version(start_rollout_id=10)

        assert len(broadcasted) == 1 and isinstance(broadcasted[0][1], AssertionError)


def test_a_save_into_a_subdir_puts_the_checkpoint_and_its_weight_version_there(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    actor = _make_actor(save=str(tmp_path))
    actor._published_weight_version = 3
    roots: list[str] = []
    actor._save_checkpoint = lambda rollout_id, *, save_root: roots.append(save_root)

    actor.save_model(rollout_id=5, save_subdir="step_000000005/run-ab")

    subdir = tmp_path / "step_000000005" / "run-ab"
    assert roots == [str(subdir)]
    assert (subdir / "published_weight_version" / "5").read_text() == "3"
    assert not (tmp_path / "published_weight_version").exists()
