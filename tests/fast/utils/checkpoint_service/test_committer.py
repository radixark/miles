import asyncio
import json
import re
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed.checkpoint as dcp
from tests.fast.utils.checkpoint_service.upload.upload_fixtures import (
    BlockingStore,
    FakeObjectStore,
    commit_local_step,
)

from miles.backends.training_utils.checkpoint.pending_save import SaveCellLostError
from miles.backends.training_utils.weight_update import weights_export as engine_weights_export
from miles.backends.training_utils.weight_update.weights_export import WeightsExport, prepare_engine_weights_dir
from miles.ray.checkpointer import SAVE_OWNER_FILE, CheckpointerContext
from miles.utils.args.runtime import OrchestratorConfig
from miles.utils.checkpoint_service import committer as checkpoint_committer
from miles.utils.checkpoint_service import retention as checkpoint_retention
from miles.utils.checkpoint_service.committer import CheckpointCommitter, UploadDrainError
from miles.utils.checkpoint_service.manifest import commit_step, committed_steps, read_manifest
from miles.utils.checkpoint_service.upload import uploader as checkpoint_uploader
from miles.utils.checkpoint_service.upload.preflight import PreflightError
from miles.utils.checkpoint_service.upload.remote_layout import list_remote_steps
from miles.utils.checkpoint_service.upload.uploader import UploadStoppedRunError

_PLUGIN_PATH = "miles.utils.checkpoint_service.plugin.create_checkpointer"


class FakeTrainer:
    """A trainer whose save keeps writing until told to finish."""

    def __init__(self) -> None:
        self.writing = False
        self.lost = False
        self.finalize_calls: list[bool] = []

    async def finalize_save(self, wait: bool = False) -> str:
        self.finalize_calls.append(wait)
        if self.lost:
            return "lost"
        if wait:
            self.writing = False
        return "writing" if self.writing else "finished"


def _args(tmp_path, **overrides) -> SimpleNamespace:
    defaults = dict(
        save=str(tmp_path / "save"),
        critic_save=str(tmp_path / "save_critic"),
        save_interval=1,
        num_rollout=10,
        save_trigger_sentinel=None,
        keep_recent_checkpoints=None,
        keep_checkpoint_every=None,
        use_critic=False,
        num_critic_only_steps=0,
        debug_exit_after_rollout=None,
        start_rollout_id=0,
        run_uuid="run",
        lora_rank=0,
        lora_adapter_path=None,
        debug_rollout_only=False,
        save_hf=None,
        hf_checkpoint=None,
        save_engine_weights_format="hf",
        custom_checkpointer_path=SimpleNamespace(path=_PLUGIN_PATH),
    )
    return SimpleNamespace(**{**defaults, **overrides})


def _new_committer(
    args,
    save_parts,
    *,
    trainers,
    weights_exporter=None,
    awake: bool = True,
    save_engine_weights_interval: int | None = None,
    upload_config=None,
) -> CheckpointCommitter:
    context = CheckpointerContext(
        save_parts=save_parts,
        num_rollout_per_epoch=None,
        trainers=trainers,
        weights_exporter=weights_exporter,
        trainers_stay_awake_after_save=awake,
    )
    return CheckpointCommitter(
        args, context, save_engine_weights_interval=save_engine_weights_interval, upload_config=upload_config
    )


def _committer(args, trainer, *, async_save: bool, awake: bool = True) -> tuple[CheckpointCommitter, list]:
    saves: list[tuple[int, bool]] = []
    trainer.attempts = []

    async def save_parts(rollout_id: int, force_sync: bool, save_subdir: str) -> None:
        saves.append((rollout_id, force_sync))
        trainer.attempts.append(save_subdir.split("/")[1])
        for root in [args.save, *([args.critic_save] if args.use_critic else [])]:
            (Path(root) / save_subdir).mkdir(parents=True)
        trainer.writing = async_save and not force_sync

    return _new_committer(args, save_parts, trainers=[trainer], awake=awake), saves


class TestSaveOwner:
    async def test_the_save_dir_is_claimed_at_its_first_commit_not_at_startup(self, tmp_path):
        """Without the claim another checkpointer could save in place through the legacy view into committed
        attempts; claiming at startup would lock a mistyped --save of a run that never commits."""
        args = _args(tmp_path)
        committer, _ = _committer(args, FakeTrainer(), async_save=False)
        assert not (Path(args.save) / SAVE_OWNER_FILE).exists()

        await committer.after_train(0)

        assert (Path(args.save) / SAVE_OWNER_FILE).read_text() == _PLUGIN_PATH


class TestCommitPoint:
    async def test_a_lora_step_without_adapter_state_never_commits(self, tmp_path):
        args = _args(tmp_path, lora_rank=2)
        committer, _ = _committer(args, FakeTrainer(), async_save=False)

        with pytest.raises(ValueError, match="missing LoRA checkpoint files"):
            await committer.after_train(0)
        assert committed_steps(args.save) == []

    @pytest.mark.parametrize("damage", ["missing", "truncated", "missing_rollout"])
    async def test_incomplete_adapter_steps_never_enter_the_manifest(self, tmp_path, damage):
        args = _args(tmp_path, lora_rank=2)

        async def save_parts(rollout_id, force_sync, save_subdir):
            adapter = Path(args.save) / save_subdir / "iter_0000000/adapter"
            writer = dcp.FileSystemWriter(adapter / "adapter_state", single_file_per_rank=False)
            dcp.save({"a": torch.ones(2), "b": torch.ones(3)}, storage_writer=writer, no_dist=True)
            (adapter / "training_state.json").write_text('{"iteration": 0}')
            (adapter / "adapter_parametrization.json").write_text("{}")
            first, second = sorted((adapter / "adapter_state").glob("*.distcp"))
            assert first.is_file()
            if damage == "missing":
                second.unlink()
            elif damage == "truncated":
                second.write_bytes(second.read_bytes()[:-1])

        committer = _new_committer(args, save_parts, trainers=[])
        message = "rollout executor snapshot" if damage == "missing_rollout" else "missing or truncated adapter shard"
        with pytest.raises(ValueError, match=message):
            await committer.after_train(0)
        assert committed_steps(args.save) == []

    async def test_the_attempt_is_made_durable_before_its_manifest(self, tmp_path, monkeypatch):
        """The manifest records the files as complete; a power loss must not keep it and lose them."""
        events = []
        monkeypatch.setattr(checkpoint_committer, "make_attempt_durable", lambda root, **_: events.append("durable"))
        real_commit = checkpoint_committer.commit_step
        monkeypatch.setattr(
            checkpoint_committer, "commit_step", lambda *a, **k: events.append("commit") or real_commit(*a, **k)
        )
        committer, _ = _committer(_args(tmp_path), FakeTrainer(), async_save=False)

        await committer.after_train(0)

        assert events == ["durable", "commit"]

    async def test_a_successful_exit_with_an_uncommitted_save_is_an_error(self, tmp_path):
        """The last rollout always commits or raises, so this means the driver skipped a protocol call."""
        committer, _ = _committer(_args(tmp_path, save_interval=5), FakeTrainer(), async_save=True)
        await committer.after_train(4)

        with pytest.raises(RuntimeError, match="ended before the save of rollout 4 committed"):
            await committer.close(succeeded=True)

    async def test_a_synchronous_save_is_committed_at_once(self, tmp_path):
        args = _args(tmp_path)
        committer, _ = _committer(args, FakeTrainer(), async_save=False)

        await committer.after_train(0)

        assert committed_steps(args.save) == [0]
        assert read_manifest(args.save, 0)["parts"] == ["rollout", "actor"]

    async def test_the_manifest_lists_the_files_of_every_part_root(self, tmp_path):
        args = _args(tmp_path, use_critic=True)
        trainer = FakeTrainer()

        async def save_parts(rollout_id: int, force_sync: bool, save_subdir: str) -> None:
            for root, name in ((args.save, "actor.distcp"), (args.critic_save, "critic.distcp")):
                (Path(root) / save_subdir).mkdir(parents=True)
                (Path(root) / save_subdir / name).write_bytes(b"xy")

        committer = _new_committer(args, save_parts, trainers=[trainer])
        await committer.after_train(9)

        assert read_manifest(args.save, 9)["files"] == {
            "save": [{"path": "actor.distcp", "size": 2}],
            "critic_save": [{"path": "critic.distcp", "size": 2}],
        }

    async def test_a_background_write_is_committed_once_it_finishes(self, tmp_path):
        args = _args(tmp_path, save_interval=5)
        trainer = FakeTrainer()
        committer, _ = _committer(args, trainer, async_save=True)

        await committer.after_train(4)
        assert committed_steps(args.save) == []

        trainer.writing = False
        await committer.after_train(5)

        assert committed_steps(args.save) == [4]
        assert True not in trainer.finalize_calls, "polling must never block on a running write"

    async def test_the_actor_is_recorded_during_critic_only_steps(self, tmp_path):
        args = _args(tmp_path, use_critic=True, num_critic_only_steps=2)
        committer, _ = _committer(args, FakeTrainer(), async_save=False)

        await committer.after_train(0)

        assert read_manifest(args.save, 0)["parts"] == ["rollout", "actor", "critic"]


class TestSkipAndQueue:
    async def test_an_ordinary_save_is_skipped_while_one_is_still_writing(self, tmp_path):
        args = _args(tmp_path)
        trainer = FakeTrainer()
        committer, saves = _committer(args, trainer, async_save=True)

        await committer.after_train(0)
        await committer.after_train(1)

        assert saves == [(0, False)]
        assert committer.skipped_saves == 1

    @pytest.mark.parametrize(
        "rollout_id, overrides",
        [(9, {}), (4, {"keep_checkpoint_every": 5}), (2, {"debug_exit_after_rollout": 3})],
        ids=["last-rollout", "milestone", "debug-exit"],
    )
    async def test_a_save_that_must_not_be_lost_waits_for_the_running_one(self, tmp_path, rollout_id, overrides):
        args = _args(tmp_path, **overrides)
        trainer = FakeTrainer()
        committer, saves = _committer(args, trainer, async_save=True)
        await committer.after_train(0)

        await committer.after_train(rollout_id)

        assert [rollout_id for rollout_id, _ in saves] == [0, rollout_id]
        assert 0 in committed_steps(args.save)
        assert committer.skipped_saves == 0

    async def test_a_debug_exit_off_the_save_cadence_commits_the_running_save(self, tmp_path):
        args = _args(tmp_path, save_interval=5, debug_exit_after_rollout=7)
        trainer = FakeTrainer()
        committer, saves = _committer(args, trainer, async_save=True)
        await committer.after_train(4)

        await committer.after_train(6)

        assert saves == [(4, False)]
        assert committed_steps(args.save) == [4]

    async def test_the_last_rollout_is_saved_synchronously_and_committed(self, tmp_path):
        args = _args(tmp_path)
        committer, saves = _committer(args, FakeTrainer(), async_save=True)

        await committer.after_train(9)

        assert saves == [(9, True)]
        assert committed_steps(args.save) == [9]


class TestSentinel:
    async def test_the_sentinel_is_removed_only_after_its_step_is_committed(self, tmp_path):
        sentinel = tmp_path / "save-now"
        sentinel.touch()
        args = _args(tmp_path, save_interval=None, save_trigger_sentinel=str(sentinel))
        committer, saves = _committer(args, FakeTrainer(), async_save=True)

        await committer.after_train(3)

        assert saves == [(3, True)]
        assert committed_steps(args.save) == [3]
        assert not sentinel.exists()

    async def test_a_sentinel_save_waits_for_a_running_write_instead_of_being_skipped(self, tmp_path):
        sentinel = tmp_path / "save-now"
        args = _args(tmp_path, save_trigger_sentinel=str(sentinel))
        committer, saves = _committer(args, FakeTrainer(), async_save=True)
        await committer.after_train(0)

        sentinel.touch()
        await committer.after_train(1)

        assert saves == [(0, False), (1, True)]
        assert committed_steps(args.save) == [0, 1]
        assert not sentinel.exists()

    async def test_a_sentinel_that_appears_after_save_due_waits_for_the_next_rollout(self, tmp_path):
        """train_async settles the prefetch only when save_due says so; a save it did not settle for loses prompts."""
        sentinel = tmp_path / "save-now"
        args = _args(tmp_path, save_interval=None, save_trigger_sentinel=str(sentinel))
        committer, saves = _committer(args, FakeTrainer(), async_save=False)

        assert not committer.save_due(0)
        sentinel.touch()
        await committer.after_train(0)
        assert saves == []

        assert committer.save_due(1)
        await committer.after_train(1)
        assert saves == [(1, True)]

    async def test_a_sentinel_step_is_pinned_before_its_manifest(self, tmp_path, monkeypatch):
        """Retention prunes an unpinned committed step; a crash between the two must not leave the step prunable."""
        events = []
        real_pin, real_commit = checkpoint_retention.pin_step, checkpoint_committer.commit_step
        monkeypatch.setattr(
            checkpoint_retention, "pin_step", lambda *a, **k: events.append("pin") or real_pin(*a, **k)
        )
        monkeypatch.setattr(
            checkpoint_committer, "commit_step", lambda *a, **k: events.append("commit") or real_commit(*a, **k)
        )
        sentinel = tmp_path / "save-now"
        sentinel.touch()
        committer, _ = _committer(
            _args(tmp_path, save_interval=None, save_trigger_sentinel=str(sentinel)), FakeTrainer(), async_save=False
        )

        await committer.after_train(0)

        assert events == ["pin", "commit"]


class TestSleepingTrainers:
    async def test_asleep_trainers_save_synchronously_and_are_never_polled(self, tmp_path):
        args = _args(tmp_path)
        trainer = FakeTrainer()
        committer, saves = _committer(args, trainer, async_save=True, awake=False)

        await committer.after_train(0)

        assert saves == [(0, True)]
        assert committed_steps(args.save) == [0]
        assert trainer.finalize_calls == []


class TestNoRewriteOfCommittedSteps:
    def test_a_run_starting_at_or_before_a_committed_step_is_refused(self, tmp_path):
        args = _args(tmp_path, start_rollout_id=1)
        commit_step(args.save, step=1, attempt="earlier-000", run_uuid="earlier", parts=["rollout", "actor"], files={})

        with pytest.raises(ValueError, match=r"already holds committed steps \[1\]"):
            _committer(args, FakeTrainer(), async_save=False)

    def test_resuming_after_the_newest_committed_step_is_allowed(self, tmp_path):
        args = _args(tmp_path, start_rollout_id=2)
        commit_step(args.save, step=1, attempt="earlier-000", run_uuid="earlier", parts=["rollout", "actor"], files={})

        _committer(args, FakeTrainer(), async_save=False)


class TestAttempts:
    async def test_every_save_gets_a_new_attempt_named_in_its_manifest(self, tmp_path):
        args = _args(tmp_path)
        trainer = FakeTrainer()
        committer, _ = _committer(args, trainer, async_save=False)

        await committer.after_train(0)
        await committer.after_train(1)

        assert len(set(trainer.attempts)) == 2
        assert all(attempt.startswith("run-") for attempt in trainer.attempts)
        assert [read_manifest(args.save, step)["attempt"] for step in (0, 1)] == trainer.attempts


class TestLostSave:
    async def test_a_lost_save_is_never_committed_and_training_goes_on(self, tmp_path):
        args = _args(tmp_path, save_interval=5)
        trainer = FakeTrainer()
        committer, saves = _committer(args, trainer, async_save=True)
        await committer.after_train(4)

        trainer.lost = True
        await committer.after_train(5)
        trainer.lost = False
        await committer.after_train(9)

        assert committed_steps(args.save) == [9]
        assert [rollout_id for rollout_id, _ in saves] == [4, 9]

    async def test_losing_the_last_save_fails_the_run(self, tmp_path):
        args = _args(tmp_path)
        trainer = FakeTrainer()
        trainer.lost = True
        committer, _ = _committer(args, trainer, async_save=False)

        with pytest.raises(RuntimeError, match="last rollout 9 was lost"):
            await committer.after_train(9)
        assert committed_steps(args.save) == []


class TestFailedSave:
    async def test_a_save_whose_cell_was_lost_is_retried_in_a_new_attempt(self, tmp_path):
        """The cell that failed may still be writing into its attempt, so the retry must not share it."""
        args = _args(tmp_path, save_interval=1)
        attempts = []

        async def save_parts(rollout_id: int, force_sync: bool, save_subdir: str) -> None:
            attempts.append(save_subdir.split("/")[1])
            (Path(args.save) / save_subdir).mkdir(parents=True)
            if len(attempts) == 1:
                raise SaveCellLostError("cell 0 died while saving")

        committer = _new_committer(args, save_parts, trainers=[FakeTrainer()])

        await committer.after_train(0)

        assert len(set(attempts)) == 2
        assert read_manifest(args.save, 0)["attempt"] == attempts[1]

    async def test_any_other_failed_save_raises_at_once(self, tmp_path):
        """Retrying a rollout state that cannot be written only delays the error."""
        args = _args(tmp_path, save_interval=1)
        calls = []

        async def save_parts(rollout_id: int, force_sync: bool, save_subdir: str) -> None:
            calls.append(save_subdir)
            raise OSError("rollout state could not be written")

        committer = _new_committer(args, save_parts, trainers=[FakeTrainer()])

        with pytest.raises(OSError, match="rollout state"):
            await committer.after_train(0)

        assert len(calls) == 1


class TestExportsOnSave:
    async def test_a_save_that_exports_is_never_skipped(self, tmp_path):
        """The HF export, which eval may reuse, runs inside each save."""
        args = _args(tmp_path, save_hf="/hf/{rollout_id}")
        committer, saves = _committer(args, FakeTrainer(), async_save=True)

        await committer.after_train(0)
        await committer.after_train(1)

        assert [rollout_id for rollout_id, _ in saves] == [0, 1]
        assert committer.skipped_saves == 0


class TestRetention:
    async def test_old_steps_are_pruned_under_every_part_root_after_commit(self, tmp_path):
        args = _args(tmp_path, num_rollout=4, use_critic=True, keep_recent_checkpoints=2, keep_checkpoint_every=100)
        trainer = FakeTrainer()
        committer, _ = _committer(args, trainer, async_save=False)
        for rollout_id in range(4):
            await committer.after_train(rollout_id)

        assert committed_steps(args.save) == [2, 3]
        for root in (args.save, args.critic_save):
            assert sorted(p.name for p in Path(root).glob("step_*")) == ["step_000000002", "step_000000003"]


class TestUncommittedAttempts:
    async def test_a_lost_save_leaves_nothing_behind_once_the_next_save_commits(self, tmp_path):
        """With retention off (the default) too: each leftover attempt is a whole checkpoint."""
        args = _args(tmp_path, save_interval=5)
        trainer = FakeTrainer()
        committer, _ = _committer(args, trainer, async_save=True)
        await committer.after_train(4)
        lost_attempt = Path(args.save) / "step_000000004" / trainer.attempts[-1]

        trainer.lost = True
        await committer.after_train(5)
        trainer.lost = False
        await committer.after_train(9)

        assert not lost_attempt.parent.exists()

    async def test_old_checkpoints_are_deleted_off_the_training_path(self, tmp_path, monkeypatch):
        release = threading.Event()
        monkeypatch.setattr(checkpoint_retention, "remove_uncommitted_attempts", lambda *_, **__: release.wait())
        args = _args(tmp_path)
        committer, _ = _committer(args, FakeTrainer(), async_save=False)

        await asyncio.wait_for(committer.after_train(0), timeout=10)
        assert committed_steps(args.save) == [0]

        release.set()
        await asyncio.wait_for(committer.after_train(1), timeout=10)
        assert committed_steps(args.save) == [0, 1]


class FakeWeightsExporter:
    """The actor's TrainerController: the weight update writes the export, which keeps writing until told to finish."""

    def __init__(self, *, outcome: str = "saved") -> None:
        self.outcome = outcome
        self.paths: list[str] = []
        self.writing = False

    def write(self, path: str) -> None:
        self.paths.append(path)
        self.writing = True
        (Path(path) / "model-r00000-00000.safetensors").write_bytes(b"shard")

    async def finalize_weights_export(self, wait: bool) -> WeightsExport | None:
        if wait:
            self.writing = False
        if self.writing:
            return WeightsExport(state="writing", files={}, error=None)
        if self.outcome == "lost":
            return None
        if self.outcome == "failed":
            return WeightsExport(state="failed", files={}, error="OSError(28, 'No space left on device')")
        return WeightsExport(state="saved", files={"lm_head.weight": "model-r00000-00000.safetensors"}, error=None)


async def _update_weights(committer: CheckpointCommitter, exporter: FakeWeightsExporter, rollout_id: int) -> None:
    """What the driver does around a weight update."""
    if (export_dir := await committer.engine_weights_export_dir(rollout_id)) is not None:
        exporter.write(export_dir)
    await committer.after_update_weights(rollout_id)


class TestEngineWeightsPart:
    @staticmethod
    def _setup(tmp_path, *, outcome: str = "saved", save_engine_weights_interval: int = 1, **overrides):
        base = tmp_path / "base"
        base.mkdir()
        (base / "config.json").write_text("{}")
        (base / "model.safetensors").write_bytes(b"base weights")
        sglang = SimpleNamespace(actor_value=lambda name: None)
        args = _args(tmp_path, **{"hf_checkpoint": str(base), "sglang": sglang, **overrides})
        exporter = FakeWeightsExporter(outcome=outcome)

        async def save_parts(rollout_id: int, force_sync: bool, save_subdir: str) -> None:
            attempt_dir = Path(args.save) / save_subdir
            attempt_dir.mkdir(parents=True)
            (attempt_dir / "model.distcp").write_bytes(b"trainer")

        committer = _new_committer(
            args,
            save_parts,
            trainers=[FakeTrainer()],
            weights_exporter=exporter,
            save_engine_weights_interval=save_engine_weights_interval,
        )
        return args, committer, exporter

    async def test_the_step_commits_only_after_the_export_finishes(self, tmp_path):
        args, committer, exporter = self._setup(tmp_path)

        await committer.after_train(0)
        assert committed_steps(args.save) == [], "the trainers finished, but the export has not started"
        await _update_weights(committer, exporter, 0)
        assert committed_steps(args.save) == [], "training never waits for the export"

        exporter.writing = False
        await committer.after_train(1)

        manifest = read_manifest(args.save, 0)
        weights_dir = Path(args.save) / "step_000000000" / manifest["attempt"] / "weights"
        assert manifest["parts"] == ["rollout", "actor", "engine_weights"]
        assert exporter.paths == [str(weights_dir)]
        assert sorted(entry["path"] for entry in manifest["files"]["save"]) == [
            "model.distcp",
            "weights/config.json",
            "weights/model-r00000-00000.safetensors",
            "weights/model.safetensors.index.json",
        ]
        index = json.loads((weights_dir / "model.safetensors.index.json").read_text())
        assert index == {
            "metadata": {"total_size": len(b"shard")},
            "weight_map": {"lm_head.weight": "model-r00000-00000.safetensors"},
        }
        assert manifest["model"] == {
            "engine_weights": "saved",
            "error": None,
            "format": "hf",
            "hf_checkpoint": args.hf_checkpoint,
            "weights_dir": "weights",
            "quantization": None,
        }

    def test_the_export_directory_holds_the_config_and_tokenizer_but_not_the_base_weights(self, tmp_path):
        """An engine starts from the directory; the base checkpoint's weights or index would shadow the export."""
        base = tmp_path / "base"
        base.mkdir()
        for name in ("config.json", "tokenizer.json", "model.safetensors", "model.safetensors.index.json"):
            (base / name).write_text("{}")

        prepare_engine_weights_dir(tmp_path / "weights", hf_checkpoint=str(base))

        assert sorted(path.name for path in (tmp_path / "weights").iterdir()) == ["config.json", "tokenizer.json"]

    @pytest.mark.parametrize("outcome", ["failed", "lost"])
    async def test_a_failed_export_commits_the_trainer_parts_without_the_weights(self, tmp_path, caplog, outcome):
        """Losing the whole step to an eval-only artifact would cost the run a resumable checkpoint."""
        args, committer, exporter = self._setup(tmp_path, outcome=outcome)

        await committer.after_train(0)
        await _update_weights(committer, exporter, 0)
        exporter.writing = False
        await committer.after_train(1)

        manifest = read_manifest(args.save, 0)
        assert manifest["parts"] == ["rollout", "actor"]
        assert manifest["model"]["engine_weights"] == "failed" and manifest["model"]["error"]
        assert [entry["path"] for entry in manifest["files"]["save"]] == ["model.distcp"]
        assert not Path(exporter.paths[0]).exists(), "a partial export is never left for an eval service to find"
        assert "engine weights export of rollout 0 failed" in caplog.text

    async def test_a_lost_save_waits_for_its_export_before_the_attempt_can_be_deleted(self, tmp_path):
        """The next commit deletes the lost attempt; the trainers must not still be writing into it."""
        args, committer, exporter = self._setup(tmp_path)
        trainer = committer._trainers[0]
        trainer.writing = True
        await committer.after_train(0)
        await _update_weights(committer, exporter, 0)

        trainer.lost = True
        await committer.after_train(1)

        assert not exporter.writing, "the export was waited for when its step was lost"
        assert committed_steps(args.save) == []

    async def test_a_failed_exports_shards_stay_out_of_the_manifest_even_if_they_cannot_be_deleted(
        self, tmp_path, monkeypatch
    ):
        args, committer, exporter = self._setup(tmp_path, outcome="failed")
        monkeypatch.setattr(engine_weights_export.shutil, "rmtree", lambda *_, **__: None)

        await committer.after_train(0)
        await _update_weights(committer, exporter, 0)
        exporter.writing = False
        await committer.after_train(1)

        assert [entry["path"] for entry in read_manifest(args.save, 0)["files"]["save"]] == ["model.distcp"]

    async def test_the_last_rollout_waits_for_its_export(self, tmp_path):
        args, committer, exporter = self._setup(tmp_path, num_rollout=1)

        await committer.after_train(0)
        assert committed_steps(args.save) == []
        await _update_weights(committer, exporter, 0)

        assert committed_steps(args.save) == [0]
        assert read_manifest(args.save, 0)["model"]["engine_weights"] == "saved"

    async def test_a_save_whose_export_finished_commits_at_the_next_weight_update(self, tmp_path):
        """Waiting for the next after_train would lose the step to a crash in the rollout before it."""
        args, committer, exporter = self._setup(tmp_path)
        await committer.after_train(0)
        await _update_weights(committer, exporter, 0)
        assert committed_steps(args.save) == []

        exporter.writing = False
        await committer.after_update_weights(1)

        assert committed_steps(args.save) == [0]

    async def test_a_step_off_the_export_cadence_commits_without_an_export(self, tmp_path):
        args, committer, exporter = self._setup(tmp_path, save_engine_weights_interval=2)

        await committer.after_train(0)
        await _update_weights(committer, exporter, 0)

        assert committed_steps(args.save) == [0]
        assert read_manifest(args.save, 0)["model"] is None and exporter.paths == []

    async def test_an_export_step_is_never_skipped_behind_a_slow_save(self, tmp_path):
        args, committer, exporter = self._setup(tmp_path, save_engine_weights_interval=2)
        committer._trainers[0].writing = True

        await committer.after_train(0)
        await committer.after_train(1)

        assert committer.skipped_saves == 0 and committed_steps(args.save) == [0]

    async def test_a_sentinel_step_waiting_for_its_export_is_saved_once(self, tmp_path):
        sentinel = tmp_path / "save-now"
        sentinel.touch()
        args, committer, exporter = self._setup(tmp_path, save_interval=None, save_trigger_sentinel=str(sentinel))

        await committer.after_train(0)
        await _update_weights(committer, exporter, 0)
        await committer.after_train(1)

        assert not (Path(args.save) / "step_000000001").exists(), "the sentinel asked for one save"
        assert not committer.save_due(1)
        exporter.writing = False
        await committer.after_train(2)
        assert committed_steps(args.save) == [0] and not sentinel.exists()

    async def test_an_export_that_cannot_start_commits_the_trainer_parts(self, tmp_path, monkeypatch):
        args, committer, exporter = self._setup(tmp_path, num_rollout=1)

        def no_space(weights_dir, *, hf_checkpoint):
            raise OSError(28, "No space left on device")

        monkeypatch.setattr(checkpoint_committer, "prepare_engine_weights_dir", no_space)

        await committer.after_train(0)
        await _update_weights(committer, exporter, 0)

        manifest = read_manifest(args.save, 0)
        assert exporter.paths == [], "the update ran without an export"
        assert manifest["parts"] == ["rollout", "actor"]
        assert manifest["model"]["engine_weights"] == "failed"
        assert "No space left" in manifest["model"]["error"]


def test_the_driver_config_carries_every_argument_the_committer_reads():
    """The driver hands the committer an OrchestratorConfig, not the parsed namespace the fakes here use; a field
    it lacks fails only on a real run."""
    sources = (Path(checkpoint_committer.__file__), Path(checkpoint_uploader.__file__))
    read = {
        name for source in sources for name in re.findall(r"(?<![\w.])(?:args|self\._args)\.(\w+)", source.read_text())
    }
    assert read - set(OrchestratorConfig.model_fields) == set()


class TestUpload:
    def _committer(self, args, store, monkeypatch):
        monkeypatch.setattr(checkpoint_uploader, "open_object_store", lambda uri, retrier: store)
        monkeypatch.setattr(checkpoint_uploader, "Retrier", lambda: store.retrier)

        async def save_parts(rollout_id: int, force_sync: bool, save_subdir: str) -> None:
            attempt_dir = Path(args.save) / save_subdir
            attempt_dir.mkdir(parents=True)
            (attempt_dir / "model.distcp").write_bytes(f"weights {rollout_id}".encode())

        return _new_committer(args, save_parts, trainers=[FakeTrainer()], upload_config=args)

    def _upload_args(self, tmp_path, **overrides):
        return _args(
            tmp_path,
            save_upload_uri="s3://bucket/run",
            save_upload_allow_user_credentials=False,
            **{"save_upload_max_lag_hours": None, "save_upload_drain_timeout_s": 10, **overrides},
        )

    def _fail_cleanup(self, monkeypatch):
        def failing_cleanup(*_, **__):
            raise RuntimeError("cleanup failed")

        monkeypatch.setattr(checkpoint_retention, "remove_uncommitted_attempts", failing_cleanup)

    async def test_a_step_still_uploading_survives_local_retention_and_the_last_rollout_drains(
        self, tmp_path, monkeypatch
    ):
        args = self._upload_args(tmp_path, num_rollout=3, keep_recent_checkpoints=1, keep_checkpoint_every=100)
        store = BlockingStore(blocked_steps={0})
        committer = self._committer(args, store, monkeypatch)

        await committer.after_train(0)
        await asyncio.to_thread(store.started.wait, 10)
        await committer.after_train(1)
        await committer._wait_for_cleanup()
        assert committed_steps(args.save) == [0, 1]

        store.release.set()
        await committer.after_train(2)

        assert list_remote_steps(store).committed == [2]

    async def test_uploads_lagging_too_long_stop_the_run_after_the_commit(self, tmp_path, monkeypatch):
        args = self._upload_args(tmp_path, num_rollout=10, save_upload_max_lag_hours=1e-9)
        store = BlockingStore(blocked_steps={0})
        committer = self._committer(args, store, monkeypatch)

        with pytest.raises(UploadStoppedRunError):
            await committer.after_train(0)

        assert committed_steps(args.save) == [0]
        store.release.set()

    async def test_a_last_step_that_cannot_upload_in_time_fails_the_run(self, tmp_path, monkeypatch):
        args = self._upload_args(tmp_path, num_rollout=1, save_upload_drain_timeout_s=0.1)
        store = BlockingStore(blocked_steps={0})
        committer = self._committer(args, store, monkeypatch)

        with pytest.raises(UploadDrainError):
            await committer.after_train(0)

        assert committed_steps(args.save) == [0]
        store.release.set()

    async def test_a_run_that_trains_nothing_still_uploads_its_outbox_on_exit(self, tmp_path, monkeypatch):
        args = self._upload_args(tmp_path, num_rollout=1, start_rollout_id=1)
        commit_local_step(Path(args.save), 0)
        store = FakeObjectStore()
        committer = self._committer(args, store, monkeypatch)

        await committer.close(succeeded=True)

        assert list_remote_steps(store).committed == [0]

    async def test_an_error_exit_stops_uploads_instead_of_draining(self, tmp_path, monkeypatch, caplog):
        args = self._upload_args(tmp_path, num_rollout=10)
        store = BlockingStore(blocked_steps={0})
        committer = self._committer(args, store, monkeypatch)
        await committer.after_train(0)
        await asyncio.to_thread(store.started.wait, 10)

        await committer.close(succeeded=False)

        assert store.uploads_stopped
        assert "steps [0] are committed but not uploaded" in caplog.text
        store.release.set()

    async def test_the_last_step_is_uploaded_even_when_its_cleanup_fails(self, tmp_path, monkeypatch):
        args = self._upload_args(tmp_path, num_rollout=1)
        self._fail_cleanup(monkeypatch)
        store = FakeObjectStore()
        committer = self._committer(args, store, monkeypatch)

        with pytest.raises(RuntimeError, match="cleanup failed"):
            await committer.after_train(0)

        assert list_remote_steps(store).committed == [0]

    async def test_a_lost_last_save_still_drains_uploads_after_an_earlier_cleanup_failed(self, tmp_path, monkeypatch):
        args = self._upload_args(tmp_path, num_rollout=2)
        self._fail_cleanup(monkeypatch)
        store = FakeObjectStore()
        committer = self._committer(args, store, monkeypatch)
        await committer.after_train(0)
        committer._trainers[0].lost = True

        with pytest.raises(RuntimeError, match="last rollout 1 was lost") as raised:
            await committer.after_train(1)

        assert "cleanup failed" in str(raised.value.__cause__)
        assert list_remote_steps(store).committed == [0]

    def test_a_failed_preflight_stops_the_run_before_training(self, tmp_path, monkeypatch):
        store = FakeObjectStore()
        store.user_credentials = True

        with pytest.raises(PreflightError, match="user credentials"):
            self._committer(self._upload_args(tmp_path), store, monkeypatch)
