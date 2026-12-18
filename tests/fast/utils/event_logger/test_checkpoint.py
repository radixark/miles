"""Tests for miles.utils.audit_utils.event_logger.checkpoint."""

from argparse import Namespace
from pathlib import Path

import pytest

from tests.fast.fixtures.megatron_config_fixtures import encode_megatron_config

from miles.backends.megatron_utils.megatron_config import resolve_megatron_config
from miles.ray.rollout.rollout_executor import compute_rollout_checkpoint_dir
from miles.utils.audit_utils.event_logger import checkpoint as event_logger_checkpoint


def _args(
    *,
    event_dir: Path | None,
    save: Path | None = None,
    load: Path | None = None,
    requested_load: Path | None = None,
    megatron_config: str | None = None,
    finetune: bool = False,
) -> Namespace:
    args = Namespace(
        save_debug_event_data=str(event_dir) if event_dir else None,
        save=str(save) if save else None,
        load=str(load) if load else None,
        requested_load=str(one) if (one := requested_load or load) else None,
        resolved_adapter_step=None,
        lora_adapter_path=None,
        debug_disable_optimizer=False,
        megatron_config=megatron_config,
        train_backend="megatron",
        enable_sample_ownership_checker=True,
        use_critic=False,
    )
    args.raw_megatron = resolve_megatron_config(args, base_args={"finetune": finetune})
    return args


def _snapshot(args: Namespace, *, ckpt: Path, iteration: int) -> None:
    directory = compute_rollout_checkpoint_dir(ckpt, rollout_id=iteration) / event_logger_checkpoint.SNAPSHOT_DIRNAME
    event_logger_checkpoint.snapshot(args, directory=directory)


def _write_tracker(ckpt: Path, content: str) -> None:
    ckpt.mkdir(parents=True, exist_ok=True)
    (ckpt / "latest_checkpointed_iteration.txt").write_text(content)


class TestSnapshotRestoreRoundtrip:
    def test_restore_replaces_live_dir_with_snapshot(self, tmp_path: Path) -> None:
        """A resumed run sees exactly the snapshotted events, not the live dir's leftovers."""
        ckpt = tmp_path / "ckpt"
        events = tmp_path / "events"
        events.mkdir()
        (events / "main.jsonl").write_text("committed\n")
        _snapshot(_args(event_dir=events, save=ckpt), ckpt=ckpt, iteration=3)

        # Events written after the save (would be re-executed by the resumed run).
        (events / "main.jsonl").write_text("committed\nrewound-future\n")
        (events / "straggler.jsonl").write_text("late\n")
        _write_tracker(ckpt, "3")
        event_logger_checkpoint.restore(_args(event_dir=events, load=ckpt))

        assert (events / "main.jsonl").read_text() == "committed\n"
        assert not (events / "straggler.jsonl").exists()

    @pytest.mark.parametrize("has_events,weights_only", [(True, False), (False, False), (True, True)])
    @pytest.mark.parametrize("finetune", [False, True])
    def test_service_adapter_owns_the_event_history_even_when_the_base_has_a_tracker(
        self, tmp_path: Path, has_events: bool, weights_only: bool, finetune: bool
    ) -> None:
        base, attempt, events = tmp_path / "base", tmp_path / "attempt", tmp_path / "events"
        args = _args(event_dir=events, load=base, finetune=finetune)
        _write_tracker(base, "9")
        events.mkdir()
        (events / "main.jsonl").write_text("base")
        _snapshot(args, ckpt=base, iteration=9)
        args.lora_adapter_path = str(attempt / "iter_0000000/adapter")
        args.resolved_adapter_step = 0
        args.debug_disable_optimizer = weights_only
        if has_events:
            (events / "main.jsonl").write_text("adapter")
            _snapshot(args, ckpt=attempt, iteration=0)
        (events / "main.jsonl").write_text("stale")

        event_logger_checkpoint.restore(args)

        if has_events and not weights_only:
            assert (events / "main.jsonl").read_text() == "adapter"
        else:
            _assert_moved_aside(tmp_path, events, stale="stale")

    def test_a_named_trainer_restores_from_the_tracker_in_its_own_namespace(self, tmp_path: Path) -> None:
        """Such a run writes every trainer's checkpoints, tracker included, under `<save>/trainers/<trainer_id>/`."""
        ckpt = tmp_path / "ckpt"
        events = tmp_path / "events"
        events.mkdir()
        (events / "main.jsonl").write_text("committed\n")
        config = encode_megatron_config("policy")
        _snapshot(_args(event_dir=events, save=ckpt, megatron_config=config), ckpt=ckpt, iteration=3)

        (events / "main.jsonl").write_text("committed\nrewound-future\n")
        _write_tracker(ckpt / "trainers" / "policy-actor", "3")
        event_logger_checkpoint.restore(_args(event_dir=events, load=ckpt, megatron_config=config))

        assert (events / "main.jsonl").read_text() == "committed\n"

    def test_snapshot_writes_into_the_directory_it_is_given(self, tmp_path: Path) -> None:
        """The save publishes one directory per rollout, so the event copy has to land inside that directory."""
        directory = tmp_path / "published" / "debug_events"
        events = tmp_path / "events"
        events.mkdir()
        (events / "main.jsonl").write_text("v1\n")

        event_logger_checkpoint.snapshot(_args(event_dir=events), directory=directory)

        assert (directory / "main.jsonl").read_text() == "v1\n"

    def test_snapshot_refuses_a_missing_event_directory(self, tmp_path: Path) -> None:
        """A checkpoint that quietly skipped the log would claim an accounting history it does not hold."""
        directory = tmp_path / "published" / "debug_events"

        with pytest.raises(AssertionError, match="absent-events"):
            event_logger_checkpoint.snapshot(_args(event_dir=tmp_path / "absent-events"), directory=directory)


def _assert_moved_aside(tmp_path: Path, events: Path, *, stale: str) -> None:
    [trash] = list(tmp_path.glob(".trash_*"))
    assert (trash / "main.jsonl").read_text() == stale
    assert not events.exists()


class TestEveryRunStartsFromACleanEventDir:
    @pytest.mark.parametrize("base_finetune,override_finetune", [(True, None), (False, True), (True, False)])
    def test_restore_uses_leader_finetune_override(
        self, tmp_path: Path, base_finetune: bool, override_finetune: bool | None
    ) -> None:
        """Leader backend settings decide whether checkpoint events belong to this run."""
        ckpt = tmp_path / "ckpt"
        events = tmp_path / "events"
        events.mkdir()
        (events / "main.jsonl").write_text("checkpoint\n")
        args = _args(event_dir=events, load=ckpt, finetune=base_finetune)
        if override_finetune is not None:
            args.raw_megatron.trainers[0].overrides["finetune"] = override_finetune
        _snapshot(args, ckpt=ckpt, iteration=3)
        _write_tracker(ckpt, "3")
        (events / "main.jsonl").write_text("stale\n")

        event_logger_checkpoint.restore(args)

        if override_finetune is False:
            assert (events / "main.jsonl").read_text() == "checkpoint\n"
        else:
            _assert_moved_aside(tmp_path, events, stale="stale\n")

    def test_restore_moves_a_stale_dir_aside_when_not_resuming(self, tmp_path: Path) -> None:
        """A fresh --save run reusing a previous run's save dir must not append to its event log."""
        events = tmp_path / "events"
        events.mkdir()
        (events / "main.jsonl").write_text("previous run\n")

        event_logger_checkpoint.restore(_args(event_dir=events))

        _assert_moved_aside(tmp_path, events, stale="previous run\n")

    def test_restore_moves_a_stale_dir_aside_when_the_checkpoint_has_no_snapshot(self, tmp_path: Path) -> None:
        """Checkpoints predating event snapshots still may not leave the previous run's events behind."""
        ckpt = tmp_path / "ckpt"
        _write_tracker(ckpt, "2")
        events = tmp_path / "events"
        events.mkdir()
        (events / "main.jsonl").write_text("previous run\n")

        event_logger_checkpoint.restore(_args(event_dir=events, load=ckpt))

        _assert_moved_aside(tmp_path, events, stale="previous run\n")

    def test_restore_does_not_import_a_reference_checkpoint_a_fresh_run_fell_back_to(self, tmp_path: Path) -> None:
        """A run whose --load holds nothing resumable must not import the reference events."""
        ref = tmp_path / "ref"
        events = tmp_path / "events"
        events.mkdir()
        (events / "main.jsonl").write_text("reference\n")
        _snapshot(_args(event_dir=events, save=ref), ckpt=ref, iteration=7)
        _write_tracker(ref, "7")

        event_logger_checkpoint.restore(_args(event_dir=events, load=ref, requested_load=tmp_path / "run"))

        _assert_moved_aside(tmp_path, events, stale="reference\n")

    def test_restore_moves_a_stale_dir_aside_for_a_release_tracker(self, tmp_path: Path) -> None:
        """A non-numeric tracker (e.g. 'release') is not a resumable iteration."""
        ckpt = tmp_path / "ckpt"
        _write_tracker(ckpt, "release")
        events = tmp_path / "events"
        events.mkdir()
        (events / "main.jsonl").write_text("previous run\n")

        event_logger_checkpoint.restore(_args(event_dir=events, load=ckpt))

        _assert_moved_aside(tmp_path, events, stale="previous run\n")

    def test_restore_of_a_named_trainer_ignores_a_tracker_left_at_the_root(self, tmp_path: Path) -> None:
        """The cursor such a run rewinds to is its own, so a root tracker is some other layout's."""
        ckpt = tmp_path / "ckpt"
        _write_tracker(ckpt, "3")
        events = tmp_path / "events"
        events.mkdir()
        (events / "main.jsonl").write_text("previous run\n")
        (ckpt / "rollout" / "3" / "debug_events").mkdir(parents=True)

        event_logger_checkpoint.restore(
            _args(event_dir=events, load=ckpt, megatron_config=encode_megatron_config("policy"))
        )

        _assert_moved_aside(tmp_path, events, stale="previous run\n")

    def test_restore_leaves_a_first_run_with_no_event_dir_alone(self, tmp_path: Path) -> None:
        """Nothing to move aside and no snapshot means the logger creates the directory itself."""
        events = tmp_path / "events"

        event_logger_checkpoint.restore(_args(event_dir=events))

        assert list(tmp_path.glob(".trash_*")) == []
        assert not events.exists()


class TestNoOpCases:
    def test_snapshot_skips_when_events_are_disabled(self, tmp_path: Path) -> None:
        """Without --save-debug-event-data there is no log to copy."""
        directory = tmp_path / "published" / "debug_events"

        event_logger_checkpoint.snapshot(_args(event_dir=None), directory=directory)

        assert not directory.exists()

    def test_restore_skips_when_events_are_disabled(self, tmp_path: Path) -> None:
        """Without --save-debug-event-data there is no directory this run owns."""
        event_logger_checkpoint.restore(_args(event_dir=None))

        assert list(tmp_path.iterdir()) == []


class TestDiscardEventLog:
    def test_moves_the_log_aside_and_leaves_an_empty_directory(self, tmp_path: Path) -> None:
        """The live loggers reopen this path on every write, so a directory that vanished crashes them."""
        events = tmp_path / "events"
        events.mkdir()
        (events / "main.jsonl").write_text("from the run being taken over\n")

        event_logger_checkpoint.discard(_args(event_dir=events))

        [trash] = list(tmp_path.glob(".trash_*"))
        assert (trash / "main.jsonl").read_text() == "from the run being taken over\n"
        assert events.is_dir() and list(events.iterdir()) == []

    def test_leaves_an_empty_directory_alone(self, tmp_path: Path) -> None:
        """A take-over of a run that logged nothing has nothing to throw away, and leaves no empty trash."""
        events = tmp_path / "events"
        events.mkdir()

        event_logger_checkpoint.discard(_args(event_dir=events))

        assert list(tmp_path.glob(".trash_*")) == []
        assert events.is_dir()

    def test_leaves_a_missing_directory_alone(self, tmp_path: Path) -> None:
        """The run may be taken over before it opened its log at all."""
        events = tmp_path / "events"

        event_logger_checkpoint.discard(_args(event_dir=events))

        assert list(tmp_path.glob(".trash_*")) == []
        assert not events.exists()

    def test_refuses_a_live_symlink(self, tmp_path: Path) -> None:
        """Moving the link aside would leave the loggers writing into a directory nobody reads."""
        target = tmp_path / "elsewhere"
        target.mkdir()
        (target / "main.jsonl").write_text("not this run's to move\n")
        events = tmp_path / "events"
        events.symlink_to(target)

        with pytest.raises(AssertionError, match="is a symlink"):
            event_logger_checkpoint.discard(_args(event_dir=events))

        assert events.is_symlink()
        assert (target / "main.jsonl").read_text() == "not this run's to move\n"

    def test_refuses_a_dangling_symlink(self, tmp_path: Path) -> None:
        """A dangling link is not a directory, so the emptiness check alone would pass it silently."""
        events = tmp_path / "events"
        events.symlink_to(tmp_path / "gone")

        with pytest.raises(AssertionError, match="is a symlink"):
            event_logger_checkpoint.discard(_args(event_dir=events))

        assert events.is_symlink()

    def test_leaves_a_run_that_logs_nowhere_alone(self, tmp_path: Path) -> None:
        """Without --save-debug-event-data there is no log to move, and nothing may be created."""
        event_logger_checkpoint.discard(_args(event_dir=None))

        assert list(tmp_path.iterdir()) == []
