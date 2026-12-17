import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from tests.fast.fixtures.args_fixtures import parse_fsdp_test_config, parse_megatron_test_config

from miles.backends.training_utils.weight_update.weights_export import WeightsExport
from miles.ray import checkpointer as checkpointer_module
from miles.ray.checkpointer import SAVE_OWNER_FILE, CheckpointerContext, PeriodicCheckpointer, create_checkpointer
from miles.utils.args.checkpointer_args import prepare_checkpointer_args
from miles.utils.args.component_orchestrator import LoadRequest
from miles.utils.args.custom_function import CustomFunctionConfig
from miles.utils.args.runtime import OrchestratorConfig
from miles.utils.function_registry import function_registry
from miles.utils.orchestration_utils import _resolve_load_again


def _args(tmp_path, **overrides) -> SimpleNamespace:
    defaults = dict(
        save=str(tmp_path),
        save_interval=2,
        num_rollout=6,
        save_trigger_sentinel=None,
        keep_recent_checkpoints=None,
        keep_checkpoint_every=None,
        start_rollout_id=0,
        debug_exit_after_rollout=None,
        save_engine_weights_interval=None,
        hf_checkpoint=None,
    )
    return SimpleNamespace(**{**defaults, **overrides})


class _FakeTrainer:
    def __init__(self) -> None:
        self.finalize_calls: list[bool] = []

    async def finalize_save(self, wait: bool = False) -> str:
        self.finalize_calls.append(wait)
        return "finished"


def _checkpointer(args, trainers=()) -> tuple[PeriodicCheckpointer, list]:
    saves = []

    async def save_parts(rollout_id: int, force_sync: bool, save_subdir: str | None) -> None:
        saves.append((rollout_id, force_sync, save_subdir))

    checkpointer = PeriodicCheckpointer(
        args, save_parts=save_parts, num_rollout_per_epoch=None, trainers=trainers, weights_exporter=None
    )
    return checkpointer, saves


class TestPeriodicCheckpointer:
    async def test_saves_in_place_on_the_save_interval_and_synchronously_at_the_last_rollout(self, tmp_path):
        checkpointer, saves = _checkpointer(_args(tmp_path))

        for rollout_id in range(6):
            assert checkpointer.save_due(rollout_id) == (rollout_id in (1, 3, 5))
            assert checkpointer.scheduled_save_due(rollout_id) == (rollout_id in (1, 3, 5))
            await checkpointer.after_train(rollout_id)

        assert saves == [(1, False, None), (3, False, None), (5, True, None)]

    async def test_a_sentinel_forces_a_synchronous_pinned_save_and_is_removed_after_it(self, tmp_path, monkeypatch):
        sentinel = tmp_path / "save_now"
        sentinel.touch()
        args = _args(tmp_path, save_trigger_sentinel=str(sentinel), keep_recent_checkpoints=1, keep_checkpoint_every=2)
        prunes = []
        monkeypatch.setattr(
            checkpointer_module.checkpoint_decay, "prune_checkpoints", lambda *a, **k: prunes.append(k)
        )
        checkpointer, saves = _checkpointer(args)

        # the sentinel is unplanned: due, but not scheduled, so the loop does not hold back the prefetch for it
        assert checkpointer.save_due(0) and not checkpointer.scheduled_save_due(0)
        await checkpointer.after_train(0)

        assert saves == [(0, True, None)]
        assert prunes == [dict(saved_step=0, keep_recent=1, keep_every=2, pin_saved=True)]
        assert not sentinel.exists()

    async def test_a_failed_save_keeps_the_sentinel_pending(self, tmp_path):
        sentinel = tmp_path / "save_now"
        sentinel.touch()

        async def failing_save(rollout_id: int, force_sync: bool, save_subdir: str | None) -> None:
            raise OSError("disk full")

        checkpointer = PeriodicCheckpointer(
            _args(tmp_path, save_trigger_sentinel=str(sentinel)),
            save_parts=failing_save,
            num_rollout_per_epoch=None,
            trainers=[],
            weights_exporter=None,
        )

        with pytest.raises(OSError, match="disk full"):
            await checkpointer.after_train(0)
        assert sentinel.exists()

    async def test_a_sentinel_removed_during_the_save_does_not_fail_the_saved_rollout(self, tmp_path):
        """A save takes minutes, in which an operator or a second run watching the path may remove the sentinel."""
        sentinel = tmp_path / "save_now"
        sentinel.touch()
        saves = []

        async def save_parts(rollout_id: int, force_sync: bool, save_subdir: str | None) -> None:
            sentinel.unlink()
            saves.append((rollout_id, force_sync, save_subdir))

        checkpointer = PeriodicCheckpointer(
            _args(tmp_path, save_trigger_sentinel=str(sentinel)),
            save_parts=save_parts,
            num_rollout_per_epoch=None,
            trainers=[],
            weights_exporter=None,
        )

        await checkpointer.after_train(0)

        assert saves == [(0, True, None)]
        assert not sentinel.exists()

    async def test_a_sentinel_that_appears_after_save_due_waits_for_the_next_rollout(self, tmp_path):
        """train_async settles the prefetch only when save_due says so; a save it did not settle for loses prompts."""
        sentinel = tmp_path / "save_now"
        checkpointer, saves = _checkpointer(_args(tmp_path, save_trigger_sentinel=str(sentinel)))

        assert not checkpointer.save_due(0)
        sentinel.touch()
        await checkpointer.after_train(0)
        assert saves == []

        assert checkpointer.save_due(1)
        await checkpointer.after_train(1)
        assert saves == [(1, True, None)]

    async def test_a_debug_exit_on_the_save_cadence_saves_synchronously(self, tmp_path):
        checkpointer, saves = _checkpointer(_args(tmp_path, debug_exit_after_rollout=2))

        for rollout_id in range(2):
            await checkpointer.after_train(rollout_id)

        assert saves == [(1, True, None)]

    async def test_a_debug_exit_off_the_save_cadence_publishes_the_save_still_being_written(self, tmp_path):
        trainers = [_FakeTrainer(), _FakeTrainer()]
        checkpointer, saves = _checkpointer(_args(tmp_path, debug_exit_after_rollout=3), trainers)

        for rollout_id in range(3):
            await checkpointer.after_train(rollout_id)

        assert saves == [(1, False, None)]
        assert [trainer.finalize_calls for trainer in trainers] == [[True], [True]]


class _FakeWeightsExporter:
    """Writes one shard into the export directory and reports it, writing until ``writing`` is cleared."""

    def __init__(self, *, outcome: str = "saved") -> None:
        self.outcome = outcome
        self.writing = True
        self.waits: list[bool] = []

    def write(self, export_dir: str) -> None:
        (Path(export_dir) / "model-r00000-00000.safetensors").write_bytes(b"shard")
        self.writing = True

    async def finalize_weights_export(self, wait: bool = False) -> WeightsExport:
        self.waits.append(wait)
        if wait:
            self.writing = False
        if self.writing:
            return WeightsExport(state="writing", files={}, error=None)
        if self.outcome == "failed":
            return WeightsExport(state="failed", files={}, error="OSError(28, 'No space left on device')")
        return WeightsExport(state="saved", files={"lm_head.weight": "model-r00000-00000.safetensors"}, error=None)


class TestEngineWeightsExport:
    @staticmethod
    def _setup(tmp_path, *, outcome: str = "saved"):
        base = tmp_path / "base"
        base.mkdir()
        (base / "config.json").write_text("{}")
        (base / "model.safetensors").write_bytes(b"base weights")
        args = _args(tmp_path / "save", save_engine_weights_interval=2, hf_checkpoint=str(base))
        exporter = _FakeWeightsExporter(outcome=outcome)

        async def save_parts(rollout_id: int, force_sync: bool, save_subdir: str | None) -> None:
            pass

        checkpointer = PeriodicCheckpointer(
            args, save_parts=save_parts, num_rollout_per_epoch=None, trainers=[], weights_exporter=exporter
        )
        return args, checkpointer, exporter

    @staticmethod
    async def _update(checkpointer, exporter, rollout_id: int) -> str | None:
        """What the driver does around a weight update."""
        if (export_dir := await checkpointer.engine_weights_export_dir(rollout_id)) is not None:
            exporter.write(export_dir)
        await checkpointer.after_update_weights(rollout_id)
        return export_dir

    async def test_an_export_lands_next_to_its_checkpoint_and_is_marked_complete_once_written(self, tmp_path):
        args, checkpointer, exporter = self._setup(tmp_path)

        assert [checkpointer.exports_engine_weights(rollout_id) for rollout_id in range(6)] == [
            False,
            True,
            False,
            True,
            False,
            True,
        ]
        export_dir = Path(await self._update(checkpointer, exporter, 1))
        assert export_dir == Path(args.save) / "iter_0000001" / "weights"
        assert (export_dir / "config.json").is_file() and not (export_dir / "model.safetensors").exists()
        assert not (export_dir / ".complete").exists(), "training never waits for the export"

        exporter.writing = False
        await checkpointer.after_train(2)

        assert (export_dir / ".complete").is_file()
        index = json.loads((export_dir / "model.safetensors.index.json").read_text())
        assert index["weight_map"] == {"lm_head.weight": "model-r00000-00000.safetensors"}

    async def test_the_last_rollout_waits_for_its_export(self, tmp_path):
        _, checkpointer, exporter = self._setup(tmp_path)

        export_dir = Path(await self._update(checkpointer, exporter, 5))

        assert exporter.waits == [True] and (export_dir / ".complete").is_file()

    async def test_a_failed_export_is_removed_and_never_raised(self, tmp_path, caplog):
        """The export is an artifact next to the checkpoint; losing it must not stop training."""
        _, checkpointer, exporter = self._setup(tmp_path, outcome="failed")

        export_dir = Path(await self._update(checkpointer, exporter, 1))
        await checkpointer.close(succeeded=True)

        assert not export_dir.exists()
        assert "engine weights export into" in caplog.text

    async def test_pruning_waits_for_the_export_still_writing_into_an_older_step(self, tmp_path, monkeypatch):
        """With --keep-recent-checkpoints 1 saving a step prunes the one before, which an export may still fill."""
        args, checkpointer, exporter = self._setup(tmp_path)
        args.keep_recent_checkpoints = 1
        writing_at_prune = []
        monkeypatch.setattr(
            checkpointer_module.checkpoint_decay,
            "prune_checkpoints",
            lambda *a, **k: writing_at_prune.append(exporter.writing),
        )
        await self._update(checkpointer, exporter, 1)

        await checkpointer.after_train(3)

        assert writing_at_prune == [False]

    async def test_an_export_that_cannot_start_is_skipped_and_never_raised(self, tmp_path, monkeypatch, caplog):
        args, checkpointer, exporter = self._setup(tmp_path)

        def no_space(weights_dir, *, hf_checkpoint):
            weights_dir.mkdir(parents=True)
            raise OSError(28, "No space left on device")

        monkeypatch.setattr(checkpointer_module, "prepare_engine_weights_dir", no_space)

        assert await self._update(checkpointer, exporter, 1) is None
        assert not (Path(args.save) / "iter_0000001" / "weights").exists()
        assert "could not start" in caplog.text

    async def test_a_step_exported_again_replaces_the_old_export(self, tmp_path):
        """A rollback saves the step again, so its old export no longer matches the checkpoint."""
        _, checkpointer, exporter = self._setup(tmp_path)
        export_dir = Path(await self._update(checkpointer, exporter, 5))
        (export_dir / "stale.safetensors").write_bytes(b"old")

        await self._update(checkpointer, exporter, 5)

        assert not (export_dir / "stale.safetensors").exists() and (export_dir / ".complete").is_file()


def test_without_an_installed_checkpointer_the_save_is_periodic(tmp_path):
    assert isinstance(
        create_checkpointer(_args(tmp_path, custom_checkpointer_path=None), _context()), PeriodicCheckpointer
    )


def test_the_finalize_timeout_is_a_registered_argument():
    """TrainerController.finalize_save reads it on every poll of an installed checkpointer."""
    assert parse_fsdp_test_config("--save-finalize-timeout-s", "5").save_finalize_timeout_s == 5.0


_FACTORY_PATH = "tests.fast.ray.resuming_checkpointer"


def _resuming_factory(resume_dir: list[str]):
    """A factory whose resolve_load points --load at whatever ``resume_dir`` holds when it is asked."""

    def factory(args, context):
        return "installed checkpointer"

    def resolve_load(request: LoadRequest) -> LoadRequest:
        return request.model_copy(update={"load": resume_dir[0], "ckpt_step": 7})

    factory.resolve_load = resolve_load
    return factory


def _validation_args(tmp_path, **overrides) -> SimpleNamespace:
    defaults = {
        "save": str(tmp_path),
        "load": str(tmp_path),
        "critic_load": None,
        "custom_checkpointer_path": None,
        "cluster_backend": "ray",
        "train_backend": "megatron",
        "advantage_estimator": "grpo",
        "megatron_config": None,
    }
    return SimpleNamespace(**defaults | overrides)


class TestPrepareCheckpointerArgs:
    def test_the_installed_factory_validates_and_resolves_the_load_keeping_the_request(self, tmp_path):
        factory = _resuming_factory([str(tmp_path / "step_7")])
        factory.prepare_args = lambda args: setattr(args, "prepared", True)
        args = _validation_args(tmp_path, custom_checkpointer_path=_FACTORY_PATH)

        with function_registry.temporary(_FACTORY_PATH, factory):
            prepare_checkpointer_args(args)

        assert args.prepared
        assert (args.load, args.ckpt_step) == (str(tmp_path / "step_7"), 7)
        assert args.load_request == LoadRequest(load=str(tmp_path), critic_load=None, ckpt_step=None)

    def test_without_an_installed_checkpointer_or_a_load_nothing_is_resolved(self, tmp_path):
        args = _validation_args(tmp_path)
        prepare_checkpointer_args(args)
        assert args.load == str(tmp_path) and "load_request" not in vars(args)

        args = _validation_args(tmp_path, load=None, custom_checkpointer_path=_FACTORY_PATH)
        with function_registry.temporary(_FACTORY_PATH, _resuming_factory([str(tmp_path / "step_7")])):
            prepare_checkpointer_args(args)
        assert args.load is None and "load_request" not in vars(args)

    @pytest.mark.parametrize(
        "overrides",
        [{"train_backend": "fsdp"}, {"advantage_estimator": "ppo"}, {"megatron_config": "trainers.yaml"}],
    )
    def test_a_kubernetes_run_whose_restart_cannot_reach_the_resolved_load_is_refused(self, tmp_path, overrides):
        """These trainers read the load the launcher wrote, so a hot restart would resume the launch-time step."""
        args = _validation_args(tmp_path, custom_checkpointer_path=_FACTORY_PATH, cluster_backend="kubernetes")

        with function_registry.temporary(_FACTORY_PATH, _resuming_factory([str(tmp_path / "step_7")])):
            with pytest.raises(ValueError, match="a restart would resume the step chosen at launch"):
                prepare_checkpointer_args(SimpleNamespace(**vars(args) | overrides))


def _context() -> CheckpointerContext:
    async def save_parts(rollout_id: int, force_sync: bool, save_subdir: str | None) -> None:
        pass

    return CheckpointerContext(
        save_parts=save_parts,
        num_rollout_per_epoch=None,
        trainers=[],
        weights_exporter=None,
        trainers_stay_awake_after_save=True,
    )


class TestSaveOwner:
    @pytest.mark.parametrize("checkpointer", [None, "tests.fast.ray.other_checkpointer"])
    def test_a_save_dir_another_checkpointer_owns_is_refused(self, tmp_path, checkpointer):
        """Saving in place there would write through the owner's layout into checkpoints it already committed."""
        (tmp_path / SAVE_OWNER_FILE).write_text(_FACTORY_PATH)

        with pytest.raises(ValueError, match=f"saved by --custom-checkpointer-path {_FACTORY_PATH}"):
            create_checkpointer(_args(tmp_path, custom_checkpointer_path=checkpointer), _context())

    def test_the_owner_saves_there_again_from_the_driver_config(self, tmp_path):
        """The driver holds the path as a resolved CustomFunctionConfig, not the string the owner file records."""
        (tmp_path / SAVE_OWNER_FILE).write_text(_FACTORY_PATH)
        installed = CustomFunctionConfig(path=_FACTORY_PATH)

        with function_registry.temporary(_FACTORY_PATH, _resuming_factory([str(tmp_path)])):
            checkpointer = create_checkpointer(_args(tmp_path, custom_checkpointer_path=installed), _context())

        assert checkpointer == "installed checkpointer"


def test_a_kubernetes_restart_resolves_the_megatron_load_again(tmp_path):
    """The payload froze --load at launch; a hot restart must resume what the run saved since."""
    resume_dir = [str(tmp_path / "step_3")]
    flags = ("--load", str(tmp_path), "--save", str(tmp_path), "--save-interval", "1")
    flags += ("--cluster-backend", "kubernetes", "--custom-checkpointer-path", _FACTORY_PATH)
    with function_registry.temporary(_FACTORY_PATH, _resuming_factory(resume_dir)):
        payload = OrchestratorConfig.slice_from(parse_megatron_test_config(*flags)).model_dump_json()
        resume_dir[0] = str(tmp_path / "step_9")

        restarted = _resolve_load_again(OrchestratorConfig.model_validate_json(payload))

    expected = str(tmp_path / "step_9")
    assert (restarted.load, restarted.requested_load, restarted.ckpt_step) == (expected, expected, 7)
    assert restarted.raw_megatron.base_args["load"] == expected
