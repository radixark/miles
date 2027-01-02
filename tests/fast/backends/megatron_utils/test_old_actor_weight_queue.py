import logging
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from tests.fast.backends.megatron_utils.test_actor import (
    _FakeWeightUpdater,
    _make_updating_actor,
    _update,
    actor_module,
)

from miles.backends.training_utils.model_companion import ModelCompanion
from miles.utils.tensor_backper import TensorBackuper
from miles.utils.types import WeightVersionSpan, WeightVersionsPerCall

__all__ = ["actor_module"]


def _rollout_data_for_versions(*versions: int) -> dict:
    return {
        "weight_versions": [
            [
                WeightVersionsPerCall(
                    spans=[WeightVersionSpan(version=str(version), abs_start=0, abs_end=2)],
                    output_start=0,
                ).to_dict()
            ]
            for version in versions
        ]
    }


class TestOldActorWeightQueue:
    @pytest.mark.parametrize(
        "keep_old,interval,old_value,rollout_value", [(False, 1, 1.0, 2.0), (True, 1, 2.0, 3.0), (True, 2, 2.0, 3.0)]
    )
    def test_weight_publication_rotates_real_tensor_snapshots_only_when_requested(
        self,
        actor_module: ModuleType,
        monkeypatch: pytest.MonkeyPatch,
        keep_old: bool,
        interval: int,
        old_value: float,
        rollout_value: float,
    ) -> None:
        """Old-actor retention rotates rollout_actor -> old_actor and actor -> rollout_actor for every interval."""
        monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
        tensor = torch.tensor([1.0])
        backups = TensorBackuper.create(source_getter=lambda: [("weight", tensor)])
        backups.backup("old_actor")
        tensor.fill_(2.0)
        backups.backup("rollout_actor")
        tensor.fill_(3.0)
        updater = _FakeWeightUpdater()
        actor = _make_updating_actor(actor_module=actor_module, monkeypatch=monkeypatch, updater=updater)
        actor.args.keep_old_actor = keep_old
        actor.args.update_weights_interval = interval
        actor.weights_backuper = backups

        output = _update(train_actor=actor, rollout_id=3)

        assert backups.get("old_actor")["weight"].item() == old_value
        assert backups.get("rollout_actor")["weight"].item() == rollout_value
        assert tensor.item() == 3.0
        assert updater.weight_versions == [7]
        assert output.weight_version == 7

    @pytest.mark.parametrize("interval", [1, 2, 3])
    def test_async_rollout_schedule_scores_with_generating_weights_for_every_interval(
        self,
        actor_module: ModuleType,
        monkeypatch: pytest.MonkeyPatch,
        interval: int,
    ) -> None:
        """In train_async order, every step selects the retained slot matching the batch's generating weights."""
        monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
        weight = torch.tensor([0.0])
        backups = TensorBackuper.create(source_getter=lambda: [("weight", weight)])
        backups.backup("actor")
        backups.backup("old_actor")
        backups.backup("rollout_actor")
        actor = _make_updating_actor(actor_module=actor_module, monkeypatch=monkeypatch, updater=_FakeWeightUpdater())
        actor.args.keep_old_actor = True
        actor.args.update_weights_interval = interval
        actor.weights_backuper = backups
        actor._get_actor_weight_version = lambda: int(weight.item())

        _update(train_actor=actor, rollout_id=None)
        engine_version = int(weight.item())
        generated_by = {0: engine_version}
        observed = []
        for rollout_id in range(6):
            generated_by[rollout_id + 1] = engine_version
            batch_version = generated_by[rollout_id]
            selected_tag = actor._select_old_actor_model_tag(_rollout_data_for_versions(batch_version))
            scored_version = int(backups.get(selected_tag)["weight"].item())
            observed.append((rollout_id, selected_tag, scored_version, batch_version))
            weight += 1
            if (rollout_id + 1) % interval == 0:
                _update(train_actor=actor, rollout_id=rollout_id)
                engine_version = int(weight.item())

        assert all(scored == gen for _, _, scored, gen in observed), observed

    def test_load_auxiliary_checkpoints_backs_up_rollout_actor_for_interval_gt_1(
        self, actor_module: ModuleType
    ) -> None:
        """Startup auxiliary loading initializes both old_actor and rollout_actor regardless of update interval."""
        actor = object.__new__(actor_module.MegatronTrainRayActor)
        actor.args = SimpleNamespace(
            keep_old_actor=True,
            update_weights_interval=2,
            colocate=False,
            offload_train=False,
            lora_rank=0,
            backend=SimpleNamespace(load="/ckpt/actor"),
        )
        actor.with_ref = False
        actor.with_opd_teacher = False
        actor.weights_backuper = Mock()
        actor.load_other_checkpoint = Mock()

        actor._load_auxiliary_checkpoints()

        actor.load_other_checkpoint.assert_called_once_with("old_actor", "/ckpt/actor")
        backed_up_tags = [call.args[0] for call in actor.weights_backuper.backup.call_args_list]
        assert backed_up_tags == ["actor", "rollout_actor"]

    def test_slot_selection_handles_colocate_companion_fallback_and_mismatch(
        self,
        actor_module: ModuleType,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Slot selection reads model_companion versions, falls back when versions are absent, and warns on mismatch."""
        monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
        real_empty_like = torch.empty_like
        monkeypatch.setattr(
            torch,
            "empty_like",
            lambda tensor, **kwargs: real_empty_like(
                tensor, **{key: value for key, value in kwargs.items() if key != "pin_memory"}
            ),
        )
        companion = ModelCompanion(pipeline_rank=0, chunk_index=0, replica_id=(0, 0, 0))
        weight = torch.nn.Parameter(torch.tensor([2.0]))
        module = torch.nn.Module()
        module.register_parameter("weight", weight)
        module.add_module("model_companion", companion)

        actor = object.__new__(actor_module.MegatronTrainRayActor)
        actor.args = SimpleNamespace(keep_old_actor=True, megatron_to_hf_mode="bridge")
        actor.model = [module]
        actor.weights_backuper = TensorBackuper.create(
            source_getter=lambda: actor._named_actor_weights(include_model_companion=True)
        )
        companion.weight_version.fill_(2)
        actor.weights_backuper.backup("old_actor")
        companion.weight_version.fill_(4)
        weight.data.fill_(4.0)
        actor.weights_backuper.backup("rollout_actor")

        assert actor._select_old_actor_model_tag(_rollout_data_for_versions(2)) == "old_actor"
        assert actor._select_old_actor_model_tag(_rollout_data_for_versions(4)) == "rollout_actor"
        assert actor._select_old_actor_model_tag({}) == "old_actor"

        with caplog.at_level(logging.WARNING, logger=actor_module.__name__):
            assert actor._select_old_actor_model_tag(_rollout_data_for_versions(1)) == "old_actor"
            assert actor._select_old_actor_model_tag(_rollout_data_for_versions(2, 4)) == "old_actor"
        assert len(caplog.records) == 2
