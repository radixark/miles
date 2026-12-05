from contextlib import nullcontext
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
from miles.utils.types import SampleLineage

__all__ = ["actor_module"]


class TestOldActorWeightQueue:
    @pytest.mark.parametrize(
        "keep_old,interval,old_value,rollout_value", [(False, 1, 1.0, 2.0), (True, 1, 2.0, 3.0), (True, 2, 3.0, 2.0)]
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
        """Old-actor retention controls the published-weight queue and its real saved tensors."""
        monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
        tensor = torch.tensor([1.0])
        backups = TensorBackuper.create(source_getter=lambda: [("weight", tensor)])
        backups.backup("old_actor")
        tensor.fill_(2.0)
        backups.backup("rollout_actor")
        tensor.fill_(3.0)
        backups.backup("actor")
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

    @pytest.mark.parametrize(
        "interval,expected_old,expected_rollout",
        [(1, 2.0, 3.0), (2, 3.0, 2.0)],
    )
    def test_offloaded_weight_publication_rotates_from_host_actor_backup_without_reading_live_tensors(
        self,
        actor_module: ModuleType,
        monkeypatch: pytest.MonkeyPatch,
        interval: int,
        expected_old: float,
        expected_rollout: float,
    ) -> None:
        """When --offload-train puts the actor asleep before update_weights(), live GPU buffers are
        unmapped by torch_memory_saver.pause(); queue rotation must copy from the host 'actor'
        backup instead of calling backup() on live tensors."""
        monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
        monkeypatch.setattr(actor_module, "reload_process_groups", lambda: None)
        monkeypatch.setattr(actor_module, "destroy_process_groups", lambda: None)
        monkeypatch.setattr(actor_module, "torch_memory_saver", SimpleNamespace(disable=lambda: nullcontext()))

        tensor = torch.tensor([1.0])
        backups = TensorBackuper.create(source_getter=lambda: [("weight", tensor)])
        backups.backup("old_actor")
        tensor.fill_(2.0)
        backups.backup("rollout_actor")
        tensor.fill_(3.0)
        backups.backup("actor")

        # Simulate sleep(): live storage is unmapped / overwritten and must never be read by backup().
        tensor.fill_(float("nan"))
        monkeypatch.setattr(
            backups,
            "backup",
            Mock(side_effect=AssertionError("update_weights() must not read live GPU tensors via backup()")),
        )

        updater = _FakeWeightUpdater()
        actor = _make_updating_actor(actor_module=actor_module, monkeypatch=monkeypatch, updater=updater)
        actor.args.offload_train = True
        actor.args.keep_old_actor = True
        actor.args.update_weights_interval = interval
        actor._asleep = True
        actor.weights_backuper = backups

        _update(train_actor=actor, rollout_id=3)

        assert backups.get("old_actor")["weight"].item() == expected_old
        assert backups.get("rollout_actor")["weight"].item() == expected_rollout

    def test_offloaded_weight_publication_preserves_dynamic_companion_across_rounds(
        self,
        actor_module: ModuleType,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Multi-round queue rotation while offloaded keeps ModelCompanion versions and dynamic
        sample-consumption buffers in sync with the rotated weights."""
        monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
        monkeypatch.setattr(actor_module, "reload_process_groups", lambda: None)
        monkeypatch.setattr(actor_module, "destroy_process_groups", lambda: None)
        monkeypatch.setattr(actor_module, "torch_memory_saver", SimpleNamespace(disable=lambda: nullcontext()))

        weight = torch.tensor([1.0])
        companion = ModelCompanion(pipeline_rank=0, chunk_index=0, replica_id=(0, 0, 0))

        def source_getter():
            yield "weight", weight
            for name, param in companion.named_parameters():
                yield f"model_companion.{name}", param
            for name, buf in companion.named_buffers():
                yield f"model_companion.{name}", buf

        backups = TensorBackuper.create(source_getter=source_getter)
        backups.backup("actor")
        backups.backup("old_actor")
        backups.backup("rollout_actor")

        updater = _FakeWeightUpdater()
        actor = _make_updating_actor(actor_module=actor_module, monkeypatch=monkeypatch, updater=updater)
        actor.args.offload_train = True
        actor.args.keep_old_actor = True
        actor.args.update_weights_interval = 1
        actor.weights_backuper = backups

        sample_1 = SampleLineage(source_sample_index=10, output_index=0, output_count=1)
        sample_2 = SampleLineage(source_sample_index=20, output_index=0, output_count=1)

        # Round 1: train to 2.0 (v1), backup("actor"), then sleep (corrupt live) -> update_weights().
        weight.fill_(2.0)
        companion.weight_version.fill_(1)
        companion.record_sample_consumptions([sample_1])
        backups.backup("actor")
        weight.fill_(float("nan"))
        actor._asleep = True
        _update(train_actor=actor, rollout_id=0)

        assert backups.get("old_actor")["weight"].item() == 1.0
        assert backups.get("old_actor")["model_companion.weight_version"].item() == 0
        assert backups.get("rollout_actor")["weight"].item() == 2.0
        assert backups.get("rollout_actor")["model_companion.weight_version"].item() == 1

        # Round 2: stand in for wake_up() + _switch_model("actor"), train to 3.0 (v2) with larger dynamic
        # companion buffer, sleep -> update_weights().
        actor._asleep = False
        backups.restore("actor")
        weight.fill_(3.0)
        companion.weight_version.fill_(2)
        companion.record_sample_consumptions([sample_2])
        backups.backup("actor")
        weight.fill_(float("nan"))
        actor._asleep = True
        _update(train_actor=actor, rollout_id=1)

        assert backups.get("old_actor")["weight"].item() == 2.0
        assert backups.get("old_actor")["model_companion.weight_version"].item() == 1
        assert backups.get("rollout_actor")["weight"].item() == 3.0
        assert backups.get("rollout_actor")["model_companion.weight_version"].item() == 2

        backups.restore("old_actor")
        assert companion.snapshot_sample_consumptions(is_skipped=False) == {sample_1: 1}
        backups.restore("rollout_actor")
        assert companion.snapshot_sample_consumptions(is_skipped=False) == {sample_1: 1, sample_2: 1}
