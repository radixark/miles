from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from tests.fast.backends.fsdp_utils.checkpoint_fixtures import cpu_checkpoint_actor
from torch.distributed.checkpoint.api import CheckpointException

from miles.backends.fsdp_utils import checkpoint
from miles.backends.fsdp_utils.config import FsdpArgsNamespace

__all__ = ["cpu_checkpoint_actor"]


class TestBackendCheckpointOwnership:
    @pytest.mark.parametrize("save_optimizer", [False, True])
    @pytest.mark.parametrize("load_optimizer", [False, True])
    def test_checkpoint_roundtrip_obeys_backend_optimizer_options_and_restores_progress(
        self, cpu_checkpoint_actor: SimpleNamespace, tmp_path: Path, save_optimizer: bool, load_optimizer: bool
    ) -> None:
        """Actual checkpoint roundtrips restore weights and progress while honoring backend optimizer flags."""
        actor = cpu_checkpoint_actor
        actor.args.backend = FsdpArgsNamespace(
            load=str(tmp_path),
            save=str(tmp_path),
            no_save_optim=not save_optimizer,
            no_load_optim=not load_optimizer,
            no_load_rng=True,
            ckpt_step=None,
        )
        saved_weight = actor.model.weight.detach().clone()
        checkpoint.save(actor=actor, iteration=6, save_root=actor.args.backend.save)
        step = tmp_path / "iter_0000007"
        assert (tmp_path / "latest_checkpointed_iteration.txt").read_text() == "7"
        assert (step / "optimizer" / ".metadata").exists() is save_optimizer
        assert (step / "lr_scheduler" / ".metadata").exists() is save_optimizer
        with torch.no_grad():
            actor.model.weight.fill_(4)
        actor.optimizer.state.clear()
        actor.optimizer.zero_grad(set_to_none=True)
        actor.optimizer.param_groups[0]["lr"] = 0.9
        actor.global_step = 0
        actor.micro_step = 0

        payload = checkpoint.load(actor=actor)
        checkpoint.finalize_load(actor=actor, checkpoint_payload=payload)

        torch.testing.assert_close(actor.model.weight, saved_weight)
        assert actor.optimizer.param_groups[0]["lr"] == (0.05 if save_optimizer and load_optimizer else 0.9)
        if save_optimizer or not load_optimizer:
            assert bool(actor.optimizer.state) is (save_optimizer and load_optimizer)
        assert actor.global_step == 11
        assert actor.micro_step == 13
        assert actor.args.start_rollout_id == 7

    @pytest.mark.parametrize("restore_rng", [False, True])
    def test_checkpoint_finalization_honors_backend_rng_restore_switch(
        self, cpu_checkpoint_actor: SimpleNamespace, restore_rng: bool
    ) -> None:
        """Checkpoint finalization restores the saved CPU RNG only when its backend option permits it."""
        actor = cpu_checkpoint_actor
        original = torch.get_rng_state()
        actor.args.backend = FsdpArgsNamespace(no_load_rng=not restore_rng)
        saved = torch.Generator().manual_seed(2718).get_state()
        payload = {"rng": {"torch": saved}, "metadata": {}, "iteration": 3}
        try:
            checkpoint.finalize_load(actor=actor, checkpoint_payload=payload)
            assert torch.equal(torch.get_rng_state(), saved if restore_rng else original)
            assert actor.args.start_rollout_id == 3
        finally:
            torch.set_rng_state(original)

    def test_every_rank_restores_its_own_rng_state(
        self, cpu_checkpoint_actor: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        actor = cpu_checkpoint_actor
        states = {}
        for rank in (0, 1):
            monkeypatch.setattr(checkpoint.dist, "get_rank", lambda *args, rank=rank, **kwargs: rank)
            torch.manual_seed(100 + rank)
            states[rank] = torch.get_rng_state()
            checkpoint.save(actor=actor, iteration=6, save_root=actor.args.backend.save)

        for rank in (0, 1):
            monkeypatch.setattr(checkpoint.dist, "get_rank", lambda *args, rank=rank, **kwargs: rank)
            payload = checkpoint.load(actor=actor)
            assert torch.equal(payload["rng"]["torch"], states[rank])

    def test_checkpoints_with_one_shared_rng_file_still_restore_on_every_rank(
        self, cpu_checkpoint_actor: SimpleNamespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        actor = cpu_checkpoint_actor
        torch.manual_seed(7)
        saved = torch.get_rng_state()
        checkpoint.save(actor=actor, iteration=6, save_root=actor.args.backend.save)
        step = tmp_path / "iter_0000007"
        (step / "rng_rank00000.pt").rename(step / "rng.pt")
        monkeypatch.setattr(checkpoint.dist, "get_rank", lambda *args, **kwargs: 1)

        payload = checkpoint.load(actor=actor)

        assert torch.equal(payload["rng"]["torch"], saved)

    def test_empty_optimizer_dirs_left_by_older_no_save_optim_checkpoints_are_skipped(
        self, cpu_checkpoint_actor: SimpleNamespace, tmp_path: Path
    ) -> None:
        """Older --no-save-optim checkpoints hold empty optimizer and scheduler directories; loading must skip them,
        not fail."""
        actor = cpu_checkpoint_actor
        actor.args.backend = FsdpArgsNamespace(
            load=str(tmp_path),
            save=str(tmp_path),
            no_save_optim=True,
            no_load_optim=False,
            no_load_rng=True,
            ckpt_step=None,
        )
        checkpoint.save(actor=actor, iteration=6, save_root=actor.args.backend.save)
        for name in ("optimizer", "lr_scheduler"):
            (tmp_path / "iter_0000007" / name).mkdir()

        assert checkpoint.load(actor=actor)["iteration"] == 7

    def test_a_save_root_redirects_the_whole_step(self, cpu_checkpoint_actor: SimpleNamespace, tmp_path: Path) -> None:
        attempt = tmp_path / "step_000000006" / "run-ab"

        checkpoint.save(actor=cpu_checkpoint_actor, iteration=6, save_root=attempt)

        assert (attempt / "latest_checkpointed_iteration.txt").read_text() == "7"
        assert (attempt / "iter_0000007" / "model" / ".metadata").exists()
        assert not (tmp_path / "latest_checkpointed_iteration.txt").exists()

    def test_an_async_save_publishes_the_step_only_after_its_writes_and_keeps_the_state_of_its_rollout(
        self, cpu_checkpoint_actor: SimpleNamespace, tmp_path: Path
    ) -> None:
        actor = cpu_checkpoint_actor
        attempt = tmp_path / "step_000000006" / "run-ab"
        torch.manual_seed(5)
        saved_rng = torch.get_rng_state()
        saved_weight = actor.model.weight.detach().clone()

        pending = checkpoint.save(
            actor=actor,
            iteration=6,
            save_root=attempt,
            async_save_groups=dict.fromkeys(checkpoint.DCP_DIRNAMES),
        )
        # training goes on while the step is written
        torch.manual_seed(99)
        with torch.no_grad():
            actor.model.weight.fill_(4)
        actor.global_step = 0
        for future in pending.futures:
            future.result()

        assert not (attempt / "latest_checkpointed_iteration.txt").exists()
        assert not (attempt / "iter_0000007" / "meta.json").exists()
        pending.publish()
        assert (attempt / "latest_checkpointed_iteration.txt").read_text() == "7"

        actor.args.backend = FsdpArgsNamespace(
            load=str(attempt), no_load_optim=False, no_load_rng=False, ckpt_step=None
        )
        payload = checkpoint.load(actor=actor)
        checkpoint.finalize_load(actor=actor, checkpoint_payload=payload)
        torch.testing.assert_close(actor.model.weight, saved_weight)
        assert torch.equal(torch.get_rng_state(), saved_rng)
        assert actor.global_step == 11

    def test_a_megatron_release_checkpoint_is_refused(
        self, cpu_checkpoint_actor: SimpleNamespace, tmp_path: Path
    ) -> None:
        (tmp_path / "latest_checkpointed_iteration.txt").write_text("release")

        with pytest.raises(ValueError, match="release checkpoint"):
            checkpoint.load(actor=cpu_checkpoint_actor)

    def test_a_selected_step_that_fails_to_load_raises(
        self, cpu_checkpoint_actor: SimpleNamespace, tmp_path: Path
    ) -> None:
        actor = cpu_checkpoint_actor
        checkpoint.save(actor=actor, iteration=6, save_root=actor.args.backend.save)
        (tmp_path / "iter_0000007" / "model" / ".metadata").write_bytes(b"corrupt")

        with pytest.raises(CheckpointException):
            checkpoint.load(actor=actor)

    def test_a_tracker_pointing_at_a_missing_step_raises(
        self, cpu_checkpoint_actor: SimpleNamespace, tmp_path: Path
    ) -> None:
        (tmp_path / "latest_checkpointed_iteration.txt").write_text("7")

        with pytest.raises(FileNotFoundError, match="iter_0000007"):
            checkpoint.load(actor=cpu_checkpoint_actor)

    def test_a_selected_step_under_a_missing_load_dir_raises(
        self, cpu_checkpoint_actor: SimpleNamespace, tmp_path: Path
    ) -> None:
        cpu_checkpoint_actor.args.backend = FsdpArgsNamespace(
            load=str(tmp_path / "typo"),
            save=str(tmp_path),
            no_save_optim=False,
            no_load_optim=False,
            no_load_rng=False,
            ckpt_step=7,
        )

        with pytest.raises(FileNotFoundError, match="--ckpt-step selects step 7"):
            checkpoint.load(actor=cpu_checkpoint_actor)

    def test_a_missing_rng_file_is_named_in_a_warning(
        self, cpu_checkpoint_actor: SimpleNamespace, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        actor = cpu_checkpoint_actor
        checkpoint.save(actor=actor, iteration=6, save_root=actor.args.backend.save)
        (tmp_path / "iter_0000007" / "rng_rank00000.pt").unlink()

        with caplog.at_level("WARNING"):
            assert checkpoint.load(actor=actor)["rng"] is None
        assert "rng_rank00000.pt not found" in caplog.text

    @pytest.mark.parametrize("saved_on,restored", [("xpu", True), ("cuda", False)])
    def test_device_rng_state_follows_the_current_platform(
        self,
        cpu_checkpoint_actor: SimpleNamespace,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        saved_on: str,
        restored: bool,
    ) -> None:
        """The device RNG state is saved based on the platform's device type and restored only on a matching platform."""
        actor = cpu_checkpoint_actor
        device_states = [torch.arange(16, dtype=torch.uint8)]
        restored_states = []
        monkeypatch.setattr(torch.cuda, "get_rng_state_all", lambda: device_states)
        monkeypatch.setattr(torch.xpu, "get_rng_state_all", lambda: device_states)
        monkeypatch.setattr(torch.xpu, "set_rng_state_all", restored_states.append)
        original = torch.get_rng_state()
        try:
            monkeypatch.setattr(checkpoint, "current_platform", SimpleNamespace(device_type=saved_on))
            checkpoint.save(actor=actor, iteration=6, save_root=actor.args.backend.save)
            assert set(torch.load(tmp_path / "iter_0000007" / "rng_rank00000.pt", weights_only=False)) == {
                "torch",
                saved_on,
            }

            monkeypatch.setattr(checkpoint, "current_platform", SimpleNamespace(device_type="xpu"))
            checkpoint.finalize_load(actor=actor, checkpoint_payload=checkpoint.load(actor=actor))
            if restored:
                [states] = restored_states
                assert all(torch.equal(a, b) for a, b in zip(states, device_states, strict=True))
            else:
                assert restored_states == []
        finally:
            torch.set_rng_state(original)
