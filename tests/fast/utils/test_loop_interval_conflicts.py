from types import SimpleNamespace

from miles.utils.arguments import compute_loop_interval_conflicts


def _args(**overrides) -> SimpleNamespace:
    values = dict(
        save="/ckpt",
        save_interval=10,
        eval_interval=20,
        keep_recent_checkpoints=None,
        keep_checkpoint_every=None,
        eval_uses_snapshots=False,
        eval_hf_dir=None,
    )
    return SimpleNamespace(**{**values, **overrides})


class TestLoopIntervalConflicts:
    def test_the_startup_intervals_have_no_conflict(self) -> None:
        assert compute_loop_interval_conflicts(_args(), save_interval=10, eval_interval=20) == []

    def test_a_run_without_a_checkpoint_directory_cannot_start_saving(self) -> None:
        conflicts = compute_loop_interval_conflicts(
            _args(save=None, save_interval=None), save_interval=5, eval_interval=20
        )

        assert conflicts == ["this run was started without --save, so it has no checkpoint directory"]

    def test_a_run_that_set_up_no_evaluation_cannot_start_evaluating(self) -> None:
        conflicts = compute_loop_interval_conflicts(_args(eval_interval=None), save_interval=10, eval_interval=5)

        assert conflicts == ["this run was started without --eval-interval, so it set up no evaluation"]

    def test_checkpoint_decay_still_needs_its_kept_steps_to_be_saved(self) -> None:
        """Decay keeps every Nth step, so a save interval that skips those steps keeps fewer than asked."""
        args = _args(keep_recent_checkpoints=2, keep_checkpoint_every=50)

        assert compute_loop_interval_conflicts(args, save_interval=25, eval_interval=20) == []
        (conflict,) = compute_loop_interval_conflicts(args, save_interval=20, eval_interval=20)
        assert "--keep-checkpoint-every 50 must be a multiple of --save-interval 20" in conflict

    def test_eval_that_reuses_saved_checkpoints_still_needs_one_at_each_eval(self) -> None:
        args = _args(eval_uses_snapshots=True)

        assert compute_loop_interval_conflicts(args, save_interval=5, eval_interval=20) == []
        (conflict,) = compute_loop_interval_conflicts(args, save_interval=15, eval_interval=20)
        assert "eval_interval=20, save_interval=15" in conflict
        assert (
            compute_loop_interval_conflicts(
                _args(eval_uses_snapshots=True, eval_hf_dir="/snap"), save_interval=15, eval_interval=20
            )
            == []
        )
