from types import SimpleNamespace

import pytest

from miles.utils.ft_utils.api_server.loop_settings import LoopSettingsHolder
from miles.utils.ft_utils.api_server.models import LoopSettings, LoopSettingsPatch, SavedLoopSettings


def _args(**overrides) -> SimpleNamespace:
    values = dict(
        save="/ckpt",
        save_interval=6,
        eval_interval=None,
        keep_recent_checkpoints=None,
        keep_checkpoint_every=None,
        eval_uses_snapshots=False,
        eval_hf_dir=None,
    )
    return SimpleNamespace(**{**values, **overrides})


def _saved(*, launch_save: int, current_save: int) -> SavedLoopSettings:
    return SavedLoopSettings(
        launch=LoopSettings(save_interval=launch_save, eval_interval=None),
        current=LoopSettings(save_interval=current_save, eval_interval=None),
    )


class TestRestoredLoopSettings:
    def test_what_a_save_records_is_the_launch_beside_the_patched_value(self) -> None:
        holder = LoopSettingsHolder(_args())
        holder.patch(LoopSettingsPatch(save_interval=2))

        assert holder.saved() == _saved(launch_save=6, current_save=2)

    def test_a_patch_survives_a_relaunch_with_the_same_arguments(self) -> None:
        holder = LoopSettingsHolder(_args(), restored=_saved(launch_save=6, current_save=2))

        assert holder.current().save_interval == 2
        assert holder.saved() == _saved(launch_save=6, current_save=2)

    def test_a_relaunch_that_sets_the_interval_itself_wins(self) -> None:
        """Changing the argument on the relaunch is a newer decision than the patch it replaces."""
        holder = LoopSettingsHolder(_args(save_interval=10), restored=_saved(launch_save=6, current_save=2))

        assert holder.current().save_interval == 10

    def test_a_restored_value_this_run_could_not_take_fails_at_startup(self) -> None:
        """A relaunch whose checkpoint decay needs every 50th step cannot keep a 20-step save interval."""
        args = _args(keep_recent_checkpoints=2, keep_checkpoint_every=50, save_interval=25)

        with pytest.raises(AssertionError, match="no longer fit this run"):
            LoopSettingsHolder(args, restored=_saved(launch_save=25, current_save=20))
