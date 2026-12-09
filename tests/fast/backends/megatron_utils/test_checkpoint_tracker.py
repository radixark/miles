from pathlib import Path

import pytest

from miles.backends.training_utils.checkpoint.tracker import (
    CHECKPOINT_TRACKER_FILENAME,
    TrackedCheckpoint,
    find_tracked_checkpoint,
    read_checkpoint_tracker_iteration,
)


def _write_tracker(directory: Path, text: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / CHECKPOINT_TRACKER_FILENAME).write_text(text)
    return directory


class TestReadCheckpointTrackerIteration:
    def test_a_tracker_answers_the_iteration_it_names(self, tmp_path):
        """This is how a caller tells which iteration a checkpoint directory stands at."""
        assert read_checkpoint_tracker_iteration(_write_tracker(tmp_path / "run", "50\n")) == 50

    def test_a_directory_without_a_tracker_holds_no_checkpoint(self, tmp_path):
        """A --save directory exists from the moment the run starts, long before it holds a checkpoint."""
        (tmp_path / "run").mkdir()

        assert read_checkpoint_tracker_iteration(tmp_path / "run") is None

    def test_a_directory_that_does_not_exist_holds_no_checkpoint(self, tmp_path):
        """The first run of a job passes a --load path nothing has created yet."""
        assert read_checkpoint_tracker_iteration(tmp_path / "nope") is None

    def test_a_tracker_naming_no_number_holds_no_iteration(self, tmp_path):
        """Megatron writes 'release' there, which names no iteration a caller could snapshot beside."""
        assert read_checkpoint_tracker_iteration(_write_tracker(tmp_path / "run", "release\n")) is None

    def test_no_directory_at_all_holds_no_checkpoint(self):
        """--save is optional, and None must not reach the filesystem."""
        assert read_checkpoint_tracker_iteration(None) is None


class TestFindTrackedCheckpoint:
    def test_the_tracker_names_the_iteration_directory(self, tmp_path):
        root = _write_tracker(tmp_path / "run", "50\n")

        assert find_tracked_checkpoint(root) == TrackedCheckpoint(root=root, iteration=50)
        assert find_tracked_checkpoint(root).directory == root / "iter_0000050"

    def test_a_release_tracker_names_the_release_directory(self, tmp_path):
        root = _write_tracker(tmp_path / "run", "release")

        assert find_tracked_checkpoint(root).directory == root / "release"

    def test_an_explicit_iteration_wins_over_the_tracker(self, tmp_path):
        root = _write_tracker(tmp_path / "run", "50")

        assert find_tracked_checkpoint(root, iteration=7).directory == root / "iter_0000007"

    def test_a_malformed_tracker_is_an_error_not_a_fresh_start(self, tmp_path):
        root = _write_tracker(tmp_path / "run", "fifty")

        with pytest.raises(ValueError, match="names neither an iteration"):
            find_tracked_checkpoint(root)
