import os
import stat
import tempfile
from pathlib import Path

import pytest
from tests.fast.fixtures.fsync_recorder import record_fsyncs

from miles.utils.file_utils import atomic_write_text, fsync_tree, mkdir_durable


class TestAtomicWriteText:
    def test_leaves_no_temporary_file_behind(self, tmp_path):
        """The write goes through a rename, and a leftover temp file would confuse a reader listing the directory."""
        path = tmp_path / "state.json"

        atomic_write_text(path, "{}")

        assert [entry.name for entry in tmp_path.iterdir()] == ["state.json"]

    def test_two_writers_of_the_same_pid_do_not_share_a_temporary(self, tmp_path, monkeypatch):
        """The launcher and the wrapper sit in different pid namespaces over one directory."""
        path = tmp_path / "state.json"
        names = set()
        real_mkstemp = tempfile.mkstemp

        def recording_mkstemp(**kwargs):
            handle, name = real_mkstemp(**kwargs)
            names.add(name)
            return handle, name

        monkeypatch.setattr("miles.utils.file_utils.tempfile.mkstemp", recording_mkstemp)
        atomic_write_text(path, "first")
        atomic_write_text(path, "second")

        assert len(names) == 2
        assert path.read_text() == "second"

    def test_removes_the_temporary_when_the_write_fails(self, tmp_path, monkeypatch):
        """A crashed write that leaves debris behind turns one failure into a directory nobody can read."""
        path = tmp_path / "state.json"
        monkeypatch.setattr(os, "replace", _raising)

        try:
            atomic_write_text(path, "{}")
        except RuntimeError:
            pass

        assert list(tmp_path.iterdir()) == []

    def test_publishes_a_file_readable_by_other_users(self, tmp_path: Path) -> None:
        """The published file is readable across user IDs on shared storage."""
        path = tmp_path / "state.json"

        atomic_write_text(path=path, text="{}")

        assert stat.S_IMODE(path.stat().st_mode) == 0o644

    def test_failed_replacement_preserves_the_previous_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A failed replacement preserves the published file and removes its temporary."""
        path = tmp_path / "state.json"
        path.write_text("old")
        monkeypatch.setattr(os, "replace", _raising)

        with pytest.raises(RuntimeError, match="no rename today"):
            atomic_write_text(path=path, text="new")

        assert path.read_text() == "old"
        assert list(tmp_path.iterdir()) == [path]

    def test_the_contents_are_synced_before_the_rename(self, tmp_path, monkeypatch):
        """A rename over unsynced contents can leave an empty file under the new name after a power loss."""
        path = tmp_path / "state.json"
        events: list[str] = []
        real_fsync, real_replace = os.fsync, os.replace
        monkeypatch.setattr(os, "fsync", lambda fd: (events.append("fsync"), real_fsync(fd))[1])
        monkeypatch.setattr(os, "replace", lambda *a: (events.append("replace"), real_replace(*a))[1])

        atomic_write_text(path, "{}")

        assert events == ["fsync", "replace"]
        assert path.read_text() == "{}"


class TestDurableDirectories:
    def test_fsync_tree_syncs_every_file_and_directory_but_no_symlink(self, tmp_path, monkeypatch):
        (tmp_path / "sub").mkdir()
        (tmp_path / "sub" / "nested").write_text("x")
        (tmp_path / "top").write_text("y")
        (tmp_path / "link").symlink_to(tmp_path / "top")
        synced = record_fsyncs(monkeypatch)

        fsync_tree(tmp_path)

        assert sorted(synced) == sorted([tmp_path, tmp_path / "top", tmp_path / "sub", tmp_path / "sub" / "nested"])

    def test_mkdir_durable_syncs_the_parent_of_every_directory_it_creates(self, tmp_path, monkeypatch):
        """A new directory whose name never reached the disk vanishes with everything under it after a crash."""
        (tmp_path / "existing").mkdir()
        synced = record_fsyncs(monkeypatch)

        mkdir_durable(tmp_path / "existing" / "new" / "newer")

        assert (tmp_path / "existing" / "new" / "newer").is_dir()
        assert synced == [tmp_path / "existing" / "new", tmp_path / "existing"]
        synced.clear()
        mkdir_durable(tmp_path / "existing" / "new" / "newer")
        assert synced == []


def _raising(*args, **kwargs):
    raise RuntimeError("no rename today")
