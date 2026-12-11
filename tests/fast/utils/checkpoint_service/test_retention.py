import json
import time
from pathlib import Path

import pytest

from miles.utils.checkpoint_service import retention as checkpoint_retention
from miles.utils.checkpoint_service.manifest import (
    acquire_lease,
    commit_step,
    committed_steps,
    is_leased,
    leased_steps,
    release_lease,
)


def _make_steps(save, steps, *, extra_roots=()):
    """Commit each step and give it an attempt directory under the save root and every extra part root."""
    for step in steps:
        for root in (save, *extra_roots):
            (root / f"step_{step:09d}" / "run-000").mkdir(parents=True)
        commit_step(save, step=step, attempt="run-000", run_uuid="run", parts=["rollout", "actor"], files={})


def _committed_steps_matching_disk(save, *, extra_roots=()):
    steps = committed_steps(save)
    for root in (save, *extra_roots):
        assert sorted(int(p.name[len("step_") :]) for p in root.glob("step_?????????")) == steps
    return steps


def _prune(save, **kwargs):
    checkpoint_retention.prune_checkpoints(str(save), part_roots=[str(save)], **kwargs)


def test_keeps_newest_and_every_nth_step(tmp_path):
    _make_steps(tmp_path, range(3, 40))

    _prune(tmp_path, saved_step=39, keep_recent=5, keep_every=10)

    assert _committed_steps_matching_disk(tmp_path) == [9, 19, 29, 35, 36, 37, 38, 39]


def test_every_part_root_loses_the_same_steps(tmp_path):
    save, critic = tmp_path / "save", tmp_path / "save_critic"
    _make_steps(save, range(1, 10), extra_roots=[critic])

    checkpoint_retention.prune_checkpoints(
        str(save), part_roots=[str(save), str(critic)], saved_step=9, keep_recent=2, keep_every=100
    )

    assert _committed_steps_matching_disk(save, extra_roots=[critic]) == [8, 9]


def test_leaves_steps_after_the_saved_one(tmp_path):
    _make_steps(tmp_path, range(90, 131))

    _prune(tmp_path, saved_step=101, keep_recent=3, keep_every=10)

    assert _committed_steps_matching_disk(tmp_path) == [99, 100, 101, *range(102, 131)]


def test_uncommitted_and_unrelated_directories_are_left_alone(tmp_path):
    _make_steps(tmp_path, range(1, 30))
    for name in ("step_000000005.bak", "iter_0000001", "logs", "step_000000040"):
        (tmp_path / name).mkdir()

    _prune(tmp_path, saved_step=29, keep_recent=3, keep_every=10)

    for name in ("step_000000005.bak", "iter_0000001", "logs", "step_000000040"):
        assert (tmp_path / name).is_dir()


def test_pinned_step_survives_while_neighbours_are_pruned(tmp_path):
    _make_steps(tmp_path, range(1, 10))

    checkpoint_retention.pin_step(str(tmp_path), step=4)
    _prune(tmp_path, saved_step=4, keep_recent=2, keep_every=100)
    _prune(tmp_path, saved_step=9, keep_recent=2, keep_every=100)

    assert (tmp_path / "step_000000004.keep").is_file()
    assert committed_steps(tmp_path) == [4, 8, 9]


def test_a_hand_made_iter_pin_is_honoured(tmp_path):
    """--keep-recent-checkpoints documents iter_NNNNNNN.keep as the pin; the service must not prune it silently."""
    _make_steps(tmp_path, range(1, 10))
    (tmp_path / "iter_0000004.keep").touch()

    _prune(tmp_path, saved_step=9, keep_recent=2, keep_every=100)

    assert committed_steps(tmp_path) == [4, 8, 9]


def test_removing_the_marker_lets_the_step_be_pruned(tmp_path):
    _make_steps(tmp_path, range(1, 10))
    checkpoint_retention.pin_step(str(tmp_path), step=4)
    _prune(tmp_path, saved_step=4, keep_recent=2, keep_every=100)
    (tmp_path / "step_000000004.keep").unlink()

    _prune(tmp_path, saved_step=9, keep_recent=2, keep_every=100)

    assert committed_steps(tmp_path) == [8, 9]


def test_a_step_that_cannot_be_removed_stops_being_committed_and_the_rest_are_pruned(tmp_path):
    """The manifest goes first, so a half-removed step can never be picked for resume."""
    outside = tmp_path / "outside"
    (outside / "keep").mkdir(parents=True)
    save = tmp_path / "save"
    save.mkdir()
    (save / "step_000000001").symlink_to(outside)
    commit_step(save, step=1, attempt="run-000", run_uuid="run", parts=["rollout"], files={})
    _make_steps(save, range(2, 10))

    _prune(save, saved_step=9, keep_recent=2, keep_every=100)

    assert (outside / "keep").is_dir()
    assert committed_steps(save) == [8, 9]


def test_with_a_save_interval_it_keeps_every_nth_saved_step(tmp_path):
    _make_steps(tmp_path, range(4, 100, 5))

    _prune(tmp_path, saved_step=99, keep_recent=2, keep_every=20)

    assert _committed_steps_matching_disk(tmp_path) == [19, 39, 59, 79, 94, 99]


def test_after_a_commit_everything_no_manifest_names_is_removed_on_every_part_root(tmp_path):
    """Uncommitted saves and failed removals are whole checkpoints; they must not stay on disk for good."""
    save, critic = tmp_path / "save", tmp_path / "save_critic"
    _make_steps(save, range(1, 6), extra_roots=[critic])
    for root in (save, critic):
        (root / "step_000000005" / "run-crashed").mkdir(parents=True)  # interrupted attempt of the committed step
        (root / "step_000000004").rename(root / "step_000000004.tmp")  # unrelated name
        (root / "step_000000010" / "run-000").mkdir(parents=True)  # above the committed step
    (save / "_manifests" / "step_000000002.json").unlink()  # step 2 lost its manifest earlier

    checkpoint_retention.remove_uncommitted_attempts(
        str(save), part_roots=[str(save), str(critic)], committed_step=5, attempt="run-000"
    )

    for root in (save, critic):
        names = sorted(p.name for p in root.glob("step_*"))
        assert names == ["step_000000001", "step_000000003", "step_000000004.tmp", "step_000000005", "step_000000010"]
        assert sorted(p.name for p in (root / "step_000000005").iterdir()) == ["run-000"]


def test_after_a_commit_expired_leases_of_uncommitted_steps_are_removed(tmp_path):
    """A reader that leased a step retention was withdrawing, then crashed, leaves its lease behind."""
    _make_steps(tmp_path, [3, 5])
    for step in (2, 3, 4, 7):
        acquire_lease(tmp_path, step, reader_id="eval-a", ttl_s=3600)
        _expire(tmp_path, step, "eval-a")
    acquire_lease(tmp_path, 1, reader_id="eval-b", ttl_s=3600)

    checkpoint_retention.remove_uncommitted_attempts(
        str(tmp_path), part_roots=[str(tmp_path)], committed_step=5, attempt="run-000"
    )

    # committed steps keep theirs until retention removes the step; above the commit a save may be in progress
    assert sorted(p.name for p in (tmp_path / "_leases").iterdir()) == [
        "step_000000001",
        "step_000000003",
        "step_000000007",
    ]


def test_steps_still_being_uploaded_are_kept(tmp_path):
    _make_steps(tmp_path, range(4))

    _prune(tmp_path, saved_step=3, keep_recent=1, keep_every=100, keep_steps=frozenset({1}))

    assert _committed_steps_matching_disk(tmp_path) == [1, 3]


def _expire(save, step, reader_id):
    lease = save / "_leases" / f"step_{step:09d}" / f"{reader_id}.json"
    lease.write_text(json.dumps({**json.loads(lease.read_text()), "expires_at": 0.0}))
    return lease


class TestLeases:
    def test_a_leased_step_survives_decay_and_its_neighbours_do_not(self, tmp_path):
        _make_steps(tmp_path, range(1, 10))
        acquire_lease(tmp_path, 4, reader_id="eval-a", ttl_s=3600)

        _prune(tmp_path, saved_step=9, keep_recent=2, keep_every=100)

        assert _committed_steps_matching_disk(tmp_path) == [4, 8, 9]

    def test_an_expired_lease_no_longer_protects_and_is_deleted(self, tmp_path):
        _make_steps(tmp_path, range(1, 10))
        acquire_lease(tmp_path, 4, reader_id="eval-a", ttl_s=3600)
        lease = _expire(tmp_path, 4, "eval-a")

        _prune(tmp_path, saved_step=9, keep_recent=2, keep_every=100)

        assert _committed_steps_matching_disk(tmp_path) == [8, 9]
        assert not lease.parent.exists()

    def test_a_released_lease_no_longer_protects(self, tmp_path):
        _make_steps(tmp_path, range(1, 10))
        acquire_lease(tmp_path, 4, reader_id="eval-a", ttl_s=3600)
        release_lease(tmp_path, 4, reader_id="eval-a")

        _prune(tmp_path, saved_step=9, keep_recent=2, keep_every=100)

        assert _committed_steps_matching_disk(tmp_path) == [8, 9]

    def test_one_unexpired_lease_among_expired_ones_keeps_the_step(self, tmp_path):
        acquire_lease(tmp_path, 4, reader_id="old", ttl_s=3600)
        _expire(tmp_path, 4, "old")
        acquire_lease(tmp_path, 4, reader_id="new", ttl_s=3600)

        assert leased_steps(tmp_path, now=time.time()) == frozenset({4})
        # expired leases stay until their step goes: deleting one by name could hit a lease renewed meanwhile
        assert sorted(p.name for p in (tmp_path / "_leases" / "step_000000004").iterdir()) == ["new.json", "old.json"]

    def test_a_lease_taken_after_the_sweep_keeps_the_step(self, tmp_path, monkeypatch):
        """The manifest is hidden before the last look at the leases, so a reader leasing in between wins."""
        _make_steps(tmp_path, range(1, 4))
        real_is_leased = checkpoint_retention.is_leased

        def lease_during_prune(save_root, step, *, now):
            acquire_lease(save_root, step, reader_id="late", ttl_s=3600)
            return real_is_leased(save_root, step, now=now)

        monkeypatch.setattr(checkpoint_retention, "is_leased", lease_during_prune)
        _prune(tmp_path, saved_step=3, keep_recent=1, keep_every=100)

        assert _committed_steps_matching_disk(tmp_path) == [1, 2, 3]
        assert is_leased(tmp_path, 1, now=0.0)

    @pytest.mark.parametrize("broken", ["not json", "nan expiry", "directory"])
    def test_an_unreadable_lease_keeps_its_step(self, tmp_path, broken):
        """A reader's broken lease file must keep the step, not end the run's housekeeping."""
        _make_steps(tmp_path, range(1, 10))
        lease = tmp_path / "_leases" / "step_000000004" / "eval-a.json"
        lease.parent.mkdir(parents=True)
        if broken == "directory":
            lease.mkdir()  # reading it raises an OSError, as a lease of another uid would
        else:
            lease.write_text("{not json" if broken == "not json" else '{"expires_at": NaN}')

        _prune(tmp_path, saved_step=9, keep_recent=2, keep_every=100)

        assert _committed_steps_matching_disk(tmp_path) == [4, 8, 9]

    def test_a_failure_while_the_manifest_is_hidden_puts_it_back(self, tmp_path, monkeypatch):
        """A step left hidden would look uncommitted and be deleted after the next commit."""
        _make_steps(tmp_path, range(1, 4))

        def failing_is_leased(*_, **__):
            raise RuntimeError("lease check failed")

        monkeypatch.setattr(checkpoint_retention, "is_leased", failing_is_leased)
        with pytest.raises(RuntimeError, match="lease check failed"):
            _prune(tmp_path, saved_step=3, keep_recent=1, keep_every=100)

        assert committed_steps(tmp_path) == [1, 2, 3]

    def test_a_leased_step_without_a_manifest_is_not_removed_as_uncommitted(self, tmp_path):
        _make_steps(tmp_path, range(1, 4))
        (tmp_path / "_manifests" / "step_000000002.json").unlink()
        acquire_lease(tmp_path, 2, reader_id="eval-a", ttl_s=3600)

        checkpoint_retention.remove_uncommitted_attempts(
            str(tmp_path), part_roots=[str(tmp_path)], committed_step=3, attempt="run-000"
        )

        assert (tmp_path / "step_000000002").is_dir()


def test_a_stray_file_in_the_committed_step_is_removed_like_an_attempt(tmp_path):
    """rmtree on a plain file raises, which would log the same failure after every commit."""
    _make_steps(tmp_path, [5])
    (tmp_path / "step_000000005" / "stray.txt").write_text("x")

    checkpoint_retention.remove_uncommitted_attempts(
        str(tmp_path), part_roots=[str(tmp_path)], committed_step=5, attempt="run-000"
    )

    assert sorted(p.name for p in (tmp_path / "step_000000005").iterdir()) == ["run-000"]


def test_a_retried_attempt_left_in_an_older_committed_step_is_removed_at_the_next_commit(tmp_path):
    """A failed removal, or a driver dying right after a commit, must not keep a whole retried attempt for good."""
    _make_steps(tmp_path, [4, 5])
    (tmp_path / "step_000000004" / "run-lost").mkdir()
    (tmp_path / "step_000000004" / "run-lost" / "model.pt").write_text("x")

    checkpoint_retention.remove_uncommitted_attempts(
        str(tmp_path), part_roots=[str(tmp_path)], committed_step=5, attempt="run-000"
    )

    assert sorted(p.name for p in (tmp_path / "step_000000004").iterdir()) == ["run-000"]
    assert sorted(p.name for p in (tmp_path / "step_000000005").iterdir()) == ["run-000"]


def test_a_crash_mid_prune_or_mid_commit_is_undone_after_the_next_commit(tmp_path):
    """A manifest hidden by an interrupted prune still names a whole step; it must not look uncommitted for good."""
    _make_steps(tmp_path, range(1, 6))
    manifests = tmp_path / "_manifests"
    (manifests / "step_000000002.json").rename(manifests / ".step_000000002.json.pruning")
    (manifests / ".step_000000003.json.pruning").write_text("{}")  # step 3 was committed again after the crash
    (manifests / ".step_000000004.json.abc123.tmp").write_text("{")

    checkpoint_retention.remove_uncommitted_attempts(
        str(tmp_path), part_roots=[str(tmp_path)], committed_step=5, attempt="run-000"
    )

    assert _committed_steps_matching_disk(tmp_path) == [1, 2, 3, 4, 5]
    assert sorted(p.name for p in manifests.iterdir()) == [f"step_{step:09d}.json" for step in range(1, 6)]


def test_a_prune_restores_a_manifest_hidden_by_an_interrupted_prune(tmp_path):
    _make_steps(tmp_path, range(1, 4))
    manifests = tmp_path / "_manifests"
    (manifests / "step_000000003.json").rename(manifests / ".step_000000003.json.pruning")

    _prune(tmp_path, saved_step=3, keep_recent=1, keep_every=100)

    assert _committed_steps_matching_disk(tmp_path) == [3]


def test_the_withdrawn_manifest_is_durable_before_the_step_data_goes(tmp_path, monkeypatch):
    """Otherwise a power loss can bring back the manifest of a half-deleted step."""
    _make_steps(tmp_path, range(1, 3))
    events = []
    monkeypatch.setattr(checkpoint_retention, "fsync_path", lambda path: events.append(("fsync", Path(path).name)))
    real_rmtree = checkpoint_retention.shutil.rmtree
    monkeypatch.setattr(
        checkpoint_retention.shutil,
        "rmtree",
        lambda path: (events.append(("rmtree", Path(path).name)), real_rmtree(path)),
    )

    _prune(tmp_path, saved_step=2, keep_recent=1, keep_every=100)

    assert events == [("fsync", "_manifests"), ("rmtree", "step_000000001")]
