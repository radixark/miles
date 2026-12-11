import json
import os
from pathlib import Path

import pytest
from tests.fast.fixtures.fsync_recorder import record_fsyncs

from miles.utils.checkpoint_service import manifest as manifest_module
from miles.utils.checkpoint_service.manifest import (
    MANIFEST_DIRNAME,
    CommittedAttempt,
    acquire_lease,
    commit_step,
    committed_steps,
    compute_attempt_dir,
    eval_result_relpath,
    find_damaged_files,
    list_attempt_files,
    make_attempt_durable,
    manifest_path,
    publish_legacy_view,
    read_manifest,
    record_eval_result,
    release_lease,
    remove_legacy_view,
    resolve_committed_attempt,
)


class TestCommitStep:
    def test_a_committed_step_records_what_was_saved(self, tmp_path):
        commit_step(tmp_path, step=42, attempt="run-000", run_uuid="abc", parts=["rollout", "actor"], files={})

        manifest = read_manifest(tmp_path, 42)
        assert (manifest["step"], manifest["run_uuid"], manifest["parts"]) == (42, "abc", ["rollout", "actor"])

    def test_a_step_is_committed_at_most_once(self, tmp_path):
        """A retried save, or a second job on the same --save, must not replace a committed step."""
        commit_step(tmp_path, step=42, attempt="run-000", run_uuid="first", parts=["rollout"], files={})

        with pytest.raises(FileExistsError):
            commit_step(tmp_path, step=42, attempt="run-000", run_uuid="second", parts=["rollout"], files={})
        assert read_manifest(tmp_path, 42)["run_uuid"] == "first"

    def test_no_temporary_file_is_left_behind(self, tmp_path):
        commit_step(tmp_path, step=1, attempt="run-000", run_uuid=None, parts=["rollout"], files={})

        assert [p.name for p in (tmp_path / MANIFEST_DIRNAME).iterdir()] == ["step_000000001.json"]

    def test_an_unknown_manifest_version_is_refused(self, tmp_path):
        commit_step(tmp_path, step=1, attempt="run-000", run_uuid=None, parts=["rollout"], files={})
        path = manifest_path(tmp_path, 1)
        path.write_text(json.dumps({**json.loads(path.read_text()), "manifest_version": 99}))

        with pytest.raises(ValueError, match="manifest version 99"):
            read_manifest(tmp_path, 1)

    def test_a_manifest_moved_to_another_step_is_refused(self, tmp_path):
        commit_step(tmp_path, step=1, attempt="run-000", run_uuid=None, parts=["rollout"], files={})
        manifest_path(tmp_path, 1).rename(manifest_path(tmp_path, 2))

        with pytest.raises(ValueError, match="records step 1"):
            read_manifest(tmp_path, 2)


class TestFileList:
    def test_every_real_file_of_the_attempt_is_listed_and_damage_is_found(self, tmp_path):
        attempt_dir = compute_attempt_dir(tmp_path, step=5, attempt="run-000")
        (attempt_dir / "iter_0000005").mkdir(parents=True)
        (attempt_dir / "iter_0000005" / "a.distcp").write_bytes(b"abc")
        (attempt_dir / "latest_checkpointed_iteration.txt").write_text("5")
        (attempt_dir / "link").symlink_to(attempt_dir / "iter_0000005")

        files = list_attempt_files(tmp_path, step=5, attempt="run-000")

        assert files == [
            {"path": "iter_0000005/a.distcp", "size": 3},
            {"path": "latest_checkpointed_iteration.txt", "size": 1},
        ]
        assert find_damaged_files(tmp_path, step=5, attempt="run-000", files=files) == []
        (attempt_dir / "iter_0000005" / "a.distcp").write_bytes(b"a")
        (attempt_dir / "latest_checkpointed_iteration.txt").unlink()
        assert find_damaged_files(tmp_path, step=5, attempt="run-000", files=files) == [
            "iter_0000005/a.distcp",
            "latest_checkpointed_iteration.txt",
        ]


class TestCommittedSteps:
    def test_steps_are_listed_in_order(self, tmp_path):
        for step in (20, 3, 100):
            commit_step(tmp_path, step=step, attempt="run-000", run_uuid=None, parts=["rollout"], files={})

        assert committed_steps(tmp_path) == [3, 20, 100]

    def test_nothing_committed_lists_nothing(self, tmp_path):
        assert committed_steps(tmp_path) == []
        assert committed_steps(None) == []


class TestResolveCommittedAttempt:
    def test_the_newest_step_and_its_attempt_are_resumed(self, tmp_path):
        commit_step(tmp_path, step=3, attempt="run-000", run_uuid="run", parts=["rollout"], files={})
        commit_step(tmp_path, step=7, attempt="run-001", run_uuid="run", parts=["rollout"], files={})

        assert resolve_committed_attempt(tmp_path, step=None) == CommittedAttempt(step=7, attempt="run-001", files={})

    def test_an_explicit_step_must_be_committed(self, tmp_path):
        commit_step(tmp_path, step=3, attempt="run-000", run_uuid="run", parts=["rollout"], files={})

        assert resolve_committed_attempt(tmp_path, step=3).attempt == "run-000"
        with pytest.raises(ValueError, match="has no committed step 5"):
            resolve_committed_attempt(tmp_path, step=5)

    def test_a_step_saved_before_manifests_is_left_to_the_old_iter_layout(self, tmp_path):
        commit_step(tmp_path, step=3, attempt="run-000", run_uuid="run", parts=["rollout"], files={})
        (tmp_path / "iter_0000001").mkdir()

        assert resolve_committed_attempt(tmp_path, step=1) is None

    def test_the_legacy_view_of_a_withdrawn_step_is_not_taken_for_the_old_layout(self, tmp_path):
        """Retention withdraws the manifest before it removes the step's symlinks and data."""
        commit_step(tmp_path, step=3, attempt="run-000", run_uuid="run", parts=["rollout"], files={})
        _attempt_with_iteration(tmp_path, 1, "run-000", 1)
        (tmp_path / "iter_0000001").symlink_to(
            compute_attempt_dir(tmp_path, step=1, attempt="run-000") / "iter_0000001"
        )

        with pytest.raises(ValueError, match="has no committed step 1"):
            resolve_committed_attempt(tmp_path, step=1)

    def test_a_root_without_manifests_resolves_to_nothing(self, tmp_path):
        assert resolve_committed_attempt(tmp_path, step=None) is None


def _attempt_with_iteration(root, step, attempt, iteration):
    directory = compute_attempt_dir(root, step=step, attempt=attempt)
    (directory / f"iter_{iteration:07d}").mkdir(parents=True)
    (directory / "rollout" / str(step)).mkdir(parents=True)
    (directory / "latest_checkpointed_iteration.txt").write_text(str(iteration))
    return directory


class TestLegacyView:
    def test_the_root_reads_like_the_layout_before_attempts(self, tmp_path):
        attempt = _attempt_with_iteration(tmp_path, 4, "run-000", 4)

        publish_legacy_view(tmp_path, step=4, attempt="run-000", with_rollout=True)

        assert (tmp_path / "latest_checkpointed_iteration.txt").read_text() == "4"
        assert (tmp_path / "iter_0000004").resolve() == (attempt / "iter_0000004").resolve()
        assert (tmp_path / "rollout" / "4").resolve() == (attempt / "rollout" / "4").resolve()

    def test_a_newer_commit_moves_the_tracker_and_keeps_older_links(self, tmp_path):
        _attempt_with_iteration(tmp_path, 4, "run-000", 4)
        _attempt_with_iteration(tmp_path, 5, "run-001", 5)

        publish_legacy_view(tmp_path, step=4, attempt="run-000", with_rollout=True)
        publish_legacy_view(tmp_path, step=5, attempt="run-001", with_rollout=True)

        assert (tmp_path / "latest_checkpointed_iteration.txt").read_text() == "5"
        assert (tmp_path / "iter_0000004").is_symlink() and (tmp_path / "iter_0000005").is_symlink()

    def test_a_real_directory_from_an_older_run_is_never_replaced(self, tmp_path):
        _attempt_with_iteration(tmp_path, 4, "run-000", 4)
        (tmp_path / "iter_0000004").mkdir()

        with pytest.raises(FileExistsError, match="not a symlink"):
            publish_legacy_view(tmp_path, step=4, attempt="run-000", with_rollout=False)
        assert not (tmp_path / "iter_0000004").is_symlink()

    def test_removing_a_step_removes_only_its_links(self, tmp_path):
        _attempt_with_iteration(tmp_path, 4, "run-000", 4)
        _attempt_with_iteration(tmp_path, 5, "run-001", 5)
        publish_legacy_view(tmp_path, step=4, attempt="run-000", with_rollout=True)
        publish_legacy_view(tmp_path, step=5, attempt="run-001", with_rollout=True)

        remove_legacy_view(tmp_path, step=4)

        assert not (tmp_path / "iter_0000004").exists() and not (tmp_path / "rollout" / "4").exists()
        assert (tmp_path / "iter_0000005").is_symlink() and (tmp_path / "rollout" / "5").is_symlink()


class TestRecordEvalResult:
    def test_a_result_is_recorded_under_its_step_and_suite(self, tmp_path):
        path = record_eval_result(tmp_path, 7, suite="aime", result={"accuracy": 0.5})

        assert path == tmp_path / "_evals" / "step_000000007" / "aime.json"
        assert json.loads(path.read_text()) == {"step": 7, "suite": "aime", "result": {"accuracy": 0.5}}

    def test_a_result_is_recorded_at_most_once(self, tmp_path):
        """Two eval services racing on one step must not silently replace each other's result."""
        record_eval_result(tmp_path, 7, suite="aime", result={"accuracy": 0.5})

        with pytest.raises(FileExistsError):
            record_eval_result(tmp_path, 7, suite="aime", result={"accuracy": 0.9})
        assert json.loads((tmp_path / "_evals" / "step_000000007" / "aime.json").read_text())["result"] == {
            "accuracy": 0.5
        }


def test_an_attempt_is_made_durable_file_by_file_up_to_its_part_root_entry(tmp_path, monkeypatch):
    """The manifest records the attempt as complete, but the trainers' writers do not all fsync."""
    attempt_dir = compute_attempt_dir(tmp_path, step=3, attempt="run-000")
    (attempt_dir / "iter_0000003").mkdir(parents=True)
    (attempt_dir / "iter_0000003" / "model.distcp").write_bytes(b"x")
    (attempt_dir / "latest").symlink_to("iter_0000003")
    synced = record_fsyncs(monkeypatch, manifest_module)

    make_attempt_durable(tmp_path, step=3, attempt="run-000")

    assert set(synced) == {
        attempt_dir / "iter_0000003" / "model.distcp",
        attempt_dir / "iter_0000003",
        attempt_dir,
        attempt_dir.parent,
        tmp_path,
        tmp_path.parent,
    }


def test_a_link_that_succeeded_but_reported_exists_still_commits(tmp_path, monkeypatch):
    """NFSv3 retransmits a LINK that already succeeded and reports EEXIST; the commit did happen."""
    real_link = os.link

    def retransmitted_link(source, target):
        real_link(source, target)
        raise FileExistsError(target)

    monkeypatch.setattr(manifest_module.os, "link", retransmitted_link)

    commit_step(tmp_path, step=1, attempt="run-000", run_uuid="abc", parts=["actor"], files={})

    assert committed_steps(tmp_path) == [1]


@pytest.mark.parametrize("name", ["../escape", "a/b", ".hidden", "..", ""])
def test_names_that_become_path_components_are_single_file_names(tmp_path, name):
    """A suite, reader or attempt name with a separator would write outside its directory or fake a manifest."""
    with pytest.raises(ValueError, match="must be a single file name"):
        record_eval_result(tmp_path, 1, suite=name, result={})
    with pytest.raises(ValueError, match="must be a single file name"):
        acquire_lease(tmp_path, 1, reader_id=name, ttl_s=60)
    with pytest.raises(ValueError, match="must be a single file name"):
        release_lease(tmp_path, 1, reader_id=name)
    with pytest.raises(ValueError, match="must be a single file name"):
        eval_result_relpath(1, suite=name)
    with pytest.raises(ValueError, match="must be a single file name"):
        commit_step(tmp_path, step=1, attempt=name, run_uuid="abc", parts=["actor"], files={})


def test_a_listing_error_inside_the_attempt_fails_the_commit(tmp_path, monkeypatch):
    """os.walk skips a directory it cannot list unless told otherwise; its files would be committed without fsync."""
    attempt_dir = compute_attempt_dir(tmp_path, step=3, attempt="run-000")
    (attempt_dir / "iter_0000003").mkdir(parents=True)
    real_scandir = os.scandir

    def failing_scandir(path):
        if Path(path).name == "iter_0000003":
            raise OSError("stale file handle")
        return real_scandir(path)

    monkeypatch.setattr(os, "scandir", failing_scandir)
    with pytest.raises(OSError, match="stale file handle"):
        make_attempt_durable(tmp_path, step=3, attempt="run-000")


def test_an_attempt_the_driver_cannot_see_is_never_committed(tmp_path):
    """A --save on a trainer node's local disk would otherwise commit the step with no files, unverifiable."""
    with pytest.raises(FileNotFoundError, match="storage every node"):
        make_attempt_durable(tmp_path, step=3, attempt="run-000")


def test_new_directories_on_the_way_to_a_record_are_made_durable(tmp_path, monkeypatch):
    synced = []
    monkeypatch.setattr(manifest_module, "fsync_path", lambda path: synced.append(Path(path)))

    record_eval_result(tmp_path, 7, suite="aime", result={})
    commit_step(tmp_path, step=1, attempt="run-000", run_uuid=None, parts=["actor"], files={})

    assert synced == [
        tmp_path / "_evals" / "step_000000007",
        tmp_path / "_evals",
        tmp_path,
        tmp_path / "_manifests",
        tmp_path,
    ]


@pytest.mark.parametrize("step", [-1, 10**9])
def test_a_step_outside_nine_digits_is_refused(tmp_path, step):
    """Its manifest would match no step pattern: committed, yet invisible to resume and retention."""
    with pytest.raises(AssertionError, match="nine digits"):
        commit_step(tmp_path, step=step, attempt="run-000", run_uuid=None, parts=["actor"], files={})


def test_a_lease_whose_directory_retention_just_removed_is_written_again(tmp_path, monkeypatch):
    real_write = manifest_module.atomic_write_text
    calls = []

    def write_after_removal(path, text):
        calls.append(path)
        if len(calls) == 1:
            raise FileNotFoundError(path.parent)
        real_write(path, text)

    monkeypatch.setattr(manifest_module, "atomic_write_text", write_after_removal)
    acquire_lease(tmp_path, 1, reader_id="eval-a", ttl_s=60)

    assert len(calls) == 2 and (tmp_path / "_leases" / "step_000000001" / "eval-a.json").is_file()
