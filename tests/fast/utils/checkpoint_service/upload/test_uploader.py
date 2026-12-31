import concurrent.futures.thread
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from tests.fast.utils.checkpoint_service.upload.upload_fixtures import (
    BlockingStore,
    FakeObjectStore,
    checksum_of,
    commit_local_step,
    make_uploader,
    wait_until,
)

from miles.utils.checkpoint_service import retention as checkpoint_retention
from miles.utils.checkpoint_service.manifest import read_manifest, record_eval_result
from miles.utils.checkpoint_service.upload import s3_store
from miles.utils.checkpoint_service.upload import uploader as uploader_module
from miles.utils.checkpoint_service.upload.remote_layout import (
    acquire_remote_lease,
    commit_remote_manifest,
    lease_key,
    list_remote_steps,
    manifest_key,
    pin_key,
    prune_remote_steps,
    read_remote_manifest,
    record_remote_eval_result,
    release_remote_lease,
    remote_leased_steps,
    tombstone_key,
)
from miles.utils.checkpoint_service.upload.retry import ConflictingWriterError, FatalStoreError, RetryableStoreError
from miles.utils.checkpoint_service.upload.uploader import UploadStoppedRunError, create_uploader

_STATE = "checkpoint_upload/state"


def _upload(uploader, *steps):
    for step in steps:
        uploader.submit(step)
        wait_until(lambda: not uploader.pinned_steps())


class TestUpload:
    def test_files_go_up_first_and_the_remote_manifest_last(self, tmp_path):
        store = FakeObjectStore()
        commit_local_step(tmp_path, 3)
        uploader, logged = make_uploader(tmp_path, store)
        uploader.start()

        assert uploader.drain(timeout_s=10)

        remote = read_remote_manifest(store, 3)
        local = read_manifest(tmp_path, 3)
        assert {k: v for k, v in remote.items() if k not in ("files", "checksum_algorithm")} == {
            k: v for k, v in local.items() if k != "files"
        }
        for entry in remote["files"]["save"]:
            assert entry["key"].startswith("data/step_000000003/run-0/") and "/save/" in entry["key"]
            assert entry["checksum"] == checksum_of(store.objects[entry["key"]])
        assert store.uploaded_keys[-1] != manifest_key(3)
        assert len(store.uploaded_keys) == 2

    def test_submit_logs_lag_metrics(self, tmp_path):
        store = BlockingStore(blocked_steps={0})
        uploader, logged = make_uploader(tmp_path, store)
        uploader.start()
        commit_local_step(tmp_path, 0)

        uploader.submit(0)

        assert logged[-1]["checkpoint_upload/step"] == 0
        assert logged[-1]["checkpoint_upload/oldest_pending_step"] == 0
        assert logged[-1]["checkpoint_upload/remote_lag_steps"] == 1
        assert logged[-1]["checkpoint_upload/bytes_pending"] > 0
        store.release.set()
        assert uploader.drain(timeout_s=10)
        assert uploader.metrics()["checkpoint_upload/remote_lag_steps"] == 0
        assert uploader.metrics()["checkpoint_upload/bytes_pending"] == 0

    def test_create_uploader_never_enables_s3_accelerate_even_when_download_env_var_is_set(
        self, tmp_path, monkeypatch
    ):
        """Checkpoint uploads stay direct to S3 even when download acceleration is opted in via the environment."""
        monkeypatch.setenv("MILES_CHECKPOINT_DOWNLOAD_S3_ACCELERATE", "1")
        monkeypatch.delenv("AWS_ENDPOINT_URL_S3", raising=False)
        monkeypatch.delenv("AWS_ENDPOINT_URL", raising=False)
        client_configs = []

        class _EmptyPaginator:
            def paginate(self, **kwargs):
                return []

        class _StubClient:
            def get_paginator(self, name):
                return _EmptyPaginator()

        def make_client(*_, config=None, **__):
            client_configs.append(config)
            return _StubClient()

        monkeypatch.setattr(s3_store.boto3, "Session", lambda: SimpleNamespace(client=make_client))
        monkeypatch.setattr(uploader_module, "run_preflight", lambda *_, **__: None)
        monkeypatch.setattr(uploader_module.tracking, "define_step_key_metric_group", lambda *_, **__: None)
        args = SimpleNamespace(
            save=str(tmp_path),
            start_rollout_id=0,
            keep_recent_checkpoints=None,
            keep_checkpoint_every=None,
        )
        config = SimpleNamespace(
            save_upload_uri="s3://bucket/run",
            save_upload_allow_user_credentials=False,
            save_upload_max_lag_hours=None,
        )

        uploader = create_uploader(args, config, part_roots={"save": str(tmp_path)})
        try:
            assert len(client_configs) == 1
            assert client_configs[0].s3 is None
        finally:
            uploader.close()
            uploader._thread.join(timeout=5)


class TestRestart:
    def test_a_restart_uploads_the_outbox_and_skips_files_already_there(self, tmp_path):
        store = FakeObjectStore()
        commit_local_step(tmp_path, 0)
        first, _ = make_uploader(tmp_path, store)
        first.start()
        assert first.drain(timeout_s=10)
        # the driver died after the files but before the manifest
        del store.objects[manifest_key(0)]
        uploaded_before = list(store.uploaded_keys)

        second, _ = make_uploader(tmp_path, store)
        second.start()
        assert second.drain(timeout_s=10)

        assert store.uploaded_keys == uploaded_before
        assert list_remote_steps(store).committed == [0]

    def test_a_changed_object_is_uploaded_again(self, tmp_path):
        store = FakeObjectStore()
        commit_local_step(tmp_path, 0)
        first, _ = make_uploader(tmp_path, store)
        first.start()
        assert first.drain(timeout_s=10)
        del store.objects[manifest_key(0)]
        damaged_key = store.uploaded_keys[0]
        store.objects[damaged_key] = b"torn"

        second, _ = make_uploader(tmp_path, store)
        second.start()
        assert second.drain(timeout_s=10)

        assert store.uploaded_keys[-1] == damaged_key
        assert store.objects[damaged_key] != b"torn"


class TestRemoteManifestCommit:
    def test_an_existing_manifest_with_the_same_bytes_is_our_earlier_write(self):
        store = FakeObjectStore()
        commit_remote_manifest(store, step=1, body=b"{}")

        commit_remote_manifest(store, step=1, body=b"{}")

    def test_an_existing_manifest_with_other_bytes_is_another_writer(self):
        store = FakeObjectStore()
        store.objects[manifest_key(1)] = b'{"other": true}'

        with pytest.raises(ConflictingWriterError, match="another run"):
            commit_remote_manifest(store, step=1, body=b"{}")

    def test_another_writer_stops_uploads_and_the_run(self, tmp_path):
        """Uploading and pruning on would mix two runs' steps in one URI, and delete the other run's."""
        store = FakeObjectStore()
        store.objects[manifest_key(0)] = b'{"other": true}'
        uploader, _ = make_uploader(tmp_path, store, keep_recent=1, keep_every=100)
        uploader.start()
        commit_local_step(tmp_path, 0)
        uploader.submit(0)
        wait_until(lambda: not uploader._thread.is_alive())
        commit_local_step(tmp_path, 1)
        uploader.submit(1)

        assert not uploader.drain(timeout_s=1)
        with pytest.raises(UploadStoppedRunError, match="another run"):
            uploader.raise_if_run_must_stop()
        assert store.objects[manifest_key(0)] == b'{"other": true}'
        assert list_remote_steps(store).committed == [0]
        assert not [key for key in store.objects if key.startswith("data/step_000000000/")], "partial upload left"

    def test_a_crashed_uploader_stops_the_run(self, tmp_path, monkeypatch):
        """Nothing is retried after a crash, so training on would only pile up steps that are never uploaded."""
        uploader, _ = make_uploader(tmp_path, FakeObjectStore())

        def internal_error(queued):
            raise RuntimeError("corrupt local manifest")

        monkeypatch.setattr(uploader, "_upload_step", internal_error)
        uploader.start()
        commit_local_step(tmp_path, 0)
        uploader.submit(0)
        wait_until(lambda: not uploader._thread.is_alive())

        with pytest.raises(UploadStoppedRunError, match="internal error"):
            uploader.raise_if_run_must_stop()

    @pytest.mark.parametrize("key", [manifest_key(5), tombstone_key(5)])
    def test_a_run_that_would_save_uploaded_or_pruned_steps_again_is_refused(self, tmp_path, monkeypatch, key):
        """A pruned step is never uploaded again, so a run saving it again could not back it up."""
        store = FakeObjectStore()
        store.objects[key] = b"{}"
        monkeypatch.setattr(uploader_module, "open_object_store", lambda uri, retrier: store)
        monkeypatch.setattr(uploader_module, "run_preflight", lambda *_, **__: None)
        args = SimpleNamespace(
            save_upload_uri="s3://bucket/run", save_upload_allow_user_credentials=False, start_rollout_id=5
        )

        with pytest.raises(ValueError, match=r"already holds steps \[5\] \(committed or pruned\)"):
            create_uploader(args, args, part_roots={"save": str(tmp_path)})


class TestFailures:
    def test_access_denied_disables_uploads_and_a_later_probe_recovers(self, tmp_path):
        store = FakeObjectStore()
        store.faults["put_if_absent"].append(FatalStoreError("AccessDenied"))
        commit_local_step(tmp_path, 0)
        uploader, _ = make_uploader(tmp_path, store, cooldown_s=0.2)
        uploader.start()

        wait_until(lambda: list_remote_steps(store).committed == [0])

        assert uploader.metrics()[_STATE] == 0
        assert uploader.metrics()["checkpoint_upload/errors/fatal"] == 1
        assert uploader.drain(timeout_s=10)

    def test_retryable_failures_are_retried_and_counted(self, tmp_path):
        store = FakeObjectStore()
        store.faults["upload_file"] += [RetryableStoreError("SlowDown"), RetryableStoreError("503")]
        commit_local_step(tmp_path, 0)
        uploader, _ = make_uploader(tmp_path, store)
        uploader.start()

        assert uploader.drain(timeout_s=10)

        assert uploader.metrics()["checkpoint_upload/retries/retryable"] == 2
        assert list_remote_steps(store).committed == [0]

    def test_the_breaker_opens_after_consecutive_failed_steps(self, tmp_path):
        store = FakeObjectStore()
        store.faults["upload_file"] += [RetryableStoreError("503")] * 100
        commit_local_step(tmp_path, 0)
        uploader, _ = make_uploader(tmp_path, store, breaker_threshold=2, cooldown_s=3600)
        uploader.start()

        wait_until(lambda: uploader.metrics()[_STATE] == 2)

        assert uploader.pinned_steps() == {0}
        assert not uploader.drain(timeout_s=0)

    def test_a_step_whose_local_files_are_gone_is_given_up(self, tmp_path):
        store = FakeObjectStore()
        commit_local_step(tmp_path, 0)
        next((tmp_path / "step_000000000").rglob("*.distcp")).unlink()
        uploader, _ = make_uploader(tmp_path, store)
        uploader.start()

        assert uploader.drain(timeout_s=10)

        assert uploader.metrics()["checkpoint_upload/skipped_steps"] == 1
        assert list_remote_steps(store).committed == []

    def test_a_step_with_a_part_this_run_does_not_save_is_given_up(self, tmp_path):
        store = FakeObjectStore()
        commit_local_step(tmp_path, 0)
        uploader, _ = make_uploader(tmp_path, store, part_roots={"critic_save": str(tmp_path)})
        uploader.start()

        assert uploader.drain(timeout_s=10)

        assert uploader.metrics()["checkpoint_upload/skipped_steps"] == 1
        assert uploader.metrics()[_STATE] == 0


class TestBackpressure:
    @pytest.mark.parametrize(
        "keep_every, expected_remote", [(None, [0, 2]), (2, [0, 1, 2])], ids=["replaced", "milestone-kept"]
    )
    def test_a_newer_step_replaces_the_waiting_one_unless_it_is_a_milestone(
        self, tmp_path, keep_every, expected_remote
    ):
        store = BlockingStore(blocked_steps={0})
        uploader, _ = make_uploader(tmp_path, store, keep_every=keep_every)
        uploader.start()
        for step in range(3):
            commit_local_step(tmp_path, step)
        uploader.submit(0)
        assert store.started.wait(timeout=10)

        uploader.submit(1)
        uploader.submit(2)

        assert uploader.pinned_steps() == set(expected_remote)
        store.release.set()
        assert uploader.drain(timeout_s=10)
        assert list_remote_steps(store).committed == expected_remote

    def test_a_pinned_step_is_never_replaced(self, tmp_path):
        store = BlockingStore(blocked_steps={0})
        uploader, _ = make_uploader(tmp_path, store)
        uploader.start()
        for step in range(3):
            commit_local_step(tmp_path, step)
        checkpoint_retention.pin_step(str(tmp_path), step=1)
        uploader.submit(0)
        assert store.started.wait(timeout=10)

        uploader.submit(1)
        uploader.submit(2)

        store.release.set()
        assert uploader.drain(timeout_s=10)
        assert list_remote_steps(store).committed == [0, 1, 2]

    def test_a_failed_step_replaced_by_a_newer_one_leaves_no_partial_upload(self, tmp_path):
        store = _RolloutStateFailsAfterTheModel()
        commit_local_step(tmp_path, 0)
        uploader, _ = make_uploader(tmp_path, store, cooldown_s=0.2)
        uploader.start()
        wait_until(lambda: uploader.metrics()[_STATE] == uploader_module._STATES.index("disabled"))
        assert any("/step_000000000/" in key for key in store.objects), "one of its two files went up"

        commit_local_step(tmp_path, 1)
        uploader.submit(1)

        assert uploader.drain(timeout_s=10)
        assert list_remote_steps(store).committed == [1]
        assert not any("/step_000000000/" in key for key in store.objects)


class _RolloutStateFailsAfterTheModel(FakeObjectStore):
    """The first upload of a step's `rollout/state.pt` fails once its model file is stored, so the step leaves a
    partial upload behind."""

    def __init__(self) -> None:
        super().__init__()
        self.failed = False

    def upload_file(self, local_path, key, *, checksum):
        if key.endswith("rollout/state.pt") and not self.failed:
            self.failed = True
            wait_until(lambda: any(k.endswith("model.distcp") for k in self.objects))
            raise FatalStoreError("AccessDenied")
        return super().upload_file(local_path, key, checksum=checksum)


class TestRemoteRetention:
    def test_old_remote_steps_are_tombstoned_then_deleted(self, tmp_path):
        store = FakeObjectStore()
        uploader, _ = make_uploader(tmp_path, store, keep_recent=2, keep_every=100)
        uploader.start()
        for step in range(5):
            commit_local_step(tmp_path, step)
        checkpoint_retention.pin_step(str(tmp_path), step=1)

        _upload(uploader, *range(5))

        assert list_remote_steps(store).committed == [1, 3, 4]
        assert all(store.head(tombstone_key(step)) for step in (0, 2))
        assert not any("/step_000000000/" in key or "/step_000000002/" in key for key in store.objects)

    def test_a_pin_is_recorded_remotely_and_kept_by_a_run_with_another_save_dir(self, tmp_path):
        """A run resuming into the same URI from a fresh --save has none of the first run's local pins."""
        store = FakeObjectStore()
        first_save, second_save = tmp_path / "a", tmp_path / "b"
        first_save.mkdir()
        second_save.mkdir()
        first, _ = make_uploader(first_save, store, keep_recent=2, keep_every=100)
        first.start()
        for step in range(3):
            commit_local_step(first_save, step)
        checkpoint_retention.pin_step(str(first_save), step=1)
        _upload(first, *range(3))
        first.close()
        keys = list(store.objects)
        assert keys.index(pin_key(1)) < keys.index(manifest_key(1))

        second, _ = make_uploader(second_save, store, keep_recent=2, keep_every=100)
        second.start()
        for step in range(3, 6):
            commit_local_step(second_save, step)
        _upload(second, *range(3, 6))

        assert list_remote_steps(store).committed == [1, 4, 5]

    def test_a_step_pinned_after_its_upload_is_kept_remotely(self, tmp_path):
        store = FakeObjectStore()
        uploader, _ = make_uploader(tmp_path, store, keep_recent=1, keep_every=100)
        uploader.start()
        commit_local_step(tmp_path, 0)
        _upload(uploader, 0)
        checkpoint_retention.pin_step(str(tmp_path), step=0)
        for step in (1, 2):
            commit_local_step(tmp_path, step)
        _upload(uploader, 1, 2)

        assert pin_key(0) in store.objects
        assert list_remote_steps(store).committed == [0, 2]

    def test_a_tombstoned_step_is_never_committed_again(self, tmp_path):
        store = FakeObjectStore()
        store.objects[tombstone_key(0)] = b""
        commit_local_step(tmp_path, 0)
        uploader, _ = make_uploader(tmp_path, store)
        uploader.start()

        uploader.submit(0)

        assert uploader.drain(timeout_s=10)
        assert manifest_key(0) not in store.objects
        assert uploader.metrics()["checkpoint_upload/skipped_steps"] == 1

    def test_an_interrupted_deletion_is_finished_after_the_next_upload(self, tmp_path):
        store = FakeObjectStore()
        uploader, _ = make_uploader(tmp_path, store, keep_recent=1, keep_every=100)
        uploader.start()
        for step in range(3):
            commit_local_step(tmp_path, step)
        _upload(uploader, 0)
        store.faults["delete_many"] += [FatalStoreError("AccessDenied")]

        _upload(uploader, 1)
        assert manifest_key(0) in store.objects and tombstone_key(0) in store.objects
        _upload(uploader, 2)

        assert manifest_key(0) not in store.objects
        assert list_remote_steps(store).committed == [2]


class TestMaxLag:
    def test_a_step_older_than_the_limit_stops_the_run(self, tmp_path):
        store = BlockingStore(blocked_steps={0})
        commit_local_step(tmp_path, 0)
        committed_at = read_manifest(tmp_path, 0)["created_at"]
        now = [committed_at]
        uploader, _ = make_uploader(tmp_path, store, max_lag_s=3600, clock=lambda: now[0])
        uploader.start()
        assert store.started.wait(timeout=10)

        uploader.raise_if_run_must_stop()
        now[0] = committed_at + 7200
        with pytest.raises(UploadStoppedRunError, match="for 2.00 h"):
            uploader.raise_if_run_must_stop()

        store.release.set()
        assert uploader.drain(timeout_s=10)
        uploader.raise_if_run_must_stop()

    def test_lag_survives_newer_commits_replacing_the_waiting_step(self, tmp_path):
        """With saves more often than the limit and no upload finishing, each commit replaces the waiting step; the
        clock must keep counting from the oldest step not uploaded."""
        for step in range(3):
            commit_local_step(tmp_path, step)
        committed_at = read_manifest(tmp_path, 0)["created_at"]
        now = [committed_at]
        # never started: nothing uploads, so every submit replaces the waiting step
        uploader, _ = make_uploader(tmp_path, FakeObjectStore(), max_lag_s=3600, clock=lambda: now[0])
        for step in range(3):
            uploader.submit(step)
            now[0] += 3600

        assert uploader.pinned_steps() == {2}
        with pytest.raises(UploadStoppedRunError, match="for 3.00 h"):
            uploader.raise_if_run_must_stop()
        uploader.close()

    def test_lag_of_a_step_from_before_a_restart_counts_from_the_restart(self, tmp_path):
        """Otherwise a long outage before the restart would stop every restart at its first commit."""
        store = BlockingStore(blocked_steps={0})
        commit_local_step(tmp_path, 0)
        restarted_at = read_manifest(tmp_path, 0)["created_at"] + 8 * 3600
        uploader, _ = make_uploader(tmp_path, store, max_lag_s=3600, clock=lambda: restarted_at)
        uploader.start()
        assert store.started.wait(timeout=10)

        uploader.raise_if_run_must_stop()

        store.release.set()
        assert uploader.drain(timeout_s=10)


class TestDrain:
    def test_queued_files_never_start_after_the_drain_times_out(self, tmp_path):
        """Interpreter exit joins the file pool, so files still queued would keep the process alive."""
        store = BlockingStore(blocked_steps={0})
        commit_local_step(tmp_path, 0, {f"model_{i}.distcp": bytes([i]) for i in range(12)})
        uploader, _ = make_uploader(tmp_path, store)
        uploader.start()
        assert store.started.wait(timeout=10)

        assert not uploader.drain(timeout_s=0.1)
        assert store.uploads_stopped, "files in flight stop before their next part"
        store.release.set()
        wait_until(lambda: not uploader._thread.is_alive())

        assert len(store.uploaded_keys) <= uploader_module._FILE_CONCURRENCY
        assert manifest_key(0) not in store.objects
        assert uploader.metrics()[_STATE] == uploader_module._STATES.index("ok"), "a closed uploader is not failing"
        assert any("/step_000000000/" in key for key in store.objects), "kept for the restart to skip"

    def test_an_uploader_never_drained_stops_queued_files_at_interpreter_exit(self, tmp_path):
        """An abnormal exit skips drain(); the exit hook still closes the uploader before the file pool is joined."""
        store = BlockingStore(blocked_steps={0})
        commit_local_step(tmp_path, 0, {f"model_{i}.distcp": bytes([i]) for i in range(12)})
        uploader, _ = make_uploader(tmp_path, store)
        uploader.start()
        assert store.started.wait(timeout=10)
        hooks = [getattr(hook, "func", hook) for hook in threading._threading_atexits]
        # threading runs its exit hooks last-registered first
        assert hooks.index(uploader.close) > hooks.index(concurrent.futures.thread._python_exit)

        uploader.close()
        store.release.set()
        wait_until(lambda: not uploader._thread.is_alive())

        assert len(store.uploaded_keys) <= uploader_module._FILE_CONCURRENCY
        assert manifest_key(0) not in store.objects

    def test_a_step_replaced_while_the_thread_waited_is_discarded_on_the_way_out(self, tmp_path):
        store = _RolloutStateFailsAfterTheModel()
        commit_local_step(tmp_path, 0)
        uploader, _ = make_uploader(tmp_path, store, cooldown_s=3600)
        uploader.start()
        wait_until(lambda: uploader.metrics()[_STATE] == uploader_module._STATES.index("disabled"))
        assert any("/step_000000000/" in key for key in store.objects), "its model file went up"
        commit_local_step(tmp_path, 1)
        uploader.submit(1)

        assert not uploader.drain(timeout_s=0.1)
        wait_until(lambda: not uploader._thread.is_alive())

        assert not any("/step_000000000/" in key for key in store.objects)


def test_the_remote_manifest_is_deterministic(tmp_path):
    store = FakeObjectStore()
    commit_local_step(tmp_path, 0)
    uploader, _ = make_uploader(tmp_path, store)
    uploader.start()
    assert uploader.drain(timeout_s=10)

    body = store.objects[manifest_key(0)]

    assert json.loads(body)["checksum_algorithm"] == "SHA256"
    commit_remote_manifest(store, step=0, body=body)


def test_a_failed_file_upload_waits_for_the_running_ones_before_the_step_is_discarded():
    """A discard or retry racing uploads still sending to the same keys would leave orphans behind."""
    release = threading.Event()
    with ThreadPoolExecutor(max_workers=2) as pool:
        running = pool.submit(release.wait)
        failing = pool.submit(lambda: (_ for _ in ()).throw(RetryableStoreError("503")))
        queued = pool.submit(lambda: None)
        threading.Timer(0.2, release.set).start()

        uploader_module._wait_all_or_cancel([running, failing, queued])

        assert running.done() and failing.done()
        assert queued.cancelled() or queued.done()


class TestRemoteLeases:
    @staticmethod
    def _store_with_steps(steps) -> FakeObjectStore:
        store = FakeObjectStore()
        for step in steps:
            commit_remote_manifest(store, step=step, body=b"{}")
            store.put(f"data/step_{step:09d}/run-0/aa/save/model.distcp", b"w")
        return store

    def _prune(self, store):
        prune_remote_steps(store, saved_step=9, keep_recent=2, keep_every=100, pinned_locally=lambda step: False)

    def test_a_leased_remote_step_survives_remote_retention(self):
        store = self._store_with_steps(range(1, 10))
        acquire_remote_lease(store, 4, reader_id="eval-a", ttl_s=3600)

        self._prune(store)

        assert list_remote_steps(store).committed == [4, 8, 9]
        assert tombstone_key(4) not in store.objects

    def test_an_expired_or_released_remote_lease_lets_the_step_go_and_expired_ones_are_deleted(self):
        store = self._store_with_steps(range(1, 10))
        acquire_remote_lease(store, 3, reader_id="eval-a", ttl_s=-1)
        acquire_remote_lease(store, 4, reader_id="eval-b", ttl_s=3600)
        release_remote_lease(store, 4, reader_id="eval-b")

        self._prune(store)

        assert list_remote_steps(store).committed == [8, 9]
        assert lease_key(3, reader_id="eval-a") not in store.objects

    def test_an_expired_lease_of_a_kept_step_is_left_for_its_renewal(self):
        """A reader may renew the lease under the same key between the read and a delete."""
        store = self._store_with_steps(range(1, 10))
        acquire_remote_lease(store, 9, reader_id="eval-a", ttl_s=-1)

        self._prune(store)

        assert lease_key(9, reader_id="eval-a") in store.objects

    def test_a_lease_released_while_it_is_read_lets_the_step_go(self, monkeypatch):
        store = self._store_with_steps(range(1, 10))
        acquire_remote_lease(store, 3, reader_id="eval-a", ttl_s=3600)
        key, get = lease_key(3, reader_id="eval-a"), store.get

        def released_meanwhile(read_key):
            if read_key == key:
                release_remote_lease(store, 3, reader_id="eval-a")
                raise FatalStoreError("NoSuchKey")
            return get(read_key)

        monkeypatch.setattr(store, "get", released_meanwhile)
        self._prune(store)

        assert list_remote_steps(store).committed == [8, 9]

    def test_a_reader_id_that_is_not_one_path_component_is_refused(self):
        """``_leases/step_N/a/b.json`` is never read as a lease, so prune would delete the step under the reader."""
        with pytest.raises(ValueError, match="single file name"):
            acquire_remote_lease(FakeObjectStore(), 4, reader_id="a/b", ttl_s=3600)

    def test_an_unreadable_remote_lease_keeps_its_step(self):
        store = self._store_with_steps(range(1, 10))
        store.put(lease_key(4, reader_id="eval-a"), b"{not json")

        self._prune(store)

        assert list_remote_steps(store).committed == [4, 8, 9]

    def test_a_tombstone_left_behind_never_deletes_a_leased_step(self):
        store = self._store_with_steps(range(1, 10))
        store.put_if_absent(tombstone_key(4), b"")  # an earlier prune could not take it back
        acquire_remote_lease(store, 4, reader_id="eval-a", ttl_s=3600)

        self._prune(store)

        assert manifest_key(4) in store.objects

    def test_a_failed_lease_check_takes_the_tombstone_back(self, monkeypatch):
        """A tombstone left unchecked would make the next prune delete a step a reader may hold."""
        store = self._store_with_steps(range(1, 4))
        real_list = store.list

        def list_failing_for_leases(prefix):
            if prefix.startswith("_leases/step_000000001"):
                raise FatalStoreError("AccessDenied")
            return real_list(prefix)

        monkeypatch.setattr(store, "list", list_failing_for_leases)
        prune_remote_steps(store, saved_step=3, keep_recent=1, keep_every=100, pinned_locally=lambda step: False)

        assert tombstone_key(1) not in store.objects
        assert 1 in list_remote_steps(store).committed

    def test_a_remote_lease_taken_after_the_sweep_keeps_the_step(self, monkeypatch):
        """The tombstone goes first, so a reader leasing in between is seen and the tombstone is taken back."""
        store = self._store_with_steps(range(1, 4))
        real_put_if_absent = store.put_if_absent

        def lease_with_the_tombstone(key, body):
            created = real_put_if_absent(key, body)
            if key == tombstone_key(1):
                acquire_remote_lease(store, 1, reader_id="late", ttl_s=3600)
            return created

        monkeypatch.setattr(store, "put_if_absent", lease_with_the_tombstone)
        prune_remote_steps(store, saved_step=3, keep_recent=1, keep_every=100, pinned_locally=lambda step: False)

        assert list_remote_steps(store).committed == [1, 3]
        assert remote_leased_steps(store, now=0.0) == frozenset({1})


class TestEvalResults:
    def test_eval_results_go_up_with_the_next_step_and_are_never_replaced(self, tmp_path):
        store = FakeObjectStore()
        store.put_if_absent("_evals/step_000000000/math.json", b"recorded remotely first")
        record_eval_result(tmp_path, 0, suite="aime", result={"accuracy": 0.5})
        record_eval_result(tmp_path, 0, suite="math", result={"accuracy": 0.7})
        commit_local_step(tmp_path, 1)
        uploader, _ = make_uploader(tmp_path, store)
        uploader.start()

        assert uploader.drain(timeout_s=10)

        assert json.loads(store.objects["_evals/step_000000000/aime.json"])["result"] == {"accuracy": 0.5}
        assert store.objects["_evals/step_000000000/math.json"] == b"recorded remotely first"

    def test_a_remote_result_is_recorded_at_most_once(self):
        store = FakeObjectStore()
        record_remote_eval_result(store, 3, suite="aime", result={"accuracy": 0.5})

        with pytest.raises(FileExistsError):
            record_remote_eval_result(store, 3, suite="aime", result={"accuracy": 0.9})
        assert json.loads(store.objects["_evals/step_000000003/aime.json"])["result"] == {"accuracy": 0.5}


def test_a_closed_uploader_drains_at_once_instead_of_waiting_out_the_timeout(tmp_path):
    """After another writer stops the uploads nothing more is sent; the last rollout must not wait 30 minutes."""
    commit_local_step(tmp_path, 0)
    store = FakeObjectStore()
    uploader, _ = make_uploader(tmp_path, store)
    uploader.submit(0)
    uploader.close()

    started = time.monotonic()
    assert not uploader.drain(timeout_s=60)
    assert time.monotonic() - started < 10


def test_a_second_drain_returns_the_first_result_without_new_requests(tmp_path):
    """The last rollout drains and exit drains again after retries stopped; a blip then must not fail the run."""
    store = FakeObjectStore()
    uploader, _ = make_uploader(tmp_path, store)
    assert uploader.drain(timeout_s=1)
    store.faults["list"].append(RetryableStoreError("503"))

    assert uploader.drain(timeout_s=1)
