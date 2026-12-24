from types import SimpleNamespace

import pytest
from tests.fast.utils.checkpoint_service.upload.upload_fixtures import (
    FakeObjectStore,
    commit_local_step,
    make_uploader,
)

from miles.utils.checkpoint_service.upload import download
from miles.utils.checkpoint_service.upload.download import download_committed_step, resolve_remote_load
from miles.utils.checkpoint_service.upload.remote_layout import (
    acquire_remote_lease,
    list_remote_steps,
    manifest_key,
    read_remote_manifest,
    tombstone_key,
)


def _remote_with_steps(tmp_path, *steps) -> FakeObjectStore:
    store = FakeObjectStore()
    save = tmp_path / "save"
    for step in steps:
        commit_local_step(save, step)
    # every step a milestone, so the outbox keeps them all
    uploader, _ = make_uploader(save, store, keep_every=1)
    uploader.start()
    assert uploader.drain(timeout_s=10)
    return store


class TestDownload:
    def test_later_adapter_download_reuses_a_manifest_published_during_transfer(self, tmp_path, monkeypatch):
        store = _remote_with_steps(tmp_path, 3)
        cache = tmp_path / "dl"
        transfer = download._download_files
        published = []

        def finish_second(store, manifest, partial):
            transfer(store, manifest, partial)
            # Let a concurrent launch publish after this transfer missed the cache but before it renames.
            monkeypatch.setattr(download, "_download_files", transfer)
            _, winner, _ = download_committed_step(store, download_dir=cache, step=3, isolate_manifest=True)
            published.append(winner.stat().st_ino)

        monkeypatch.setattr(download, "_download_files", finish_second)
        _, final, _ = download_committed_step(store, download_dir=cache, step=3, isolate_manifest=True)
        assert published == [final.stat().st_ino]

    def test_a_download_never_deletes_unowned_step_or_staging_directories(self, tmp_path):
        store = _remote_with_steps(tmp_path, 0)
        cache = tmp_path / "dl"
        paths = [cache / name / "weights" for name in ("step_000000000", "step_000000000.partial")]
        for path in paths:
            path.parent.mkdir(parents=True)
            path.write_bytes(b"original")

        with pytest.raises(ValueError, match="Refusing to replace"):
            download_committed_step(store, download_dir=cache, step=0)
        assert all(path.read_bytes() == b"original" for path in paths)

    @pytest.mark.parametrize("marker", ["{}", "", None])
    def test_repair_preserves_files_outside_the_download_inventory(self, tmp_path, marker):
        store = _remote_with_steps(tmp_path, 0)
        cache = tmp_path / "dl"
        _, step, _ = download_committed_step(store, download_dir=cache, step=0)
        if marker is not None:
            (step / "remote_manifest.json").write_text(marker)
        (step / "save/iter_0000000/model.distcp").unlink()
        unrelated = step / "unrelated"
        unrelated.write_bytes(b"keep")
        with pytest.raises(ValueError, match="Refusing to replace"):
            download_committed_step(store, download_dir=cache, step=0)
        assert unrelated.read_bytes() == b"keep"

    def test_the_newest_step_is_downloaded_and_renamed_into_place(self, tmp_path):
        store = _remote_with_steps(tmp_path, 0, 1)

        step, step_dir, rejected = download_committed_step(store, download_dir=tmp_path / "dl", step=None)

        assert (step, step_dir, rejected) == (1, tmp_path / "dl" / "step_000000001", [])
        assert (step_dir / "save" / "iter_0000000" / "model.distcp").read_bytes() == b"weights of 1"
        assert not (tmp_path / "dl" / "step_000000001.partial").exists()

    def test_a_newest_step_failing_verification_falls_back_to_the_previous_one(self, tmp_path, caplog):
        store = _remote_with_steps(tmp_path, 0, 1)
        key = read_remote_manifest(store, 1)["files"]["save"][0]["key"]
        store.objects[key] = b"corrupt"

        step, step_dir, rejected = download_committed_step(store, download_dir=tmp_path / "dl", step=None)

        assert (step, step_dir.name, rejected) == (0, "step_000000000", [1])
        assert "RESUMING FROM THE EARLIER STEP 0" in caplog.text

    def test_a_named_step_failing_verification_is_an_error(self, tmp_path):
        store = _remote_with_steps(tmp_path, 0, 1)
        del store.objects[read_remote_manifest(store, 0)["files"]["save"][0]["key"]]

        with pytest.raises(ValueError, match="step 0 fails verification"):
            download_committed_step(store, download_dir=tmp_path / "dl", step=0)

    def test_bytes_corrupted_in_transit_are_rejected(self, tmp_path, monkeypatch):
        store = _remote_with_steps(tmp_path, 0)
        monkeypatch.setattr(store, "download_file", lambda key, path: path.write_bytes(b"x" * 12))

        with pytest.raises(ValueError, match="another size or checksum"):
            download_committed_step(store, download_dir=tmp_path / "dl", step=None)
        assert not (tmp_path / "dl" / "step_000000000").exists()

    def test_a_file_damaged_in_transit_is_downloaded_again_before_the_step_is_given_up(self, tmp_path, monkeypatch):
        """The remote copy was verified first, so falling back to an older step would throw away a good one."""
        store = _remote_with_steps(tmp_path, 0, 1)
        download_file, torn = store.download_file, []

        def tear_once(key, path):
            download_file(key, path)
            if not torn:
                torn.append(key)
                path.write_bytes(b"x" * path.stat().st_size)

        monkeypatch.setattr(store, "download_file", tear_once)

        step, _, rejected = download_committed_step(store, download_dir=tmp_path / "dl", step=None)

        assert (step, rejected) == (1, [])

    def test_a_download_record_emptied_by_a_power_loss_downloads_again(self, tmp_path):
        store = _remote_with_steps(tmp_path, 0)
        _, step_dir, _ = download_committed_step(store, download_dir=tmp_path / "dl", step=None)
        (step_dir / "remote_manifest.json").write_text("")

        assert download_committed_step(store, download_dir=tmp_path / "dl", step=None)[1] == step_dir

    def test_a_finished_download_damaged_since_is_downloaded_again(self, tmp_path):
        store = _remote_with_steps(tmp_path, 0)
        _, step_dir, _ = download_committed_step(store, download_dir=tmp_path / "dl", step=None)
        model = step_dir / "save" / "iter_0000000" / "model.distcp"
        model.write_bytes(b"x" * len(model.read_bytes()))  # same size, other bytes

        download_committed_step(store, download_dir=tmp_path / "dl", step=None)

        assert model.read_bytes() == b"weights of 0"

    def test_a_finished_download_is_reused(self, tmp_path, monkeypatch):
        store = _remote_with_steps(tmp_path, 0)
        download_committed_step(store, download_dir=tmp_path / "dl", step=None)
        monkeypatch.setattr(store, "download_file", lambda *_: pytest.fail("downloaded again"))

        download_committed_step(store, download_dir=tmp_path / "dl", step=None)


class TestResolveRemoteLoad:
    def _args(self, tmp_path, **overrides):
        return SimpleNamespace(
            **{
                "load": "s3://bucket/run",
                "load_download_dir": str(tmp_path / "dl"),
                "load_download_range_concurrency": None,
                "critic_load": None,
                "save": None,
                "critic_save": None,
                "save_upload_uri": None,
                **overrides,
            }
        )

    def test_a_remote_load_becomes_the_downloaded_checkpoint_root(self, tmp_path, monkeypatch):
        store = _remote_with_steps(tmp_path, 4)
        monkeypatch.setattr(download, "open_object_store", lambda uri, retrier, download_range_concurrency=None: store)
        args = self._args(tmp_path)

        resolve_remote_load(args)

        assert args.load == str(tmp_path / "dl" / "step_000000004" / "save")
        assert args.critic_load is None

    def test_load_download_range_concurrency_is_forwarded_to_open_object_store(self, tmp_path, monkeypatch):
        store = _remote_with_steps(tmp_path, 4)
        opened_calls = []

        def fake_open(uri, *, retrier, download_range_concurrency=None):
            opened_calls.append((uri, download_range_concurrency))
            return store

        monkeypatch.setattr(download, "open_object_store", fake_open)
        args = self._args(tmp_path, load_download_range_concurrency=128)

        resolve_remote_load(args)

        assert opened_calls == [("s3://bucket/run", 128)]

    @pytest.mark.parametrize(
        "overrides, message",
        [
            (
                {"load": None, "load_download_dir": None, "load_download_range_concurrency": 64},
                "--load-download-range-concurrency is only used with an s3:// --load",
            ),
            (
                {"load": "/local/ckpt", "load_download_dir": None, "load_download_range_concurrency": 64},
                "--load-download-range-concurrency is only used with an s3:// --load",
            ),
            (
                {"load": "gs://bucket/run", "load_download_range_concurrency": 64},
                "--load-download-range-concurrency is only supported for s3://",
            ),
            (
                {"load_download_range_concurrency": 0},
                "--load-download-range-concurrency must be a positive integer",
            ),
            (
                {"load_download_range_concurrency": -4},
                "--load-download-range-concurrency must be a positive integer",
            ),
            (
                {"load_download_range_concurrency": True},
                "--load-download-range-concurrency must be a positive integer",
            ),
        ],
        ids=["no-load", "local-load", "gcs-load", "zero", "negative", "bool"],
    )
    def test_invalid_or_misplaced_load_download_range_concurrency_is_refused(
        self, tmp_path, monkeypatch, overrides, message
    ):
        """A silent no-op on local/GCS loads or a non-positive concurrency must fail before opening a store."""
        monkeypatch.setattr(download, "open_object_store", lambda *_, **__: pytest.fail("opened store"))

        with pytest.raises(ValueError, match=message):
            resolve_remote_load(self._args(tmp_path, **overrides))

    def test_a_remote_load_needs_a_download_dir(self, tmp_path):
        with pytest.raises(ValueError, match="--load-download-dir"):
            resolve_remote_load(self._args(tmp_path, load_download_dir=None))

    def test_a_local_load_is_left_alone(self, tmp_path):
        args = self._args(tmp_path, load=str(tmp_path), load_download_dir=None)

        resolve_remote_load(args)

        assert args.load == str(tmp_path)

    def test_resuming_into_the_same_uri_deletes_a_step_that_failed_verification(self, tmp_path, monkeypatch):
        """The run saves that step again; its manifest or a tombstone would refuse the upload forever."""
        store = _remote_with_steps(tmp_path, 0, 1)
        store.objects[read_remote_manifest(store, 1)["files"]["save"][0]["key"]] = b"corrupt"
        monkeypatch.setattr(download, "open_object_store", lambda uri, retrier, download_range_concurrency=None: store)

        resolve_remote_load(self._args(tmp_path, save_upload_uri="s3://bucket/run/"))

        assert list_remote_steps(store).committed == [0]
        assert not any("step_000000001" in key for key in store.objects)

    @pytest.mark.parametrize("cause", ["leased", "local"])
    def test_a_failed_step_that_is_leased_or_intact_remotely_stops_the_run(self, tmp_path, monkeypatch, cause):
        """The run would save that step again, and the tombstone a kept step needs would refuse its upload."""
        store = _remote_with_steps(tmp_path, 0, 1)
        if cause == "leased":
            store.objects[read_remote_manifest(store, 1)["files"]["save"][0]["key"]] = b"corrupt"
            acquire_remote_lease(store, 1, reader_id="eval", ttl_s=3600)
        else:
            download_file = store.download_file
            monkeypatch.setattr(
                store,
                "download_file",
                lambda key, path: path.write_bytes(b"torn") if "step_000000001" in key else download_file(key, path),
            )
        monkeypatch.setattr(download, "open_object_store", lambda uri, retrier, download_range_concurrency=None: store)

        with pytest.raises(ValueError, match="leases it" if cause == "leased" else "remote copy is intact"):
            resolve_remote_load(self._args(tmp_path, save_upload_uri="s3://bucket/run/"))

        assert manifest_key(1) in store.objects and tombstone_key(1) not in store.objects

    @pytest.mark.parametrize("arg, flag", [("save", "--save"), ("critic_save", "--critic-save")])
    def test_a_download_dir_inside_a_save_dir_is_refused(self, tmp_path, arg, flag):
        """The first commit removes every save dir's step directories that have no manifest, as a download has."""
        with pytest.raises(ValueError, match=f"inside {flag} "):
            resolve_remote_load(self._args(tmp_path, **{arg: str(tmp_path)}))

    def test_a_newer_tombstone_refuses_the_resume_before_a_failed_step_is_deleted(self, tmp_path, monkeypatch):
        """The uploader refuses tombstoned steps too; deleting the newest first would lose it for nothing."""
        store = _remote_with_steps(tmp_path, 0, 1, 2)
        store.objects[read_remote_manifest(store, 2)["files"]["save"][0]["key"]] = b"corrupt"
        store.objects[tombstone_key(1)] = b""
        monkeypatch.setattr(download, "open_object_store", lambda uri, retrier, download_range_concurrency=None: store)

        with pytest.raises(ValueError, match=r"newer steps \[1\]"):
            resolve_remote_load(self._args(tmp_path, save_upload_uri="s3://bucket/run"))

        assert manifest_key(2) in store.objects

    def test_resuming_an_older_step_into_the_same_uri_is_refused_before_training(self, tmp_path, monkeypatch):
        store = _remote_with_steps(tmp_path, 0, 1)
        monkeypatch.setattr(download, "open_object_store", lambda uri, retrier, download_range_concurrency=None: store)

        with pytest.raises(ValueError, match=r"newer steps \[1\] \(committed or pruned\) again"):
            resolve_remote_load(self._args(tmp_path, save_upload_uri="s3://bucket/run", ckpt_step=0))
