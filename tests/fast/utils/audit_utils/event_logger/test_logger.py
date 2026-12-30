import weakref
from pathlib import Path
from typing import Any

import pytest

from miles.utils.audit_utils.event_logger import logger as event_logger_module
from miles.utils.audit_utils.event_logger.logger import EVENTS_DIRNAME, EventLogger, EventReader, detect_fuse_mount
from miles.utils.audit_utils.event_logger.models import MetricEvent, TrainEngineLocalWeightChecksumEvent
from miles.utils.audit_utils.process_identity import SimpleProcessIdentity


class TestEventsDirectoryName:
    def test_events_directory_name_matches_the_on_disk_contract(self) -> None:
        """The exported events directory name remains compatible with stored audit data."""
        assert EVENTS_DIRNAME == "events"


class TestEventReaderSelection:
    def test_selected_reads_do_not_retain_unrelated_checksum_payloads(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Progress readers retain metrics without caching large checksum histories."""
        writer = EventLogger(log_dir=tmp_path, source=SimpleProcessIdentity(component="main"))
        writer.log(MetricEvent, {"rollout_id": 1, "metrics": {"train/grad_norm": 1.0}}, print_log=False)
        writer.log(
            TrainEngineLocalWeightChecksumEvent,
            {
                "rollout_id": 1,
                "state": {"param_hashes": {"weight": "x" * 100000}, "buffer_hashes": {}, "optimizer_hashes": []},
            },
            print_log=False,
        )
        original = event_logger_module._event_adapter.validate_json
        unrelated: list[weakref.ReferenceType] = []

        def validate_json(data: bytes, **kwargs: Any) -> Any:
            event = original(data, **kwargs)
            if isinstance(event, TrainEngineLocalWeightChecksumEvent):
                unrelated.append(weakref.ref(event))
            return event

        monkeypatch.setattr(event_logger_module._event_adapter, "validate_json", validate_json)
        reader = EventReader(tmp_path, event_types=(MetricEvent,))
        [metric] = reader.read()
        assert metric.rollout_id == 1
        assert unrelated and all(reference() is None for reference in unrelated)
        assert reader.read() == [metric]
        assert len(EventReader(tmp_path).read()) == 2

    def test_selected_reads_still_reject_malformed_events_in_strict_mode(self, tmp_path: Path) -> None:
        """Selecting event types must not bypass strict event validation."""
        (tmp_path / "events.jsonl").write_text('{"type":"unknown"}\n')
        with pytest.raises(ValueError):
            EventReader(tmp_path, strict=True, event_types=(MetricEvent,)).read()


class TestDetectFuseMount:
    @staticmethod
    def _write_mounts(tmp_path: Path, lines: list[str]) -> Path:
        mounts = tmp_path / "mounts"
        mounts.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return mounts

    @pytest.mark.parametrize(
        ("mount_line", "target", "expected"),
        [
            # GKE gcs-fuse-csi-driver mounts buckets with bare fstype "fuse" and source "<bucketName>".
            ("gcs-bucket /gcs fuse rw,nosuid,nodev 0 0", "/gcs/run/ckpt/events", ("fuse", "/gcs")),
            ("gcs-bucket /gcs fuse.gcsfuse rw,nosuid 0 0", "/gcs/run/ckpt/events", ("fuse.gcsfuse", "/gcs")),
            ("my-bucket /mnt/s3 fuse.s3fs rw 0 0", "/mnt/s3/ckpts/events", ("fuse.s3fs", "/mnt/s3")),
            ("s3-bucket /s3mp fuse.mountpoint-s3 rw 0 0", "/s3mp/a/b", ("fuse.mountpoint-s3", "/s3mp")),
            ("blob /mnt/az fuse.blobfuse2 rw 0 0", "/mnt/az/events", ("fuse.blobfuse2", "/mnt/az")),
            ("bucket /mnt/my\\040gcs gcsfuse rw 0 0", "/mnt/my gcs/run/events", ("gcsfuse", "/mnt/my gcs")),
        ],
    )
    def test_detects_fuse_and_object_store_mounts(
        self, tmp_path: Path, mount_line: str, target: str, expected: tuple[str, str]
    ) -> None:
        mounts = self._write_mounts(tmp_path, ["/dev/sda1 / ext4 rw 0 0", mount_line])
        assert detect_fuse_mount(target, mounts_path=mounts) == expected

    def test_ignores_local_filesystems_and_prefix_collisions(self, tmp_path: Path) -> None:
        mounts = self._write_mounts(
            tmp_path,
            [
                "/dev/sda1 / ext4 rw 0 0",
                "tmpfs /tmp tmpfs rw 0 0",
                "gcs-bucket /gcs fuse rw 0 0",
                "tmpfs /gcs/local_tmp tmpfs rw 0 0",
            ],
        )
        assert detect_fuse_mount("/tmp/events", mounts_path=mounts) is None
        assert detect_fuse_mount("/gcs_local/events", mounts_path=mounts) is None
        # More specific nested tmpfs mount overrides parent fuse mount.
        assert detect_fuse_mount("/gcs/local_tmp/events", mounts_path=mounts) is None

    def test_resolves_symlinks_to_fuse_mount_and_handles_missing_proc_mounts(self, tmp_path: Path) -> None:
        real_dir = tmp_path / "gcs_mount"
        sub_dir = real_dir / "sub"
        sub_dir.mkdir(parents=True)
        link = tmp_path / "ckpt_link"
        link.symlink_to(real_dir)
        sub_link = tmp_path / "sub_link"
        sub_link.symlink_to(sub_dir)
        mounts = self._write_mounts(
            tmp_path,
            ["/dev/sda1 / ext4 rw 0 0", f"gcs-bucket {real_dir} fuse rw 0 0"],
        )
        assert detect_fuse_mount(link / "run1" / "events", mounts_path=mounts) == ("fuse", str(real_dir))
        # Parent traversal after a symlink resolves through the symlink target (real_dir/events),
        # even when the leaf directory does not exist yet.
        assert detect_fuse_mount(sub_link / ".." / "events", mounts_path=mounts) == ("fuse", str(real_dir))
        assert detect_fuse_mount(real_dir / "events", mounts_path=tmp_path / "does_not_exist") is None

    def test_returns_none_on_permission_error_or_symlink_loop(self, tmp_path: Path, monkeypatch) -> None:
        mounts = self._write_mounts(tmp_path, ["/dev/sda1 / ext4 rw 0 0", "gcs-bucket /gcs fuse rw 0 0"])
        loop_a = tmp_path / "loop_a"
        loop_b = tmp_path / "loop_b"
        loop_a.symlink_to(loop_b)
        loop_b.symlink_to(loop_a)
        assert detect_fuse_mount(loop_a / "events", mounts_path=mounts) is None

        monkeypatch.setattr(
            Path, "resolve", lambda self, strict=False: (_ for _ in ()).throw(PermissionError("denied"))
        )
        assert detect_fuse_mount(tmp_path / "events", mounts_path=mounts) is None
