"""Tests for ``tools/serve_hf_ckpt_safe.py`` and ``tools/pull_hf_ckpt.py``."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from contextlib import contextmanager
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest
from tools.pull_hf_ckpt import download_file, pull_checkpoint, verify_source_entries, wait_for_stable_source
from tools.serve_hf_ckpt_safe import make_handler


@contextmanager
def _serve_dir(root: Path, *, max_bytes_per_sec: float = 0.0):
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(root, max_bytes_per_sec))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()


def _write_sharded_checkpoint(ckpt_dir: Path, *, shard_one_tag: bytes = b"shard-one-payload") -> dict[str, bytes]:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    shards = {
        "model-00001-of-00002.safetensors": shard_one_tag * 1024,
        "model-00002-of-00002.safetensors": b"shard-two-payload" * 512,
    }
    for name, payload in shards.items():
        (ckpt_dir / name).write_bytes(payload)
    (ckpt_dir / "config.json").write_text(json.dumps({"architectures": ["TestForCausalLM"]}))
    (ckpt_dir / "tokenizer_config.json").write_text(json.dumps({"bos_token": "<s>"}))
    (ckpt_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {},
                "weight_map": {
                    "model.layers.0.weight": "model-00001-of-00002.safetensors",
                    "model.embed_tokens.weight": "model-00002-of-00002.safetensors",
                },
            }
        )
    )
    return shards


def test_server_rejects_path_traversal_and_symlinks_outside_root(tmp_path: Path) -> None:
    """Requests escaping --root via .. or an external symlink must return 404 without reading outside --root."""
    outside = tmp_path / "secret.txt"
    outside.write_text("top-secret")
    root = tmp_path / "served"
    root.mkdir()
    (root / "escape_link").symlink_to(outside)

    with _serve_dir(root) as base_url:
        for bad_path in ("/../secret.txt", "/..%2fsecret.txt", "/escape_link"):
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                urllib.request.urlopen(f"{base_url}{bad_path}", timeout=5)
            assert exc_info.value.code == 404


def test_pull_checkpoint_verifies_index_and_skips_matching_existing_files(tmp_path: Path) -> None:
    """All indexed shards and assets transfer intact, and re-running skips already matching files."""
    src_root = tmp_path / "src"
    ckpt = src_root / "hf_step_10"
    shards = _write_sharded_checkpoint(ckpt)
    dst = tmp_path / "dst"

    with _serve_dir(src_root) as base_url:
        pull_checkpoint(f"{base_url}/hf_step_10", dst, workers=2)
        for name, payload in shards.items():
            assert (dst / name).read_bytes() == payload
        assert json.loads((dst / "config.json").read_text()) == {"architectures": ["TestForCausalLM"]}

        # Re-pulling the same verified checkpoint skips already-downloaded files without rewriting them.
        mtime_before = (dst / "model-00001-of-00002.safetensors").stat().st_mtime_ns
        pull_checkpoint(f"{base_url}/hf_step_10", dst, workers=2)
        assert (dst / "model-00001-of-00002.safetensors").stat().st_mtime_ns == mtime_before


def test_verify_and_stability_wait_reject_incomplete_or_staging_exports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exports still writing .tmp files or missing declared shards fail immediate verification and wait until stable."""
    import tools.pull_hf_ckpt as pull_mod

    src_root = tmp_path / "src"
    ckpt = src_root / "hf_step_20"
    _write_sharded_checkpoint(ckpt)
    tmp_marker = ckpt / ".model-00002-of-00002.safetensors.tmp"
    tmp_marker.write_bytes(b"partial")

    with _serve_dir(src_root) as base_url:
        url = f"{base_url}/hf_step_20"
        with pytest.raises(RuntimeError, match=r"\.tmp"):
            verify_source_entries(url)

        tmp_marker.unlink()
        missing_shard = ckpt / "model-00002-of-00002.safetensors"
        saved_bytes = missing_shard.read_bytes()
        missing_shard.unlink()
        with pytest.raises(RuntimeError, match="missing or empty shards"):
            verify_source_entries(url)

        missing_shard.write_bytes(saved_bytes)
        real_verify = pull_mod.verify_source_entries
        polls = {"count": 0}

        def staged_verify(src_url: str, *, timeout_s: float = 30.0):
            polls["count"] += 1
            if polls["count"] == 1:
                raise RuntimeError("export still writing")
            entries, expected_shards = real_verify(src_url, timeout_s=timeout_s)
            if polls["count"] == 2:
                # Simulate shard still growing on poll 2; stability requires two matching consecutive polls (3 and 4).
                entries = [
                    {**e, "size": 16} if e["name"] == "model-00002-of-00002.safetensors" else e for e in entries
                ]
            return entries, expected_shards

        monkeypatch.setattr(pull_mod, "verify_source_entries", staged_verify)
        entries, expected = wait_for_stable_source(url, wait_timeout_s=2.0, poll_interval_s=0.005)
        assert polls["count"] == 4
        sizes = {e["name"]: e["size"] for e in entries}
        assert expected == {"model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"}
        assert sizes["model-00002-of-00002.safetensors"] == len(saved_bytes)


def test_download_file_cleans_up_staging_file_on_size_mismatch_and_stream_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Truncated responses and mid-stream read exceptions must unlink .tmp rather than leaving partial files."""
    import tools.pull_hf_ckpt as pull_mod

    src_root = tmp_path / "src"
    src_root.mkdir()
    (src_root / "shard.bin").write_bytes(b"abcd")
    dst = tmp_path / "dst" / "shard.bin"
    dst.parent.mkdir()

    with _serve_dir(src_root) as base_url:
        with pytest.raises(RuntimeError, match="Size mismatch"):
            download_file(f"{base_url}/shard.bin", dst, expected_size=10)
    assert not dst.exists()
    assert list(dst.parent.iterdir()) == []

    class BrokenStream:
        def __init__(self) -> None:
            self._reads = 0

        def __enter__(self) -> BrokenStream:
            return self

        def __exit__(self, *exc_info: object) -> None:
            pass

        def read(self, _nbytes: int) -> bytes:
            self._reads += 1
            if self._reads == 1:
                return b"partial-bytes"
            raise TimeoutError("simulated mid-stream network timeout")

    monkeypatch.setattr(pull_mod.urllib.request, "urlopen", lambda *_a, **_kw: BrokenStream())
    with pytest.raises(TimeoutError, match="mid-stream"):
        download_file("http://example.invalid/shard.bin", dst, expected_size=100)
    assert not dst.exists()
    assert list(dst.parent.iterdir()) == []


def test_download_file_syncs_before_dropping_page_cache_per_window_and_on_finish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each sync window and final close must flush data to disk before POSIX_FADV_DONTNEED."""
    import os

    import tools.pull_hf_ckpt as pull_mod

    src_root = tmp_path / "src"
    src_root.mkdir()
    payload = b"w" * 24
    (src_root / "shard.bin").write_bytes(payload)
    dst = tmp_path / "dst" / "shard.bin"
    dst.parent.mkdir()

    monkeypatch.setattr(pull_mod, "CHUNK_BYTES", 8)
    monkeypatch.setattr(pull_mod, "SYNC_WINDOW_BYTES", 16)

    caller_thread = threading.current_thread()
    events: list[tuple[str, int, int]] = []
    monkeypatch.setattr(pull_mod, "_sync_file_data", lambda fd: events.append(("sync", fd, 0)))
    monkeypatch.setattr(os, "POSIX_FADV_DONTNEED", 4, raising=False)
    monkeypatch.setattr(
        os,
        "posix_fadvise",
        lambda fd, offset, nbytes, advice: (
            events.append((f"fadvise:{advice}", offset, nbytes))
            if threading.current_thread() is caller_thread
            else None
        ),
        raising=False,
    )

    with _serve_dir(src_root) as base_url:
        download_file(f"{base_url}/shard.bin", dst, expected_size=len(payload))

    assert dst.read_bytes() == payload
    kinds = [kind for kind, _, _ in events]
    # Window at 16 bytes (sync -> fadvise(0, 16)), then final sync -> fadvise(0, 0).
    assert kinds == ["sync", "fadvise:4", "sync", "fadvise:4"]
    assert [(offset, nbytes) for kind, offset, nbytes in events if kind == "fadvise:4"] == [(0, 16), (0, 0)]


def test_pull_checkpoint_cancels_queued_shards_on_first_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With workers=1 and multiple pending files, a failure on the first download cancels remaining queued tasks."""
    import tools.pull_hf_ckpt as pull_mod

    src_root = tmp_path / "src"
    ckpt = src_root / "hf_step_30"
    _write_sharded_checkpoint(ckpt)
    for idx in range(5):
        (ckpt / f"extra_{idx}.json").write_text("{}")
    dst = tmp_path / "dst"

    attempted: list[str] = []

    def failing_download(
        src_url: str,
        target: Path,
        expected_size: int,
        *,
        expected_etag: str | None = None,
        timeout_s: float = 900.0,
    ) -> None:
        attempted.append(target.name)
        raise RuntimeError(f"boom on {target.name}")

    with _serve_dir(src_root) as base_url:
        monkeypatch.setattr(pull_mod, "download_file", failing_download)
        with pytest.raises(RuntimeError, match="boom on"):
            pull_checkpoint(f"{base_url}/hf_step_30", dst, workers=1)

    # Without cancel_futures=True all 9 queued files would execute; with cancellation at most one
    # already-dequeued worker item can run before shutdown(cancel_futures=True) drains the queue.
    assert 1 <= len(attempted) <= 2
    assert list(dst.glob("*.tmp")) == []


def test_server_directory_listing_and_streaming_edge_cases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Listing skips broken/external symlinks and vanished .tmp files; streaming opens before 200 and clamps pread."""
    import os

    import tools.serve_hf_ckpt_safe as serve_mod

    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"outside")
    root = tmp_path / "served"
    root.mkdir()
    (root / "good.bin").write_bytes(b"0123456789")
    (root / "broken_link").symlink_to(root / "does_not_exist")
    (root / "external_link").symlink_to(outside)

    with _serve_dir(root) as base_url:
        real_iterdir = Path.iterdir
        monkeypatch.setattr(
            Path,
            "iterdir",
            lambda self: (
                [*real_iterdir(self), self / ".vanished_shard.safetensors.tmp"]
                if self == root.resolve()
                else real_iterdir(self)
            ),
        )
        listing = json.loads(urllib.request.urlopen(f"{base_url}/", timeout=5).read())["entries"]
        assert [entry["name"] for entry in listing] == ["good.bin"]
        monkeypatch.setattr(Path, "iterdir", real_iterdir)

        # Simulate os.open failing with PermissionError: server must return 403 before sending 200 OK headers.
        real_open = os.open
        monkeypatch.setattr(os, "open", lambda *_a, **_kw: (_ for _ in ()).throw(PermissionError("denied")))
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(f"{base_url}/good.bin", timeout=5)
        assert exc_info.value.code == 403
        monkeypatch.setattr(os, "open", real_open)

        # Simulate file growing on disk after fstat: server must clamp os.pread to the advertised Content-Length.
        real_pread = os.pread

        def growing_pread(fd: int, nbytes: int, offset: int) -> bytes:
            with (root / "good.bin").open("ab") as extra_writer:
                extra_writer.write(b"EXTRA_APPENDED_BYTES")
            return real_pread(fd, nbytes, offset)

        monkeypatch.setattr(serve_mod, "CHUNK_BYTES", 4)
        monkeypatch.setattr(os, "pread", growing_pread)
        with urllib.request.urlopen(f"{base_url}/good.bin", timeout=5) as resp:
            body = resp.read()
            assert int(resp.headers["Content-Length"]) == 10
        assert body == b"0123456789"


def test_pull_checkpoint_rejects_reusing_destination_for_different_or_changed_source(tmp_path: Path) -> None:
    """Reusing a destination for another step or mutated source with identical shard sizes must fail loudly."""
    src_root = tmp_path / "src"
    step1_shards = _write_sharded_checkpoint(src_root / "hf_step_10", shard_one_tag=b"step1-one-payload")
    step2_shards = _write_sharded_checkpoint(src_root / "hf_step_20", shard_one_tag=b"step2-one-payload")
    assert len(step1_shards["model-00001-of-00002.safetensors"]) == len(
        step2_shards["model-00001-of-00002.safetensors"]
    )
    assert step1_shards["model-00001-of-00002.safetensors"] != step2_shards["model-00001-of-00002.safetensors"]

    dst = tmp_path / "dst"
    latest_link = src_root / "latest"
    latest_link.symlink_to(src_root / "hf_step_10")

    with _serve_dir(src_root) as base_url:
        # 1. Different source URL with identical shard filenames and byte sizes must be rejected.
        pull_checkpoint(f"{base_url}/hf_step_10", dst, workers=2)
        with pytest.raises(RuntimeError, match="already belongs to source"):
            pull_checkpoint(f"{base_url}/hf_step_20", dst, workers=2)
        assert (dst / "model-00001-of-00002.safetensors").read_bytes() == step1_shards[
            "model-00001-of-00002.safetensors"
        ]

        # 2. Same source URL whose underlying checkpoint files changed (same filenames & sizes) must be rejected.
        dst_latest = tmp_path / "dst_latest"
        pull_checkpoint(f"{base_url}/latest", dst_latest, workers=2)
        latest_link.unlink()
        latest_link.symlink_to(src_root / "hf_step_20")
        with pytest.raises(RuntimeError, match="checkpoint identity"):
            pull_checkpoint(f"{base_url}/latest", dst_latest, workers=2)

        # 3. Pre-existing non-empty destination without a pull manifest must be rejected rather than skipped.
        dst_unverified = tmp_path / "dst_unverified"
        dst_unverified.mkdir()
        (dst_unverified / "model-00001-of-00002.safetensors").write_bytes(
            step1_shards["model-00001-of-00002.safetensors"]
        )
        with pytest.raises(RuntimeError, match="non-empty without"):
            pull_checkpoint(f"{base_url}/hf_step_20", dst_unverified, workers=2)


def test_pull_checkpoint_resumes_verified_partial_pull_and_rejects_mid_pull_etag_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Interrupted pull of the same checkpoint skips verified files on resume; mid-pull ETag drift fails cleanly."""
    import tools.pull_hf_ckpt as pull_mod

    src_root = tmp_path / "src"
    shards = _write_sharded_checkpoint(src_root / "hf_step_10")
    dst = tmp_path / "dst"
    real_download = pull_mod.download_file

    with _serve_dir(src_root) as base_url:
        # Fail only on shard 2 during the first pull so shard 1 is recorded in the manifest.
        def fail_shard_two(
            src_url: str,
            target: Path,
            expected_size: int,
            *,
            expected_etag: str | None = None,
            timeout_s: float = 900.0,
        ) -> None:
            if target.name == "model-00002-of-00002.safetensors":
                raise RuntimeError("transient error on shard 2")
            real_download(src_url, target, expected_size, expected_etag=expected_etag, timeout_s=timeout_s)

        monkeypatch.setattr(pull_mod, "download_file", fail_shard_two)
        with pytest.raises(RuntimeError, match="transient error on shard 2"):
            pull_checkpoint(f"{base_url}/hf_step_10", dst, workers=1)
        assert (dst / "model-00001-of-00002.safetensors").is_file()
        assert not (dst / "model-00002-of-00002.safetensors").exists()

        # Resuming the same source must skip shard 1 and only fetch remaining files.
        fetched: list[str] = []

        def spy_download(
            src_url: str,
            target: Path,
            expected_size: int,
            *,
            expected_etag: str | None = None,
            timeout_s: float = 900.0,
        ) -> None:
            fetched.append(target.name)
            real_download(src_url, target, expected_size, expected_etag=expected_etag, timeout_s=timeout_s)

        monkeypatch.setattr(pull_mod, "download_file", spy_download)
        pull_checkpoint(f"{base_url}/hf_step_10", dst, workers=1)
        assert "model-00001-of-00002.safetensors" not in fetched
        assert "model-00002-of-00002.safetensors" in fetched
        for name, payload in shards.items():
            assert (dst / name).read_bytes() == payload

        # Mid-pull source swap detected via ETag mismatch must fail and clean up staging file.
        etag_dst = tmp_path / "etag_dst" / "model-00001-of-00002.safetensors"
        etag_dst.parent.mkdir()
        with pytest.raises(RuntimeError, match="Source identity mismatch"):
            real_download(
                f"{base_url}/hf_step_10/model-00001-of-00002.safetensors",
                etag_dst,
                len(shards["model-00001-of-00002.safetensors"]),
                expected_etag='"stale-etag"',
            )
        assert not etag_dst.exists()
        assert list(etag_dst.parent.iterdir()) == []
