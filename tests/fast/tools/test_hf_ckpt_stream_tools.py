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


def _write_sharded_checkpoint(ckpt_dir: Path) -> dict[str, bytes]:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    shards = {
        "model-00001-of-00002.safetensors": b"shard-one-payload" * 1024,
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

        # Remove source shard payload on disk would fail a re-fetch, proving matching size skips re-download.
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


def test_download_file_cleans_up_staging_file_on_size_mismatch(tmp_path: Path) -> None:
    """A truncated response must unlink its .tmp file rather than leaving corrupt bytes behind."""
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
