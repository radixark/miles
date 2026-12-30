#!/usr/bin/env python3
"""Pull a HuggingFace checkpoint served by ``serve_hf_ckpt_safe.py`` with shard-stability and index verification.

Verifies that no ``.tmp`` staging files remain, all shards declared in ``model.safetensors.index.json``
(or single-file ``model.safetensors``) are present with stable byte sizes, and writes each file atomically
via ``.<name>.tmp`` -> rename while syncing written windows with ``fdatasync`` before advising
``POSIX_FADV_DONTNEED`` so pulled shards are evicted from destination OS page cache.

Usage:
    python tools/pull_hf_ckpt.py \\
        --src-url http://trainer-node:28900/run_01/ckpt/hf_step_10 \\
        --dst-dir /local/eval_ckpts/hf_step_10 \\
        --wait-timeout-sec 600
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import stat
import time
import urllib.request
from pathlib import Path
from typing import Any

CHUNK_BYTES = 4 * 1024 * 1024
SYNC_WINDOW_BYTES = 64 * 1024 * 1024
MANIFEST_FILENAME = ".pull_hf_ckpt_manifest.json"
MANIFEST_VERSION = 1
_IGNORED_SOURCE_ENTRIES = frozenset({".READY", MANIFEST_FILENAME})


def _sync_file_data(fd: int) -> None:
    if hasattr(os, "fdatasync"):
        os.fdatasync(fd)
    else:
        os.fsync(fd)


def _drop_page_cache(fd: int, offset: int, nbytes: int) -> None:
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
        os.posix_fadvise(fd, offset, nbytes, os.POSIX_FADV_DONTNEED)


def _sync_and_drop_page_cache(fd: int, offset: int, nbytes: int) -> None:
    # Linux POSIX_FADV_DONTNEED ignores dirty pages; sync the written range first so pages are evicted.
    _sync_file_data(fd)
    _drop_page_cache(fd, offset, nbytes)


def fetch_json(url: str, *, timeout_s: float = 30.0) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout_s) as response:
        return json.loads(response.read())


def _expected_weight_shards(src_url: str, files_by_name: dict[str, int], *, timeout_s: float = 30.0) -> set[str]:
    if "model.safetensors.index.json" in files_by_name:
        index = fetch_json(f"{src_url}/model.safetensors.index.json", timeout_s=timeout_s)
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise RuntimeError(f"Invalid or empty weight_map in {src_url}/model.safetensors.index.json")
        return set(weight_map.values())
    if "model.safetensors" in files_by_name:
        return {"model.safetensors"}
    raise RuntimeError(f"Neither model.safetensors.index.json nor model.safetensors found at {src_url}")


def verify_source_entries(src_url: str, *, timeout_s: float = 30.0) -> tuple[list[dict[str, Any]], set[str]]:
    """Verify once that ``src_url`` has no ``.tmp`` files and all declared weight shards are non-empty."""
    entries = fetch_json(f"{src_url}/", timeout_s=timeout_s)["entries"]
    tmp_names = [e["name"] for e in entries if str(e["name"]).endswith(".tmp")]
    if tmp_names:
        raise RuntimeError(f"Source {src_url} has staging .tmp files (export in progress): {tmp_names[:5]}")
    files_by_name = {str(e["name"]): int(e["size"]) for e in entries if not e.get("is_dir")}
    expected_shards = _expected_weight_shards(src_url, files_by_name, timeout_s=timeout_s)
    missing = sorted(shard for shard in expected_shards if files_by_name.get(shard, 0) <= 0)
    if missing:
        raise RuntimeError(f"Source {src_url} missing or empty shards: {missing[:5]} ({len(missing)} total)")
    return entries, expected_shards


def _stat_identity(file_stat: os.stat_result) -> dict[str, int]:
    return {
        "size": file_stat.st_size,
        "mtime_ns": file_stat.st_mtime_ns,
        "ino": file_stat.st_ino,
        "dev": file_stat.st_dev,
    }


def _source_file_identities(entries: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    identities: dict[str, dict[str, Any]] = {}
    for entry in entries:
        name = str(entry["name"])
        if entry.get("is_dir") or name in _IGNORED_SOURCE_ENTRIES:
            continue
        try:
            identities[name] = {
                "size": int(entry["size"]),
                "mtime_ns": int(entry["mtime_ns"]),
                "ino": int(entry["ino"]),
                "dev": int(entry["dev"]),
                "etag": str(entry["etag"]),
            }
        except KeyError as exc:
            raise RuntimeError(
                f"Source listing entry {name!r} is missing required identity field {exc.args[0]!r}; "
                "ensure serve_hf_ckpt_safe.py and pull_hf_ckpt.py versions match."
            ) from exc
    return identities


def _load_manifest(manifest_path: Path) -> dict[str, Any]:
    try:
        data = json.loads(manifest_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Unreadable pull manifest at {manifest_path}") from exc
    if (
        not isinstance(data, dict)
        or data.get("version") != MANIFEST_VERSION
        or not isinstance(data.get("src_url"), str)
        or not isinstance(data.get("source_files"), dict)
        or not isinstance(data.get("downloaded"), dict)
    ):
        raise RuntimeError(f"Invalid pull manifest at {manifest_path}")
    return data


def _write_manifest(manifest_path: Path, manifest: dict[str, Any]) -> None:
    staging_path = manifest_path.with_name(f".{manifest_path.name}.tmp")
    try:
        staging_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
        staging_path.replace(manifest_path)
    except BaseException:
        staging_path.unlink(missing_ok=True)
        raise


def _local_file_matches(path: Path, recorded: dict[str, Any]) -> bool:
    try:
        file_stat = path.lstat()
    except OSError:
        return False
    return stat.S_ISREG(file_stat.st_mode) and _stat_identity(file_stat) == recorded


def _prepare_manifest(dst_dir: Path, base_url: str) -> dict[str, Any] | None:
    """Validate an existing destination before fetching from source so mismatches fail fast."""
    if not dst_dir.exists():
        return None
    if not dst_dir.is_dir():
        raise NotADirectoryError(f"Destination {dst_dir} exists and is not a directory")
    manifest_path = dst_dir / MANIFEST_FILENAME
    if manifest_path.exists():
        manifest = _load_manifest(manifest_path)
        if manifest["src_url"] != base_url:
            raise RuntimeError(
                f"Destination {dst_dir} already belongs to source {manifest['src_url']}; "
                f"refusing to pull from {base_url}. Use a fresh destination directory."
            )
        return manifest
    if any(dst_dir.iterdir()):
        raise RuntimeError(
            f"Destination {dst_dir} is non-empty without {MANIFEST_FILENAME}; "
            "refusing to reuse unverified destination."
        )
    return None


def wait_for_stable_source(
    src_url: str,
    *,
    wait_timeout_s: float,
    poll_interval_s: float = 10.0,
    request_timeout_s: float = 30.0,
) -> tuple[list[dict[str, Any]], set[str]]:
    """Poll ``src_url`` until all shards exist without ``.tmp`` files and two consecutive polls match."""
    deadline = time.monotonic() + wait_timeout_s
    previous_identities: dict[str, dict[str, Any]] | None = None
    last_error: Exception | None = None
    while True:
        try:
            entries, expected_shards = verify_source_entries(src_url, timeout_s=request_timeout_s)
            identities = _source_file_identities(entries)
            if "config.json" not in identities:
                raise RuntimeError(f"Source {src_url} is missing config.json")
            if previous_identities == identities:
                return entries, expected_shards
            previous_identities = identities
        except Exception as exc:
            last_error = exc
            previous_identities = None
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Timed out after {wait_timeout_s}s waiting for stable checkpoint at {src_url}") from (
                last_error
            )
        time.sleep(poll_interval_s)


def download_file(
    src_url: str,
    dst: Path,
    expected_size: int,
    *,
    expected_etag: str | None = None,
    timeout_s: float = 900.0,
) -> None:
    staging_path = dst.with_name(f".{dst.name}.tmp")
    try:
        with urllib.request.urlopen(src_url, timeout=timeout_s) as response, staging_path.open("wb") as staging_file:
            if expected_etag is not None:
                actual_etag = response.headers.get("ETag")
                if actual_etag != expected_etag:
                    raise RuntimeError(
                        f"Source identity mismatch for {dst.name}: got ETag {actual_etag!r}, expected {expected_etag!r}"
                    )
            fd = staging_file.fileno()
            written_nbytes = 0
            synced_offset = 0
            while True:
                chunk = response.read(CHUNK_BYTES)
                if not chunk:
                    break
                staging_file.write(chunk)
                written_nbytes += len(chunk)
                window_nbytes = written_nbytes - synced_offset
                if window_nbytes >= SYNC_WINDOW_BYTES:
                    staging_file.flush()
                    _sync_and_drop_page_cache(fd, synced_offset, window_nbytes)
                    synced_offset = written_nbytes
            staging_file.flush()
            _sync_and_drop_page_cache(fd, 0, 0)
        actual_size = staging_path.stat().st_size
        if actual_size != expected_size:
            raise RuntimeError(f"Size mismatch for {dst.name}: got {actual_size}, expected {expected_size}")
        staging_path.replace(dst)
    except BaseException:
        staging_path.unlink(missing_ok=True)
        raise


def pull_checkpoint(
    src_url: str,
    dst_dir: Path,
    *,
    workers: int = 2,
    wait_timeout_s: float = 0.0,
    poll_interval_s: float = 10.0,
) -> None:
    if workers <= 0:
        raise ValueError(f"workers must be positive, got {workers}")
    base_url = src_url.rstrip("/")
    started_at = time.monotonic()
    manifest_path = dst_dir / MANIFEST_FILENAME
    manifest = _prepare_manifest(dst_dir, base_url)

    if wait_timeout_s > 0:
        entries, expected_shards = wait_for_stable_source(
            base_url, wait_timeout_s=wait_timeout_s, poll_interval_s=poll_interval_s
        )
    else:
        entries, expected_shards = verify_source_entries(base_url)

    source_files = _source_file_identities(entries)
    dst_dir.mkdir(parents=True, exist_ok=True)

    if manifest is None:
        if manifest_path.exists() or any(dst_dir.iterdir()):
            raise RuntimeError(
                f"Destination {dst_dir} was modified before pull started; refusing to reuse destination."
            )
        manifest = {
            "version": MANIFEST_VERSION,
            "src_url": base_url,
            "source_files": source_files,
            "downloaded": {},
        }
        _write_manifest(manifest_path, manifest)
    elif manifest["source_files"] != source_files:
        raise RuntimeError(
            f"Destination {dst_dir} does not match current checkpoint identity at {base_url} "
            "(source files changed); use a fresh destination directory."
        )

    downloaded: dict[str, dict[str, int]] = manifest["downloaded"]
    pending_downloads: list[tuple[str, Path, int, str]] = []
    for name, src_meta in source_files.items():
        target = dst_dir / name
        recorded_dst = downloaded.get(name)
        if recorded_dst is not None and _local_file_matches(target, recorded_dst):
            continue
        pending_downloads.append((f"{base_url}/{name}", target, src_meta["size"], src_meta["etag"]))

    total_gb = sum(size for _, _, size, _ in pending_downloads) / 1e9
    print(
        f"[pull_hf_ckpt] Pulling {len(pending_downloads)} files ({total_gb:.2f} GB) with workers={workers}",
        flush=True,
    )

    completed_bytes = 0
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=workers)
    try:
        futures = {
            executor.submit(download_file, url, target, size, expected_etag=etag): (target, size)
            for url, target, size, etag in pending_downloads
        }
        for future in concurrent.futures.as_completed(futures):
            target, size = futures[future]
            future.result()
            downloaded[target.name] = _stat_identity(target.lstat())
            _write_manifest(manifest_path, manifest)
            completed_bytes += size
            if target.name.endswith(".safetensors"):
                elapsed_s = max(time.monotonic() - started_at, 0.1)
                print(
                    f"[pull_hf_ckpt] {target.name} ({completed_bytes / 1e9:.2f}/{total_gb:.2f} GB, "
                    f"{completed_bytes / 1e6 / elapsed_s:.0f} MB/s)",
                    flush=True,
                )
    except BaseException:
        executor.shutdown(wait=True, cancel_futures=True)
        raise
    else:
        executor.shutdown(wait=True)

    for shard in sorted(expected_shards):
        if not (dst_dir / shard).is_file():
            raise RuntimeError(f"Missing shard after pull: {shard}")
    print(f"[pull_hf_ckpt] Completed {dst_dir} in {time.monotonic() - started_at:.1f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Pull a HuggingFace checkpoint served by serve_hf_ckpt_safe.py.")
    parser.add_argument("--src-url", type=str, required=True, help="HTTP URL of the source checkpoint directory.")
    parser.add_argument("--dst-dir", type=Path, required=True, help="Local destination directory.")
    parser.add_argument("--workers", type=int, default=2, help="Parallel download workers (default: 2).")
    parser.add_argument(
        "--wait-timeout-sec",
        type=float,
        default=0.0,
        help="If > 0, poll until all shards exist without .tmp files and sizes stabilize across two checks.",
    )
    parser.add_argument(
        "--poll-interval-sec",
        type=float,
        default=10.0,
        help="Polling interval in seconds when --wait-timeout-sec > 0 (default: 10).",
    )
    args = parser.parse_args()
    pull_checkpoint(
        args.src_url,
        args.dst_dir,
        workers=args.workers,
        wait_timeout_s=args.wait_timeout_sec,
        poll_interval_s=args.poll_interval_sec,
    )


if __name__ == "__main__":
    main()
