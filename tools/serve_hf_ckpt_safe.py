#!/usr/bin/env python3
"""Read-only, rate-limited HTTP server that streams HuggingFace checkpoints without inflating OS page cache.

Calls ``os.posix_fadvise(..., POSIX_FADV_DONTNEED)`` after each 4 MiB chunk so serving multi-hundred-GB
safetensors directories off a live training node on local NVMe storage leaves host memory untouched.

Usage:
    ionice -c 3 python tools/serve_hf_ckpt_safe.py --root /path/to/checkpoints --port 28900 --max-mbps 300
"""

from __future__ import annotations

import argparse
import json
import os
import posixpath
import stat
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

CHUNK_BYTES = 4 * 1024 * 1024


def _safe_resolve(root: Path, url_path: str) -> Path | None:
    resolved_root = root.resolve()
    rel = posixpath.normpath(unquote(url_path)).lstrip("/")
    if rel in ("", "."):
        return resolved_root
    if rel.startswith("..") or "/../" in f"/{rel}/":
        return None
    try:
        target = (resolved_root / rel).resolve()
        target.relative_to(resolved_root)
    except (OSError, RuntimeError, ValueError):
        return None
    return target


def _drop_page_cache(fd: int, offset: int, nbytes: int) -> None:
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
        os.posix_fadvise(fd, offset, nbytes, os.POSIX_FADV_DONTNEED)


def _stat_etag(file_stat: os.stat_result) -> str:
    return f'"{file_stat.st_dev:x}-{file_stat.st_ino:x}-{file_stat.st_size:x}-{file_stat.st_mtime_ns:x}"'


def make_handler(root: Path, max_bytes_per_sec: float) -> type[BaseHTTPRequestHandler]:
    resolved_root = root.resolve()

    class CheckpointStreamHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: object) -> None:
            pass

        def do_GET(self) -> None:
            target = _safe_resolve(resolved_root, self.path.split("?", 1)[0])
            if target is None:
                self.send_error(HTTPStatus.NOT_FOUND)
                return

            try:
                target_stat = target.stat()
            except OSError:
                self.send_error(HTTPStatus.NOT_FOUND)
                return

            if stat.S_ISDIR(target_stat.st_mode):
                try:
                    children = sorted(target.iterdir())
                except OSError:
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                entries = []
                for entry in children:
                    try:
                        resolved_entry = entry.resolve(strict=True)
                        resolved_entry.relative_to(resolved_root)
                        entry_stat = resolved_entry.stat()
                    except (OSError, RuntimeError, ValueError):
                        continue
                    entries.append(
                        {
                            "name": entry.name,
                            "is_dir": stat.S_ISDIR(entry_stat.st_mode),
                            "size": entry_stat.st_size,
                            "mtime_ns": entry_stat.st_mtime_ns,
                            "ino": entry_stat.st_ino,
                            "dev": entry_stat.st_dev,
                            "etag": _stat_etag(entry_stat),
                        }
                    )
                body = json.dumps({"entries": entries}).encode()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            try:
                fd = os.open(str(target), os.O_RDONLY)
            except PermissionError:
                self.send_error(HTTPStatus.FORBIDDEN)
                return
            except OSError:
                self.send_error(HTTPStatus.NOT_FOUND)
                return

            try:
                file_stat = os.fstat(fd)
                if not stat.S_ISREG(file_stat.st_mode):
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                size = file_stat.st_size
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(size))
                self.send_header("ETag", _stat_etag(file_stat))
                self.end_headers()

                if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_SEQUENTIAL"):
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_SEQUENTIAL)
                offset = 0
                started_at = time.monotonic()
                while offset < size:
                    read_nbytes = min(CHUNK_BYTES, size - offset)
                    buf = os.pread(fd, read_nbytes, offset)
                    if not buf:
                        self.close_connection = True
                        break
                    self.wfile.write(buf)
                    nbytes = len(buf)
                    _drop_page_cache(fd, offset, nbytes)
                    offset += nbytes
                    if max_bytes_per_sec > 0:
                        lag_s = (offset / max_bytes_per_sec) - (time.monotonic() - started_at)
                        if lag_s > 0.005:
                            time.sleep(lag_s)
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True
            finally:
                _drop_page_cache(fd, 0, 0)
                os.close(fd)

    return CheckpointStreamHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="Stream HuggingFace checkpoints over HTTP without page-cache growth.")
    parser.add_argument("--root", type=Path, required=True, help="Directory of checkpoints to serve read-only.")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Bind address (default: 0.0.0.0).")
    parser.add_argument("--port", type=int, default=28900, help="Listen port (default: 28900).")
    parser.add_argument(
        "--max-mbps",
        type=float,
        default=300.0,
        help="Per-stream throughput cap in MB/s; 0 disables throttling (default: 300).",
    )
    args = parser.parse_args()
    if not args.root.is_dir():
        raise FileNotFoundError(f"--root {args.root} is not an existing directory")
    if args.max_mbps < 0:
        raise ValueError(f"--max-mbps must be non-negative, got {args.max_mbps}")

    server = ThreadingHTTPServer((args.host, args.port), make_handler(args.root, args.max_mbps * 1e6))
    print(
        f"[serve_hf_ckpt_safe] Serving {args.root} on {args.host}:{args.port} (cap={args.max_mbps} MB/s)",
        flush=True,
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
