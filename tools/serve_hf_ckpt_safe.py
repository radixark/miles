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
    target = (resolved_root / rel).resolve()
    try:
        target.relative_to(resolved_root)
    except ValueError:
        return None
    return target


def _drop_page_cache(fd: int, offset: int, length: int) -> None:
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
        os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)


def make_handler(root: Path, max_bytes_per_sec: float) -> type[BaseHTTPRequestHandler]:
    resolved_root = root.resolve()

    class CheckpointStreamHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: object) -> None:
            pass

        def do_GET(self) -> None:
            target = _safe_resolve(resolved_root, self.path.split("?", 1)[0])
            if target is None or not target.exists():
                self.send_error(HTTPStatus.NOT_FOUND)
                return

            if target.is_dir():
                entries = []
                for entry in sorted(target.iterdir()):
                    stat = entry.stat()
                    entries.append({"name": entry.name, "is_dir": entry.is_dir(), "size": stat.st_size})
                body = json.dumps({"entries": entries}).encode()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            size = target.stat().st_size
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(size))
            self.end_headers()

            fd = os.open(str(target), os.O_RDONLY)
            try:
                if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_SEQUENTIAL"):
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_SEQUENTIAL)
                offset = 0
                started_at = time.monotonic()
                while offset < size:
                    buf = os.pread(fd, CHUNK_BYTES, offset)
                    if not buf:
                        break
                    self.wfile.write(buf)
                    nbytes = len(buf)
                    _drop_page_cache(fd, offset, nbytes)
                    offset += nbytes
                    if max_bytes_per_sec > 0:
                        lag_s = (offset / max_bytes_per_sec) - (time.monotonic() - started_at)
                        if lag_s > 0.005:
                            time.sleep(lag_s)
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
