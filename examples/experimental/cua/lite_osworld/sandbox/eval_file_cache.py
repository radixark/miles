"""One host-wide copy of each file CUA-Lite's evaluator downloads, shared by every evaluation on the box.

CUA-Lite's runner gives each evaluation a fresh temporary cache, so 64 evaluations at once fetch the same gold files
from Hugging Face and draw HTTP 429 (EnvBlocked). ``install()`` makes its ``_download_url`` copy from ``SHARED``,
filling it through the original function, with its retries, on first use.

    python eval_file_cache.py <eval catalog.jsonl>...   (fills SHARED ahead of a run)
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

from lite.gym.envs.lite.osworld.src.eval import runner

SHARED = Path(os.environ.get("LITE_EVAL_FILE_CACHE", "/opt/lite-eval/eval_file_cache"))
_original = runner._download_url
logger = logging.getLogger(__name__)


def fetch(url: str) -> Path:
    shared = SHARED / hashlib.sha256(url.encode()).hexdigest()
    if shared.exists() and shared.stat().st_size > 0:
        return shared
    SHARED.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.mkdtemp(dir=SHARED)
    try:
        os.replace(_original(url, tmp), shared)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return shared


def _download_url(url: str, cache_dir: str, dest: str = "") -> str | None:
    if url:
        name = dest or f"{hashlib.md5(url.encode()).hexdigest()[:12]}_{os.path.basename(url)}"
        target = runner._cache_output_path(cache_dir, name, label="download dest" if dest else "download filename")
        if not (os.path.exists(target) and os.path.getsize(target) > 0):
            shutil.copyfile(fetch(url), target)
    return _original(url, cache_dir, dest)


def install() -> None:
    runner._download_url = _download_url


def main() -> None:
    urls = sorted(
        {u for path in sys.argv[1:] for u in re.findall(r"https://huggingface\.co/[^\"'\s]+", Path(path).read_text())}
    )
    done = 0
    for url in urls:
        try:
            fetch(url)
            done += 1
        except Exception as e:  # noqa: BLE001
            print(f"failed {url}: {e}", flush=True)
        time.sleep(0.5)
    print(f"{done} of {len(urls)} files in {SHARED}")


if __name__ == "__main__":
    main()
