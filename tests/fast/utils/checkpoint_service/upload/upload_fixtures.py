"""An in-memory ObjectStore with fault injection, going through a Retrier like the S3 and GCS adapters, and helpers
to commit local steps and build an Uploader on it."""

from __future__ import annotations

import base64
import hashlib
import threading
import time
from collections import defaultdict
from pathlib import Path

from miles.utils.checkpoint_service.manifest import commit_step, compute_attempt_dir, list_attempt_files
from miles.utils.checkpoint_service.upload.object_store import CredentialsSource, ObjectInfo
from miles.utils.checkpoint_service.upload.retry import Retrier, StoreError
from miles.utils.checkpoint_service.upload.uploader import Uploader


def checksum_of(data: bytes) -> str:
    return base64.b64encode(hashlib.sha256(data).digest()).decode()


class FakeObjectStore:
    checksum_algorithm = "SHA256"

    def __init__(self, retrier: Retrier | None = None) -> None:
        self.objects: dict[str, bytes] = {}
        self.retrier = retrier or Retrier(sleep=lambda _: None)
        # per operation, the errors its next requests raise, in order
        self.faults: dict[str, list[StoreError]] = defaultdict(list)
        self.uploaded_keys: list[str] = []
        self.refreshes = 0
        self.user_credentials = False
        self.lifecycle = ([], [])
        self.uploads_stopped = False

    def file_checksum(self, local_path: Path) -> str:
        return checksum_of(local_path.read_bytes())

    def upload_file(self, local_path: Path, key: str, *, checksum: str) -> ObjectInfo:
        def request() -> ObjectInfo:
            data = local_path.read_bytes()
            assert checksum_of(data) == checksum, "the store rejects bytes that do not match the declared checksum"
            self.objects[key] = data
            self.uploaded_keys.append(key)
            return ObjectInfo(size=len(data), checksum=checksum)

        return self._request("upload_file", request)

    def download_file(self, key: str, local_path: Path) -> None:
        self._request("download_file", lambda: local_path.write_bytes(self.objects[key]))

    def head(self, key: str) -> ObjectInfo | None:
        def request() -> ObjectInfo | None:
            data = self.objects.get(key)
            return None if data is None else ObjectInfo(size=len(data), checksum=checksum_of(data))

        return self._request("head", request)

    def put_if_absent(self, key: str, body: bytes) -> bool:
        def request() -> bool:
            if key in self.objects:
                return False
            self.objects[key] = body
            return True

        return self._request("put_if_absent", request)

    def put(self, key: str, body: bytes) -> None:
        def request() -> None:
            self.objects[key] = body

        self._request("put", request)

    def get(self, key: str) -> bytes:
        return self._request("get", lambda: self.objects[key])

    def list(self, prefix: str) -> list[str]:
        return self._request("list", lambda: sorted(key for key in self.objects if key.startswith(prefix)))

    def delete_many(self, keys: list[str]) -> None:
        def request() -> None:
            for key in keys:
                self.objects.pop(key, None)

        self._request("delete_many", request)

    def credentials_source(self) -> CredentialsSource:
        return CredentialsSource(description="fake", is_user_credentials=self.user_credentials)

    def stop_uploads(self) -> None:
        self.uploads_stopped = True

    def lifecycle_problems(self) -> tuple[list[str], list[str]]:
        return self.lifecycle

    def _request(self, operation: str, request):
        def faulty():
            if self.faults[operation]:
                raise self.faults[operation].pop(0)
            return request()

        return self.retrier.call(faulty, what=operation, refresh_credentials=self._refresh)

    def _refresh(self) -> None:
        self.refreshes += 1


class BlockingStore(FakeObjectStore):
    """Uploads of the steps in ``blocked_steps`` wait until ``release`` is set."""

    def __init__(self, blocked_steps: set[int]) -> None:
        super().__init__()
        self.blocked_steps = blocked_steps
        self.release = threading.Event()
        self.started = threading.Event()

    def upload_file(self, local_path: Path, key: str, *, checksum: str) -> ObjectInfo:
        if any(f"/step_{step:09d}/" in key for step in self.blocked_steps):
            self.started.set()
            assert self.release.wait(timeout=10)
        return super().upload_file(local_path, key, checksum=checksum)


def commit_local_step(save: Path, step: int, files: dict[str, bytes] | None = None, *, attempt: str = "run-0") -> None:
    files = files or {"iter_0000000/model.distcp": f"weights of {step}".encode(), "rollout/state.pt": b"rollout"}
    attempt_dir = compute_attempt_dir(save, step=step, attempt=attempt)
    for relpath, data in files.items():
        (attempt_dir / relpath).parent.mkdir(parents=True, exist_ok=True)
        (attempt_dir / relpath).write_bytes(data)
    commit_step(
        save,
        step=step,
        attempt=attempt,
        run_uuid="run",
        parts=["rollout", "actor"],
        files={"save": list_attempt_files(save, step=step, attempt=attempt)},
    )


def make_uploader(save: Path, store: FakeObjectStore, **overrides) -> tuple[Uploader, list[dict]]:
    logged: list[dict] = []
    kwargs = dict(
        store=store,
        retrier=store.retrier,
        save_root=str(save),
        part_roots={"save": str(save)},
        keep_recent=None,
        keep_every=None,
        max_lag_s=None,
        log_metrics=logged.append,
        failure_backoff_s=0,
        cooldown_s=60,
    )
    return Uploader(**{**kwargs, **overrides}), logged


def wait_until(predicate, timeout_s: float = 10) -> None:
    deadline = time.monotonic() + timeout_s
    while not predicate():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)
