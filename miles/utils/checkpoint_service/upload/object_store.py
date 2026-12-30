"""The object store operations the checkpoint uploader needs, and the S3 / GCS adapter for a URI.

An adapter is rooted at the URI's prefix: every key it takes or returns is relative to it. It raises only the
errors of ``retry``, after retrying the retryable ones, so callers never see a client library's exceptions.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from miles.utils.checkpoint_service.upload.retry import Retrier

REMOTE_SCHEMES = ("s3", "gs")
DELETE_BATCH_SIZE = 1000
# read timeout = one part/chunk at this rate; clients apply it to socket inactivity only
MIN_TRANSFER_RATE_BYTES_PER_S = 4 * 1024 * 1024
# shared by every file for S3 ranged GETs
DEFAULT_DOWNLOAD_RANGE_CONCURRENCY = 32


@dataclass(frozen=True)
class ObjectInfo:
    size: int
    checksum: str  # the store's own full-object checksum, base64, comparable to file_checksum


@dataclass(frozen=True)
class CredentialsSource:
    description: str
    is_user_credentials: bool  # an SSO login or long-term user keys rather than a workload identity


class ObjectStore(Protocol):
    checksum_algorithm: str

    def file_checksum(self, local_path: Path) -> str:
        """The checksum the store records for an object with this file's bytes."""

    def upload_file(self, local_path: Path, key: str, *, checksum: str) -> ObjectInfo:
        """Upload under ``key``; the store validates the bytes against ``checksum`` (from file_checksum)."""

    def stop_uploads(self) -> None:
        """Uploads in flight end with CancelledError before their next part; a part already sending finishes."""

    def download_file(self, key: str, local_path: Path) -> None: ...

    def head(self, key: str) -> ObjectInfo | None: ...

    def put_if_absent(self, key: str, body: bytes) -> bool:
        """Create ``key`` only if it does not exist; False when it already does."""

    def put(self, key: str, body: bytes) -> None:
        """Create or replace ``key``."""

    def get(self, key: str) -> bytes: ...

    def list(self, prefix: str) -> list[str]: ...

    def delete_many(self, keys: list[str]) -> None: ...

    def credentials_source(self) -> CredentialsSource: ...

    def lifecycle_problems(self) -> tuple[list[str], list[str]]:
        """(warnings, errors) about bucket lifecycle rules that cover the prefix."""


def is_remote_uri(path: str | None) -> bool:
    return path is not None and path.startswith(tuple(f"{scheme}://" for scheme in REMOTE_SCHEMES))


def split_uri(uri: str) -> tuple[str, str, str]:
    """``s3://bucket/a/b`` -> ("s3", "bucket", "a/b")."""
    scheme, _, rest = uri.partition("://")
    bucket, _, prefix = rest.partition("/")
    if scheme not in REMOTE_SCHEMES or not bucket:
        raise ValueError(f"{uri!r} is not an s3://bucket[/prefix] or gs://bucket[/prefix] URI")
    return scheme, bucket, prefix.strip("/")


def join_key(*parts: str) -> str:
    return "/".join(part for part in parts if part)


def transfer_read_timeout_s(num_bytes: int) -> float:
    return num_bytes / MIN_TRANSFER_RATE_BYTES_PER_S + 60


def validate_download_range_concurrency(
    value: int, *, uri: str | None = None, name: str = "download_range_concurrency"
) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")
    if uri is not None and split_uri(uri)[0] != "s3":
        raise ValueError(
            f"{name} is only supported for s3:// URIs, got {uri!r} (GCS downloads each file in one stream)."
        )
    return value


def validate_s3_use_accelerate(value: bool, *, uri: str | None = None) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"s3_use_accelerate must be a bool, got {value!r}.")
    if value and uri is not None and split_uri(uri)[0] != "s3":
        raise ValueError(f"s3_use_accelerate is only supported for s3:// URIs, got {uri!r}.")
    return value


def open_object_store(
    uri: str,
    *,
    retrier: Retrier,
    download_range_concurrency: int | None = None,
    s3_use_accelerate: bool = False,
) -> ObjectStore:
    scheme, bucket, prefix = split_uri(uri)
    if download_range_concurrency is not None:
        validate_download_range_concurrency(download_range_concurrency, uri=uri)
    validate_s3_use_accelerate(s3_use_accelerate, uri=uri)
    # imported here: the cloud SDKs are an optional extra
    try:
        if scheme == "s3":
            from miles.utils.checkpoint_service.upload.s3_store import S3ObjectStore as store_class
        else:
            from miles.utils.checkpoint_service.upload.gcs_store import GcsObjectStore as store_class
    except ImportError as error:
        raise ImportError(f"{uri} needs the cloud storage SDKs: pip install 'miles[checkpoint-upload]'") from error
    if scheme == "s3":
        return store_class(
            bucket=bucket,
            prefix=prefix,
            retrier=retrier,
            download_range_concurrency=(
                DEFAULT_DOWNLOAD_RANGE_CONCURRENCY
                if download_range_concurrency is None
                else download_range_concurrency
            ),
            s3_use_accelerate=s3_use_accelerate,
        )
    return store_class(bucket=bucket, prefix=prefix, retrier=retrier)
