"""GCS adapter of ObjectStore on google-cloud-storage, with CRC32C checksums and generation-0 preconditions.

The client library's own retries are turned off (``retry=None``) so the Retrier classifies and counts every retry.
"""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import google.auth
import google_crc32c
import requests
from google.api_core import exceptions as api_exceptions
from google.auth import exceptions as auth_exceptions
from google.cloud import storage
from google.oauth2.credentials import Credentials as UserCredentials
from google.oauth2.service_account import Credentials as ServiceAccountKeyCredentials

from miles.utils.checkpoint_service.upload.object_store import (
    DELETE_BATCH_SIZE,
    CredentialsSource,
    ObjectInfo,
    join_key,
    transfer_read_timeout_s,
)
from miles.utils.checkpoint_service.upload.retry import (
    ExpiredCredentialsError,
    FatalStoreError,
    Retrier,
    RetryableStoreError,
    StoreError,
)

try:
    from google.cloud.storage.exceptions import DataCorruption  # google-cloud-storage >= 3
except ImportError:
    from google.resumable_media.common import DataCorruption

_CHUNK_BYTES = 128 * 1024 * 1024  # resumable upload chunk; a multiple of 256 KiB
_READ_CHUNK_BYTES = 8 * 1024 * 1024
_METADATA_TIMEOUT_S = 60
_RETRYABLE_ERRORS = (
    api_exceptions.TooManyRequests,
    api_exceptions.ServerError,
    auth_exceptions.TransportError,
    requests.exceptions.ConnectionError,
    requests.exceptions.Timeout,
    requests.exceptions.ChunkedEncodingError,
    DataCorruption,
)
_EXPIRED_ERRORS = (api_exceptions.Unauthorized, auth_exceptions.RefreshError)


class GcsObjectStore:
    checksum_algorithm = "CRC32C"

    def __init__(self, *, bucket: str, prefix: str, retrier: Retrier) -> None:
        self._bucket_name = bucket
        self._prefix = prefix
        self._retrier = retrier
        self._client = storage.Client()

    def file_checksum(self, local_path: Path) -> str:
        crc = google_crc32c.Checksum()
        with open(local_path, "rb") as file:
            while chunk := file.read(_READ_CHUNK_BYTES):
                crc.update(chunk)
        return base64.b64encode(crc.digest()).decode()

    def upload_file(self, local_path: Path, key: str, *, checksum: str) -> ObjectInfo:
        def request(bucket: Any) -> ObjectInfo:
            blob = bucket.blob(join_key(self._prefix, key), chunk_size=_CHUNK_BYTES)
            # GCS rejects the upload when the bytes do not match the crc32c in its metadata
            blob.crc32c = checksum
            blob.upload_from_filename(
                str(local_path), checksum="crc32c", retry=None, timeout=transfer_read_timeout_s(_CHUNK_BYTES)
            )
            return ObjectInfo(size=blob.size, checksum=blob.crc32c)

        return self._request(f"upload {key}", request)

    def stop_uploads(self) -> None:
        pass  # one resumable stream per file: an upload already sending finishes

    def download_file(self, key: str, local_path: Path) -> None:
        self._request(
            f"download {key}",
            lambda bucket: bucket.blob(join_key(self._prefix, key)).download_to_filename(
                str(local_path), checksum="crc32c", retry=None, timeout=transfer_read_timeout_s(_CHUNK_BYTES)
            ),
        )

    def head(self, key: str) -> ObjectInfo | None:
        blob = self._request(
            f"head {key}",
            lambda bucket: bucket.get_blob(join_key(self._prefix, key), retry=None, timeout=_METADATA_TIMEOUT_S),
        )
        return None if blob is None else ObjectInfo(size=blob.size, checksum=blob.crc32c)

    def put_if_absent(self, key: str, body: bytes) -> bool:
        def request(bucket: Any) -> bool:
            try:
                bucket.blob(join_key(self._prefix, key)).upload_from_string(
                    body, if_generation_match=0, retry=None, timeout=_METADATA_TIMEOUT_S
                )
            except api_exceptions.PreconditionFailed:
                return False
            return True

        return self._request(f"create {key}", request)

    def put(self, key: str, body: bytes) -> None:
        self._request(
            f"put {key}",
            lambda bucket: bucket.blob(join_key(self._prefix, key)).upload_from_string(
                body, if_generation_match=None, retry=None, timeout=_METADATA_TIMEOUT_S
            ),
        )

    def get(self, key: str) -> bytes:
        return self._request(
            f"get {key}",
            lambda bucket: bucket.blob(join_key(self._prefix, key)).download_as_bytes(
                retry=None, timeout=_METADATA_TIMEOUT_S
            ),
        )

    def list(self, prefix: str) -> list[str]:
        root = f"{self._prefix}/" if self._prefix else ""
        return self._request(
            f"list {prefix}",
            lambda bucket: [
                blob.name[len(root) :]
                for blob in self._client.list_blobs(
                    bucket, prefix=root + prefix, retry=None, timeout=_METADATA_TIMEOUT_S
                )
            ],
        )

    def delete_many(self, keys: list[str]) -> None:
        for start in range(0, len(keys), DELETE_BATCH_SIZE):
            names = [join_key(self._prefix, key) for key in keys[start : start + DELETE_BATCH_SIZE]]
            # on_error gets only the objects that are already gone; any other failure raises
            self._request(
                f"delete {len(names)} objects",
                lambda bucket, names=names: bucket.delete_blobs(
                    names, on_error=lambda blob: None, retry=None, timeout=_METADATA_TIMEOUT_S
                ),
            )

    def credentials_source(self) -> CredentialsSource:
        credentials, _ = google.auth.default()
        return CredentialsSource(
            description=f"google.auth credentials {type(credentials).__module__}.{type(credentials).__name__}",
            # a service-account key file is a long-term key, like static AWS keys
            is_user_credentials=isinstance(credentials, (UserCredentials, ServiceAccountKeyCredentials)),
        )

    def lifecycle_problems(self) -> tuple[list[str], list[str]]:
        def request(bucket: Any) -> tuple[list[dict], bool]:
            bucket.reload(retry=None, timeout=_METADATA_TIMEOUT_S)
            return list(bucket.lifecycle_rules), bool(bucket.versioning_enabled)

        try:
            rules, versioned = self._request("read the lifecycle rules", request)
        except FatalStoreError as error:
            return [f"could not read the lifecycle rules of gs://{self._bucket_name} ({error})"], []
        expires_noncurrent = any(
            rule.get("action", {}).get("type") == "Delete"
            and (
                "daysSinceNoncurrentTime" in rule.get("condition", {})
                or rule.get("condition", {}).get("isLive") is False
            )
            for rule in rules
        )
        warnings = (
            [
                f"gs://{self._bucket_name} is versioned with no lifecycle rule deleting noncurrent versions; pruned "
                "checkpoints stay billed"
            ]
            if versioned and not expires_noncurrent
            else []
        )
        return warnings, gcs_lifecycle_errors(rules, bucket=self._bucket_name, prefix=self._prefix)

    def _request(self, what: str, request):
        return self._retrier.call(lambda: self._translated(request), what=what, refresh_credentials=self._refresh)

    def _translated(self, request):
        try:
            return request(self._client.bucket(self._bucket_name))
        except StoreError:
            raise
        except _EXPIRED_ERRORS as error:
            raise ExpiredCredentialsError(str(error)) from error
        except _RETRYABLE_ERRORS as error:
            raise RetryableStoreError(str(error)) from error
        except api_exceptions.GoogleAPICallError as error:
            # 408, and the 400 GCS answers when an upload's bytes miss their crc32c, may succeed when sent again
            # (https://cloud.google.com/storage/docs/retry-strategy)
            if error.code == 408 or (error.code == 400 and "crc32c" in str(error).lower()):
                raise RetryableStoreError(str(error)) from error
            raise FatalStoreError(str(error)) from error
        except auth_exceptions.GoogleAuthError as error:
            raise FatalStoreError(str(error)) from error

    def _refresh(self) -> None:
        # runs outside _translated, inside the Retrier; an untranslated error would crash the uploader thread
        try:
            self._client = storage.Client()
        except (api_exceptions.GoogleAPICallError, auth_exceptions.GoogleAuthError) as error:
            raise FatalStoreError(f"could not refresh the GCS credentials: {error}") from error


def gcs_lifecycle_errors(rules: list[dict], *, bucket: str, prefix: str) -> list[str]:
    """Delete rules that can remove live objects under the prefix delete checkpoints behind miles' back."""
    ours = f"{prefix}/" if prefix else ""
    noncurrent_conditions = {"daysSinceNoncurrentTime", "noncurrentTimeBefore", "numNewerVersions"}
    errors = []
    for rule in rules:
        condition = rule.get("condition", {})
        deletes_live = condition.get("isLive", True) and not noncurrent_conditions & set(condition)
        if rule.get("action", {}).get("type") != "Delete" or not deletes_live:
            continue
        prefixes = condition.get("matchesPrefix") or [""]
        if any(ours.startswith(p) or p.startswith(ours) for p in prefixes):
            errors.append(
                f"a Delete lifecycle rule of gs://{bucket} ({condition}) covers the checkpoint prefix {ours!r}; "
                "remove it or upload to another prefix"
            )
    return errors
