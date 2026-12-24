"""Startup checks of the upload destination; each failure names its remedy, so a misconfigured run never trains."""

from __future__ import annotations

import logging
import secrets
import tempfile
from pathlib import Path

from miles.utils.checkpoint_service.upload.object_store import ObjectStore
from miles.utils.checkpoint_service.upload.retry import StoreError

logger = logging.getLogger(__name__)

_CANARY_PREFIX = "_canary/"
_PERMISSIONS = (
    "put, get, head, list and delete objects under the prefix (S3: s3:PutObject, s3:GetObject, s3:ListBucket, "
    "s3:DeleteObject, s3:AbortMultipartUpload, and kms:GenerateDataKey + kms:Decrypt for an SSE-KMS bucket; "
    "GCS: roles/storage.objectAdmin)"
)


class PreflightError(RuntimeError):
    pass


def run_preflight(store: ObjectStore, *, uri: str, allow_user_credentials: bool) -> None:
    _check_credentials(store, allow_user_credentials=allow_user_credentials)
    _upload_canary(store, uri=uri)
    _check_lifecycle(store, uri=uri)


def _check_credentials(store: ObjectStore, *, allow_user_credentials: bool) -> None:
    try:
        source = store.credentials_source()
    except StoreError as error:
        raise PreflightError(f"--save-upload-uri: no usable credentials ({error})") from error
    logger.info(f"checkpoint upload: credentials from {source.description}")
    if source.is_user_credentials and not allow_user_credentials:
        raise PreflightError(
            f"--save-upload-uri: refusing user credentials ({source.description}). An SSO session expires "
            "after at most 12 h (8 h by default) and long-term user keys outlive the person's access, so uploads "
            "of a long run stop or leak. Run with a workload identity (instance profile, IRSA, EKS Pod Identity, "
            "IAM Roles Anywhere, GCS workload identity), or pass --save-upload-allow-user-credentials."
        )


def _upload_canary(store: ObjectStore, *, uri: str) -> None:
    """Checksummed upload, HEAD, create-only write and delete: the requests and permissions a checkpoint needs."""
    key = f"{_CANARY_PREFIX}{secrets.token_hex(8)}"
    try:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "canary"
            path.write_bytes(secrets.token_bytes(1024))
            checksum = store.file_checksum(path)
            uploaded = store.upload_file(path, key, checksum=checksum)
        head = store.head(key)
        # a store that ignores create-only writes would let two runs overwrite each other's manifests
        first, second = store.put_if_absent(f"{key}.once", b"1"), store.put_if_absent(f"{key}.once", b"2")
        store.delete_many([key, f"{key}.once"])
    except StoreError as error:
        raise PreflightError(
            f"--save-upload-uri {uri}: the canary upload failed ({error!r}). Check that the bucket exists and "
            f"that the credentials may {_PERMISSIONS}."
        ) from error
    if not first or second:
        raise PreflightError(
            f"--save-upload-uri {uri}: a create-only write (If-None-Match: * / ifGenerationMatch=0) "
            f"{'was refused' if not first else 'overwrote an existing object'}; the store does not enforce "
            "create-only writes, which commits and conflicting-writer detection rely on"
        )
    if head is None or head != uploaded or uploaded.checksum != checksum:
        raise PreflightError(
            f"--save-upload-uri {uri}: the canary object reads back as {head}, uploaded as {uploaded} with local "
            f"checksum {checksum}; the store does not record full-object checksums for this bucket"
        )


def _check_lifecycle(store: ObjectStore, *, uri: str) -> None:
    warnings, errors = store.lifecycle_problems()
    for warning in warnings:
        logger.warning(f"checkpoint upload: {warning}")
    if errors:
        raise PreflightError(f"--save-upload-uri {uri}: " + "; ".join(errors))
