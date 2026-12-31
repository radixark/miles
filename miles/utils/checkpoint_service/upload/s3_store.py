"""S3 adapter of ObjectStore on boto3.

Every file goes up as an explicit multipart upload that declares a full-object CRC64NVME at
CreateMultipartUpload, so S3 validates the whole object against the checksum sent at Complete and stores it for
HEAD (a checksum sent only at Complete is accepted but not validated). Multipart ETags are never compared. s3transfer
and the CRT client are not used: neither lets the caller declare that checksum type or force multipart, which the
preflight canary needs to exercise the same path (and the same KMS permissions) as a checkpoint file.
"""

from __future__ import annotations

import base64
import logging
import math
import os
import threading
from concurrent.futures import CancelledError, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

import boto3
from awscrt.checksums import crc64nvme
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError
from botocore.exceptions import ConnectionError as BotoConnectionError
from botocore.exceptions import (
    CredentialRetrievalError,
    FlexibleChecksumError,
    HTTPClientError,
    IncompleteReadError,
    NoCredentialsError,
)

from miles.utils.checkpoint_service.upload.object_store import (
    DEFAULT_DOWNLOAD_RANGE_CONCURRENCY,
    DELETE_BATCH_SIZE,
    CredentialsSource,
    ObjectInfo,
    join_key,
    transfer_read_timeout_s,
    validate_download_range_concurrency,
    validate_s3_use_accelerate,
)
from miles.utils.checkpoint_service.upload.retry import (
    ExpiredCredentialsError,
    FatalStoreError,
    Retrier,
    RetryableStoreError,
    StoreError,
)

logger = logging.getLogger(__name__)

_MIN_PART_BYTES = 128 * 1024 * 1024
_MAX_PARTS = 10_000  # S3's limit per object
_PART_CONCURRENCY = 8  # shared by every file, which bounds part buffers to 8 x part size
_READ_CHUNK_BYTES = 8 * 1024 * 1024
# one GET stream reaches only a few MB/s across regions; throughput grows with the streams
_RANGE_BYTES = 64 * 1024 * 1024
_RETRYABLE_CODES = {
    # bytes corrupted in transit: resending the part fixes it
    "BadDigest",
    "XAmzContentChecksumMismatch",
    "SlowDown",
    "ServiceUnavailable",
    "InternalError",
    "RequestTimeout",
    "RequestTimeoutException",
    "Throttling",
    "ThrottlingException",
    "TooManyRequestsException",
    "RequestLimitExceeded",
    "KMS.ThrottlingException",
    "ConditionalRequestConflict",
    "OperationAborted",
}
_EXPIRED_CODES = {"ExpiredToken", "ExpiredTokenException", "TokenRefreshRequired", "RequestExpired"}
# botocore credential provider methods that mean a person's login or long-term keys; env keys never refresh
_USER_CREDENTIAL_METHODS = {"sso", "login", "shared-credentials-file", "config-file", "explicit", "env"}
_CUSTOM_S3_ENDPOINT_ENV_VARS = ("AWS_ENDPOINT_URL_S3", "AWS_ENDPOINT_URL")


class S3ObjectStore:
    checksum_algorithm = "CRC64NVME"

    def __init__(
        self,
        *,
        bucket: str,
        prefix: str,
        retrier: Retrier,
        download_range_concurrency: int = DEFAULT_DOWNLOAD_RANGE_CONCURRENCY,
        s3_use_accelerate: bool = False,
    ) -> None:
        download_range_concurrency = validate_download_range_concurrency(download_range_concurrency)
        s3_use_accelerate = validate_s3_use_accelerate(s3_use_accelerate)
        # keep default pool floor for the shared client even when range concurrency is lowered
        self._max_pool_connections = _PART_CONCURRENCY * 2 + max(
            download_range_concurrency, DEFAULT_DOWNLOAD_RANGE_CONCURRENCY
        )
        self._bucket = bucket
        self._prefix = prefix
        self._retrier = retrier
        self._s3_use_accelerate = s3_use_accelerate
        self._session = boto3.Session()
        self._client = self._create_client()
        self._parts = ThreadPoolExecutor(max_workers=_PART_CONCURRENCY, thread_name_prefix="s3-upload-part")
        self._ranges = ThreadPoolExecutor(
            max_workers=download_range_concurrency, thread_name_prefix="s3-download-range"
        )
        self._uploads_stopped = threading.Event()

    def file_checksum(self, local_path: Path) -> str:
        crc = 0
        with open(local_path, "rb") as file:
            while chunk := file.read(_READ_CHUNK_BYTES):
                crc = crc64nvme(chunk, crc)
        return base64.b64encode(crc.to_bytes(8, "big")).decode()

    def upload_file(self, local_path: Path, key: str, *, checksum: str) -> ObjectInfo:
        size = local_path.stat().st_size
        part_size = max(_MIN_PART_BYTES, math.ceil(size / _MAX_PARTS))
        full_key = join_key(self._prefix, key)
        upload_id = self._request(
            f"create upload of {key}",
            lambda client: client.create_multipart_upload(
                Bucket=self._bucket, Key=full_key, ChecksumAlgorithm="CRC64NVME", ChecksumType="FULL_OBJECT"
            ),
        )["UploadId"]
        futures = []
        try:
            # an empty file is one empty part
            for number, offset in enumerate(range(0, max(size, 1), part_size), start=1):
                futures.append(
                    self._parts.submit(
                        self._upload_part,
                        local_path,
                        key=full_key,
                        upload_id=upload_id,
                        number=number,
                        offset=offset,
                        length=min(part_size, size - offset),
                    )
                )
            parts = [future.result() for future in futures]
            response = self._request(
                f"complete upload of {key}",
                lambda client: self._complete(
                    client, key=full_key, upload_id=upload_id, parts=parts, checksum=checksum, size=size
                ),
            )
        except BaseException:
            for future in futures:
                future.cancel()
            # parts still sending after the abort would be stored again and billed
            wait(futures)
            self._abort(full_key, upload_id=upload_id)
            raise
        return ObjectInfo(size=size, checksum=response["ChecksumCRC64NVME"])

    def download_file(self, key: str, local_path: Path) -> None:
        full_key = join_key(self._prefix, key)
        size = self._request(
            f"head {key}", lambda client: client.head_object(Bucket=self._bucket, Key=full_key)["ContentLength"]
        )
        with open(local_path, "wb") as file:
            file.truncate(size)
        futures = [
            self._ranges.submit(
                self._download_range, full_key, local_path, offset=offset, end=min(offset + _RANGE_BYTES, size)
            )
            for offset in range(0, size, _RANGE_BYTES)
        ]
        try:
            for future in futures:
                future.result()
        except BaseException:
            for future in futures:
                future.cancel()
            wait(futures)
            raise

    def _download_range(self, key: str, local_path: Path, *, offset: int, end: int) -> None:
        def request(client: Any) -> None:
            body = client.get_object(Bucket=self._bucket, Key=key, Range=f"bytes={offset}-{end - 1}")["Body"]
            with open(local_path, "r+b") as file:
                file.seek(offset)
                for chunk in body.iter_chunks(_READ_CHUNK_BYTES):
                    file.write(chunk)
                if file.tell() != end:
                    raise RetryableStoreError(f"bytes {offset}-{end - 1} of {key} ended at {file.tell()}")

        self._request(f"download {key} bytes {offset}-{end - 1}", request)

    def head(self, key: str) -> ObjectInfo | None:
        def request(client: Any) -> dict | None:
            try:
                return client.head_object(Bucket=self._bucket, Key=join_key(self._prefix, key), ChecksumMode="ENABLED")
            except ClientError as error:
                if _status(error) == 404:
                    return None
                raise

        response = self._request(f"head {key}", request)
        if response is None:
            return None
        return ObjectInfo(size=response["ContentLength"], checksum=response.get("ChecksumCRC64NVME", ""))

    def put_if_absent(self, key: str, body: bytes) -> bool:
        def request(client: Any) -> bool:
            try:
                client.put_object(Bucket=self._bucket, Key=join_key(self._prefix, key), Body=body, IfNoneMatch="*")
            except ClientError as error:
                if _status(error) == 412:
                    return False
                raise
            return True

        return self._request(f"create {key}", request)

    def put(self, key: str, body: bytes) -> None:
        self._request(
            f"put {key}",
            lambda client: client.put_object(Bucket=self._bucket, Key=join_key(self._prefix, key), Body=body),
        )

    def get(self, key: str) -> bytes:
        return self._request(
            f"get {key}",
            lambda client: client.get_object(Bucket=self._bucket, Key=join_key(self._prefix, key))["Body"].read(),
        )

    def list(self, prefix: str) -> list[str]:
        root = f"{self._prefix}/" if self._prefix else ""

        def request(client: Any) -> list[str]:
            pages = client.get_paginator("list_objects_v2").paginate(Bucket=self._bucket, Prefix=root + prefix)
            return [item["Key"][len(root) :] for page in pages for item in page.get("Contents", [])]

        return self._request(f"list {prefix}", request)

    def delete_many(self, keys: list[str]) -> None:
        for start in range(0, len(keys), DELETE_BATCH_SIZE):
            batch = keys[start : start + DELETE_BATCH_SIZE]
            self._request(
                f"delete {len(batch)} objects", lambda client, batch=batch: self._delete_batch(client, batch)
            )

    def credentials_source(self) -> CredentialsSource:
        credentials = self._session.get_credentials()
        if credentials is None:
            raise FatalStoreError("no AWS credentials found")
        method = credentials.method
        return CredentialsSource(
            description=f"botocore credential method {method!r}",
            is_user_credentials=method in _USER_CREDENTIAL_METHODS,
        )

    def lifecycle_problems(self) -> tuple[list[str], list[str]]:
        def request(client: Any) -> list[dict]:
            try:
                return client.get_bucket_lifecycle_configuration(Bucket=self._bucket)["Rules"]
            except ClientError as error:
                if _code(error) == "NoSuchLifecycleConfiguration":
                    return []
                raise

        try:
            rules = self._request("read the lifecycle rules", request)
        except FatalStoreError as error:
            return [f"could not read the lifecycle rules of s3://{self._bucket} ({error})"], []
        # read apart: without s3:GetBucketVersioning, an expiring rule must still fail the preflight
        try:
            versioning = self._request(
                "read the versioning state", lambda client: client.get_bucket_versioning(Bucket=self._bucket)
            )
        except FatalStoreError as error:
            warnings, errors = s3_lifecycle_problems(rules, bucket=self._bucket, prefix=self._prefix, versioned=False)
            return [f"could not read the versioning state of s3://{self._bucket} ({error})", *warnings], errors
        return s3_lifecycle_problems(
            rules, bucket=self._bucket, prefix=self._prefix, versioned=versioning.get("Status") == "Enabled"
        )

    def stop_uploads(self) -> None:
        self._uploads_stopped.set()

    def _upload_part(self, local_path: Path, *, key: str, upload_id: str, number: int, offset: int, length: int):
        # interpreter exit joins this pool, so parts queued behind a closed uploader would otherwise all still send
        if self._uploads_stopped.is_set():
            raise CancelledError(f"uploads stopped before part {number} of {key}")
        with open(local_path, "rb") as file:
            file.seek(offset)
            body = file.read(length)
        response = self._request(
            f"upload part {number} of {key}",
            lambda client: client.upload_part(
                Bucket=self._bucket,
                Key=key,
                UploadId=upload_id,
                PartNumber=number,
                Body=body,
                ChecksumAlgorithm="CRC64NVME",
            ),
        )
        return {"PartNumber": number, "ETag": response["ETag"], "ChecksumCRC64NVME": response["ChecksumCRC64NVME"]}

    def _complete(self, client: Any, *, key: str, upload_id: str, parts: list[dict], checksum: str, size: int):
        try:
            response = client.complete_multipart_upload(
                Bucket=self._bucket,
                Key=key,
                UploadId=upload_id,
                MultipartUpload={"Parts": parts},
                ChecksumCRC64NVME=checksum,
                ChecksumType="FULL_OBJECT",
            )
            # a Complete resent after a lost reply succeeds again but without the checksum
            if "ChecksumCRC64NVME" in response:
                return response
        except ClientError as error:
            if _code(error) in {"BadDigest", "XAmzContentChecksumMismatch"}:
                # the stored parts do not change, so neither does a resent Complete; the step retries the file
                raise StoreError(f"the parts of {key} do not combine to the file's checksum ({error})") from error
            if _code(error) != "NoSuchUpload":
                raise
        # an earlier Complete may have succeeded and lost its reply; the stored object tells
        try:
            head = client.head_object(Bucket=self._bucket, Key=key, ChecksumMode="ENABLED")
        except ClientError as error:
            if _status(error) != 404:
                raise
        else:
            if head["ContentLength"] == size and head.get("ChecksumCRC64NVME") == checksum:
                return head
            if "ChecksumCRC64NVME" not in head:
                raise FatalStoreError(
                    f"S3 stored {key} without a full-object CRC64NVME checksum; this endpoint does not support "
                    "the checksums miles verifies uploads with"
                )
        # not retryable here: every retry of this Complete finds the same dead upload; the step retries the file
        raise StoreError(f"the multipart upload of {key} is gone and the object was not stored")

    def _abort(self, key: str, *, upload_id: str) -> None:
        try:
            self._request(
                f"abort upload of {key}",
                lambda client: client.abort_multipart_upload(Bucket=self._bucket, Key=key, UploadId=upload_id),
            )
        except StoreError:
            # a bucket rule for AbortIncompleteMultipartUpload reclaims it; preflight warns when there is none
            logger.warning(f"checkpoint upload: could not abort the multipart upload of {key}", exc_info=True)

    def _delete_batch(self, client: Any, keys: list[str]) -> None:
        objects = [{"Key": join_key(self._prefix, key)} for key in keys]
        response = client.delete_objects(Bucket=self._bucket, Delete={"Objects": objects, "Quiet": True})
        if errors := response.get("Errors"):
            first = errors[0]
            raise _classify(first["Code"], status=None, message=f"{len(errors)} deletes failed, e.g. {first}")

    def _request(self, what: str, request):
        return self._retrier.call(lambda: self._translated(request), what=what, refresh_credentials=self._refresh)

    def _translated(self, request):
        try:
            return request(self._client)
        except StoreError:
            raise
        except ClientError as error:
            raise _classify(_code(error), status=_status(error), message=str(error)) from error
        # a truncated or corrupted response body is a network event, not a refusal
        except (BotoConnectionError, HTTPClientError, IncompleteReadError, FlexibleChecksumError) as error:
            raise RetryableStoreError(str(error)) from error
        except CredentialRetrievalError as error:
            raise ExpiredCredentialsError(str(error)) from error
        except (NoCredentialsError, BotoCoreError) as error:
            raise FatalStoreError(str(error)) from error

    def _refresh(self) -> None:
        self._session = boto3.Session()
        self._client = self._create_client()

    def _create_client(self) -> Any:
        # botocore refuses S3 Transfer Acceleration when any custom endpoint URL is configured
        s3_config = (
            {"use_accelerate_endpoint": True}
            if self._s3_use_accelerate and not _has_custom_s3_endpoint(self._session)
            else None
        )
        return self._session.client(
            "s3",
            config=Config(
                retries={"total_max_attempts": 1},  # the Retrier retries, classifies and counts
                connect_timeout=10,
                read_timeout=transfer_read_timeout_s(_MIN_PART_BYTES),
                max_pool_connections=self._max_pool_connections,
                s3=s3_config,
            ),
        )


def s3_lifecycle_problems(
    rules: list[dict], *, bucket: str, prefix: str, versioned: bool
) -> tuple[list[str], list[str]]:
    """(warnings, errors): an expiration rule on the prefix deletes checkpoints behind miles' back; without an
    AbortIncompleteMultipartUpload rule the parts of an interrupted upload are billed forever; in a versioned bucket
    without NoncurrentVersionExpiration, every pruned checkpoint stays billed as a noncurrent version."""
    ours = f"{prefix}/" if prefix else ""
    enabled = [(rule, rule_prefix) for rule in rules if (rule_prefix := _rule_prefix(rule)) is not None]
    errors = [
        f"lifecycle rule {rule.get('ID')!r} of s3://{bucket} expires objects under {rule_prefix!r}, which "
        f"overlaps the checkpoint prefix {ours!r}; remove it or upload to another prefix"
        for rule, rule_prefix in enabled
        if {"Days", "Date"} & set(rule.get("Expiration", {}))
        and (ours.startswith(rule_prefix) or rule_prefix.startswith(ours))
    ]
    aborts = any("AbortIncompleteMultipartUpload" in rule and ours.startswith(p) for rule, p in enabled)
    warnings = (
        []
        if aborts
        else [
            f"s3://{bucket} has no AbortIncompleteMultipartUpload lifecycle rule covering {ours!r}; the parts of "
            "interrupted uploads stay billed until one is added"
        ]
    )
    expires_noncurrent = any("NoncurrentVersionExpiration" in rule and ours.startswith(p) for rule, p in enabled)
    if versioned and not expires_noncurrent:
        warnings.append(
            f"s3://{bucket} is versioned with no NoncurrentVersionExpiration rule covering {ours!r}; pruned "
            "checkpoints stay billed as noncurrent versions"
        )
    return warnings, errors


def _rule_prefix(rule: dict) -> str | None:
    """The prefix an enabled rule applies to; None when disabled or filtered by tag (miles never tags objects)."""
    if rule.get("Status") != "Enabled":
        return None
    rule_filter = rule.get("Filter", {})
    conjunction = rule_filter.get("And", {})
    if "Tag" in rule_filter or conjunction.get("Tags"):
        return None
    return rule_filter.get("Prefix", conjunction.get("Prefix", rule.get("Prefix", "")))


def _classify(code: str, *, status: int | None, message: str) -> StoreError:
    if code in _EXPIRED_CODES:
        return ExpiredCredentialsError(message)
    if code in _RETRYABLE_CODES or status == 429 or (status is not None and status >= 500):
        return RetryableStoreError(message)
    return FatalStoreError(message)


def _code(error: ClientError) -> str:
    return error.response.get("Error", {}).get("Code", "")


def _has_custom_s3_endpoint(session: boto3.Session) -> bool:
    botocore_session = session._session
    if botocore_session.get_config_variable("ignore_configured_endpoint_urls"):
        return False
    if any(os.environ.get(name) for name in _CUSTOM_S3_ENDPOINT_ENV_VARS):
        return True
    scoped_config = botocore_session.get_scoped_config()
    if scoped_config.get("endpoint_url"):
        return True
    if services_name := scoped_config.get("services"):
        services = (botocore_session.full_config.get("services") or {}).get(services_name)
        if isinstance(services, dict):
            s3_service = services.get("s3")
            if isinstance(s3_service, dict) and s3_service.get("endpoint_url"):
                return True
    return False


def _status(error: ClientError) -> int | None:
    return error.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
