"""The S3 requests the checkpoint uploader relies on, against a real bucket.

Run with credentials for the bucket and CKPT_S3_TEST_URI=s3://bucket/prefix; every test works under a fresh
sub-prefix that it deletes afterwards.
"""

import os
import secrets
from concurrent.futures import ThreadPoolExecutor

import pytest

URI = os.environ.get("CKPT_S3_TEST_URI")
pytestmark = pytest.mark.skipif(not URI, reason="set CKPT_S3_TEST_URI=s3://bucket/prefix to run")

from miles.utils.checkpoint_service.upload import s3_store  # noqa: E402
from miles.utils.checkpoint_service.upload.object_store import open_object_store  # noqa: E402
from miles.utils.checkpoint_service.upload.preflight import PreflightError, run_preflight  # noqa: E402
from miles.utils.checkpoint_service.upload.remote_layout import delete_prefix  # noqa: E402
from miles.utils.checkpoint_service.upload.retry import (  # noqa: E402
    FatalStoreError,
    Retrier,
    RetryableStoreError,
    StoreError,
)


@pytest.fixture
def store():
    uri = f"{URI.rstrip('/')}/contract-{secrets.token_hex(4)}"
    opened = open_object_store(uri, retrier=Retrier())
    yield opened
    delete_prefix(opened, "")
    assert opened.list("") == []
    leaked = opened._client.list_multipart_uploads(Bucket=opened._bucket, Prefix=opened._prefix).get("Uploads", [])
    assert leaked == [], "an upload that failed was not aborted"


def test_preflight_accepts_the_bucket_only_with_user_credentials_allowed(store):
    run_preflight(store, uri=URI, allow_user_credentials=True)
    if store.credentials_source().is_user_credentials:
        with pytest.raises(PreflightError, match="refusing user credentials"):
            run_preflight(store, uri=URI, allow_user_credentials=False)


def test_the_lifecycle_rules_raise_no_error(store):
    warnings, errors = store.lifecycle_problems()
    print("lifecycle warnings:", warnings)
    assert errors == []


@pytest.mark.parametrize("size", [0, 1, 20 * 1024 * 1024 + 7], ids=["empty", "one-byte", "four-parts"])
def test_a_multipart_upload_records_the_full_object_crc64nvme(store, tmp_path, monkeypatch, size):
    monkeypatch.setattr(s3_store, "_MIN_PART_BYTES", 5 * 1024 * 1024)  # S3's minimum part size
    path = tmp_path / "f"
    path.write_bytes(secrets.token_bytes(size))
    checksum = store.file_checksum(path)

    uploaded = store.upload_file(path, "data/f", checksum=checksum)

    assert (uploaded.size, uploaded.checksum) == (size, checksum)
    assert store.head("data/f") == uploaded
    store.download_file("data/f", tmp_path / "back")
    assert (tmp_path / "back").read_bytes() == path.read_bytes()


def test_a_wrong_checksum_is_refused(store, tmp_path):
    path = tmp_path / "f"
    path.write_bytes(b"payload")
    other = tmp_path / "other"
    other.write_bytes(b"different")

    with pytest.raises(StoreError, match="do not combine") as raised:
        store.upload_file(path, "data/f", checksum=store.file_checksum(other))

    assert not isinstance(raised.value, (RetryableStoreError, FatalStoreError)), "a resent Complete fails the same"
    assert store.head("data/f") is None


def test_create_only_writes_are_enforced(store):
    assert store.put_if_absent("manifests/x", b"1")
    assert not store.put_if_absent("manifests/x", b"2")
    assert store.get("manifests/x") == b"1"


def test_listing_and_deleting_page_past_1000_keys(store):
    keys = [f"many/{i:05d}" for i in range(1100)]
    with ThreadPoolExecutor(32) as pool:
        list(pool.map(lambda key: store.put(key, b""), keys))

    assert sorted(store.list("many/")) == keys
    store.delete_many(keys)
    assert store.list("many/") == []


def test_a_second_complete_after_a_lost_reply_reads_the_stored_object(store, tmp_path):
    path = tmp_path / "f"
    path.write_bytes(b"x" * 1000)
    checksum = store.file_checksum(path)
    key = s3_store.join_key(store._prefix, "data/f")
    client = store._client
    upload_id = client.create_multipart_upload(
        Bucket=store._bucket, Key=key, ChecksumAlgorithm="CRC64NVME", ChecksumType="FULL_OBJECT"
    )["UploadId"]
    part = store._upload_part(path, key=key, upload_id=upload_id, number=1, offset=0, length=1000)
    complete = dict(key=key, upload_id=upload_id, parts=[part], checksum=checksum, size=1000)
    store._complete(client, **complete)

    # S3 answers a repeated Complete again for a while, and from the stored object (NoSuchUpload) after that
    response = store._complete(client, **complete)

    assert response["ChecksumCRC64NVME"] == checksum


def test_a_complete_of_an_aborted_upload_fails_the_file_at_once(store, tmp_path):
    path = tmp_path / "f"
    path.write_bytes(b"x" * 1000)
    key = s3_store.join_key(store._prefix, "data/f")
    client = store._client
    upload_id = client.create_multipart_upload(
        Bucket=store._bucket, Key=key, ChecksumAlgorithm="CRC64NVME", ChecksumType="FULL_OBJECT"
    )["UploadId"]
    part = store._upload_part(path, key=key, upload_id=upload_id, number=1, offset=0, length=1000)
    client.abort_multipart_upload(Bucket=store._bucket, Key=key, UploadId=upload_id)

    with pytest.raises(StoreError, match="is gone") as raised:
        store._complete(
            client, key=key, upload_id=upload_id, parts=[part], checksum=store.file_checksum(path), size=1000
        )

    assert not isinstance(raised.value, (RetryableStoreError, FatalStoreError))
    assert store.head("data/f") is None
