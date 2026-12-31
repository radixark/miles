"""The GCS adapter against stub bucket objects; no real GCS is contacted."""

from types import SimpleNamespace

import pytest
from google.api_core import exceptions as api_exceptions

from miles.utils.checkpoint_service.upload import gcs_store
from miles.utils.checkpoint_service.upload.gcs_store import GcsObjectStore, gcs_lifecycle_errors
from miles.utils.checkpoint_service.upload.object_store import open_object_store
from miles.utils.checkpoint_service.upload.retry import (
    ExpiredCredentialsError,
    FatalStoreError,
    Retrier,
    RetryableStoreError,
)


class StubBlob:
    def __init__(self, bucket, name):
        self.bucket, self.name = bucket, name

    def upload_from_string(self, body, *, if_generation_match, retry, timeout):
        assert if_generation_match in (0, None) and retry is None
        if self.bucket.faults:
            raise self.bucket.faults.pop(0)
        if if_generation_match == 0 and self.name in self.bucket.objects:
            raise api_exceptions.PreconditionFailed("exists")
        self.bucket.objects[self.name] = body


class StubBucket:
    def __init__(self):
        self.objects, self.faults = {}, []

    def blob(self, name, **_):
        return StubBlob(self, name)


@pytest.fixture
def store(monkeypatch):
    bucket = StubBucket()
    monkeypatch.setattr(gcs_store.storage, "Client", lambda: SimpleNamespace(bucket=lambda name: bucket))
    gcs = GcsObjectStore(bucket="b", prefix="runs/a", retrier=Retrier(sleep=lambda _: None, max_attempts=2))
    return SimpleNamespace(gcs=gcs, bucket=bucket)


def test_put_if_absent_uses_generation_zero_and_412_means_it_exists(store):
    assert store.gcs.put_if_absent("_manifests/step_000000001.json", b"{}")
    assert not store.gcs.put_if_absent("_manifests/step_000000001.json", b"{}")
    assert list(store.bucket.objects) == ["runs/a/_manifests/step_000000001.json"]


def test_put_replaces_an_existing_object(store):
    store.gcs.put("_leases/step_000000001/eval.json", b"old")
    store.gcs.put("_leases/step_000000001/eval.json", b"new")

    assert store.bucket.objects["runs/a/_leases/step_000000001/eval.json"] == b"new"


@pytest.mark.parametrize(
    "error, expected",
    [
        (api_exceptions.TooManyRequests("429"), RetryableStoreError),
        (api_exceptions.ServiceUnavailable("503"), RetryableStoreError),
        (api_exceptions.Unauthorized("401"), ExpiredCredentialsError),
        (api_exceptions.Forbidden("403"), FatalStoreError),
        (api_exceptions.NotFound("no bucket"), FatalStoreError),
        (api_exceptions.from_http_status(408, "request timeout"), RetryableStoreError),
        (api_exceptions.BadRequest("Provided CRC32C does not match the computed one"), RetryableStoreError),
        (api_exceptions.BadRequest("invalid argument"), FatalStoreError),
    ],
)
def test_errors_are_classified(store, error, expected):
    store.bucket.faults = [error] * 2

    with pytest.raises(expected):
        store.gcs.put_if_absent("k", b"{}")


def test_delete_rules_that_reach_live_objects_under_the_prefix_are_errors():
    rules = [
        {"action": {"type": "Delete"}, "condition": {"age": 30}},
        {"action": {"type": "Delete"}, "condition": {"age": 1, "matchesPrefix": ["logs/"]}},
        {"action": {"type": "Delete"}, "condition": {"daysSinceNoncurrentTime": 7}},
        {"action": {"type": "Delete"}, "condition": {"isLive": False, "age": 1}},
        {"action": {"type": "SetStorageClass", "storageClass": "COLDLINE"}, "condition": {"age": 30}},
    ]

    errors = gcs_lifecycle_errors(rules, bucket="b", prefix="runs/a")

    assert len(errors) == 1 and "'age': 30" in errors[0]


def test_a_failed_credential_refresh_is_a_store_error_not_a_crash(store, monkeypatch):
    """The refresh runs inside the Retrier, outside the error translation; an untranslated error kills the uploader."""
    store.bucket.faults = [api_exceptions.Unauthorized("401")]

    def no_credentials():
        raise gcs_store.auth_exceptions.DefaultCredentialsError("no credentials")

    monkeypatch.setattr(gcs_store.storage, "Client", no_credentials)

    with pytest.raises(FatalStoreError, match="refresh"):
        store.gcs.put_if_absent("k", b"{}")


def test_open_object_store_accepts_s3_use_accelerate_false_for_gcs(monkeypatch):
    bucket = StubBucket()
    monkeypatch.setattr(gcs_store.storage, "Client", lambda: SimpleNamespace(bucket=lambda name: bucket))

    opened = open_object_store("gs://b/runs/a", retrier=Retrier(sleep=lambda _: None), s3_use_accelerate=False)

    assert isinstance(opened, GcsObjectStore)
