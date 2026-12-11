"""The S3 adapter against a stub client whose every call is validated against botocore's S3 model. No real S3 is
contacted."""

import io
from concurrent.futures import CancelledError
from types import SimpleNamespace

import boto3
import pytest
from botocore.exceptions import ClientError, EndpointConnectionError
from botocore.response import StreamingBody
from botocore.validate import ParamValidator

from miles.utils.checkpoint_service.upload import s3_store
from miles.utils.checkpoint_service.upload.retry import FatalStoreError, Retrier, RetryableStoreError, StoreError
from miles.utils.checkpoint_service.upload.s3_store import S3ObjectStore, s3_lifecycle_problems

_MODEL = (
    boto3.session.Session(region_name="us-east-1")
    .client("s3", aws_access_key_id="x", aws_secret_access_key="y")
    .meta.service_model
)


def _client_error(code: str, status: int, operation: str) -> ClientError:
    return ClientError({"Error": {"Code": code}, "ResponseMetadata": {"HTTPStatusCode": status}}, operation)


class StubS3Client:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []
        self.faults: dict[str, list[Exception]] = {}
        self.objects: dict[str, bytes] = {}
        self.lifecycle_rules: list[dict] = []

    def _record(self, operation: str, params: dict) -> None:
        shape = _MODEL.operation_model(operation).input_shape
        report = ParamValidator().validate(params, shape)
        assert not report.has_errors(), report.generate_report()
        self.calls.append((operation, params))
        if self.faults.get(operation):
            raise self.faults[operation].pop(0)

    def create_multipart_upload(self, **params):
        self._record("CreateMultipartUpload", params)
        return {"UploadId": "upload-1"}

    def upload_part(self, **params):
        self._record("UploadPart", params)
        return {"ETag": f'"etag-{params["PartNumber"]}"', "ChecksumCRC64NVME": f"part-{params['PartNumber']}"}

    def complete_multipart_upload(self, **params):
        self._record("CompleteMultipartUpload", params)
        return {"ChecksumCRC64NVME": params["ChecksumCRC64NVME"]}

    def abort_multipart_upload(self, **params):
        self._record("AbortMultipartUpload", params)

    def head_object(self, **params):
        self._record("HeadObject", params)
        if params["Key"] not in self.objects:
            raise _client_error("404", 404, "HeadObject")
        return {"ContentLength": len(self.objects[params["Key"]]), "ChecksumCRC64NVME": "crc"}

    def put_object(self, **params):
        self._record("PutObject", params)
        if "IfNoneMatch" in params and params["Key"] in self.objects:
            raise _client_error("PreconditionFailed", 412, "PutObject")
        self.objects[params["Key"]] = params["Body"]

    def get_object(self, **params):
        self._record("GetObject", params)
        data = self.objects[params["Key"]]
        if "Range" in params:
            start, _, end = params["Range"].removeprefix("bytes=").partition("-")
            data = data[int(start) : int(end) + 1]
        return {"Body": StreamingBody(io.BytesIO(data), len(data))}

    def delete_objects(self, **params):
        self._record("DeleteObjects", params)
        return {}

    def get_bucket_lifecycle_configuration(self, **params):
        self._record("GetBucketLifecycleConfiguration", params)
        return {"Rules": self.lifecycle_rules}

    def get_bucket_versioning(self, **params):
        self._record("GetBucketVersioning", params)
        return {"Status": "Enabled"}


@pytest.fixture
def stub(monkeypatch):
    client = StubS3Client()
    credentials = SimpleNamespace(method="iam-role", get_frozen_credentials=lambda: SimpleNamespace(token="t"))
    sessions = []

    def session():
        sessions.append(1)
        return SimpleNamespace(client=lambda *_, **__: client, get_credentials=lambda: credentials)

    monkeypatch.setattr(s3_store.boto3, "Session", session)
    store = S3ObjectStore(bucket="bucket", prefix="runs/a", retrier=Retrier(sleep=lambda _: None))
    return SimpleNamespace(client=client, store=store, credentials=credentials, sessions=sessions)


class TestUpload:
    def test_every_file_is_a_multipart_upload_declaring_a_full_object_crc64nvme(self, stub, tmp_path, monkeypatch):
        monkeypatch.setattr(s3_store, "_MIN_PART_BYTES", 4)
        path = tmp_path / "f"
        path.write_bytes(b"0123456789")

        info = stub.store.upload_file(path, "data/ab/step_000000001/x", checksum="full-crc")

        operations = [operation for operation, _ in stub.client.calls]
        assert operations == [
            "CreateMultipartUpload",
            "UploadPart",
            "UploadPart",
            "UploadPart",
            "CompleteMultipartUpload",
        ]
        create, *parts, complete = (params for _, params in stub.client.calls)
        assert create["Key"] == "runs/a/data/ab/step_000000001/x"
        assert (create["ChecksumAlgorithm"], create["ChecksumType"]) == ("CRC64NVME", "FULL_OBJECT")
        assert [part["Body"] for part in sorted(parts, key=lambda p: p["PartNumber"])] == [b"0123", b"4567", b"89"]
        assert (complete["ChecksumCRC64NVME"], complete["ChecksumType"]) == ("full-crc", "FULL_OBJECT")
        assert [p["PartNumber"] for p in complete["MultipartUpload"]["Parts"]] == [1, 2, 3]
        assert (info.size, info.checksum) == (10, "full-crc")

    def test_an_empty_file_is_one_empty_part(self, stub, tmp_path):
        path = tmp_path / "empty"
        path.write_bytes(b"")

        stub.store.upload_file(path, "k", checksum="AAAAAAAAAAA=")

        assert [params["Body"] for operation, params in stub.client.calls if operation == "UploadPart"] == [b""]

    def test_a_failed_part_aborts_the_upload(self, stub, tmp_path):
        stub.client.faults["UploadPart"] = [_client_error("AccessDenied", 403, "UploadPart")]
        path = tmp_path / "f"
        path.write_bytes(b"x")

        with pytest.raises(FatalStoreError):
            stub.store.upload_file(path, "k", checksum="c")

        assert stub.client.calls[-1][0] == "AbortMultipartUpload"

    def test_a_part_that_cannot_be_submitted_aborts_the_upload(self, stub, tmp_path):
        stub.store._parts.shutdown()
        path = tmp_path / "f"
        path.write_bytes(b"x")

        with pytest.raises(RuntimeError, match="after shutdown"):
            stub.store.upload_file(path, "k", checksum="c")

        assert [operation for operation, _ in stub.client.calls] == ["CreateMultipartUpload", "AbortMultipartUpload"]

    def test_stopped_uploads_send_no_more_parts_and_abort(self, stub, tmp_path, monkeypatch):
        """Interpreter exit joins the part pool, so parts queued behind a closed uploader must not all still send."""
        monkeypatch.setattr(s3_store, "_MIN_PART_BYTES", 4)
        path = tmp_path / "f"
        path.write_bytes(b"0123456789")
        stub.store.stop_uploads()

        with pytest.raises(CancelledError):
            stub.store.upload_file(path, "k", checksum="c")

        assert [operation for operation, _ in stub.client.calls] == ["CreateMultipartUpload", "AbortMultipartUpload"]

    def test_no_such_upload_after_a_lost_complete_reply_is_success_when_the_object_matches(self, stub, tmp_path):
        stub.client.faults["CompleteMultipartUpload"] = [_client_error("NoSuchUpload", 404, "CompleteMultipartUpload")]
        stub.client.objects["runs/a/k"] = b"x"
        path = tmp_path / "f"
        path.write_bytes(b"x")

        info = stub.store.upload_file(path, "k", checksum="crc")

        assert (info.size, info.checksum) == (1, "crc")
        assert [operation for operation, _ in stub.client.calls][-2:] == ["CompleteMultipartUpload", "HeadObject"]

    @pytest.mark.parametrize("stored", [None, b"other size"], ids=["missing", "different"])
    def test_no_such_upload_without_the_object_fails_the_file_at_once(self, stub, tmp_path, stored):
        """Every retry of that Complete finds the same dead upload; the step-level retry uploads the file anew."""
        stub.client.faults["CompleteMultipartUpload"] = [_client_error("NoSuchUpload", 404, "CompleteMultipartUpload")]
        if stored is not None:
            stub.client.objects["runs/a/k"] = stored
        path = tmp_path / "f"
        path.write_bytes(b"x")

        with pytest.raises(StoreError, match="is gone") as raised:
            stub.store.upload_file(path, "k", checksum="crc")

        assert not isinstance(raised.value, (RetryableStoreError, FatalStoreError))
        assert [operation for operation, _ in stub.client.calls].count("CompleteMultipartUpload") == 1

    def test_a_checksum_mismatch_at_complete_fails_the_file_at_once(self, stub, tmp_path):
        """The stored parts do not change, so a resent Complete would fail the same way."""
        stub.client.faults["CompleteMultipartUpload"] = [_client_error("BadDigest", 400, "CompleteMultipartUpload")]
        path = tmp_path / "f"
        path.write_bytes(b"x")

        with pytest.raises(StoreError, match="do not combine") as raised:
            stub.store.upload_file(path, "k", checksum="crc")

        assert not isinstance(raised.value, (RetryableStoreError, FatalStoreError))
        operations = [operation for operation, _ in stub.client.calls]
        assert operations.count("CompleteMultipartUpload") == 1 and operations[-1] == "AbortMultipartUpload"

    @pytest.mark.parametrize("size", [0, 10], ids=["empty", "three-ranges"])
    def test_a_download_reads_ranges_in_parallel_into_one_file(self, stub, tmp_path, monkeypatch, size):
        """One GET stream reaches only a few MB/s across regions, so a file is read as many ranges."""
        monkeypatch.setattr(s3_store, "_RANGE_BYTES", 4)
        stub.client.objects["runs/a/k"] = bytes(range(size))

        stub.store.download_file("k", tmp_path / "f")

        assert (tmp_path / "f").read_bytes() == bytes(range(size))
        ranges = sorted(params["Range"] for operation, params in stub.client.calls if operation == "GetObject")
        assert ranges == ([] if size == 0 else ["bytes=0-3", "bytes=4-7", "bytes=8-9"])

    def test_a_resent_complete_answering_without_the_checksum_reads_the_stored_object(
        self, stub, tmp_path, monkeypatch
    ):
        """Real S3 answers a repeated Complete (first reply lost) with success but no checksum."""
        monkeypatch.setattr(stub.client, "complete_multipart_upload", lambda **params: {})
        stub.client.objects["runs/a/k"] = b"x"
        path = tmp_path / "f"
        path.write_bytes(b"x")

        info = stub.store.upload_file(path, "k", checksum="crc")

        assert (info.size, info.checksum) == (1, "crc")

    def test_an_endpoint_that_stores_no_checksum_is_fatal(self, stub, tmp_path, monkeypatch):
        monkeypatch.setattr(stub.client, "complete_multipart_upload", lambda **params: {})
        monkeypatch.setattr(stub.client, "head_object", lambda **params: {"ContentLength": 1})
        path = tmp_path / "f"
        path.write_bytes(b"x")

        with pytest.raises(FatalStoreError, match="without a full-object CRC64NVME"):
            stub.store.upload_file(path, "k", checksum="crc")

    def test_the_part_size_keeps_a_huge_file_under_the_part_limit(self):
        size = 4 * 1024**4
        part_size = max(s3_store._MIN_PART_BYTES, -(-size // s3_store._MAX_PARTS))

        assert -(-size // part_size) <= 10_000


class TestRequests:
    def test_put_if_absent_is_a_conditional_put_and_412_means_it_exists(self, stub):
        assert stub.store.put_if_absent("_manifests/step_000000001.json", b"{}")
        assert not stub.store.put_if_absent("_manifests/step_000000001.json", b"{}")
        assert stub.client.calls[0][1]["IfNoneMatch"] == "*"

    def test_put_replaces_an_existing_object(self, stub):
        stub.store.put("_leases/step_000000001/eval.json", b"old")
        stub.store.put("_leases/step_000000001/eval.json", b"new")

        assert stub.store.get("_leases/step_000000001/eval.json") == b"new"

    def test_a_conditional_request_conflict_is_retried(self, stub):
        stub.client.faults["PutObject"] = [_client_error("ConditionalRequestConflict", 409, "PutObject")]

        assert stub.store.put_if_absent("k", b"{}")

    @pytest.mark.parametrize(
        "error, expected",
        [
            (_client_error("SlowDown", 503, "HeadObject"), RetryableStoreError),
            (_client_error("ThrottlingException", 400, "HeadObject"), RetryableStoreError),
            (EndpointConnectionError(endpoint_url="https://s3"), RetryableStoreError),
            (_client_error("AccessDenied", 403, "HeadObject"), FatalStoreError),
            (_client_error("NoSuchBucket", 404, "HeadObject"), None),
            (_client_error("KMS.DisabledException", 400, "HeadObject"), FatalStoreError),
        ],
    )
    def test_errors_are_classified(self, stub, error, expected):
        stub.client.faults["HeadObject"] = [error] * 10
        if expected is None:  # a 404 on HEAD is a missing object, whatever its code
            assert stub.store.head("k") is None
            return
        with pytest.raises(expected):
            stub.store.head("k")

    def test_an_expired_token_recreates_the_session_and_client(self, stub):
        stub.client.faults["HeadObject"] = [_client_error("ExpiredToken", 400, "HeadObject")]

        assert stub.store.head("k") is None
        assert len(stub.sessions) == 2

    def test_delete_many_sends_batches_of_1000_and_checks_per_key_errors(self, stub, monkeypatch):
        stub.store.delete_many([f"k{i}" for i in range(2500)])

        sizes = [len(params["Delete"]["Objects"]) for operation, params in stub.client.calls]
        assert sizes == [1000, 1000, 500]

        monkeypatch.setattr(
            stub.client,
            "delete_objects",
            lambda **_: {"Errors": [{"Key": "k", "Code": "AccessDenied", "Message": ""}]},
        )
        with pytest.raises(FatalStoreError, match="1 deletes failed"):
            stub.store.delete_many(["k"])


class TestCredentials:
    @pytest.mark.parametrize(
        "method, token, is_user",
        [
            ("iam-role", "t", False),
            ("assume-role-with-web-identity", "t", False),
            ("container-role", "t", False),
            ("sso", "t", True),
            ("shared-credentials-file", None, True),
            ("env", None, True),
            ("env", "t", True),
        ],
    )
    def test_user_credentials_are_recognised(self, stub, method, token, is_user):
        stub.credentials.method = method
        stub.credentials.get_frozen_credentials = lambda: SimpleNamespace(token=token)

        assert stub.store.credentials_source().is_user_credentials is is_user


class TestLifecycle:
    def test_an_expiration_rule_on_the_prefix_is_an_error(self):
        rules = [{"ID": "expire", "Status": "Enabled", "Filter": {"Prefix": "runs/"}, "Expiration": {"Days": 30}}]

        warnings, errors = s3_lifecycle_problems(rules, bucket="b", prefix="runs/a", versioned=False)

        assert len(errors) == 1 and "expire" in errors[0]
        assert len(warnings) == 1 and "AbortIncompleteMultipartUpload" in warnings[0]

    def test_rules_on_other_prefixes_tags_or_delete_markers_are_ignored(self):
        rules = [
            {"ID": "other", "Status": "Enabled", "Filter": {"Prefix": "logs/"}, "Expiration": {"Days": 1}},
            {
                "ID": "tagged",
                "Status": "Enabled",
                "Filter": {"Tag": {"Key": "t", "Value": "v"}},
                "Expiration": {"Days": 1},
            },
            {"ID": "markers", "Status": "Enabled", "Filter": {}, "Expiration": {"ExpiredObjectDeleteMarker": True}},
            {"ID": "off", "Status": "Disabled", "Filter": {}, "Expiration": {"Days": 1}},
            {
                "ID": "abort",
                "Status": "Enabled",
                "Filter": {},
                "AbortIncompleteMultipartUpload": {"DaysAfterInitiation": 7},
            },
        ]

        assert s3_lifecycle_problems(rules, bucket="b", prefix="runs/a", versioned=False) == ([], [])

    def test_a_versioned_bucket_without_noncurrent_expiry_is_warned(self):
        rules = [
            {
                "ID": "abort",
                "Status": "Enabled",
                "Filter": {},
                "AbortIncompleteMultipartUpload": {"DaysAfterInitiation": 7},
            }
        ]

        warnings, errors = s3_lifecycle_problems(rules, bucket="b", prefix="runs/a", versioned=True)

        assert errors == [] and len(warnings) == 1 and "noncurrent versions" in warnings[0]
        rules.append(
            {"ID": "old", "Status": "Enabled", "Filter": {}, "NoncurrentVersionExpiration": {"NoncurrentDays": 1}}
        )
        assert s3_lifecycle_problems(rules, bucket="b", prefix="runs/a", versioned=True) == ([], [])

    def test_an_unreadable_versioning_state_still_reports_an_expiring_rule(self, stub):
        stub.client.lifecycle_rules = [
            {"ID": "expire", "Status": "Enabled", "Filter": {"Prefix": "runs/"}, "Expiration": {"Days": 30}}
        ]
        stub.client.faults["GetBucketVersioning"] = [_client_error("AccessDenied", 403, "GetBucketVersioning")]

        warnings, errors = stub.store.lifecycle_problems()

        assert len(errors) == 1 and "expire" in errors[0]
        assert "could not read the versioning state" in warnings[0]


def test_the_local_checksum_is_a_base64_crc64nvme(tmp_path):
    path = tmp_path / "f"
    path.write_bytes(b"123456789")

    # CRC-64/NVME check value of "123456789"
    assert S3ObjectStore.file_checksum(None, path) == "rosUhgp5mIg="


@pytest.mark.parametrize("code", ["BadDigest", "XAmzContentChecksumMismatch"])
def test_bytes_corrupted_in_transit_are_retried(code):
    """Resending the part fixes it; a fatal error would disable uploads for ten minutes."""
    assert isinstance(s3_store._classify(code, status=400, message=code), RetryableStoreError)
