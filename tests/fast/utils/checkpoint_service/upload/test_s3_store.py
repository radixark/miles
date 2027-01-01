"""The S3 adapter against a stub client whose every call is validated against botocore's S3 model. No real S3 is
contacted."""

import io
import threading
import time
from concurrent.futures import CancelledError, ThreadPoolExecutor
from types import SimpleNamespace

import boto3
import botocore.session
import pytest
from botocore.exceptions import ClientError, EndpointConnectionError
from botocore.response import StreamingBody
from botocore.validate import ParamValidator

from miles.utils.checkpoint_service.upload import s3_store
from miles.utils.checkpoint_service.upload.object_store import open_object_store, transfer_read_timeout_s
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


def _stub_session(monkeypatch):
    client = StubS3Client()
    credentials = SimpleNamespace(method="iam-role", get_frozen_credentials=lambda: SimpleNamespace(token="t"))
    sessions: list[int] = []
    client_configs = []

    def make_client(*_, config=None, **__):
        client_configs.append(config)
        return client

    def session():
        sessions.append(1)
        return SimpleNamespace(
            client=make_client,
            get_credentials=lambda: credentials,
            _session=botocore.session.Session(),
        )

    monkeypatch.setattr(s3_store.boto3, "Session", session)
    return SimpleNamespace(client=client, credentials=credentials, sessions=sessions, client_configs=client_configs)


@pytest.fixture
def stub(monkeypatch):
    s3_session = _stub_session(monkeypatch)
    store = S3ObjectStore(bucket="bucket", prefix="runs/a", retrier=Retrier(sleep=lambda _: None))
    return SimpleNamespace(
        client=s3_session.client,
        store=store,
        credentials=s3_session.credentials,
        sessions=s3_session.sessions,
    )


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


class TestDownloadRangeConcurrency:
    @pytest.mark.parametrize(
        "concurrency, expected_workers, expected_pool",
        [
            (None, 32, 48),
            (128, 128, 144),
            (256, 256, 272),
            (4, 4, 48),
        ],
        ids=["default-32", "raised-128", "raised-256", "lowered-keeps-pool-floor"],
    )
    def test_pool_workers_and_connection_pool_size_follow_concurrency(
        self, monkeypatch, concurrency, expected_workers, expected_pool
    ):
        """A higher range concurrency without matching max_pool_connections stalls behind urllib3's pool;
        a lower one must not shrink the shared client pool below the default."""
        s3_session = _stub_session(monkeypatch)
        kwargs = {} if concurrency is None else {"download_range_concurrency": concurrency}

        store = S3ObjectStore(bucket="bucket", prefix="runs/a", retrier=Retrier(sleep=lambda _: None), **kwargs)

        assert store._ranges._max_workers == expected_workers
        assert s3_session.client_configs[-1].max_pool_connections == expected_pool

    def test_credential_refresh_preserves_scaled_connection_pool(self, monkeypatch):
        """Refreshing expired credentials recreates the client; it must keep the raised pool size."""
        s3_session = _stub_session(monkeypatch)
        store = S3ObjectStore(
            bucket="bucket", prefix="runs/a", retrier=Retrier(sleep=lambda _: None), download_range_concurrency=128
        )
        s3_session.client.faults["HeadObject"] = [_client_error("ExpiredToken", 400, "HeadObject")]

        assert store.head("k") is None
        assert [config.max_pool_connections for config in s3_session.client_configs] == [144, 144]

    def test_concurrent_file_downloads_share_one_range_concurrency_cap(self, monkeypatch, tmp_path):
        """File-level concurrency in download.py must not multiply with range concurrency."""
        s3_session = _stub_session(monkeypatch)
        monkeypatch.setattr(s3_store, "_RANGE_BYTES", 4)
        for name in ("a", "b"):
            s3_session.client.objects[f"runs/a/{name}"] = b"0123456789abcdef"

        lock = threading.Lock()
        active = peak = 0
        barrier = threading.Barrier(2, timeout=2)
        real_get_object = s3_session.client.get_object

        def tracked_get_object(**params):
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
            try:
                barrier.wait()
                time.sleep(0.02)
                return real_get_object(**params)
            finally:
                with lock:
                    active -= 1

        monkeypatch.setattr(s3_session.client, "get_object", tracked_get_object)
        store = S3ObjectStore(
            bucket="bucket", prefix="runs/a", retrier=Retrier(sleep=lambda _: None), download_range_concurrency=2
        )

        with ThreadPoolExecutor(max_workers=2) as files:
            futures = [files.submit(store.download_file, name, tmp_path / name) for name in ("a", "b")]
            for future in futures:
                future.result()

        assert peak == 2, f"expected shared cap of 2 concurrent range GETs across 2 files, saw {peak}"
        for name in ("a", "b"):
            assert (tmp_path / name).read_bytes() == b"0123456789abcdef"

    @pytest.mark.parametrize(
        "invalid_concurrency",
        [0, -1, True, False, 1.5, "32", None],
        ids=["zero", "negative", "bool-true", "bool-false", "float", "str", "none"],
    )
    def test_invalid_concurrency_is_rejected_before_opening_session(self, monkeypatch, invalid_concurrency):
        s3_session = _stub_session(monkeypatch)

        with pytest.raises(ValueError, match="download_range_concurrency must be a positive integer"):
            S3ObjectStore(
                bucket="bucket",
                prefix="runs/a",
                retrier=Retrier(sleep=lambda _: None),
                download_range_concurrency=invalid_concurrency,
            )

        assert s3_session.sessions == [], "invalid concurrency must fail before creating a boto3 session"

    def test_open_object_store_forwards_concurrency_for_s3_and_refuses_gcs(self, monkeypatch):
        s3_session = _stub_session(monkeypatch)

        default_store = open_object_store("s3://bucket/runs/a", retrier=Retrier(sleep=lambda _: None))
        custom_store = open_object_store(
            "s3://bucket/runs/a", retrier=Retrier(sleep=lambda _: None), download_range_concurrency=128
        )

        assert default_store._ranges._max_workers == 32
        assert custom_store._ranges._max_workers == 128
        assert [config.max_pool_connections for config in s3_session.client_configs] == [48, 144]

        with pytest.raises(ValueError, match="only supported for s3://"):
            open_object_store(
                "gs://bucket/runs/a", retrier=Retrier(sleep=lambda _: None), download_range_concurrency=64
            )


class TestS3Accelerate:
    @pytest.fixture(autouse=True)
    def _clear_custom_endpoint_env(self, monkeypatch, tmp_path):
        monkeypatch.delenv("AWS_ENDPOINT_URL_S3", raising=False)
        monkeypatch.delenv("AWS_ENDPOINT_URL", raising=False)
        monkeypatch.delenv("AWS_PROFILE", raising=False)
        monkeypatch.delenv("AWS_DEFAULT_PROFILE", raising=False)
        monkeypatch.delenv("AWS_IGNORE_CONFIGURED_ENDPOINT_URLS", raising=False)
        monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "missing_aws_config"))

    def test_s3_use_accelerate_enables_accelerate_endpoint_and_preserves_client_config(self, monkeypatch):
        s3_session = _stub_session(monkeypatch)

        S3ObjectStore(
            bucket="bucket",
            prefix="runs/a",
            retrier=Retrier(sleep=lambda _: None),
            s3_use_accelerate=True,
        )

        config = s3_session.client_configs[-1]
        assert config.s3 == {"use_accelerate_endpoint": True}
        assert config.retries == {"total_max_attempts": 1}
        assert config.connect_timeout == 10
        assert config.read_timeout == transfer_read_timeout_s(s3_store._MIN_PART_BYTES)
        assert config.max_pool_connections == 48

    def test_empty_custom_endpoint_env_vars_do_not_disable_accelerate(self, monkeypatch):
        monkeypatch.setenv("AWS_ENDPOINT_URL_S3", "")
        monkeypatch.setenv("AWS_ENDPOINT_URL", "")
        s3_session = _stub_session(monkeypatch)

        S3ObjectStore(
            bucket="bucket",
            prefix="runs/a",
            retrier=Retrier(sleep=lambda _: None),
            s3_use_accelerate=True,
        )

        assert s3_session.client_configs[-1].s3 == {"use_accelerate_endpoint": True}

    @pytest.mark.parametrize("kwargs", [{}, {"s3_use_accelerate": False}], ids=["default", "false"])
    def test_s3_use_accelerate_off_leaves_s3_config_unset(self, monkeypatch, kwargs):
        s3_session = _stub_session(monkeypatch)

        S3ObjectStore(bucket="bucket", prefix="runs/a", retrier=Retrier(sleep=lambda _: None), **kwargs)

        assert s3_session.client_configs[-1].s3 is None

    @pytest.mark.parametrize("env_var", ["AWS_ENDPOINT_URL_S3", "AWS_ENDPOINT_URL"])
    def test_custom_endpoint_env_var_disables_accelerate(self, monkeypatch, env_var):
        """botocore refuses to combine a custom S3 endpoint with use_accelerate_endpoint."""
        monkeypatch.setenv(env_var, "http://localhost:9000")
        s3_session = _stub_session(monkeypatch)

        S3ObjectStore(
            bucket="bucket",
            prefix="runs/a",
            retrier=Retrier(sleep=lambda _: None),
            s3_use_accelerate=True,
        )

        config = s3_session.client_configs[-1]
        assert config.s3 is None
        assert config.retries == {"total_max_attempts": 1}
        assert config.connect_timeout == 10
        assert config.read_timeout == transfer_read_timeout_s(s3_store._MIN_PART_BYTES)
        assert config.max_pool_connections == 48

    @pytest.mark.parametrize(
        "aws_config, expected_s3",
        [
            ("[default]\nendpoint_url = http://localhost:9000\n", None),
            (
                "[default]\nservices = custom\n\n[services custom]\ns3 =\n  endpoint_url = http://localhost:9000\n",
                None,
            ),
            (
                "[default]\nservices = custom\n\n[services custom]\ndynamodb =\n  endpoint_url = http://localhost:8000\n",
                {"use_accelerate_endpoint": True},
            ),
        ],
        ids=["profile-endpoint-url", "services-s3-endpoint-url", "services-non-s3-endpoint-url"],
    )
    def test_aws_config_file_custom_s3_endpoint_disables_accelerate(
        self, monkeypatch, tmp_path, aws_config, expected_s3
    ):
        """A custom S3 endpoint from AWS_CONFIG_FILE also conflicts with use_accelerate_endpoint in botocore."""
        config_file = tmp_path / "aws_config"
        config_file.write_text(aws_config)
        monkeypatch.setenv("AWS_CONFIG_FILE", str(config_file))
        s3_session = _stub_session(monkeypatch)

        S3ObjectStore(
            bucket="bucket",
            prefix="runs/a",
            retrier=Retrier(sleep=lambda _: None),
            s3_use_accelerate=True,
        )

        assert s3_session.client_configs[-1].s3 == expected_s3

    def test_ignore_configured_endpoint_urls_re_enables_accelerate(self, monkeypatch, tmp_path):
        config_file = tmp_path / "aws_config"
        config_file.write_text("[default]\nendpoint_url = http://localhost:9000\n")
        monkeypatch.setenv("AWS_CONFIG_FILE", str(config_file))
        monkeypatch.setenv("AWS_IGNORE_CONFIGURED_ENDPOINT_URLS", "true")
        s3_session = _stub_session(monkeypatch)

        S3ObjectStore(
            bucket="bucket",
            prefix="runs/a",
            retrier=Retrier(sleep=lambda _: None),
            s3_use_accelerate=True,
        )

        assert s3_session.client_configs[-1].s3 == {"use_accelerate_endpoint": True}

    def test_credential_refresh_preserves_s3_accelerate(self, monkeypatch):
        s3_session = _stub_session(monkeypatch)
        store = S3ObjectStore(
            bucket="bucket",
            prefix="runs/a",
            retrier=Retrier(sleep=lambda _: None),
            s3_use_accelerate=True,
        )
        s3_session.client.faults["HeadObject"] = [_client_error("ExpiredToken", 400, "HeadObject")]

        assert store.head("k") is None
        assert [config.s3 for config in s3_session.client_configs] == [
            {"use_accelerate_endpoint": True},
            {"use_accelerate_endpoint": True},
        ]

    @pytest.mark.parametrize("invalid_accelerate", [1, 0, "true", None], ids=["int-1", "int-0", "str", "none"])
    def test_invalid_s3_use_accelerate_is_rejected_before_opening_session(self, monkeypatch, invalid_accelerate):
        s3_session = _stub_session(monkeypatch)

        with pytest.raises(ValueError, match="s3_use_accelerate must be a bool"):
            S3ObjectStore(
                bucket="bucket",
                prefix="runs/a",
                retrier=Retrier(sleep=lambda _: None),
                s3_use_accelerate=invalid_accelerate,
            )

        assert s3_session.sessions == []

    def test_open_object_store_forwards_s3_use_accelerate_and_refuses_true_for_gcs(self, monkeypatch):
        s3_session = _stub_session(monkeypatch)

        open_object_store("s3://bucket/runs/a", retrier=Retrier(sleep=lambda _: None))
        open_object_store("s3://bucket/runs/a", retrier=Retrier(sleep=lambda _: None), s3_use_accelerate=True)

        assert [config.s3 for config in s3_session.client_configs] == [None, {"use_accelerate_endpoint": True}]

        with pytest.raises(ValueError, match="s3_use_accelerate is only supported for s3://"):
            open_object_store("gs://bucket/runs/a", retrier=Retrier(sleep=lambda _: None), s3_use_accelerate=True)
