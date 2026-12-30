import pytest
from tests.fast.utils.checkpoint_service.upload.upload_fixtures import FakeObjectStore

from miles.utils.checkpoint_service.upload.preflight import PreflightError, run_preflight
from miles.utils.checkpoint_service.upload.retry import (
    ExpiredCredentialsError,
    FatalStoreError,
    Retrier,
    RetryableStoreError,
)


def _failing(errors):
    errors = list(errors)

    def request():
        if errors:
            raise errors.pop(0)
        return "ok"

    return request


class TestRetrier:
    def test_retryable_errors_back_off_then_succeed(self):
        sleeps = []
        retrier = Retrier(sleep=sleeps.append, base_delay_s=1, max_delay_s=60)

        result = retrier.call(
            _failing([RetryableStoreError("503"), RetryableStoreError("SlowDown")]),
            what="put",
            refresh_credentials=lambda: None,
        )

        assert result == "ok"
        assert len(sleeps) == 2 and 0 <= sleeps[0] <= 2 and 0 <= sleeps[1] <= 4
        assert retrier.retries["retryable"] == 2

    def test_expired_credentials_are_refreshed_before_the_retry(self):
        refreshes = []
        retrier = Retrier(sleep=lambda _: None)

        retrier.call(
            _failing([ExpiredCredentialsError("ExpiredToken")]),
            what="put",
            refresh_credentials=lambda: refreshes.append(1),
        )

        assert refreshes == [1]
        assert retrier.retries["expired_credentials"] == 1

    def test_fatal_errors_are_not_retried(self):
        retrier = Retrier(sleep=lambda _: None)

        with pytest.raises(FatalStoreError):
            retrier.call(_failing([FatalStoreError("AccessDenied")]), what="put", refresh_credentials=lambda: None)

        assert retrier.errors["fatal"] == 1 and not retrier.retries

    def test_retries_stop_after_the_last_attempt(self):
        retrier = Retrier(max_attempts=3, sleep=lambda _: None)

        with pytest.raises(RetryableStoreError):
            retrier.call(_failing([RetryableStoreError("503")] * 5), what="put", refresh_credentials=lambda: None)

        assert retrier.retries["retryable"] == 2 and retrier.errors["retryable"] == 3

    def test_a_stopped_retrier_raises_at_once_instead_of_backing_off(self):
        """Exit joins the upload pools; a request still retrying with backoff would hold it for minutes."""
        retrier = Retrier(sleep=lambda _: pytest.fail("backed off after stop"))
        retrier.stop()

        with pytest.raises(RetryableStoreError):
            retrier.call(_failing([RetryableStoreError("503")]), what="put", refresh_credentials=lambda: None)


class TestPreflight:
    def test_a_store_that_ignores_create_only_writes_is_refused(self):
        """Remote commits and the conflicting-writer check rely on If-None-Match / ifGenerationMatch=0."""

        class OverwritingStore(FakeObjectStore):
            def put_if_absent(self, key, body):
                self.objects[key] = body
                return True

        with pytest.raises(PreflightError, match="overwrote an existing object"):
            run_preflight(OverwritingStore(), uri="s3://bucket/run", allow_user_credentials=False)

    def test_a_healthy_store_passes_and_leaves_no_canary(self):
        store = FakeObjectStore()

        run_preflight(store, uri="s3://bucket/run", allow_user_credentials=False)

        assert store.uploaded_keys and not store.objects

    def test_user_credentials_are_refused_unless_allowed(self):
        store = FakeObjectStore()
        store.user_credentials = True

        with pytest.raises(PreflightError, match="--save-upload-allow-user-credentials"):
            run_preflight(store, uri="s3://bucket/run", allow_user_credentials=False)
        run_preflight(store, uri="s3://bucket/run", allow_user_credentials=True)

    def test_a_failing_canary_names_the_permissions(self):
        store = FakeObjectStore()
        store.faults["upload_file"].append(FatalStoreError("AccessDenied"))

        with pytest.raises(PreflightError, match="s3:PutObject"):
            run_preflight(store, uri="s3://bucket/run", allow_user_credentials=False)

    def test_an_expiring_lifecycle_rule_fails_and_a_missing_abort_rule_warns(self, caplog):
        store = FakeObjectStore()
        store.lifecycle = (["no AbortIncompleteMultipartUpload rule"], ["rule 'expire' expires objects"])

        with pytest.raises(PreflightError, match="expires objects"):
            run_preflight(store, uri="s3://bucket/run", allow_user_credentials=False)

        assert "no AbortIncompleteMultipartUpload rule" in caplog.text
