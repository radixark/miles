"""Error classes every object store adapter maps its failures into, and the retry loop that acts on them."""

from __future__ import annotations

import logging
import random
import threading
from collections import Counter
from collections.abc import Callable
from typing import TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")


class StoreError(Exception):
    error_class = "store"


class RetryableStoreError(StoreError):
    """Throttling, 5xx, timeouts, connection resets, DNS: the same request may succeed later."""

    error_class = "retryable"


class ExpiredCredentialsError(StoreError):
    """The credentials expired: refresh them, then retry."""

    error_class = "expired_credentials"


class FatalStoreError(StoreError):
    """Access denied, no such bucket, a disabled KMS key, a bad request: retrying the same request cannot help."""

    error_class = "fatal"


class ConflictingWriterError(FatalStoreError):
    """Another writer created an object we create exactly once (a remote manifest) with other content."""

    error_class = "conflicting_writer"


class Retrier:
    """Retries one request with exponential backoff and full jitter; counts retries and errors per class."""

    def __init__(
        self,
        *,
        max_attempts: int = 6,
        base_delay_s: float = 1.0,
        max_delay_s: float = 60.0,
        sleep: Callable[[float], object] | None = None,
    ) -> None:
        self._max_attempts = max_attempts
        self._base_delay_s = base_delay_s
        self._max_delay_s = max_delay_s
        self._stopped = threading.Event()
        # waiting on the stop event lets stop() cut a backoff short
        self._sleep = sleep or self._stopped.wait
        self._lock = threading.Lock()
        self.retries: Counter[str] = Counter()
        self.errors: Counter[str] = Counter()

    def call(self, request: Callable[[], T], *, what: str, refresh_credentials: Callable[[], None]) -> T:
        attempt = 1
        while True:
            try:
                return request()
            except StoreError as error:
                retry = (
                    isinstance(error, (RetryableStoreError, ExpiredCredentialsError))
                    and attempt < self._max_attempts
                    and not self._stopped.is_set()
                )
                self._count(error, retried=retry)
                if not retry:
                    raise
                logger.warning(f"checkpoint upload: {what} failed ({error!r}); retry {attempt}")
                if isinstance(error, ExpiredCredentialsError):
                    refresh_credentials()
                else:
                    self._sleep(random.uniform(0, min(self._max_delay_s, self._base_delay_s * 2**attempt)))
            attempt += 1

    def stop(self) -> None:
        """No more retries: a request failing from now on raises at once, so exit is not held by a backoff."""
        self._stopped.set()

    def snapshot(self) -> tuple[dict[str, int], dict[str, int]]:
        """Copies of the retry and error counters; other threads add classes while uploading."""
        with self._lock:
            return dict(self.retries), dict(self.errors)

    def _count(self, error: StoreError, *, retried: bool) -> None:
        with self._lock:
            self.errors[error.error_class] += 1
            if retried:
                self.retries[error.error_class] += 1
