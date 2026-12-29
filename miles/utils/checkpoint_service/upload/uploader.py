"""Uploads committed steps from the driver in a background thread; training never waits for it.

One step uploads and one newest step waits (a newer commit replaces it unless it is a milestone or pinned);
retention keeps both (``pinned_steps``). Failures retry, open a breaker, or disable uploads; only
``raise_if_run_must_stop`` stops the run.
"""

from __future__ import annotations

import logging
import threading
import time
from argparse import Namespace
from collections.abc import Callable
from concurrent.futures import FIRST_EXCEPTION, CancelledError, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from miles.utils.checkpoint_service import retention as checkpoint_retention
from miles.utils.checkpoint_service.adapter import iter_upload_files
from miles.utils.checkpoint_service.manifest import (
    EVALS_DIRNAME,
    committed_steps,
    compute_attempt_dir,
    find_damaged_files,
    read_manifest,
)
from miles.utils.checkpoint_service.upload.object_store import ObjectInfo, ObjectStore, open_object_store
from miles.utils.checkpoint_service.upload.preflight import run_preflight
from miles.utils.checkpoint_service.upload.remote_layout import (
    EVALS_PREFIX,
    commit_remote_manifest,
    data_key,
    data_prefix,
    delete_prefix,
    encode_remote_manifest,
    list_remote_steps,
    pin_key,
    prune_remote_steps,
    tombstone_key,
)
from miles.utils.checkpoint_service.upload.retry import (
    ConflictingWriterError,
    FatalStoreError,
    Retrier,
    RetryableStoreError,
    StoreError,
)
from miles.utils.misc import should_run_periodic_action
from miles.utils.tracking_utils import tracking
from miles.utils.tracking_utils.structured_log import log_structured

if TYPE_CHECKING:
    from miles.utils.checkpoint_service.plugin import CheckpointServiceConfig

logger = logging.getLogger(__name__)

STEP_KEY = "checkpoint_upload/step"
_STATES = ("ok", "backing_off", "breaker_open", "disabled", "crashed", "conflicting_writer")
_FILE_CONCURRENCY = 4
# a restart queues its committed steps the way commits are queued: the newest, milestones and pinned steps
_RESTART_UPLOADS = (
    "A run restarted with the same --save uploads its newest committed step, milestones and pinned steps; "
    "older ones stay local only"
)


class UploadStoppedRunError(RuntimeError):
    pass


class _StepNotUploadable(Exception):
    """This step can never be uploaded: its local copy is gone or damaged, or its remote copy was pruned."""


@dataclass(frozen=True)
class _QueuedStep:
    step: int
    attempt: str
    protected: bool  # a milestone or pinned step, never replaced by a newer one
    committed_at: float
    num_bytes: int


def create_uploader(args: Namespace, config: CheckpointServiceConfig, *, part_roots: dict[str, str]) -> Uploader:
    """The uploader of --save-upload-uri, started after its preflight passed."""
    retrier = Retrier()
    store = open_object_store(config.save_upload_uri, retrier=retrier)
    run_preflight(store, uri=config.save_upload_uri, allow_user_credentials=config.save_upload_allow_user_credentials)
    remote = list_remote_steps(store)
    # a tombstoned step is never uploaded again, so a run that would save it again cannot back it up
    if rewritten := sorted(step for step in remote.manifests | remote.tombstones if step >= args.start_rollout_id):
        raise ValueError(
            f"--save-upload-uri {config.save_upload_uri} already holds steps {rewritten} "
            f"(committed or pruned), at or after this run's first rollout {args.start_rollout_id}; this run would "
            "save them again. Upload to a new URI."
        )
    tracking.define_step_key_metric_group("checkpoint_upload", STEP_KEY)
    uploader = Uploader(
        store=store,
        retrier=retrier,
        save_root=args.save,
        part_roots=part_roots,
        keep_recent=args.keep_recent_checkpoints,
        keep_every=args.keep_checkpoint_every,
        max_lag_s=None if config.save_upload_max_lag_hours is None else config.save_upload_max_lag_hours * 3600,
        log_metrics=lambda metrics: tracking.log(args, metrics, step_key=STEP_KEY),
    )
    uploader.start()
    return uploader


class Uploader:
    def __init__(
        self,
        *,
        store: ObjectStore,
        retrier: Retrier,
        save_root: str,
        part_roots: dict[str, str],
        keep_recent: int | None,
        keep_every: int | None,
        max_lag_s: float | None,
        log_metrics: Callable[[dict[str, Any]], None],
        clock: Callable[[], float] = time.time,
        breaker_threshold: int = 5,
        cooldown_s: float = 600,
        failure_backoff_s: float = 30,
    ) -> None:
        self._store = store
        self._retrier = retrier
        self._save_root = save_root
        self._part_roots = part_roots
        self._keep_recent = keep_recent
        self._keep_every = keep_every
        self._max_lag_s = max_lag_s
        self._log_metrics = log_metrics
        self._clock = clock
        self._breaker_threshold = breaker_threshold
        self._cooldown_s = cooldown_s
        self._failure_backoff_s = failure_backoff_s
        self._files = ThreadPoolExecutor(max_workers=_FILE_CONCURRENCY, thread_name_prefix="checkpoint-upload-file")
        self._thread = threading.Thread(target=self._run, name="checkpoint-upload", daemon=True)
        self._cond = threading.Condition()
        # guarded by _cond
        self._waiting: list[_QueuedStep] = []
        self._current: _QueuedStep | None = None
        self._replaced: list[_QueuedStep] = []  # their partial uploads are deleted by the upload thread
        self._closed = False
        self._drained: bool | None = None
        self._state = "ok"
        self._state_reason = ""
        self._paused_until = 0.0
        self._consecutive_failures = 0
        self._newest_local_step: int | None = None
        self._newest_remote_step: int | None = None
        self._skipped_steps = 0
        self._current_bytes_done = 0
        self._throughput_bytes_per_s = 0.0
        # replaced or dropped steps keep counting, so an outage cannot hide behind newer commits
        self._oldest_unuploaded_at: float | None = None
        # lag counts from here for steps committed before a restart, or a long outage stops every restart at once
        self._started_at = clock()
        # runs before concurrent.futures joins the file pool, even without a drain
        threading._register_atexit(self.close)

    def start(self) -> None:
        """Queue the committed local steps with no remote manifest (the outbox), then start uploading."""
        remote = list_remote_steps(self._store)
        if remote.committed:
            self._newest_remote_step = remote.committed[-1]
        local_steps = committed_steps(self._save_root)
        if local_steps:
            self._newest_local_step = local_steps[-1]
        for step in local_steps:
            if step not in remote.manifests | remote.tombstones:
                self._enqueue(step)
        self._thread.start()

    def submit(self, step: int) -> None:
        """Call after committing ``step`` locally (and pinning it, for a sentinel save)."""
        self._enqueue(step)
        self._log_metrics({STEP_KEY: step, **self.metrics()})

    def pinned_steps(self) -> frozenset[int]:
        """Steps local retention must keep: the one uploading and those waiting."""
        with self._cond:
            return frozenset(queued.step for queued in self._pending())

    def raise_if_run_must_stop(self) -> None:
        with self._cond:
            if self._state == "conflicting_writer":
                raise UploadStoppedRunError(
                    f"checkpoint uploads stopped: {self._state_reason}. Give each run its own --save-upload-uri."
                )
            if self._state == "crashed":
                raise UploadStoppedRunError(f"checkpoint uploads stopped: {self._state_reason}. {_RESTART_UPLOADS}")
            if self._max_lag_s is None or (lag_s := self._lag_s()) <= self._max_lag_s:
                return
            raise UploadStoppedRunError(
                f"no checkpoint step has uploaded for {lag_s / 3600:.2f} h since the oldest one still not uploaded "
                f"was committed, beyond --save-upload-max-lag-hours {self._max_lag_s / 3600}; uploads are "
                f"{self._state} ({self._state_reason}). {_RESTART_UPLOADS}"
            )

    def drain(self, *, timeout_s: float) -> bool:
        """Wait up to ``timeout_s`` for every queued step to upload, then stop; False when some step or eval result
        did not. Answered once: a second drain (the last rollout, then exit) returns the first result, since retries
        stop with the first."""
        if self._drained is not None:
            return self._drained
        deadline = time.monotonic() + timeout_s
        eval_results_uploaded = self._upload_eval_results()  # results recorded after the last step upload
        with self._cond:
            # a closed uploader (another writer) uploads nothing more, so waiting on it only burns the timeout
            while (
                self._pending()
                and self._state != "crashed"
                and not self._closed
                and (left := deadline - time.monotonic()) > 0
            ):
                self._cond.wait(timeout=left)
            not_uploaded = sorted(queued.step for queued in self._pending())
        self.close()
        if not_uploaded:
            logger.error(
                f"checkpoint upload: steps {not_uploaded} are committed locally but not uploaded after waiting "
                f"{timeout_s} s (uploads {self._state}: {self._state_reason}). {_RESTART_UPLOADS}"
            )
        self._drained = eval_results_uploaded and not not_uploaded
        return self._drained

    def close(self) -> None:
        """Stop uploading: queued files end at once (_upload_file), and files in flight before their next part.

        shortcut: a part already sending (an S3 part, a whole GCS file) finishes before interpreter exit, which joins
        the pools. Abort in-flight requests if exit must be bounded tighter."""
        with self._cond:
            self._closed = True
            self._cond.notify_all()
        self._store.stop_uploads()
        self._retrier.stop()

    def metrics(self) -> dict[str, Any]:
        with self._cond:
            pending = self._pending()
            newest_remote = -1 if self._newest_remote_step is None else self._newest_remote_step
            newest_local = newest_remote if self._newest_local_step is None else self._newest_local_step
            bytes_pending = sum(queued.num_bytes for queued in pending) - (
                self._current_bytes_done if self._current else 0
            )
            values = {
                "checkpoint_upload/remote_lag_steps": newest_local - newest_remote,
                "checkpoint_upload/remote_lag_seconds": self._lag_s(),
                "checkpoint_upload/oldest_pending_step": min((queued.step for queued in pending), default=-1),
                "checkpoint_upload/bytes_pending": bytes_pending,
                "checkpoint_upload/throughput_bytes_per_s": self._throughput_bytes_per_s,
                "checkpoint_upload/state": _STATES.index(self._state),
                "checkpoint_upload/skipped_steps": self._skipped_steps,
            }
        retries, errors = self._retrier.snapshot()
        values |= {f"checkpoint_upload/retries/{name}": count for name, count in retries.items()}
        values |= {f"checkpoint_upload/errors/{name}": count for name, count in errors.items()}
        return values

    def _pending(self) -> list[_QueuedStep]:
        return [*([self._current] if self._current is not None else []), *self._waiting]

    def _lag_s(self) -> float:
        return 0.0 if self._oldest_unuploaded_at is None else max(0.0, self._clock() - self._oldest_unuploaded_at)

    def _enqueue(self, step: int) -> None:
        manifest = read_manifest(self._save_root, step)
        queued = _QueuedStep(
            step=step,
            attempt=manifest["attempt"],
            protected=should_run_periodic_action(step, self._keep_every)
            or checkpoint_retention.is_pinned(self._save_root, step=step),
            committed_at=max(manifest["created_at"], self._started_at),
            num_bytes=sum(entry["size"] for entries in manifest["files"].values() for entry in entries),
        )
        with self._cond:
            replaced = [waiting for waiting in self._waiting if not waiting.protected]
            self._waiting = [*(waiting for waiting in self._waiting if waiting.protected), queued]
            self._replaced += replaced
            self._skipped_steps += len(replaced)
            self._oldest_unuploaded_at = min(self._oldest_unuploaded_at or queued.committed_at, queued.committed_at)
            self._newest_local_step = max(step, self._newest_local_step or step)
            self._cond.notify_all()
        for waiting in replaced:
            logger.warning(
                f"checkpoint upload: step {waiting.step} is not uploaded; the newer step {step} replaces it while "
                "an earlier upload is still running"
            )

    def _run(self) -> None:
        try:
            while (queued := self._next_step()) is not None:
                self._discard_replaced()
                self._upload_and_record(queued)
            # steps replaced while this thread waited
            self._discard_replaced()
        except Exception:
            logger.exception("checkpoint upload: the uploader crashed; no further step is uploaded in this run")
            with self._cond:
                self._state, self._state_reason = "crashed", "internal error, see the traceback above"
                self._cond.notify_all()

    def _next_step(self) -> _QueuedStep | None:
        with self._cond:
            while not self._closed and (not self._waiting or self._clock() < self._paused_until):
                self._cond.wait(timeout=max(0.0, self._paused_until - self._clock()) if self._waiting else None)
            if self._closed:
                return None
            self._current = self._waiting.pop(0)
            self._current_bytes_done = 0
            return self._current

    def _upload_and_record(self, queued: _QueuedStep) -> None:
        started = time.monotonic()
        try:
            uploaded_bytes = self._upload_step(queued)
        except _StepNotUploadable as error:
            logger.error(f"checkpoint upload: giving up on step {queued.step}: {error}")
            self._discard_upload(queued)
            self._finish(queued, skipped=True)
        except ConflictingWriterError as error:
            self._stop_for_another_writer(queued, error)
        except CancelledError:
            logger.warning(
                f"checkpoint upload: step {queued.step} stopped uploading when the uploader closed. {_RESTART_UPLOADS}"
            )
        except FatalStoreError as error:
            self._requeue(queued, state="disabled", delay_s=self._cooldown_s, reason=repr(error))
        except (StoreError, OSError) as error:
            self._consecutive_failures += 1
            if self._consecutive_failures >= self._breaker_threshold:
                self._requeue(queued, state="breaker_open", delay_s=self._cooldown_s, reason=repr(error))
            else:
                delay_s = self._failure_backoff_s * self._consecutive_failures
                self._requeue(queued, state="backing_off", delay_s=delay_s, reason=repr(error))
        else:
            self._consecutive_failures = 0
            self._throughput_bytes_per_s = uploaded_bytes / max(time.monotonic() - started, 1e-6)
            # pruned while the step is still pending, so a drain waits for it before retries stop
            try:
                self._prune_remote(queued.step)
            finally:
                self._finish(queued, skipped=False)

    def _upload_step(self, queued: _QueuedStep) -> int:
        """Upload the files of ``queued`` that are not already remote, then commit its remote manifest; returns the
        bytes sent."""
        step = queued.step
        self._refuse_tombstoned(step)
        manifest = read_manifest(self._save_root, step)
        attempt = manifest["attempt"]
        jobs = []
        for label, entries in manifest["files"].items():
            if (root := self._part_roots.get(label)) is None:
                raise _StepNotUploadable(
                    f"this run saves no part {label!r} (a critic step, run without --use-critic?)"
                )
            if damaged := find_damaged_files(root, step=step, attempt=attempt, files=entries):
                raise _StepNotUploadable(f"{len(damaged)} committed files are missing or changed, e.g. {damaged[:3]}")
            attempt_dir = compute_attempt_dir(root, step=step, attempt=attempt)
            try:
                # Only the actor attempt owns rollout state.
                sources = iter_upload_files(attempt_dir, step, entries, require_rollout=label == "save")
                jobs.extend((label, entry, path) for entry, path in sources)
            except ValueError as error:
                raise _StepNotUploadable(str(error)) from error
        futures = [
            self._files.submit(
                self._upload_file,
                path,
                key=data_key(step=step, attempt=attempt, label=label, relpath=entry["path"]),
                entry=entry,
            )
            for label, entry, path in jobs
        ]
        _wait_all_or_cancel(futures)
        if errors := [error for future in futures if not future.cancelled() and (error := future.exception())]:
            # the cancellations follow the first real failure; raising one of them would take the closed-uploader path
            raise next((error for error in errors if not isinstance(error, CancelledError)), errors[0])
        results = [future.result() for future in futures]
        objects = {label: [] for label in manifest["files"]}
        for (label, _, _), (entry, _) in zip(jobs, results, strict=True):
            objects[label].append(entry)
        body = encode_remote_manifest(manifest, objects=objects, checksum_algorithm=self._store.checksum_algorithm)
        self._upload_eval_results()
        self._refuse_tombstoned(step)
        if checkpoint_retention.is_pinned(self._save_root, step=step):
            self._store.put_if_absent(pin_key(step), b"")  # before the manifest: no committed step is ever unpinned
        commit_remote_manifest(self._store, step=step, body=body)
        return sum(sent for _, sent in results)

    def _upload_file(self, path: Path, *, key: str, entry: dict[str, Any]) -> tuple[dict[str, Any], int]:
        """The remote manifest entry of one file, and the bytes sent (0 when the object was already there)."""
        with self._cond:
            if self._closed:
                raise CancelledError(f"the uploader closed before {key} started uploading")
        checksum = self._store.file_checksum(path)
        expected = ObjectInfo(size=entry["size"], checksum=checksum)
        sent = 0
        if self._store.head(key) != expected:
            uploaded = self._store.upload_file(path, key, checksum=checksum)
            if uploaded != expected:
                raise RetryableStoreError(f"{key} was stored as {uploaded}, expected {expected}")
            sent = entry["size"]
        with self._cond:
            self._current_bytes_done += entry["size"]
        return {**entry, "key": key, "checksum": checksum}, sent

    def _refuse_tombstoned(self, step: int) -> None:
        if self._store.head(tombstone_key(step)) is not None:
            raise _StepNotUploadable("its remote copy was pruned (tombstone), so it is never committed again")

    def _finish(self, queued: _QueuedStep, *, skipped: bool) -> None:
        with self._cond:
            self._current = None
            if skipped:
                self._skipped_steps += 1
            else:
                self._newest_remote_step = max(queued.step, self._newest_remote_step or queued.step)
                # every older step is superseded by this upload; only newer waiting steps still count
                self._oldest_unuploaded_at = min((waiting.committed_at for waiting in self._waiting), default=None)
            if self._state != "ok":
                logger.info(f"checkpoint upload: uploads resumed after {self._state} ({self._state_reason})")
            self._state, self._state_reason = "ok", ""
            self._cond.notify_all()
        if not skipped:
            log_structured(logger.info, tag="checkpoint_upload", event="committed", **self.metrics(), step=queued.step)

    def _stop_for_another_writer(self, queued: _QueuedStep, error: ConflictingWriterError) -> None:
        """Another run commits into this URI: uploading or pruning on would mix the two runs' steps, so uploads
        stop with the step still pending, and raise_if_run_must_stop stops this run."""
        logger.error(f"checkpoint upload: another writer uses this upload URI ({error}); uploads stop")
        self._discard_upload(queued)
        with self._cond:
            self._current = None
            self._waiting.insert(0, queued)
            self._state, self._state_reason = "conflicting_writer", str(error)
            self._closed = True
            self._cond.notify_all()

    def _requeue(self, queued: _QueuedStep, *, state: str, delay_s: float, reason: str) -> None:
        log = logger.warning if state == "backing_off" else logger.error
        log(f"checkpoint upload: step {queued.step} failed; uploads {state} for {delay_s:.0f} s: {reason}")
        discarded = None
        with self._cond:
            self._current = None
            if queued.protected or all(waiting.protected for waiting in self._waiting):
                # back at the head, where a newer commit replaces it unless it is protected
                self._waiting.insert(0, queued)
            else:
                self._skipped_steps += 1
                discarded = queued
                logger.warning(f"checkpoint upload: step {queued.step} is not retried; a newer step replaces it")
            self._state, self._state_reason = state, reason
            self._paused_until = self._clock() + delay_s
            self._cond.notify_all()
        if discarded is not None:
            self._discard_upload(discarded)

    def _discard_replaced(self) -> None:
        with self._cond:
            replaced, self._replaced = self._replaced, []
        for queued in replaced:
            self._discard_upload(queued)

    def _discard_upload(self, queued: _QueuedStep) -> None:
        """Delete what an abandoned upload of ``queued`` already sent; it is never committed, so nothing else would."""
        try:
            delete_prefix(self._store, data_prefix(step=queued.step, attempt=queued.attempt))
        except StoreError:
            logger.exception(f"checkpoint upload: could not delete the partial upload of step {queued.step}")

    def _prune_remote(self, saved_step: int) -> None:
        if self._keep_recent is None:
            return
        try:
            prune_remote_steps(
                self._store,
                saved_step=saved_step,
                keep_recent=self._keep_recent,
                keep_every=self._keep_every,
                pinned_locally=lambda step: checkpoint_retention.is_pinned(self._save_root, step=step),
            )
        except StoreError:
            logger.exception("checkpoint upload: could not list remote steps to prune; retrying after the next upload")

    def _upload_eval_results(self) -> bool:
        local = sorted(Path(self._save_root, EVALS_DIRNAME).rglob("*.json"))
        try:
            remote = set(self._store.list(EVALS_PREFIX))
            for path in local:
                if (key := path.relative_to(self._save_root).as_posix()) not in remote:
                    self._store.put_if_absent(key, path.read_bytes())
        except (StoreError, OSError):
            logger.exception("checkpoint upload: could not upload eval results; retrying after the next upload")
            return False
        return True


def _wait_all_or_cancel(futures: list[Future]) -> None:
    """On the first failure, cancel the queued uploads and wait for the running ones, so a discard or retry never
    races uploads still sending to the same keys."""
    _, not_done = wait(futures, return_when=FIRST_EXCEPTION)
    for future in not_done:
        future.cancel()
    wait(not_done)
