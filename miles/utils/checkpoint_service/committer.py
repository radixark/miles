"""Saves each checkpoint step into a fresh attempt and commits its manifest once every part is finished.

An interval save is skipped while the previous one is still writing; sentinel, milestone, last-rollout and
engine-weights steps wait for it. A failed engine weights export commits the step without that part.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import secrets
import shutil
from argparse import Namespace
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from miles.backends.training_utils.checkpoint.pending_save import SaveCellLostError
from miles.backends.training_utils.weight_update.weights_export import WeightsExport
from miles.ray.checkpointer import SAVE_OWNER_FILE, CheckpointerContext
from miles.ray.train.group import RETRY_MAX_ATTEMPTS
from miles.utils.checkpoint_service import retention as checkpoint_retention
from miles.utils.checkpoint_service.manifest import (
    ENGINE_WEIGHTS_DIRNAME,
    MANIFEST_DIRNAME,
    commit_step,
    committed_steps,
    compute_attempt_dir,
    compute_attempt_subdir,
    list_attempt_files,
    make_attempt_durable,
    publish_legacy_view,
)
from miles.utils.checkpoint_service.upload.uploader import UploadStoppedRunError, create_uploader
from miles.utils.file_utils import atomic_write_text
from miles.utils.hf_utils.metadata_files import copy_hf_metadata_files
from miles.utils.misc import should_run_periodic_action

if TYPE_CHECKING:
    from miles.utils.checkpoint_service.plugin import CheckpointServiceConfig

logger = logging.getLogger(__name__)
_SAFETENSORS_INDEX = "model.safetensors.index.json"


class UploadDrainError(RuntimeError):
    pass


@dataclass(frozen=True)
class _PendingStep:
    rollout_id: int
    requested_by_sentinel: bool
    attempt: str
    exports_engine_weights: bool


class CheckpointCommitter:
    def __init__(
        self,
        args: Namespace,
        context: CheckpointerContext,
        *,
        save_engine_weights_interval: int | None,
        upload_config: CheckpointServiceConfig | None = None,
    ) -> None:
        self._args = args
        self._save_parts = context.save_parts
        self._trainers = list(context.trainers)
        self._weights_exporter = context.weights_exporter
        self._num_rollout_per_epoch = context.num_rollout_per_epoch
        self._trainers_awake = context.trainers_stay_awake_after_save
        self._save_engine_weights_interval = save_engine_weights_interval
        self._pending: _PendingStep | None = None
        self._last_export_started_step: int | None = None
        self._export_start_failure: WeightsExport | None = None
        self._cleanup: asyncio.Task | None = None
        self.skipped_saves = 0
        # skipping a save drops its HF export
        self._saves_export_hf = args.save_hf is not None
        _refuse_rewriting_committed_steps(args)
        self._upload_drain_timeout_s = None if upload_config is None else upload_config.save_upload_drain_timeout_s
        self._uploader = (
            None
            if upload_config is None or upload_config.save_upload_uri is None
            else create_uploader(args, upload_config, part_roots=self._part_roots())
        )

    async def after_train(self, rollout_id: int) -> None:
        """Call once per rollout, after training and before the trainers offload."""
        await self._commit_if_finished(wait=False)

        requested_by_sentinel = self._sentinel_requests_save()
        if not requested_by_sentinel and not self.scheduled_save_due(rollout_id):
            if self._is_last_rollout(rollout_id):  # a debug exit off the save cadence
                await self._finish_without_saving(rollout_id)
            return

        is_last = self._is_last_rollout(rollout_id)
        if self._pending is not None:
            must_save = (
                requested_by_sentinel
                or is_last
                or self._is_milestone(rollout_id)
                or self._saves_export_hf
                or self.exports_engine_weights(rollout_id)
            )
            if not must_save:
                self.skipped_saves += 1
                logger.warning(
                    f"checkpoint: skipping the save of rollout {rollout_id}; rollout {self._pending.rollout_id} "
                    f"is still being written ({self.skipped_saves} skipped so far)"
                )
                return
            await self._commit_if_finished(wait=True)
            assert self._pending is None, f"a waited finalize left rollout {self._pending.rollout_id} uncommitted"

        force_sync = requested_by_sentinel or is_last or not self._trainers_awake
        attempt = await self._save_in_new_attempt(rollout_id, force_sync=force_sync)
        self._pending = _PendingStep(
            rollout_id=rollout_id,
            requested_by_sentinel=requested_by_sentinel,
            attempt=attempt,
            exports_engine_weights=self.exports_engine_weights(rollout_id),
        )
        await self._commit_if_finished(wait=False)

    async def _save_in_new_attempt(self, rollout_id: int, *, force_sync: bool) -> str:
        """Save the step into a fresh attempt. A trainer cell lost mid-save (SaveCellLostError) is retried on the
        next live cell in another attempt, which the lost one never wrote into; any other failure raises."""
        for try_index in range(RETRY_MAX_ATTEMPTS):
            # random, not a counter: a restarted driver keeps its run_uuid
            attempt = f"{self._args.run_uuid}-{secrets.token_hex(4)}"
            try:
                await self._save_parts(
                    rollout_id, force_sync, compute_attempt_subdir(step=rollout_id, attempt=attempt)
                )
                return attempt
            except SaveCellLostError:
                if try_index == RETRY_MAX_ATTEMPTS - 1:
                    raise
                logger.exception(f"checkpoint: retrying the save of rollout {rollout_id} in a new attempt")
        raise AssertionError("unreachable")

    def save_due(self, rollout_id: int) -> bool:
        """Whether after_train saves ``rollout_id`` (or skips it behind a save still being written)."""
        return self._sentinel_requests_save() or self.scheduled_save_due(rollout_id)

    def scheduled_save_due(self, rollout_id: int) -> bool:
        return should_run_periodic_action(
            rollout_id, self._args.save_interval, self._num_rollout_per_epoch, self._args.num_rollout
        )

    def exports_engine_weights(self, rollout_id: int) -> bool:
        """Whether the weight update after ``rollout_id`` writes its weights into the step; the driver updates the
        engines on these steps even when it would not otherwise (the last rollout)."""
        return should_run_periodic_action(rollout_id, self._save_engine_weights_interval, None, self._args.num_rollout)

    async def engine_weights_export_dir(self, rollout_id: int) -> str | None:
        """Call right before the weight update after ``rollout_id``: the directory it writes the weights into, with
        the HF config and tokenizer already in place, or None when this update exports nothing."""
        pending = self._pending
        if pending is None or pending.rollout_id != rollout_id or not pending.exports_engine_weights:
            return None
        self._last_export_started_step = rollout_id
        weights_dir = self._engine_weights_dir(pending)
        try:
            await asyncio.to_thread(_create_engine_weights_dir, weights_dir, hf_checkpoint=self._args.hf_checkpoint)
        except Exception as error:
            logger.exception(f"checkpoint: the engine weights export of rollout {rollout_id} could not start")
            self._export_start_failure = WeightsExport(state="failed", files={}, error=repr(error))
            return None
        self._export_start_failure = None
        return str(weights_dir)

    async def after_update_weights(self, rollout_id: int) -> None:
        """Call after the weight update after ``rollout_id``; the last rollout waits for its export and the commit.
        Other rollouts commit a save that finished meanwhile, so a crash before the next save does not lose it."""
        await self._commit_if_finished(wait=self._is_last_rollout(rollout_id))

    async def _commit_if_finished(self, *, wait: bool) -> None:
        pending = self._pending
        if pending is None:
            return
        # asleep trainers saved synchronously
        if self._trainers_awake:
            states = await asyncio.gather(*(trainer.finalize_save(wait=wait) for trainer in self._trainers))
            if "lost" in states:
                if pending.exports_engine_weights and self._last_export_started_step == pending.rollout_id:
                    # the attempt is deleted after the next commit; the writers must stop writing into it first
                    await self._weights_exporter.finalize_weights_export(wait=True)
                self._pending = None
                logger.error(f"checkpoint: the save of rollout {pending.rollout_id} was lost; it is not committed")
                if self._is_last_rollout(pending.rollout_id):
                    await self._finish_after_losing_the_last_save(pending.rollout_id)
                return
            if any(state == "writing" for state in states):
                return
        export = None
        if pending.exports_engine_weights:
            if self._last_export_started_step != pending.rollout_id:
                assert not wait, (
                    f"rollout {pending.rollout_id} exports engine weights, but its export never started: the driver "
                    f"must update the engines with engine_weights_export_dir on that rollout"
                )
                return
            export = self._export_start_failure or await self._weights_exporter.finalize_weights_export(wait=wait)
            if export is not None and export.state == "writing":
                return
        self._pending = None
        # raise a cleanup failure only after this commit
        cleanup_error = await self._previous_cleanup_error()
        await asyncio.to_thread(self._commit, pending, export)
        self._cleanup = asyncio.create_task(asyncio.to_thread(self._after_commit, pending))
        if self._uploader is not None:
            await self._hand_to_uploader(pending.rollout_id)
        if self._is_last_rollout(pending.rollout_id):
            last_cleanup_error = await self._previous_cleanup_error()  # always waited for, even after an error
            cleanup_error = cleanup_error or last_cleanup_error
        if cleanup_error is not None:
            raise cleanup_error

    async def _hand_to_uploader(self, step: int) -> None:
        """Queue the committed step for upload; at the last rollout, wait a bounded time for the queue to drain.
        Stops the run when uploads lag beyond --save-upload-max-lag-hours."""
        await asyncio.to_thread(self._uploader.submit, step)
        try:
            if self._is_last_rollout(step):
                await self._drain_uploads()
            self._uploader.raise_if_run_must_stop()
        except (UploadStoppedRunError, UploadDrainError):
            if (cleanup_error := await self._previous_cleanup_error()) is not None:
                logger.error("checkpoint: removing old steps failed", exc_info=cleanup_error)
            raise

    async def _drain_uploads(self) -> None:
        timeout_s = self._upload_drain_timeout_s
        if not await asyncio.to_thread(self._uploader.drain, timeout_s=timeout_s):
            self._uploader.raise_if_run_must_stop()  # another writer or a crash names its own cause
            raise UploadDrainError(
                "the committed checkpoints did not finish uploading within --save-upload-drain-timeout-s "
                f"{timeout_s}; they are kept under --save, and a run restarted with the same --save uploads the newest "
                "of them, milestones and pinned steps"
            )

    async def close(self, succeeded: bool) -> None:
        """Run at every exit of the training loop. After success the uploads drain (a run that trained nothing still
        has its outbox); after an error they stop. A save still being written is reported, never committed; after
        success that means the driver broke the protocol (the last rollout always commits or raises)."""
        cleanup_error = await self._previous_cleanup_error()
        if cleanup_error is not None:
            # logged here too: a drain or protocol error raised below would hide it
            logger.error("checkpoint: removing old steps failed", exc_info=cleanup_error)
        protocol_error = None
        if self._pending is not None:
            message = f"checkpoint: the run ended before the save of rollout {self._pending.rollout_id} committed"
            protocol_error = RuntimeError(message) if succeeded else None
            logger.error(message)
        if self._uploader is not None:
            if succeeded and protocol_error is None:
                await self._drain_uploads()
            else:
                self._uploader.close()
                if steps := sorted(self._uploader.pinned_steps()):
                    logger.error(
                        f"checkpoint: steps {steps} are committed but not uploaded; a restart uploads the newest of "
                        "them, milestones and pinned steps"
                    )
        if protocol_error is not None:
            raise protocol_error
        if cleanup_error is not None and succeeded:
            raise cleanup_error

    async def _finish_without_saving(self, rollout_id: int) -> None:
        """The run ends at ``rollout_id`` without saving it: commit the step still being written, then let the
        committed steps finish their cleanup and uploads, as the last rollout's own commit would."""
        await self._commit_if_finished(wait=True)
        if self._uploader is not None:
            try:
                await self._drain_uploads()
            except UploadDrainError:
                await self._wait_for_cleanup()
                raise
        await self._wait_for_cleanup()
        logger.info(f"checkpoint: the run ends at rollout {rollout_id}, which is off the save cadence")

    async def _finish_after_losing_the_last_save(self, rollout_id: int) -> None:
        """Let the earlier steps finish their cleanup and uploads, then fail: the run's final state is not saved."""
        cleanup_error = await self._previous_cleanup_error()
        if self._uploader is not None:
            await asyncio.to_thread(self._uploader.drain, timeout_s=self._upload_drain_timeout_s)
        raise RuntimeError(
            f"the save of the last rollout {rollout_id} was lost; the final checkpoint is not committed"
        ) from cleanup_error

    async def _previous_cleanup_error(self) -> Exception | None:
        try:
            await self._wait_for_cleanup()
        except Exception as error:
            return error
        return None

    async def _wait_for_cleanup(self) -> None:
        if self._cleanup is not None:
            cleanup, self._cleanup = self._cleanup, None
            await cleanup

    def _commit(self, pending: _PendingStep, export: WeightsExport | None) -> None:
        args = self._args
        model = self._engine_weights_manifest_section(pending, export) if pending.exports_engine_weights else None
        engine_weights_saved = model is not None and model["engine_weights"] == "saved"
        if not committed_steps(args.save):
            _claim_save_dir(args)
        # created before the part roots are fsynced, so their names in --save are durable too
        (Path(args.save) / MANIFEST_DIRNAME).mkdir(exist_ok=True)
        if pending.requested_by_sentinel:
            # a pin without a manifest is ignored; a manifest without its pin could be pruned
            checkpoint_retention.pin_step(args.save, step=pending.rollout_id)
        for part_root in self._part_roots().values():
            make_attempt_durable(part_root, step=pending.rollout_id, attempt=pending.attempt)
        path = commit_step(
            args.save,
            step=pending.rollout_id,
            attempt=pending.attempt,
            run_uuid=args.run_uuid,
            parts=[*self._saved_parts(pending.rollout_id), *(["engine_weights"] if engine_weights_saved else [])],
            files=self._list_files(pending, with_engine_weights=engine_weights_saved),
            model=model,
        )
        logger.info(f"checkpoint: committed rollout {pending.rollout_id} ({path})")
        self._publish_legacy_views(pending)
        if pending.requested_by_sentinel:
            Path(args.save_trigger_sentinel).unlink(missing_ok=True)

    def _engine_weights_manifest_section(self, pending: _PendingStep, export: WeightsExport | None) -> dict[str, Any]:
        """The manifest's ``model`` section; a failed export's partial files are removed."""
        weights_dir = self._engine_weights_dir(pending)
        error = "no export ran" if export is None else export.error
        if export is not None and export.state == "saved" and not export.files:
            error = "the export wrote no files"
        elif export is not None and export.state == "saved":
            try:
                _write_safetensors_index(weights_dir, weight_map=export.files)
            except OSError as index_error:
                error = repr(index_error)
            else:
                error = None
        if error is not None:
            logger.error(
                f"checkpoint: the engine weights export of rollout {pending.rollout_id} failed ({error}); the step "
                "is committed without its engine weights"
            )
            shutil.rmtree(weights_dir, ignore_errors=True)
        return {
            "engine_weights": "saved" if error is None else "failed",
            "error": error,
            "hf_checkpoint": self._args.hf_checkpoint,
            "weights_dir": ENGINE_WEIGHTS_DIRNAME,
            # engines quantizing on load need the same --quantization
            "quantization": self._args.sglang.actor_value("quantization"),
        }

    def _engine_weights_dir(self, pending: _PendingStep) -> Path:
        attempt_dir = compute_attempt_dir(self._args.save, step=pending.rollout_id, attempt=pending.attempt)
        return attempt_dir / ENGINE_WEIGHTS_DIRNAME

    def _part_roots(self) -> dict[str, str]:
        args = self._args
        return {"save": args.save, **({"critic_save": args.critic_save} if args.use_critic else {})}

    def _list_files(self, pending: _PendingStep, *, with_engine_weights: bool) -> dict[str, list[dict]]:
        # a failed export's shards stay out even when deleting them failed
        excluded = () if with_engine_weights else (f"{ENGINE_WEIGHTS_DIRNAME}/",)
        return {
            label: [
                entry
                for entry in list_attempt_files(root, step=pending.rollout_id, attempt=pending.attempt)
                if not entry["path"].startswith(excluded)
            ]
            for label, root in self._part_roots().items()
        }

    def _after_commit(self, pending: _PendingStep) -> None:
        try:
            self._remove_old_checkpoints(pending)
        except OSError:
            logger.exception("checkpoint: removing old steps failed; they are removed after the next commit")

    def _remove_old_checkpoints(self, pending: _PendingStep) -> None:
        """Only steps at or below the committed one are touched, so a newer save writing meanwhile is safe."""
        args = self._args
        part_roots = list(self._part_roots().values())
        checkpoint_retention.remove_uncommitted_attempts(
            args.save, part_roots=part_roots, committed_step=pending.rollout_id, attempt=pending.attempt
        )
        if args.keep_recent_checkpoints is not None:
            checkpoint_retention.prune_checkpoints(
                args.save,
                part_roots=part_roots,
                saved_step=pending.rollout_id,
                keep_recent=args.keep_recent_checkpoints,
                keep_every=args.keep_checkpoint_every,
                keep_steps=frozenset() if self._uploader is None else self._uploader.pinned_steps(),
            )

    def _publish_legacy_views(self, pending: _PendingStep) -> None:
        args = self._args
        roots = [(args.save, True), *([(args.critic_save, False)] if args.use_critic else [])]
        for part_root, with_rollout in roots:
            try:
                publish_legacy_view(
                    part_root, step=pending.rollout_id, attempt=pending.attempt, with_rollout=with_rollout
                )
            except OSError:
                # the step is committed; only the legacy view is stale
                logger.exception(f"checkpoint: could not refresh the legacy view under {part_root}")

    def _saved_parts(self, rollout_id: int) -> list[str]:
        args = self._args
        actor_trained = not args.use_critic or rollout_id >= args.num_critic_only_steps
        return ["rollout", *(["actor"] if actor_trained else []), *(["critic"] if args.use_critic else [])]

    def _is_last_rollout(self, rollout_id: int) -> bool:
        args = self._args
        exits_early = (
            args.debug_exit_after_rollout is not None
            and rollout_id - args.start_rollout_id + 1 >= args.debug_exit_after_rollout
        )
        return rollout_id == args.num_rollout - 1 or exits_early

    def _sentinel_requests_save(self) -> bool:
        # the sentinel is removed when its step commits; a step still waiting for its engine weights export keeps it
        if self._pending is not None and self._pending.requested_by_sentinel:
            return False
        path = self._args.save_trigger_sentinel
        return path is not None and os.path.exists(path)

    def _is_milestone(self, rollout_id: int) -> bool:
        return should_run_periodic_action(rollout_id, self._args.keep_checkpoint_every)


def _create_engine_weights_dir(weights_dir: Path, *, hf_checkpoint: str) -> None:
    """Copy the HF config and tokenizer so an engine can start from the directory; the exported weights keep the
    checkpoint's format."""
    weights_dir.mkdir(parents=True)
    copy_hf_metadata_files(hf_checkpoint, weights_dir)


def _write_safetensors_index(weights_dir: Path, *, weight_map: dict[str, str]) -> None:
    total_size = sum((weights_dir / file).stat().st_size for file in set(weight_map.values()))
    index = {"metadata": {"total_size": total_size}, "weight_map": dict(sorted(weight_map.items()))}
    atomic_write_text(weights_dir / _SAFETENSORS_INDEX, json.dumps(index, indent=2))


def _refuse_rewriting_committed_steps(args: Namespace) -> None:
    """A run may not save over steps already committed in its --save: a manifest is never replaced, and resuming
    from an older step in place would rewrite the files a committed manifest points at."""
    if args.save is None:
        return
    rewritten = [step for step in committed_steps(args.save) if step >= args.start_rollout_id]
    if rewritten:
        raise ValueError(
            f"--save {args.save} already holds committed steps {rewritten}, at or after this run's first rollout "
            f"{args.start_rollout_id}. Resume from the newest committed step, or save to a new directory "
            f"(--load the old one with --ckpt-step to branch from it)."
        )


def _claim_save_dir(args: Namespace) -> None:
    """Mark ``--save`` as this service's, so miles refuses a run whose in-place checkpointer would write through the
    legacy view into committed attempts."""
    os.makedirs(args.save, exist_ok=True)
    atomic_write_text(Path(args.save) / SAVE_OWNER_FILE, args.custom_checkpointer_path.path)
