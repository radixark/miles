import asyncio
import logging
import os
import shutil
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from miles.backends.megatron_utils.megatron_config import ACTOR_ROLE, compute_trainer_checkpoint_dir
from miles.utils.hf_utils.config import HF_EXPORT_COMPLETE_MARKER, validate_hf_export_dirs

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _EvalSnapshot:
    path: Path
    marker: os.stat_result

    @classmethod
    def capture(cls, path: Path) -> "_EvalSnapshot | None":
        # The driver may not see a trainer's node-local files. Never claim an unseen directory.
        try:
            return cls(path, (path / HF_EXPORT_COMPLETE_MARKER).stat())
        except OSError as exc:
            logger.warning("Cannot track eval snapshot %s for cleanup: %s", path, exc)
            return None

    def remove(self) -> None:
        try:
            current = (self.path / HF_EXPORT_COMPLETE_MARKER).stat()
            if not os.path.samestat(self.marker, current) or self.marker.st_ctime_ns != current.st_ctime_ns:
                logger.warning("Leaving replaced eval snapshot at %s", self.path)
                return
            shutil.rmtree(self.path)
        except OSError as exc:
            logger.warning("Cannot remove eval snapshot %s: %s", self.path, exc)


class EvalDispatcher:
    """Dispatches eval points without holding up the training loop.

    Exports a snapshot per point, fires the eval, and reclaims the snapshot once the
    point settles. Failures degrade to a skipped point outside CI; under ``--ci-test``,
    every skipped point fails the run. Shared-engine eval takes the plain blocking call
    instead.
    """

    def __init__(self, args, actor_model, rollout_manager):
        self.args = args
        self.actor_model = actor_model
        self.rollout_manager = rollout_manager
        self.pending: deque[tuple[int, asyncio.Task, _EvalSnapshot | None]] = deque()
        self._exported: list[_EvalSnapshot] = []
        self._periodic_export_rollout_id: int | None = None

    def record_periodic_export(self, rollout_id: int, succeeded: bool) -> None:
        self._periodic_export_rollout_id = rollout_id if succeeded else None

    async def dispatch(
        self, rollout_id: int, hf_dir: str | None = None, force: bool = False, *, resume: bool = False
    ) -> None:
        """A caller-supplied ``hf_dir`` is an existing checkpoint, not one of our exports."""
        if not self.args.eval_uses_snapshots:
            await self.rollout_manager.eval(rollout_id)
            return

        await self._reap_finished()
        if len(self.pending) >= self.args.eval_max_in_flight:
            if self.args.eval_overflow_policy == "skip" and not force:
                await self.rollout_manager.report_eval_skip(rollout_id, "busy")
                return
            await self._settle(*self.pending.popleft())

        export_time = None
        exported_dir = None
        require_marker = hf_dir is None
        if hf_dir is None:
            if self.args.eval_hf_dir is None and not resume:
                if self._periodic_export_rollout_id != rollout_id:
                    await self.rollout_manager.report_eval_skip(rollout_id, "export_failed")
                    return
                hf_dir = self.args.save_hf.format(rollout_id=rollout_id)
                # Named trainers publish under their own directory, even with a single policy.
                [actor] = [t for t in self.args.raw_megatron.trainers if t.role == ACTOR_ROLE]
                if actor.model_id is not None:
                    hf_dir = compute_trainer_checkpoint_dir(base_dir=hf_dir, trainer_id=actor.trainer_id)
            else:
                try:
                    if self.args.eval_hf_dir is None:
                        # An old .complete cannot identify the save we restored. Never overwrite the periodic copy.
                        periodic = Path(self.args.save_hf.format(rollout_id=rollout_id))
                        path = periodic.parent.resolve() / f".resume-{rollout_id}-{uuid4().hex}"
                    else:
                        staging = validate_hf_export_dirs(self.args.save_hf, self.args.eval_hf_dir, rollout_id)
                        path = staging / f"step_{rollout_id}"
                    hf_dir = str(path)
                    export_time = await self._export(rollout_id, hf_dir)
                except Exception as e:
                    logger.error(f"HF snapshot export for eval {rollout_id} failed: {e}")
                    await self.rollout_manager.report_eval_skip(rollout_id, "export_failed")
                    return
                exported_dir = _EvalSnapshot.capture(path)

        task = asyncio.ensure_future(
            self.rollout_manager.eval(
                rollout_id, hf_dir=hf_dir, export_time_seconds=export_time, require_marker=require_marker
            )
        )
        self.pending.append((rollout_id, task, exported_dir))

    async def drain(self) -> None:
        while self.pending:
            await self._settle(*self.pending.popleft())

    async def _export(self, rollout_id: int, hf_dir: str) -> float:
        start = time.time()
        if self.args.offload_train:
            await self.actor_model.onload()
        try:
            await self.actor_model.export_hf(rollout_id, hf_dir)
        finally:
            if self.args.offload_train:
                await self.actor_model.offload()
        return time.time() - start

    async def _reap_finished(self) -> None:
        while self.pending:
            if not self.pending[0][1].done():
                break
            await self._settle(*self.pending.popleft())

    async def _settle(self, rollout_id: int, task: asyncio.Task, exported_dir: _EvalSnapshot | None) -> None:
        try:
            await task
        except Exception:
            logger.exception(f"Async eval for rollout {rollout_id} raised")
            await self.rollout_manager.report_eval_skip(rollout_id, "crashed")
        finally:
            self._retire(exported_dir)

    def _retire(self, exported_dir: _EvalSnapshot | None) -> None:
        """Every settled point retires exactly one snapshot, whatever its outcome."""
        if exported_dir is None:
            return
        if self.args.eval_hf_dir is None:
            exported_dir.remove()
            return
        self._exported.append(exported_dir)
        while len(self._exported) > self.args.eval_keep_snapshots:
            self._exported.pop(0).remove()
