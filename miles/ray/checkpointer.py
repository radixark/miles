"""The driver's checkpoint seam: PeriodicCheckpointer saves in place on --save-interval, or a factory installed with
--custom-checkpointer-path replaces it."""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
from argparse import Namespace
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from miles.backends.training_utils.weight_update.weights_export import (
    ENGINE_WEIGHTS_DIRNAME,
    finish_engine_weights_export,
    prepare_engine_weights_dir,
)
from miles.utils import checkpoint_decay
from miles.utils.args.custom_function import CustomFunctionConfig
from miles.utils.file_utils import atomic_write_text
from miles.utils.function_registry import load_function
from miles.utils.hf_utils.config import HF_EXPORT_COMPLETE_MARKER
from miles.utils.misc import should_run_periodic_action

if TYPE_CHECKING:
    from miles.ray.train.group import TrainerController

logger = logging.getLogger(__name__)

# (rollout_id, force_sync, save_subdir): save rollout state and every trainer, into save_subdir of each save root
# (None: the roots themselves)
SaveParts = Callable[[int, bool, str | None], Awaitable[None]]


class Checkpointer(Protocol):
    def save_due(self, rollout_id: int) -> bool:
        """Whether after_train saves ``rollout_id``."""

    def scheduled_save_due(self, rollout_id: int) -> bool:
        """Whether ``rollout_id`` saves on a schedule known before it trains; the loop then holds back the next
        prefetch."""

    def exports_engine_weights(self, rollout_id: int) -> bool:
        """Whether the weight update after ``rollout_id`` also writes the engine weights into the checkpoint; the
        loop updates the engines on such a rollout even when it otherwise would not (the last one)."""

    async def after_train(self, rollout_id: int) -> None:
        """Call once per rollout, after training and before the trainers offload."""

    async def engine_weights_export_dir(self, rollout_id: int) -> str | None:
        """Call right before the weight update after ``rollout_id``; where it writes the engine weights, if anywhere."""

    async def after_update_weights(self, rollout_id: int) -> None:
        """Call after the weight update after ``rollout_id``."""

    async def close(self, succeeded: bool) -> None:
        """Call at every exit of the training loop."""


@dataclass(frozen=True)
class CheckpointerContext:
    """What the driver hands a checkpointer; an installed one reads its own flags from
    ``args.custom_checkpointer_path.config``."""

    save_parts: SaveParts
    num_rollout_per_epoch: int | None
    trainers: Sequence[TrainerController]
    weights_exporter: TrainerController | None
    # False when a trainer sleeps once its save returns (a critic with --offload-train): it cannot finalize later
    trainers_stay_awake_after_save: bool


def is_last_rollout(args: Namespace, rollout_id: int) -> bool:
    """Whether the run ends after ``rollout_id``: the last rollout, or the one --debug-exit-after-rollout stops at."""
    exits_early = (
        args.debug_exit_after_rollout is not None
        and rollout_id - args.start_rollout_id + 1 >= args.debug_exit_after_rollout
    )
    return rollout_id == args.num_rollout - 1 or exits_early


class PeriodicCheckpointer:
    """Saves in place every --save-interval rollouts or when the sentinel file appears, then prunes old steps. With
    --save-engine-weights-interval, the weight update after such a step also exports the engine weights into the
    step's ``iter_N/weights``, marked complete once every rank has written its share."""

    def __init__(
        self,
        args: Namespace,
        *,
        save_parts: SaveParts,
        num_rollout_per_epoch: int | None,
        trainers: Sequence[TrainerController],
        weights_exporter: TrainerController | None,
    ) -> None:
        self._args = args
        self._save_parts = save_parts
        self._num_rollout_per_epoch = num_rollout_per_epoch
        self._trainers = trainers
        self._weights_exporter = weights_exporter
        # the export started by the last update that exported, until it settles
        self._pending_export: Path | None = None
        # (rollout_id, present): save_due and after_train of one rollout must see the same sentinel
        self._sentinel_seen: tuple[int, bool] | None = None

    def save_due(self, rollout_id: int) -> bool:
        return self._sentinel_present(rollout_id) or self.scheduled_save_due(rollout_id)

    def exports_engine_weights(self, rollout_id: int) -> bool:
        interval = self._args.save_engine_weights_interval
        return interval is not None and should_run_periodic_action(rollout_id, interval, None, self._args.num_rollout)

    async def after_train(self, rollout_id: int) -> None:
        await self._settle_export(wait=False)
        args = self._args
        is_last = is_last_rollout(args, rollout_id)
        external_save = self._sentinel_present(rollout_id)
        if not external_save and not self.scheduled_save_due(rollout_id):
            # a debug exit off the save cadence: publish the interval save still being written
            if is_last and args.save_interval is not None:
                await asyncio.gather(*(trainer.finalize_save(wait=True) for trainer in self._trainers))
            return
        await self._save_parts(rollout_id, external_save or is_last, None)
        if args.keep_recent_checkpoints is not None:
            # pruning may remove the step an export is still writing into
            await self._settle_export(wait=True)
            await asyncio.to_thread(
                checkpoint_decay.prune_checkpoints,
                args.save,
                saved_step=rollout_id,
                keep_recent=args.keep_recent_checkpoints,
                keep_every=args.keep_checkpoint_every,
                pin_saved=external_save,
            )
        if external_save:
            # the sentinel may already be gone: its writer can remove it during the save
            Path(args.save_trigger_sentinel).unlink(missing_ok=True)

    async def engine_weights_export_dir(self, rollout_id: int) -> str | None:
        if not self.exports_engine_weights(rollout_id):
            return None
        await self._settle_export(wait=True)
        weights_dir = Path(self._args.save) / f"iter_{rollout_id:07d}" / ENGINE_WEIGHTS_DIRNAME
        # a step saved again (a rollback) replaces its checkpoint, so its old export goes too
        await asyncio.to_thread(shutil.rmtree, weights_dir, ignore_errors=True)
        try:
            await asyncio.to_thread(prepare_engine_weights_dir, weights_dir, hf_checkpoint=self._args.hf_checkpoint)
        except OSError:
            # like the checkpoint service, a failed export never fails training
            logger.exception(f"checkpoint: the engine weights export of rollout {rollout_id} could not start")
            await asyncio.to_thread(shutil.rmtree, weights_dir, ignore_errors=True)
            return None
        self._pending_export = weights_dir
        return str(weights_dir)

    async def after_update_weights(self, rollout_id: int) -> None:
        await self._settle_export(wait=is_last_rollout(self._args, rollout_id))

    async def close(self, succeeded: bool) -> None:
        await self._settle_export(wait=True)

    async def _settle_export(self, *, wait: bool) -> None:
        """Complete the pending export once it is written; a failed one is removed and logged, never raised."""
        weights_dir = self._pending_export
        if weights_dir is None:
            return
        export = await self._weights_exporter.finalize_weights_export(wait=wait)
        if export is not None and export.state == "writing":
            return
        self._pending_export = None
        error = await asyncio.to_thread(finish_engine_weights_export, weights_dir, export)
        if error is not None:
            logger.error(f"checkpoint: the engine weights export into {weights_dir} failed ({error})")
            return
        await asyncio.to_thread(atomic_write_text, weights_dir / HF_EXPORT_COMPLETE_MARKER, "")

    def scheduled_save_due(self, rollout_id: int) -> bool:
        args = self._args
        return should_run_periodic_action(
            rollout_id, args.save_interval, self._num_rollout_per_epoch, args.num_rollout
        )

    def _sentinel_present(self, rollout_id: int) -> bool:
        if self._sentinel_seen is None or self._sentinel_seen[0] != rollout_id:
            path = self._args.save_trigger_sentinel
            self._sentinel_seen = (rollout_id, path is not None and os.path.exists(path))
        return self._sentinel_seen[1]


def create_checkpointer(args: Namespace, context: CheckpointerContext) -> Checkpointer:
    # here, not at argument validation: a Kubernetes launcher may not mount --save
    _refuse_save_owned_by_another_checkpointer(args)
    if args.custom_checkpointer_path is None:
        return PeriodicCheckpointer(
            args,
            save_parts=context.save_parts,
            num_rollout_per_epoch=context.num_rollout_per_epoch,
            trainers=context.trainers,
            weights_exporter=context.weights_exporter,
        )
    return load_function(args.custom_checkpointer_path)(args, context)


# under --save: the --custom-checkpointer-path of a checkpointer that keeps its own layout there
SAVE_OWNER_FILE = ".miles-checkpointer"


def _refuse_save_owned_by_another_checkpointer(args: Namespace) -> None:
    if args.save is None:
        return
    owner_file = Path(args.save) / SAVE_OWNER_FILE
    if not owner_file.is_file():
        return
    owner = owner_file.read_text().strip()
    installed = args.custom_checkpointer_path
    if owner != (installed.path if isinstance(installed, CustomFunctionConfig) else installed):
        raise ValueError(
            f"--save {args.save} holds checkpoints saved by --custom-checkpointer-path {owner}; pass "
            f"--custom-checkpointer-path {owner} to save there, or save to a new directory."
        )
