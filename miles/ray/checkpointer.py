"""The driver's checkpoint seam: PeriodicCheckpointer saves in place on --save-interval, or a factory installed with
--custom-checkpointer-path replaces it."""

from __future__ import annotations

import asyncio
import os
from argparse import Namespace
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from miles.utils import checkpoint_decay
from miles.utils.args.custom_function import CustomFunctionConfig
from miles.utils.function_registry import load_function
from miles.utils.misc import should_run_periodic_action

if TYPE_CHECKING:
    from miles.ray.train.group import TrainerController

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


class PeriodicCheckpointer:
    """Saves in place every --save-interval rollouts or when the sentinel file appears, then prunes old steps."""

    def __init__(self, args: Namespace, *, save_parts: SaveParts, num_rollout_per_epoch: int | None) -> None:
        self._args = args
        self._save_parts = save_parts
        self._num_rollout_per_epoch = num_rollout_per_epoch

    def save_due(self, rollout_id: int) -> bool:
        return self._sentinel_present() or self.scheduled_save_due(rollout_id)

    def exports_engine_weights(self, rollout_id: int) -> bool:
        return False

    async def after_train(self, rollout_id: int) -> None:
        args = self._args
        external_save = self._sentinel_present()
        if not external_save and not self.scheduled_save_due(rollout_id):
            return
        await self._save_parts(rollout_id, external_save or rollout_id == args.num_rollout - 1, None)
        if args.keep_recent_checkpoints is not None:
            await asyncio.to_thread(
                checkpoint_decay.prune_checkpoints,
                args.save,
                saved_step=rollout_id,
                keep_recent=args.keep_recent_checkpoints,
                keep_every=args.keep_checkpoint_every,
                pin_saved=external_save,
            )
        if external_save:
            os.remove(args.save_trigger_sentinel)

    async def engine_weights_export_dir(self, rollout_id: int) -> str | None:
        return None

    async def after_update_weights(self, rollout_id: int) -> None:
        pass

    async def close(self, succeeded: bool) -> None:
        pass

    def scheduled_save_due(self, rollout_id: int) -> bool:
        args = self._args
        return should_run_periodic_action(
            rollout_id, args.save_interval, self._num_rollout_per_epoch, args.num_rollout
        )

    def _sentinel_present(self) -> bool:
        path = self._args.save_trigger_sentinel
        return path is not None and os.path.exists(path)


def create_checkpointer(args: Namespace, context: CheckpointerContext) -> Checkpointer:
    # here, not at argument validation: a Kubernetes launcher may not mount --save
    _refuse_save_owned_by_another_checkpointer(args)
    if args.custom_checkpointer_path is None:
        return PeriodicCheckpointer(
            args, save_parts=context.save_parts, num_rollout_per_epoch=context.num_rollout_per_epoch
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
