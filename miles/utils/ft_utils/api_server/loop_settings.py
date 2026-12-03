from __future__ import annotations

import logging
import threading
from argparse import Namespace
from pathlib import Path

from miles.utils.arguments import compute_loop_interval_conflicts
from miles.utils.ft_utils.api_server.models import LoopSettings, LoopSettingsPatch, SavedLoopSettings

logger = logging.getLogger(__name__)

_FILENAME = "loop_settings.json"


class LoopSettingsConflictError(Exception):
    pass


class LoopSettingsHolder:
    """The training loop's settings that may change while it runs. The loop reads them once per rollout; the api
    server, on another thread, replaces them."""

    def __init__(
        self, args: Namespace, *, restored: SavedLoopSettings | None = None, refusal_reason: str | None = None
    ) -> None:
        self._args = args
        self._refusal_reason = refusal_reason
        self._lock = threading.Lock()
        self._launch = LoopSettings(save_interval=args.save_interval, eval_interval=args.eval_interval)
        self._settings = self._launch if restored is None else _restore(self._launch, restored)
        if self._settings != self._launch:
            conflicts = compute_loop_interval_conflicts(
                args, save_interval=self._settings.save_interval, eval_interval=self._settings.eval_interval
            )
            assert (
                not conflicts
            ), f"the checkpoint's loop settings {self._settings} no longer fit this run: {conflicts}"
            logger.info(f"Loop settings restored from the checkpoint: {self._settings}")

    def current(self) -> LoopSettings:
        with self._lock:
            return self._settings

    def saved(self) -> SavedLoopSettings:
        with self._lock:
            return SavedLoopSettings(launch=self._launch, current=self._settings)

    def patch(self, patch: LoopSettingsPatch) -> LoopSettings:
        with self._lock:
            settings = self._settings.model_copy(update=patch.model_dump(exclude_none=True))
            conflicts = (
                [self._refusal_reason]
                if self._refusal_reason is not None
                else compute_loop_interval_conflicts(
                    self._args, save_interval=settings.save_interval, eval_interval=settings.eval_interval
                )
            )
            if conflicts:
                raise LoopSettingsConflictError("; ".join(conflicts))
            logger.info(f"Loop settings changed over the api server: {self._settings} -> {settings}")
            self._settings = settings
            return settings


def write_saved_loop_settings(directory: Path, saved: SavedLoopSettings) -> None:
    (directory / _FILENAME).write_text(saved.model_dump_json())


def read_saved_loop_settings(directory: Path) -> SavedLoopSettings | None:
    path = directory / _FILENAME
    # absent in a checkpoint from before loop settings were saved, and in one a run without them wrote
    if not path.is_file():
        return None
    return SavedLoopSettings.model_validate_json(path.read_text())


def _restore(launch: LoopSettings, restored: SavedLoopSettings) -> LoopSettings:
    """A saved value survives unless this launch sets that field differently from the saved run's launch: then the
    relaunch's argument is the newer decision."""
    launched, saved_launch, saved = launch.model_dump(), restored.launch.model_dump(), restored.current.model_dump()
    values = {}
    for field, value in launched.items():
        if value == saved_launch[field]:
            values[field] = saved[field]
        else:
            values[field] = value
            if saved[field] != value:
                logger.info(f"--{field.replace('_', '-')} {value} on this launch replaces the saved {saved[field]}")
    return LoopSettings(**values)
