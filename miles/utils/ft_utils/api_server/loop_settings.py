from __future__ import annotations

import logging
import threading
from argparse import Namespace

from miles.utils.arguments import compute_loop_interval_conflicts
from miles.utils.ft_utils.api_server.models import LoopSettings, LoopSettingsPatch

logger = logging.getLogger(__name__)


class LoopSettingsConflictError(Exception):
    pass


class LoopSettingsHolder:
    """The training loop's settings that may change while it runs. The loop reads them once per rollout; the api
    server, on another thread, replaces them."""

    def __init__(self, args: Namespace, *, refusal_reason: str | None = None) -> None:
        self._args = args
        self._refusal_reason = refusal_reason
        self._lock = threading.Lock()
        self._settings = LoopSettings(save_interval=args.save_interval, eval_interval=args.eval_interval)

    def current(self) -> LoopSettings:
        with self._lock:
            return self._settings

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
