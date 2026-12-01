from __future__ import annotations

import logging
import threading
from collections.abc import Callable

from miles.utils.ft_utils.api_server.models import LoopSettings, LoopSettingsPatch

logger = logging.getLogger(__name__)


class LoopSettingsConflictError(Exception):
    pass


class LoopSettingsHolder:
    """The training loop's settings that may change while it runs. The loop reads them once per rollout; the api
    server, on another thread, replaces them."""

    def __init__(
        self,
        *,
        initial: LoopSettings,
        compute_conflicts: Callable[[LoopSettings], list[str]],
    ) -> None:
        self._compute_conflicts = compute_conflicts
        self._lock = threading.Lock()
        self._settings = initial

    @classmethod
    def refusing_changes(cls, *, initial: LoopSettings, reason: str) -> LoopSettingsHolder:
        return cls(initial=initial, compute_conflicts=lambda _: [reason])

    def current(self) -> LoopSettings:
        with self._lock:
            return self._settings

    def patch(self, patch: LoopSettingsPatch) -> LoopSettings:
        with self._lock:
            settings = self._settings.model_copy(update=patch.model_dump(exclude_none=True))
            if conflicts := self._compute_conflicts(settings):
                raise LoopSettingsConflictError("; ".join(conflicts))
            logger.info(f"Loop settings changed over the api server: {self._settings} -> {settings}")
            self._settings = settings
            return settings
