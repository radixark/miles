from pathlib import Path
from types import ModuleType

import pytest

from miles.utils import file_utils


def record_fsyncs(monkeypatch: pytest.MonkeyPatch, *importers: ModuleType) -> list[Path]:
    """Record every path fsync_path syncs, in order: through file_utils and through each module that imported it."""
    synced: list[Path] = []
    real_fsync_path = file_utils.fsync_path

    def record(path) -> None:
        synced.append(Path(path))
        real_fsync_path(path)

    for module in (file_utils, *importers):
        monkeypatch.setattr(module, "fsync_path", record)
    return synced
