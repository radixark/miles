from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from miles.utils.msc_utils import storage_is_dir, storage_is_file, storage_path

CHECKPOINT_TRACKER_FILENAME = "latest_checkpointed_iteration.txt"
_RELEASE = "release"


@dataclass(frozen=True)
class TrackedCheckpoint:
    """One checkpoint in the Megatron/FSDP layout: ``<root>/iter_NNNNNNN`` or ``<root>/release``."""

    root: Any  # pathlib.Path, or multistorageclient.Path for an msc:// root
    iteration: int | None  # None: converted "release" checkpoint

    @property
    def directory(self) -> Any:
        return self.root / (_RELEASE if self.iteration is None else f"iter_{self.iteration:07d}")


def find_tracked_checkpoint(
    checkpoint_root: str | Path | None, *, iteration: int | None = None
) -> TrackedCheckpoint | None:
    """The checkpoint a tracker-layout root holds: ``iteration`` if given, else the one its tracker names.

    None when the root is missing or has no tracker; an explicit ``iteration`` is not checked to exist.
    """
    if checkpoint_root is None:
        return None
    root = storage_path(checkpoint_root)
    if not storage_is_dir(root):
        return None
    if iteration is not None:
        return TrackedCheckpoint(root=root, iteration=iteration)

    tracker = root / CHECKPOINT_TRACKER_FILENAME
    if not storage_is_file(tracker):
        return None
    content = tracker.read_text().strip()
    if content == _RELEASE:
        return TrackedCheckpoint(root=root, iteration=None)
    if not content.isdigit():
        raise ValueError(f"{tracker} names neither an iteration nor {_RELEASE!r}: {content!r}")
    return TrackedCheckpoint(root=root, iteration=int(content))


def tracked_checkpoint_dir(root: str | Path) -> Any:
    """The directory a tracker names under ``root``, or ``root`` itself when it has no tracker."""
    tracked = find_tracked_checkpoint(root)
    return storage_path(root) if tracked is None else tracked.directory


def read_checkpoint_tracker_iteration(checkpoint_root: str | Path | None) -> int | None:
    """The trained iteration a root's tracker names; None without a tracker or for a release checkpoint."""
    tracked = find_tracked_checkpoint(checkpoint_root)
    return None if tracked is None else tracked.iteration
