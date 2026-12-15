from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

CHECKPOINT_TRACKER_FILENAME = "latest_checkpointed_iteration.txt"
_RELEASE = "release"


@dataclass(frozen=True)
class TrackedCheckpoint:
    """One checkpoint in the Megatron/FSDP layout: ``<root>/iter_NNNNNNN`` or ``<root>/release``."""

    root: Path
    iteration: int | None  # None: converted "release" checkpoint

    @property
    def directory(self) -> Path:
        return self.root / (_RELEASE if self.iteration is None else f"iter_{self.iteration:07d}")


def find_tracked_checkpoint(
    checkpoint_root: str | Path | None, *, iteration: int | None = None
) -> TrackedCheckpoint | None:
    """The checkpoint a tracker-layout root holds: ``iteration`` if given, else the one its tracker names.

    None when the root is missing or has no tracker; an explicit ``iteration`` is not checked to exist.
    """
    if checkpoint_root is None or not Path(checkpoint_root).is_dir():
        return None
    root = Path(checkpoint_root)
    if iteration is not None:
        return TrackedCheckpoint(root=root, iteration=iteration)

    tracker = root / CHECKPOINT_TRACKER_FILENAME
    if not tracker.is_file():
        return None
    content = tracker.read_text().strip()
    if content == _RELEASE:
        return TrackedCheckpoint(root=root, iteration=None)
    if not content.isdigit():
        raise ValueError(f"{tracker} names neither an iteration nor {_RELEASE!r}: {content!r}")
    return TrackedCheckpoint(root=root, iteration=int(content))


def tracked_checkpoint_dir(root: str | Path) -> Path:
    """The directory a tracker names under ``root``, or ``root`` itself when it has no tracker."""
    tracked = find_tracked_checkpoint(root)
    return Path(root) if tracked is None else tracked.directory


def read_checkpoint_tracker_iteration(checkpoint_root: str | Path | None) -> int | None:
    """The trained iteration a root's tracker names; None without a tracker or for a release checkpoint."""
    tracked = find_tracked_checkpoint(checkpoint_root)
    return None if tracked is None else tracked.iteration
