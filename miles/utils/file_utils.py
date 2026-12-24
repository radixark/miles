from __future__ import annotations

import os
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import IO, Any, Literal


def resolve_checkpoint_destination(path: str | Path, *, protected_paths: Sequence[str | Path | None] = ()) -> Path:
    target = Path(path).resolve()
    if not str(path).strip() or Path.cwd().is_relative_to(target):
        raise ValueError(f"Unsafe checkpoint destination {path!r}. Use a dedicated output directory.")
    for source in protected_paths:
        if source is None:
            continue
        protected = Path(source).expanduser().resolve()
        if protected.is_relative_to(target) or target.is_relative_to(protected):
            raise ValueError(f"Checkpoint destination {target} overlaps protected checkpoint {protected}")
    return target


def atomic_write_text(path: str | Path, text: str) -> None:
    _atomic_write(Path(path), mode="w", write=lambda file: file.write(text))


def atomic_write_bytes(path: str | Path, data: bytes) -> None:
    _atomic_write(Path(path), mode="wb", write=lambda file: file.write(data))


def atomic_torch_save(path: str | Path, obj: Any) -> None:
    import torch

    _atomic_write(Path(path), mode="wb", write=lambda file: torch.save(obj, file))


def _atomic_write(path: Path, *, mode: Literal["w", "wb"], write: Callable[[IO[Any]], Any]) -> None:
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=f"{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(handle, mode) as file:
            write(file)
            # mkstemp opens 0600, which leaves a file one uid wrote unreadable to the next one
            os.fchmod(file.fileno(), 0o644)
            # without it a power loss can publish the new name over an empty file
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def fsync_path(path: str | Path) -> None:
    """fsync a file, or a directory so the names created in it survive a power loss."""
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def fsync_tree(root: str | Path) -> None:
    """fsync every file and directory under ``root``, and ``root`` itself; symlinks are skipped."""
    for directory, _, names in os.walk(root, onerror=_raise):
        for name in names:
            if not os.path.islink(path := os.path.join(directory, name)):
                fsync_path(path)
        fsync_path(directory)


def mkdir_durable(path: str | Path) -> None:
    """``mkdir -p``, then fsync the parent of every directory it created, so the new names survive a crash."""
    path = Path(path)
    missing = [directory for directory in (path, *path.parents) if not directory.exists()]
    path.mkdir(parents=True, exist_ok=True)
    for directory in missing:
        fsync_path(directory.parent)


def _raise(error: OSError) -> None:
    raise error
