"""Checkpoint paths that may be Multi-Storage Client (MSC) URLs.

Megatron reads and writes ``msc://`` checkpoints when ``--enable-msc`` is set. Miles inspects
``--load`` / ``--ref-load`` before handing them to Megatron, so those checks go through these helpers
instead of ``pathlib`` / ``os.path``, which cannot see an ``msc://`` URL. The Megatron-specific checks
live in ``miles.backends.megatron_utils.msc``.

``multistorageclient`` is an optional dependency, so it is imported only for ``msc://`` paths.
"""

import stat
from pathlib import Path
from typing import Any

MSC_PREFIX = "msc://"


def is_msc_path(path: str | Path | None) -> bool:
    return path is not None and str(path).startswith(MSC_PREFIX)


def reject_msc_checkpoint_args(args) -> None:
    """Non-Megatron backends read and write checkpoints on the local filesystem only, so an ``msc://``
    path would be skipped on load or written to a local ``./msc:/...`` directory."""
    for flag, path in (("--load", args.load), ("--save", args.save), ("--ref-load", args.ref_load)):
        if is_msc_path(path):
            raise ValueError(
                f"{flag} {path}: msc:// checkpoints are read only by --train-backend megatron, "
                f"not {args.train_backend}."
            )


def join_storage_path(base: str, *parts: str) -> str:
    """``base / parts`` as a string, keeping the ``msc://`` scheme that ``pathlib`` would collapse."""
    if is_msc_path(base):
        return "/".join([base.rstrip("/"), *parts])
    return str(Path(base).joinpath(*parts))


def storage_path(path: str | Path) -> Any:
    """A ``pathlib.Path``, or a ``multistorageclient.Path`` with the same interface for an ``msc://`` URL."""
    if is_msc_path(path):
        import multistorageclient as msc  # optional dependency, needed only for msc:// paths

        return msc.Path(str(path))
    return Path(path)


def storage_is_dir(path: Any) -> bool:
    """``path.is_dir()``, except that for an ``msc://`` path only a missing path reads as False.

    ``multistorageclient.Path.is_dir()`` / ``is_file()`` return False on any error (403, missing
    credentials, timeouts), which would skip a checkpoint load and train from random weights. ``stat()``
    raises those errors instead."""
    path = storage_path(path) if isinstance(path, str) else path
    if isinstance(path, Path):
        return path.is_dir()
    return _remote_mode_is(path, stat.S_ISDIR)


def storage_is_file(path: Any) -> bool:
    """``path.is_file()`` with the error handling of :func:`storage_is_dir`."""
    path = storage_path(path) if isinstance(path, str) else path
    if isinstance(path, Path):
        return path.is_file()
    return _remote_mode_is(path, stat.S_ISREG)


def _remote_mode_is(path: Any, predicate) -> bool:
    try:
        return predicate(path.stat().st_mode)
    except FileNotFoundError:
        return False


def storage_reader(path: str | Path) -> Any:
    """A torch.distributed.checkpoint reader for a local or ``msc://`` checkpoint directory."""
    if is_msc_path(path):
        import multistorageclient as msc  # optional dependency, needed only for msc:// paths

        return msc.torch.MultiStorageFileSystemReader(str(path))
    # Deferred like the other checkpoint helpers, so importing path utilities does not import torch.
    from torch.distributed.checkpoint import FileSystemReader

    return FileSystemReader(path)
