"""Snapshot/restore the event directory alongside the rollout-side checkpoint state."""

import logging
import os
import shutil
import time
import uuid
from argparse import Namespace
from pathlib import Path

from miles.backends.megatron_utils.megatron_config import compute_trainer_checkpoint_dir
from miles.backends.training_utils.checkpoint.tracker import read_checkpoint_tracker_iteration

logger = logging.getLogger(__name__)

SNAPSHOT_DIRNAME = "debug_events"

# The kernel's own "not supported": errno has no name for it, and shutil does not pass over it
_ENOTSUPP = 524


def snapshot(args: Namespace, directory: Path) -> None:
    if args.save_debug_event_data is None:
        return

    src = Path(args.save_debug_event_data)
    assert src.is_dir(), f"--save-debug-event-data names {src}, and a checkpoint cannot copy a log that is not there"

    _copy_log(src, directory)
    logger.info("Snapshotted event dir %s -> %s", src, directory)


def restore(args: Namespace) -> None:
    if args.save_debug_event_data is None:
        return

    dst = Path(args.save_debug_event_data)
    if dst.exists():
        trash = _move_aside(dst)
        logger.info("Moved pre-restore event dir %s -> %s", dst, trash)

    src = _restorable_snapshot_dir(args)
    if src is None:
        return

    _copy_log(src, dst)
    logger.info("Restored event dir %s <- %s", dst, src)


def discard(args: Namespace) -> None:
    if args.save_debug_event_data is None:
        return

    dst = Path(args.save_debug_event_data)
    assert not dst.is_symlink(), f"a take-over moves the event log aside, and {dst} is a symlink"
    if not dst.is_dir() or not any(dst.iterdir()):
        return

    # TODO: startup events the new incarnation already wrote go into the trash with the abandoned log
    trash = _move_aside(dst)
    dst.mkdir(parents=True)
    logger.info("Moved the log of the run a hot restart takes over %s -> %s", dst, trash)


def _restorable_snapshot_dir(args: Namespace) -> Path | None:
    if args.train_backend == "megatron":
        backend_args = args.raw_megatron.base_args | args.raw_megatron.trainers[0].overrides
        if backend_args["finetune"]:
            return None

    if args.requested_load is None:
        return None

    iteration = _read_checkpoint_iteration(args)
    if iteration is None:
        return None

    src = _snapshot_dir(Path(args.requested_load), iteration)
    return src if src.is_dir() else None


def _read_checkpoint_iteration(args: Namespace) -> int | None:
    leader = args.raw_megatron.trainers[0]
    load_dir = (
        compute_trainer_checkpoint_dir(base_dir=args.requested_load, trainer_id=leader.trainer_id)
        if leader.model_id is not None
        else args.requested_load
    )
    return read_checkpoint_tracker_iteration(load_dir)


def _copy_log(src: os.DirEntry | Path, dst: Path) -> None:
    """``shutil.copytree(src, dst)`` for a mount that refuses the metadata of a copy.

    ``copytree`` copies the bytes of a file or folder and then its metadata with ``shutil.copystat``. An NFS mount
    that an object store backs fails the set of an extended attribute with errno 524, and ``copytree`` fails with
    every byte copied. Here a file or folder that gets this error keeps its permission bits, and the copy goes on.
    """
    with os.scandir(src) as scan:
        entries = list(scan)
    dst.mkdir(parents=True)  # as copytree: after the listing, and a destination that exists is refused
    try:
        for entry in entries:
            if entry.is_dir():
                _copy_log(entry, dst / entry.name)
            else:
                shutil.copyfile(entry, dst / entry.name)
                _copy_metadata(entry, dst / entry.name)
    finally:
        _copy_metadata(src, dst)  # as copytree: also when a file failed


def _copy_metadata(src: os.DirEntry | Path, dst: Path) -> None:
    try:
        shutil.copystat(src, dst)
    except OSError as error:
        shutil.copymode(src, dst)  # the permission bits in every case, also for a copy that fails
        if error.errno != _ENOTSUPP:
            raise


def _move_aside(dst: Path) -> Path:
    trash = dst.parent / f".trash_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
    dst.rename(trash)
    return trash


def _snapshot_dir(checkpoint_root: Path, iteration: int) -> Path:
    from miles.ray.rollout.rollout_executor import compute_rollout_checkpoint_dir

    return compute_rollout_checkpoint_dir(checkpoint_root, rollout_id=iteration) / SNAPSHOT_DIRNAME
