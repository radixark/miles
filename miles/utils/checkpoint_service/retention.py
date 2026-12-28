"""Delete old committed checkpoint steps, keeping the newest few and every Nth older one."""

import contextlib
import logging
import os
import shutil
import time
from pathlib import Path

from miles.utils import checkpoint_decay
from miles.utils.checkpoint_service.manifest import (
    LEASES_DIRNAME,
    MANIFEST_DIRNAME,
    STEP_DIRNAME,
    committed_steps,
    compute_step_dir,
    is_leased,
    leased_steps,
    manifest_path,
    read_manifest,
    remove_legacy_view,
    step_name,
)
from miles.utils.file_utils import fsync_path

logger = logging.getLogger(__name__)

_PRUNING_SUFFIX = ".pruning"


def _pin_marker(root: Path, step: int) -> Path:
    return root / f"{step_name(step)}.keep"


def pin_step(save_dir: str, *, step: int) -> None:
    """Keep `step` through every later prune (used for sentinel-triggered saves)."""
    _pin_marker(Path(save_dir), step).touch()


def is_pinned(save_dir: str, *, step: int) -> bool:
    root = Path(save_dir)
    # the pin --keep-recent-checkpoints documents
    return _pin_marker(root, step).exists() or checkpoint_decay.pin_marker(root, step).exists()


def prune_checkpoints(
    save_dir: str,
    *,
    part_roots: list[str],
    saved_step: int,
    keep_recent: int,
    keep_every: int,
    keep_steps: frozenset[int] = frozenset(),
) -> None:
    """Remove committed steps up to `saved_step` except the newest `keep_recent`, every `keep_every`th step, pinned,
    leased and `keep_steps` (still being uploaded); a removed step's leases go with it.

    The manifest goes first, so a half-removed step is never resumed; a removal failure is logged and retried after
    the next commit."""
    root = Path(save_dir)
    _recover_manifest_dir(save_dir)
    leased = leased_steps(root, now=time.time())
    prunable = checkpoint_decay.select_prunable_steps(
        committed_steps(root),
        saved_step=saved_step,
        keep_recent=keep_recent,
        keep_every=keep_every,
        keep=lambda step: step in keep_steps or step in leased or is_pinned(save_dir, step=step),
    )
    for step in prunable:
        try:
            if not _withdraw_manifest_unless_leased(root, step):
                logger.info(f"checkpoint retention: keeping step {step}; a reader leased it meanwhile")
                continue
            logger.info(f"checkpoint retention: removing step {step}")
            # a reader leasing from now on finds the manifest gone, so its lease may go too
            if (leases := compute_step_dir(root / LEASES_DIRNAME, step=step)).is_dir():
                shutil.rmtree(leases)
            for part_root in part_roots:
                remove_legacy_view(part_root, step=step)
                if (directory := compute_step_dir(part_root, step=step)).is_dir():
                    shutil.rmtree(directory)
        except OSError:
            logger.exception(
                f"checkpoint retention: could not remove step {step}; it is removed after the next commit"
            )


def _withdraw_manifest_unless_leased(root: Path, step: int) -> bool:
    """Delete the manifest of `step` unless a reader leased the step after the sweep. The manifest is hidden before
    the leases are read again, so a reader leasing later finds it gone (see acquire_lease)."""
    manifest = manifest_path(root, step)
    hidden = manifest.with_name(f".{manifest.name}{_PRUNING_SUFFIX}")
    os.replace(manifest, hidden)
    try:
        leased = is_leased(root, step, now=time.time())
    except BaseException:
        os.replace(hidden, manifest)  # never leave a committed step hidden, or the next commit deletes it
        raise
    if leased:
        os.replace(hidden, manifest)
        return False
    hidden.unlink()
    fsync_path(manifest.parent)  # the withdrawal must be durable before any of the step's data goes
    return True


def _recover_manifest_dir(save_dir: str) -> None:
    """Undo what a crash left in the manifest directory: put back a manifest that retention hid but had not yet
    deleted (its step is still whole, and retention decides again), and delete half-written manifests."""
    directory = Path(save_dir) / MANIFEST_DIRNAME
    leftovers = list(directory.glob(".step_*.json.*")) if directory.is_dir() else []
    for path in leftovers:
        if path.name.endswith(_PRUNING_SUFFIX):
            with contextlib.suppress(FileExistsError):  # the step was committed again after the crash
                os.link(path, manifest := path.with_name(path.name[1 : -len(_PRUNING_SUFFIX)]))
                logger.info(f"checkpoint: restored {manifest}, hidden by an interrupted prune")
        path.unlink(missing_ok=True)
    if leftovers:
        fsync_path(directory)


def remove_uncommitted_attempts(save_dir: str, *, part_roots: list[str], committed_step: int, attempt: str) -> None:
    """After committing `attempt` of `committed_step`, delete what no manifest or lease names at or below that step,
    on every part root.

    Higher steps are left alone: one run writes a --save at a time, so a newer save may be in progress there."""
    _recover_manifest_dir(save_dir)
    committed = committed_steps(save_dir)
    kept = set(committed) | leased_steps(save_dir, now=time.time())
    # an older step keeps a retried attempt when its removal failed or the driver died before it
    committed_attempts = {
        step: attempt if step == committed_step else _read_committed_attempt(save_dir, step)
        for step in committed
        if step <= committed_step
    }
    for part_root in part_roots:
        root = Path(part_root)
        if not root.is_dir():
            continue
        leftovers: list[tuple[Path, int | None]] = [
            (path, step)
            for path in root.iterdir()
            if (match := STEP_DIRNAME.fullmatch(path.name)) is not None
            and (step := int(match.group(1))) <= committed_step
            and step not in kept
        ]
        for step, kept_attempt in committed_attempts.items():
            step_dir = compute_step_dir(root, step=step)
            if kept_attempt is not None and step_dir.is_dir():
                leftovers += [(path, None) for path in step_dir.iterdir() if path.name != kept_attempt]
        for leftover, step in leftovers:
            try:
                if step is not None:
                    remove_legacy_view(root, step=step)
                logger.info(f"checkpoint: removing uncommitted {leftover}")
                if leftover.is_dir() and not leftover.is_symlink():
                    shutil.rmtree(leftover)
                else:
                    leftover.unlink()
            except OSError:
                logger.exception(f"checkpoint: could not remove {leftover}; trying again after the next commit")
    # a lease taken on a step retention was withdrawing, by a reader that then crashed
    leases_root = Path(save_dir) / LEASES_DIRNAME
    for lease_dir in leases_root.iterdir() if leases_root.is_dir() else ():
        match = STEP_DIRNAME.fullmatch(lease_dir.name)
        if match is not None and (step := int(match.group(1))) <= committed_step and step not in kept:
            try:
                shutil.rmtree(lease_dir)
            except OSError:
                logger.exception(f"checkpoint: could not remove {lease_dir}; trying again after the next commit")


def _read_committed_attempt(save_dir: str, step: int) -> str | None:
    try:
        return read_manifest(save_dir, step)["attempt"]
    except (OSError, ValueError) as error:
        logger.warning(f"checkpoint: cannot read the manifest of step {step} ({error!r}); leaving its attempts alone")
        return None
