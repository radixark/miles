"""Delete old checkpoint steps, keeping the newest few and every Nth older one."""

import logging
import pathlib
import re
import shutil
from collections.abc import Callable

from miles.utils import misc

logger = logging.getLogger(__name__)

_ITER_DIR = re.compile(r"iter_(\d{7})")


def pin_marker(root: str | pathlib.Path, step: int) -> pathlib.Path:
    """The marker that keeps `step` through every prune."""
    return pathlib.Path(root) / f"iter_{step:07d}.keep"


def select_prunable_steps(
    steps: list[int], *, saved_step: int, keep_recent: int, keep_every: int, keep: Callable[[int], bool]
) -> list[int]:
    """The steps up to `saved_step` that decay removes: all but the newest `keep_recent`, every `keep_every`th
    step and the steps `keep` names."""
    assert keep_recent >= 1, f"keep_recent must be at least 1, got {keep_recent}"
    candidates = sorted(step for step in steps if step <= saved_step)[:-keep_recent]
    return [step for step in candidates if not (misc.should_run_periodic_action(step, keep_every) or keep(step))]


def prune_checkpoints(
    save_dir: str, *, saved_step: int, keep_recent: int, keep_every: int, pin_saved: bool = False
) -> None:
    """Remove steps up to `saved_step` unless among the newest `keep_recent` or ending every `keep_every`th rollout.

    Step N is rollout N; it is kept on the same cadence `--save-interval` saves on, so every kept step was saved.

    A step is megatron's `iter_NNNNNNN` directory plus the rollout side's `rollout/N`; both go together. Steps
    above `saved_step` (left by a run resumed from an earlier `--ckpt-step`) are not touched.

    A step that cannot be removed (a symlink, an NFS busy file) is logged and kept, so housekeeping never ends a
    run whose new checkpoint is already written. `iter_NNNNNNN` goes first, so a failure keeps `rollout/N`.

    A step with a sibling `iter_NNNNNNN.keep` marker is never removed. `pin_saved` writes that marker for
    `saved_step` first (used for sentinel-triggered saves); a marker can also be created or deleted by hand.
    """
    root = pathlib.Path(save_dir)
    if pin_saved:
        pin_marker(root, saved_step).touch()
    steps = [int(m.group(1)) for p in root.iterdir() if (m := _ITER_DIR.fullmatch(p.name))]
    prunable = select_prunable_steps(
        steps,
        saved_step=saved_step,
        keep_recent=keep_recent,
        keep_every=keep_every,
        keep=lambda step: pin_marker(root, step).exists(),
    )
    for step in prunable:
        try:
            for directory in (root / f"iter_{step:07d}", root / "rollout" / str(step)):
                if directory.is_dir():
                    logger.info(f"checkpoint decay: removing {directory}")
                    shutil.rmtree(directory)
        except OSError:
            logger.exception(f"checkpoint decay: could not remove step {step}; keeping it")
