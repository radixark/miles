from __future__ import annotations

import os
from pathlib import Path


def latest_torchtitan_step_dir(load_root: str | Path | None, dump_subdir: str = "actor") -> str | None:
    """Return the newest completed torchtitan DCP ``step-N`` directory under ``load_root``, or None.

    DCP writes ``.metadata`` last, so step directories without it are half-written and ignored.
    """
    if load_root is None:
        return None
    folder = os.path.join(os.fspath(load_root), "torchtitan", dump_subdir, "checkpoint")
    if not os.path.isdir(folder):
        return None
    steps = [
        int(suffix)
        for name in os.listdir(folder)
        if name.startswith("step-")
        and (suffix := name.removeprefix("step-")).isascii()
        and suffix.isdigit()
        and os.path.isfile(os.path.join(folder, name, ".metadata"))
    ]
    return os.path.join(folder, f"step-{max(steps)}") if steps else None
