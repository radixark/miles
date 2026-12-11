"""Commit records of checkpoint steps: a step is committed once ``<save>/_manifests/step_NNNNNNNNN.json`` exists.

Each save writes a fresh attempt directory ``<part root>/step_NNNNNNNNN/<attempt>``; the manifest names the attempt
and is created at most once. Leases (``_leases/``) keep a step from retention and assume synced clocks and rename
visibility across nodes (Lustre, not NFS).
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from miles.backends.training_utils.checkpoint.tracker import CHECKPOINT_TRACKER_FILENAME
from miles.utils.file_utils import atomic_write_text, fsync_path

logger = logging.getLogger(__name__)

MANIFEST_DIRNAME = "_manifests"
LEASES_DIRNAME = "_leases"
EVALS_DIRNAME = "_evals"
ENGINE_WEIGHTS_DIRNAME = "weights"
MANIFEST_VERSION = 1
_MANIFEST_NAME = re.compile(r"step_(\d{9})\.json")
STEP_DIRNAME = re.compile(r"step_(\d{9})")


def step_name(step: int) -> str:
    assert 0 <= step < 10**9, f"step {step} does not fit the nine digits every step name has"
    return f"step_{step:09d}"


@dataclass(frozen=True)
class CommittedAttempt:
    step: int
    attempt: str
    files: dict[str, list[dict[str, Any]]]  # per part root ("save", "critic_save")


def manifest_path(save_root: str | Path, step: int) -> Path:
    return Path(save_root) / MANIFEST_DIRNAME / f"{step_name(step)}.json"


def compute_step_dir(part_root: str | Path, *, step: int) -> Path:
    return Path(part_root) / step_name(step)


def compute_attempt_subdir(*, step: int, attempt: str) -> str:
    """The attempt directory relative to each part root."""
    return f"{step_name(step)}/{attempt}"


def compute_attempt_dir(part_root: str | Path, *, step: int, attempt: str) -> Path:
    return Path(part_root) / compute_attempt_subdir(step=step, attempt=attempt)


def list_attempt_files(part_root: str | Path, *, step: int, attempt: str) -> list[dict[str, Any]]:
    attempt_dir = compute_attempt_dir(part_root, step=step, attempt=attempt)
    return [
        {"path": path.relative_to(attempt_dir).as_posix(), "size": path.stat().st_size}
        for path in sorted(attempt_dir.rglob("*"))
        if path.is_file() and not path.is_symlink()
    ]


def make_attempt_durable(part_root: str | Path, *, step: int, attempt: str) -> None:
    """fsync every file and directory of an attempt, up to the part root.

    Covers only what this node's page cache holds; a writer on another node must fsync its own files before
    reporting them saved: the DCP and Megatron .distcp writers do, Megatron's rank 0 metadata is fsynced by the
    trainer's finalize_save, and the engine weights export fsyncs each shard."""
    attempt_dir = compute_attempt_dir(part_root, step=step, attempt=attempt)
    if not attempt_dir.is_dir():
        # every part root gets a part of every step: a missing attempt is a root the driver cannot see
        raise FileNotFoundError(
            f"{attempt_dir} is missing after the trainers saved step {step}: the checkpoint service needs "
            "--save and --critic-save on storage every node, the driver included, sees"
        )
    for directory, _, names in os.walk(attempt_dir, onerror=_raise):
        for name in names:
            if not os.path.islink(path := os.path.join(directory, name)):
                fsync_path(path)
        fsync_path(directory)
    fsync_path(attempt_dir.parent)
    fsync_path(part_root)
    fsync_path(Path(part_root).parent)  # the first save creates the part root


def find_damaged_files(part_root: str | Path, *, step: int, attempt: str, files: list[dict[str, Any]]) -> list[str]:
    """The listed files that are missing or have another size than when the step was committed."""
    attempt_dir = compute_attempt_dir(part_root, step=step, attempt=attempt)
    return [
        entry["path"]
        for entry in files
        if not (path := attempt_dir / entry["path"]).is_file() or path.stat().st_size != entry["size"]
    ]


def commit_step(
    save_root: str | Path,
    *,
    step: int,
    attempt: str,
    run_uuid: str | None,
    parts: list[str],
    files: dict[str, list[dict[str, Any]]],
    model: dict[str, Any] | None = None,
) -> Path:
    """Create the manifest of ``step``; raises FileExistsError if the step was already committed. ``model`` tells an
    eval service how to start an engine from the step's engine weights; None on steps without them."""
    check_path_component(attempt)
    path = manifest_path(save_root, step)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = {
        "manifest_version": MANIFEST_VERSION,
        "step": step,
        "attempt": attempt,
        "run_uuid": run_uuid,
        "parts": parts,
        "files": files,
        "model": model,
        "created_at": time.time(),
    }
    _create_exclusively(path, json.dumps(content, indent=2, sort_keys=True).encode(), durable_up_to=Path(save_root))
    return path


def read_manifest(save_root: str | Path, step: int) -> dict[str, Any]:
    path = manifest_path(save_root, step)
    content = json.loads(path.read_text())
    if content.get("manifest_version") != MANIFEST_VERSION:
        raise ValueError(
            f"{path} has manifest version {content.get('manifest_version')}, expected {MANIFEST_VERSION}; "
            "it was written by another miles version"
        )
    if content["step"] != step:
        raise ValueError(f"{path} records step {content['step']}; was it copied or renamed?")
    check_path_component(content["attempt"])
    return content


def committed_steps(save_root: str | Path | None) -> list[int]:
    """Every committed step under ``save_root``, ascending; empty when nothing was committed."""
    if save_root is None or not (directory := Path(save_root) / MANIFEST_DIRNAME).is_dir():
        return []
    return sorted(int(m.group(1)) for p in directory.iterdir() if (m := _MANIFEST_NAME.fullmatch(p.name)))


def resolve_committed_attempt(load_root: str | Path | None, *, step: int | None) -> CommittedAttempt | None:
    """The committed attempt to resume from: the newest step, or ``step`` when given; None without manifests."""
    steps = committed_steps(load_root)
    if not steps:
        return None
    if step is None:
        step = steps[-1]
    elif step not in steps:
        # pre-manifest step: the caller loads iter_*; a symlink is the legacy view of a step retention withdrew
        if (iteration := Path(load_root) / f"iter_{step:07d}").is_dir() and not iteration.is_symlink():
            return None
        raise ValueError(f"{load_root} has no committed step {step}; its committed steps are {steps}")
    manifest = read_manifest(load_root, step)
    return CommittedAttempt(step=step, attempt=manifest["attempt"], files=manifest["files"])


def acquire_lease(save_root: str | Path, step: int, *, reader_id: str, ttl_s: float) -> float:
    """Keep ``step`` from retention for ``ttl_s`` seconds, renewing ``reader_id``'s lease; returns the expiry time.
    The caller must then check the step is still committed: retention hides a manifest before it looks for leases
    the last time, so a lease taken after that look always finds the manifest gone."""
    check_path_component(reader_id)
    expires_at = time.time() + ttl_s
    path = _lease_dir(save_root, step) / f"{reader_id}.json"
    for retry in (True, False):
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            atomic_write_text(path, json.dumps({"reader_id": reader_id, "step": step, "expires_at": expires_at}))
            return expires_at
        except FileNotFoundError:  # retention removed the directory of a step it withdrew
            if not retry:
                raise


def release_lease(save_root: str | Path, step: int, *, reader_id: str) -> None:
    check_path_component(reader_id)
    (_lease_dir(save_root, step) / f"{reader_id}.json").unlink(missing_ok=True)


def is_leased(save_root: str | Path, step: int, *, now: float) -> bool:
    return any(_read_lease_expiry(lease) > now for lease in _lease_dir(save_root, step).glob("*.json"))


def leased_steps(save_root: str | Path, *, now: float) -> frozenset[int]:
    """The steps under ``save_root`` that hold an unexpired lease. Expired leases are not deleted here: a reader may
    have just replaced one under the same name; retention removes them with their step."""
    directory = Path(save_root) / LEASES_DIRNAME
    if not directory.is_dir():
        return frozenset()
    return frozenset(
        int(match.group(1))
        for step_dir in directory.iterdir()
        if (match := STEP_DIRNAME.fullmatch(step_dir.name)) is not None
        and is_leased(save_root, int(match.group(1)), now=now)
    )


def eval_result_relpath(step: int, *, suite: str) -> str:
    """Relative to --save, and the same key under the upload prefix."""
    check_path_component(suite)
    return f"{EVALS_DIRNAME}/{step_name(step)}/{suite}.json"


def encode_eval_result(step: int, *, suite: str, result: dict[str, Any]) -> bytes:
    return json.dumps({"step": step, "suite": suite, "result": result}, indent=2, sort_keys=True).encode()


def record_eval_result(save_root: str | Path, step: int, *, suite: str, result: dict[str, Any]) -> Path:
    """Record ``suite``'s result for ``step``; raises FileExistsError if it was already recorded."""
    path = Path(save_root) / eval_result_relpath(step, suite=suite)
    path.parent.mkdir(parents=True, exist_ok=True)
    _create_exclusively(path, encode_eval_result(step, suite=suite, result=result), durable_up_to=Path(save_root))
    return path


def check_path_component(name: str) -> None:
    if not name or Path(name).name != name or name.startswith("."):
        raise ValueError(f"{name!r} must be a single file name: it becomes part of a checkpoint path")


def _lease_dir(save_root: str | Path, step: int) -> Path:
    return Path(save_root) / LEASES_DIRNAME / step_name(step)


def _read_lease_expiry(lease: Path) -> float:
    try:
        expiry = float(json.loads(lease.read_text())["expires_at"])
    except FileNotFoundError:
        return 0.0  # released meanwhile
    except (OSError, ValueError, KeyError, TypeError):
        pass
    else:
        if not math.isnan(expiry):
            return expiry
    logger.warning(f"checkpoint: unreadable lease {lease} keeps its step until it is fixed or removed")
    return math.inf


def publish_legacy_view(part_root: str | Path, *, step: int, attempt: str, with_rollout: bool) -> None:
    """Point the pre-attempt layout of ``part_root`` at a committed attempt: iteration and rollout symlinks first,
    the tracker last, so a reader that follows the tracker always finds its iteration."""
    root = Path(part_root)
    attempt_dir = compute_attempt_dir(root, step=step, attempt=attempt)
    links = [(root / iteration.name, iteration) for iteration in attempt_dir.glob("iter_*")]
    if with_rollout and (rollout := attempt_dir / "rollout" / str(step)).is_dir():
        links.append((root / "rollout" / str(step), rollout))
    for link, target in links:
        _replace_symlink(link, target=target)
    tracker = attempt_dir / CHECKPOINT_TRACKER_FILENAME
    if tracker.is_file():
        atomic_write_text(root / CHECKPOINT_TRACKER_FILENAME, tracker.read_text())


def remove_legacy_view(part_root: str | Path, *, step: int) -> None:
    """Remove the symlinks of the legacy view that point into ``step``; real directories are never touched."""
    root = Path(part_root)
    step_dir = compute_step_dir(root, step=step).resolve()
    for link in [*root.glob("iter_*"), root / "rollout" / str(step)]:
        if link.is_symlink() and step_dir in link.resolve().parents:
            link.unlink()


def _replace_symlink(link: Path, *, target: Path) -> None:
    if link.exists() and not link.is_symlink():
        raise FileExistsError(f"{link} is not a symlink; the legacy view only replaces its own symlinks")
    link.parent.mkdir(parents=True, exist_ok=True)
    temporary = link.with_name(f".{link.name}.tmp")
    temporary.unlink(missing_ok=True)
    temporary.symlink_to(os.path.relpath(target, link.parent))
    os.replace(temporary, link)


def _create_exclusively(path: Path, data: bytes, *, durable_up_to: Path) -> None:
    # link() fails if the name exists: the file appears whole and at most once
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(handle, "wb") as file:
            file.write(data)
            os.fchmod(file.fileno(), 0o644)
            file.flush()
            os.fsync(file.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            # NFSv3 retransmits a LINK that already succeeded and reports EEXIST
            if os.stat(temporary).st_ino != os.stat(path).st_ino:
                raise
    finally:
        Path(temporary).unlink(missing_ok=True)
    # up to the save root: mkdir may have just created the directories in between
    for directory in [path.parent, *path.parent.parents]:
        fsync_path(directory)
        if directory == durable_up_to:
            break


def _raise(error: OSError) -> None:
    raise error
