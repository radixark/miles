"""Resume from a remote --load: download one committed step, verified, into --load-download-dir."""

from __future__ import annotations

import itertools
import json
import logging
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from miles.utils.checkpoint_service.manifest import step_name
from miles.utils.checkpoint_service.upload.object_store import (
    ObjectStore,
    is_remote_uri,
    open_object_store,
    split_uri,
    validate_download_range_concurrency,
)
from miles.utils.checkpoint_service.upload.remote_layout import (
    find_unverified_objects,
    forget_remote_step,
    list_remote_steps,
    read_remote_manifest,
    tombstone_unless_leased,
)
from miles.utils.checkpoint_service.upload.retry import Retrier

logger = logging.getLogger(__name__)

_REMOTE_MANIFEST_FILENAME = "remote_manifest.json"
_DOWNLOAD_CONCURRENCY = 8
_DOWNLOAD_ATTEMPTS = 2  # the remote object was verified before the download, so a mismatch is usually in transit
_S3_ACCELERATE_ENV = "MILES_CHECKPOINT_DOWNLOAD_S3_ACCELERATE"
_TRUTHY_ENV_VALUES = frozenset({"1", "true", "yes", "on"})
_FALSY_ENV_VALUES = frozenset({"", "0", "false", "no", "off"})


def _s3_download_accelerate_enabled() -> bool:
    raw = os.environ.get(_S3_ACCELERATE_ENV)
    if raw is None:
        return False
    normalized = raw.strip().lower()
    if normalized in _TRUTHY_ENV_VALUES:
        return True
    if normalized in _FALSY_ENV_VALUES:
        return False
    raise ValueError(f"Invalid {_S3_ACCELERATE_ENV}={raw!r}; expected one of 1/true/yes/on or 0/false/no/off.")


class StepVerificationError(Exception):
    pass


def resolve_remote_load(args) -> None:
    """Replace a remote --load with the local copy of its newest committed step, or the one --ckpt-step names.

    The step lands in ``<--load-download-dir>/step_NNNNNNNNN/<part root label>``; --load (and --critic-load, when
    the step has a critic part) then name plain checkpoint roots."""
    if not is_remote_uri(args.load):
        if args.load_download_dir is not None:
            raise ValueError("--load-download-dir is only used with a remote --load (s3:// or gs://).")
        if args.load_download_range_concurrency is not None:
            raise ValueError("--load-download-range-concurrency is only used with an s3:// --load.")
        return
    if args.load_download_dir is None:
        raise ValueError(f"--load {args.load} is remote: set --load-download-dir to a directory to download it into.")
    if args.load_download_range_concurrency is not None:
        validate_download_range_concurrency(
            args.load_download_range_concurrency, uri=args.load, name="--load-download-range-concurrency"
        )
    if args.critic_load is not None:
        raise ValueError("With a remote --load, the critic is restored from the same step; do not set --critic-load.")
    for flag, save_root in (("--save", args.save), ("--critic-save", args.critic_save)):
        if save_root is not None and Path(args.load_download_dir).resolve().is_relative_to(Path(save_root).resolve()):
            raise ValueError(
                f"--load-download-dir {args.load_download_dir} is inside {flag} {save_root}: the first commit "
                f"removes its step directories, which have no manifest there. Download outside {flag}."
            )
    s3_use_accelerate = split_uri(args.load)[0] == "s3" and _s3_download_accelerate_enabled()
    store = open_object_store(
        args.load,
        retrier=Retrier(),
        download_range_concurrency=args.load_download_range_concurrency,
        s3_use_accelerate=s3_use_accelerate,
    )
    # only Megatron registers --ckpt-step
    requested_step = vars(args).get("ckpt_step")
    uploads_back = args.save_upload_uri is not None and args.save_upload_uri.rstrip("/") == args.load.rstrip("/")
    if uploads_back and requested_step is not None:
        _refuse_saving_newer_steps_again(store, uri=args.load, step=requested_step)  # before a long download
    step, step_dir, rejected = download_committed_step(
        store, download_dir=Path(args.load_download_dir), step=requested_step
    )
    if uploads_back:
        _prepare_to_upload_after(store, uri=args.load, step=step, rejected=rejected)
    files_by_label = json.loads((step_dir / _REMOTE_MANIFEST_FILENAME).read_text())["files"]
    logger.info(f"Resuming from {args.load}: downloaded into {step_dir}")
    args.load = str(step_dir / "save")
    if "critic_save" in files_by_label:
        args.critic_load = str(step_dir / "critic_save")


def _prepare_to_upload_after(store: ObjectStore, *, uri: str, step: int, rejected: list[int]) -> None:
    """Resuming ``step`` into the URI it came from: the run saves every newer step again, so each must be gone
    remotely or the run stops now. A step that failed verification is deleted when its remote objects are damaged
    and no reader leases it; one that is intact remotely, or leased, stops the run, since a tombstone would refuse
    the run's own upload of that step number."""
    _refuse_saving_newer_steps_again(store, uri=uri, step=step, deletable=rejected)
    for bad in rejected:
        if not find_unverified_objects(store, read_remote_manifest(store, bad)):
            raise ValueError(
                f"step {bad} of {uri} failed verification after downloading, but its remote copy is intact; resume "
                "again to download it again"
            )
        if not tombstone_unless_leased(store, bad):
            raise ValueError(
                f"step {bad} of {uri} is damaged remotely but a reader leases it, so it cannot be deleted for this "
                "run to save again. Upload to a new --save-upload-uri."
            )
        forget_remote_step(store, bad)


def _refuse_saving_newer_steps_again(store: ObjectStore, *, uri: str, step: int, deletable: list[int] = ()) -> None:
    """The uploader refuses a run whose steps the URI already holds, committed or tombstoned."""
    remote = list_remote_steps(store)
    held = remote.manifests | remote.tombstones
    if newer := sorted(other for other in held if other > step and other not in deletable):
        raise ValueError(
            f"Resuming step {step} from {uri} and uploading back to it would save its newer steps {newer} "
            "(committed or pruned) again. Upload to a new --save-upload-uri."
        )


def download_committed_step(
    store: ObjectStore, *, download_dir: Path, step: int | None
) -> tuple[int, Path, list[int]]:
    """Download ``step``, or the newest committed step; when the newest fails verification, the one before it.
    Returns the step, its directory and the steps that failed verification."""
    committed = list_remote_steps(store).committed
    if step is not None and step not in committed:
        raise ValueError(f"the remote has no committed step {step}; its committed steps are {committed}")
    candidates = [step] if step is not None else committed[::-1][:2]
    if not candidates:
        raise ValueError("the remote has no committed checkpoint step")
    rejected = []
    for candidate, fallback in itertools.pairwise(candidates):
        try:
            return candidate, _download_step(store, step=candidate, download_dir=download_dir), rejected
        except StepVerificationError as error:
            rejected.append(candidate)
            logger.error(
                f"remote step {candidate} fails verification ({error}); RESUMING FROM THE EARLIER STEP {fallback}"
            )
    try:
        return candidates[-1], _download_step(store, step=candidates[-1], download_dir=download_dir), rejected
    except StepVerificationError as error:
        raise ValueError(f"remote step {candidates[-1]} fails verification: {error}") from error


def _download_step(store: ObjectStore, *, step: int, download_dir: Path) -> Path:
    final = download_dir / step_name(step)
    manifest = read_remote_manifest(store, step)
    if _is_complete_download(store, final, manifest):
        return final
    if unverified := find_unverified_objects(store, manifest):
        raise StepVerificationError(f"{len(unverified)} objects are missing or differ, e.g. {unverified[:3]}")
    partial = download_dir / f"{step_name(step)}.partial"
    shutil.rmtree(partial, ignore_errors=True)
    entries = [(label, entry) for label, files in manifest["files"].items() for entry in files]
    with ThreadPoolExecutor(max_workers=_DOWNLOAD_CONCURRENCY) as pool:
        futures = [
            pool.submit(_download_file, store, partial / label / entry["path"], entry) for label, entry in entries
        ]
        try:
            for future in futures:
                future.result()
        except BaseException:
            pool.shutdown(cancel_futures=True)  # a bad file fails the step now, not after every download
            raise
    (partial / _REMOTE_MANIFEST_FILENAME).write_text(json.dumps(manifest, sort_keys=True))
    shutil.rmtree(final, ignore_errors=True)
    partial.rename(final)
    return final


def _download_file(store: ObjectStore, path: Path, entry: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(_DOWNLOAD_ATTEMPTS):
        store.download_file(entry["key"], path)
        if path.stat().st_size == entry["size"] and store.file_checksum(path) == entry["checksum"]:
            return
        logger.warning(
            f"{entry['key']} downloaded with another size or checksum than its manifest (try {attempt + 1})"
        )
    raise StepVerificationError(f"{entry['key']} downloaded with another size or checksum than its manifest")


def _is_complete_download(store: ObjectStore, final: Path, manifest: dict[str, Any]) -> bool:
    """An earlier download of the same step finished (the rename is its commit) and every file still matches its
    size and checksum: a local copy can be damaged after it was verified."""
    try:
        if json.loads((final / _REMOTE_MANIFEST_FILENAME).read_text()) != manifest:
            return False
    except (FileNotFoundError, ValueError):
        return False  # never finished, or emptied by a power loss after the rename
    return all(
        (path := final / label / entry["path"]).is_file()
        and path.stat().st_size == entry["size"]
        and store.file_checksum(path) == entry["checksum"]
        for label, files in manifest["files"].items()
        for entry in files
    )
