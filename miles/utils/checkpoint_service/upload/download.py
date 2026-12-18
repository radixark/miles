"""Download one verified model or adapter checkpoint into --load-download-dir."""

from __future__ import annotations

import fcntl
import hashlib
import itertools
import json
import logging
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from miles.utils.checkpoint_service.adapter import (
    is_adapter_checkpoint,
    local_base_paths,
    resolve_rl_adapter,
    validate_adapter_critic,
)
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


class StepVerificationError(Exception):
    pass


def resolve_remote_load(args, *, adapter_uri: str | None = None) -> None:
    """Download one verified step, preserving the frozen base's --load when resuming an adapter."""
    uri = adapter_uri or args.load
    source = "--lora-adapter-path" if adapter_uri else "--load"
    if not is_remote_uri(uri):
        if args.load_download_dir is not None:
            raise ValueError(
                "--load-download-dir is only used with a remote --load or --lora-adapter-path (s3:// or gs://)."
            )
        if args.load_download_range_concurrency is not None:
            raise ValueError(
                "--load-download-range-concurrency is only used with an s3:// --load or --lora-adapter-path."
            )
        return
    if args.load_download_dir is None:
        raise ValueError(f"{source} {uri} is remote: set --load-download-dir to a directory to download it into.")
    if args.load_download_range_concurrency is not None:
        validate_download_range_concurrency(
            args.load_download_range_concurrency, uri=uri, name="--load-download-range-concurrency"
        )
    # A local adapter may have already selected the critic before this base download.
    base_only = vars(args).get("resolved_adapter_step") is not None
    if not base_only and args.critic_load is not None:
        raise ValueError(
            f"With a remote {source}, the critic is restored from the same step; do not set --critic-load."
        )
    download_dir = Path(args.load_download_dir)
    if adapter_uri:
        # A previously downloaded base can have the same step number as the adapter.
        download_dir = download_dir / "adapters"
        cache = download_dir.resolve()
        for flag, local in local_base_paths(args):
            if cache.is_relative_to(local) or local.is_relative_to(cache):
                raise ValueError(
                    f"Adapter download directory {cache} overlaps {flag} {local}. Use a separate --load-download-dir."
                )
    for flag, save_root in (("--save", args.save), ("--critic-save", args.critic_save)):
        if save_root is not None and download_dir.resolve().is_relative_to(Path(save_root).resolve()):
            raise ValueError(
                f"--load-download-dir {args.load_download_dir} is inside {flag} {save_root}: the first commit "
                f"removes its step directories, which have no manifest there. Download outside {flag}."
            )
    store = open_object_store(uri, retrier=Retrier(), download_range_concurrency=args.load_download_range_concurrency)
    # only Megatron registers --ckpt-step
    requested_step = vars(args).get("ckpt_step")
    uploads_back = args.save_upload_uri is not None and split_uri(args.save_upload_uri) == split_uri(uri)
    if uploads_back and requested_step is not None:
        _refuse_saving_newer_steps_again(store, uri=uri, step=requested_step)  # before a long download
    step, step_dir, rejected = download_committed_step(
        store, download_dir=download_dir, step=requested_step, isolate_manifest=adapter_uri is not None
    )
    files_by_label = json.loads((step_dir / _REMOTE_MANIFEST_FILENAME).read_text())["files"]
    root = step_dir / "save"
    if adapter_uri:
        adapter = resolve_rl_adapter(root, step, files_by_label["save"], downloaded=True)
        validate_adapter_critic(step, files_by_label, advantage_estimator=args.advantage_estimator)
    elif is_adapter_checkpoint(root, step, files_by_label["save"]):
        raise ValueError(
            f"Step {step} of {uri} is a LoRA checkpoint. Pass it as --lora-adapter-path instead of --load."
        )
    if uploads_back:
        _prepare_to_upload_after(store, uri=uri, step=step, rejected=rejected)
    logger.info(f"Resuming from {uri}: downloaded into {step_dir}")
    if adapter_uri:
        args.lora_adapter_path = str(adapter)
        args.resolved_adapter_step = step
        args.ckpt_step = None
    else:
        args.load = str(root)
    if not base_only and "critic_save" in files_by_label:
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
    store: ObjectStore, *, download_dir: Path, step: int | None, isolate_manifest: bool = False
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
            return (
                candidate,
                _download_step(store, step=candidate, download_dir=download_dir, isolate_manifest=isolate_manifest),
                rejected,
            )
        except StepVerificationError as error:
            rejected.append(candidate)
            logger.error(
                f"remote step {candidate} fails verification ({error}); RESUMING FROM THE EARLIER STEP {fallback}"
            )
    try:
        return (
            candidates[-1],
            _download_step(store, step=candidates[-1], download_dir=download_dir, isolate_manifest=isolate_manifest),
            rejected,
        )
    except StepVerificationError as error:
        raise ValueError(f"remote step {candidates[-1]} fails verification: {error}") from error


def _download_step(store: ObjectStore, *, step: int, download_dir: Path, isolate_manifest: bool) -> Path:
    manifest = read_remote_manifest(store, step)
    if isolate_manifest:
        # Trainers reopen the selected adapter later. A different run at the same step must not replace it.
        download_dir /= hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    final = download_dir / step_name(step)
    if _is_complete_download(store, final, manifest):
        return final
    if unverified := find_unverified_objects(store, manifest):
        raise StepVerificationError(f"{len(unverified)} objects are missing or differ, e.g. {unverified[:3]}")
    download_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=download_dir, prefix=f"{final.name}.partial-") as staging:
        partial = Path(staging) / "checkpoint"
        _download_files(store, manifest, partial)
        # Another driver may have published this manifest while we were downloading it.
        with (download_dir / ".publish.lock").open("a") if isolate_manifest else nullcontext() as lock:
            if lock is not None:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if _is_complete_download(store, final, manifest):
                    return final
            if final.exists():
                if not _can_replace_download(store, final, manifest):
                    raise ValueError(f"Refusing to replace {final}: it is not a checkpoint download.")
                shutil.rmtree(final)
            partial.rename(final)
    return final


def _can_replace_download(store: ObjectStore, final: Path, incoming: dict) -> bool:
    """Only remove a previous download if its inventory accounts for everything in the directory."""
    record = final / _REMOTE_MANIFEST_FILENAME
    if final.is_symlink() or record.is_symlink() or not record.is_file():
        return False
    try:
        saved = record.read_bytes()
        manifest = json.loads(saved) if saved else incoming
        if manifest["step"] != incoming["step"] or not manifest["files"]["save"]:
            return False
        # A marker emptied by power loss is recoverable only if the files still match the incoming step.
        if not saved and not _files_match(store, final, incoming):
            return False
        owned = {record}
        for label, entries in manifest["files"].items():
            for entry in entries:
                path = final / label / entry["path"]
                owned.add(path)
                owned.update(path.parents)
    except (ValueError, KeyError, TypeError, AttributeError):
        return False
    return all(path in owned and not path.is_symlink() for path in final.rglob("*"))


def _download_files(store: ObjectStore, manifest: dict, partial: Path) -> None:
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
    return _files_match(store, final, manifest)


def _files_match(store: ObjectStore, final: Path, manifest: dict[str, Any]) -> bool:
    return all(
        (path := final / label / entry["path"]).is_file()
        and path.stat().st_size == entry["size"]
        and store.file_checksum(path) == entry["checksum"]
        for label, files in manifest["files"].items()
        for entry in files
    )
