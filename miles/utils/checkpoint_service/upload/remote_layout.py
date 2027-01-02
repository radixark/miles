"""The remote copy of committed checkpoint steps, under the upload URI's prefix.

    data/step_NNNNNNNNN/<attempt>/<2 hex of sha1(relpath)>/<part root label>/<relpath>
    _manifests/step_NNNNNNNNN.json     # the remote commit record, written last and created at most once
    _manifests/step_NNNNNNNNN.pruned   # tombstone: the step is being or was deleted; never committed again
                                       # (forget_remote_step deletes it last, freeing the step number)
    _leases/step_NNNNNNNNN/<reader_id>.json  # a reader's lease, as under --save: remote retention keeps the step
    _pins/step_NNNNNNNNN               # a pinned step, written before its manifest: remote retention keeps it
    _evals/step_NNNNNNNNN/<suite>.json       # an eval result, as under --save, created at most once

The hash shard spreads one step's objects over key prefixes (S3 scales per prefix); step and attempt come first so
either is deleted by prefix, orphans included. A step is trusted only with a manifest, no tombstone, and matching
objects.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from miles.utils.checkpoint_decay import select_prunable_steps
from miles.utils.checkpoint_service.manifest import (
    EVALS_DIRNAME,
    check_path_component,
    encode_eval_result,
    eval_result_relpath,
    step_name,
)
from miles.utils.checkpoint_service.upload.object_store import ObjectStore
from miles.utils.checkpoint_service.upload.retry import ConflictingWriterError, StoreError

logger = logging.getLogger(__name__)

MANIFESTS_PREFIX = "_manifests/"
LEASES_PREFIX = "_leases/"
PINS_PREFIX = "_pins/"
EVALS_PREFIX = f"{EVALS_DIRNAME}/"
_MANIFEST_KEY = re.compile(r"_manifests/step_(\d{9})\.(json|pruned)")
_LEASE_KEY = re.compile(r"_leases/step_(\d{9})/[^/]+\.json")
_PIN_KEY = re.compile(r"_pins/step_(\d{9})")


def data_key(*, step: int, attempt: str, label: str, relpath: str) -> str:
    shard = hashlib.sha1(relpath.encode()).hexdigest()[:2]
    return f"{data_prefix(step=step, attempt=attempt)}{shard}/{label}/{relpath}"


def data_prefix(*, step: int, attempt: str | None = None) -> str:
    return f"data/{step_name(step)}/" + ("" if attempt is None else f"{attempt}/")


def delete_prefix(store: ObjectStore, prefix: str) -> None:
    store.delete_many(store.list(prefix))


def manifest_key(step: int) -> str:
    return f"{MANIFESTS_PREFIX}{step_name(step)}.json"


def tombstone_key(step: int) -> str:
    return f"{MANIFESTS_PREFIX}{step_name(step)}.pruned"


def pin_key(step: int) -> str:
    return f"{PINS_PREFIX}{step_name(step)}"


def remote_pinned_steps(store: ObjectStore) -> frozenset[int]:
    return frozenset(int(match.group(1)) for key in store.list(PINS_PREFIX) if (match := _PIN_KEY.fullmatch(key)))


def encode_remote_manifest(
    local_manifest: dict[str, Any], *, objects: dict[str, list[dict[str, Any]]], checksum_algorithm: str
) -> bytes:
    """Deterministic bytes, so a retried commit can tell its own earlier write from another writer's."""
    content = {**local_manifest, "files": objects, "checksum_algorithm": checksum_algorithm}
    return json.dumps(content, indent=2, sort_keys=True).encode()


def commit_remote_manifest(store: ObjectStore, *, step: int, body: bytes) -> None:
    if store.put_if_absent(manifest_key(step), body):
        return
    # exists: identical bytes mean our earlier attempt landed
    if store.get(manifest_key(step)) != body:
        raise ConflictingWriterError(
            f"remote manifest of step {step} already exists with other content: another run uploads to the same "
            "prefix. Give each run its own --save-upload-uri."
        )


def read_remote_manifest(store: ObjectStore, step: int) -> dict[str, Any]:
    return json.loads(store.get(manifest_key(step)))


@dataclass(frozen=True)
class RemoteSteps:
    manifests: frozenset[int]
    tombstones: frozenset[int]

    @property
    def committed(self) -> list[int]:
        return sorted(self.manifests - self.tombstones)


def list_remote_steps(store: ObjectStore) -> RemoteSteps:
    manifests, tombstones = set(), set()
    for key in store.list(MANIFESTS_PREFIX):
        if (match := _MANIFEST_KEY.fullmatch(key)) is not None:
            (manifests if match.group(2) == "json" else tombstones).add(int(match.group(1)))
    return RemoteSteps(manifests=frozenset(manifests), tombstones=frozenset(tombstones))


def find_unverified_objects(store: ObjectStore, manifest: dict[str, Any]) -> list[str]:
    """The manifest's objects that are missing or whose size or checksum differ from the manifest."""
    unverified = []
    for entries in manifest["files"].values():
        for entry in entries:
            info = store.head(entry["key"])
            if info is None or (info.size, info.checksum) != (entry["size"], entry["checksum"]):
                unverified.append(entry["key"])
    return unverified


def lease_key(step: int, *, reader_id: str) -> str:
    check_path_component(reader_id)
    return f"{lease_prefix(step)}{reader_id}.json"


def lease_prefix(step: int) -> str:
    return f"{LEASES_PREFIX}{step_name(step)}/"


def acquire_remote_lease(store: ObjectStore, step: int, *, reader_id: str, ttl_s: float) -> float:
    """The remote acquire_lease: keep ``step`` from remote retention for ``ttl_s`` seconds; returns the expiry."""
    expires_at = time.time() + ttl_s
    body = json.dumps({"reader_id": reader_id, "step": step, "expires_at": expires_at}).encode()
    store.put(lease_key(step, reader_id=reader_id), body)
    return expires_at


def release_remote_lease(store: ObjectStore, step: int, *, reader_id: str) -> None:
    store.delete_many([lease_key(step, reader_id=reader_id)])


def remote_leased_steps(store: ObjectStore, *, now: float, prefix: str = LEASES_PREFIX) -> frozenset[int]:
    """The steps under ``prefix`` that hold an unexpired lease. Expired leases are not deleted here: a reader may
    have just renewed one under the same key; they are deleted with their step (the local leased_steps rule)."""
    return frozenset(
        int(match.group(1))
        for key in store.list(prefix)
        if (match := _LEASE_KEY.fullmatch(key)) is not None and _remote_lease_expiry(store, key) > now
    )


def record_remote_eval_result(store: ObjectStore, step: int, *, suite: str, result: dict[str, Any]) -> None:
    """The remote record_eval_result; raises FileExistsError if the result was already recorded."""
    key = eval_result_relpath(step, suite=suite)
    if not store.put_if_absent(key, encode_eval_result(step, suite=suite, result=result)):
        raise FileExistsError(f"the remote eval result {key} was already recorded")


def prune_remote_steps(
    store: ObjectStore, *, saved_step: int, keep_recent: int, keep_every: int, pinned_locally: Callable[[int], bool]
) -> None:
    """Mirror local decay on the remote: tombstone, delete the objects, then the manifest. The newest committed
    remote step, pinned steps and leased steps are never deleted; a deleted step's leases go with it. A step whose
    deletion failed keeps its tombstone and is finished next time."""
    remote = list_remote_steps(store)
    committed = remote.committed
    unfinished = sorted(remote.manifests & remote.tombstones)
    pinned = set(remote_pinned_steps(store))
    for step in committed:
        # pinned after its upload
        if step not in pinned and pinned_locally(step):
            store.put_if_absent(pin_key(step), b"")
            pinned.add(step)
    leased = remote_leased_steps(store, now=time.time())
    prunable = select_prunable_steps(
        committed,
        saved_step=saved_step,
        keep_recent=keep_recent,
        keep_every=keep_every,
        keep=lambda step: step == committed[-1] or step in pinned or step in leased,
    )
    for step in [*unfinished, *prunable]:
        try:
            if step in unfinished and step in leased:
                continue  # a tombstone that could not be taken back still never deletes a leased step
            if step in prunable and not tombstone_unless_leased(store, step):
                logger.info(f"checkpoint upload: keeping remote step {step}; a reader leased it meanwhile")
                continue
            _delete_remote_step(store, step)
        except StoreError:
            logger.exception(f"checkpoint upload: could not delete remote step {step}; retrying after the next upload")


def tombstone_unless_leased(store: ObjectStore, step: int) -> bool:
    """Tombstone ``step`` unless a reader leased it after the sweep; the tombstone goes first, so a reader leasing
    later finds it and gives the step up."""
    store.put_if_absent(tombstone_key(step), b"")
    try:
        leased = remote_leased_steps(store, now=time.time(), prefix=lease_prefix(step))
    except BaseException:
        store.delete_many([tombstone_key(step)])  # an unchecked tombstone would delete a step a reader may hold
        raise
    if leased:
        store.delete_many([tombstone_key(step)])
        return False
    return True


def _remote_lease_expiry(store: ObjectStore, key: str) -> float:
    try:
        expiry = float(json.loads(store.get(key))["expires_at"])
    except StoreError:
        if store.head(key) is None:
            return 0.0  # released meanwhile
        raise
    except (ValueError, KeyError, TypeError):
        pass
    else:
        if not math.isnan(expiry):
            return expiry
    logger.warning(f"checkpoint upload: unreadable remote lease {key} keeps its step until it is removed")
    return math.inf


def _delete_remote_step(store: ObjectStore, step: int) -> None:
    logger.info(f"checkpoint upload: deleting remote step {step}")
    store.put_if_absent(tombstone_key(step), b"")
    delete_prefix(store, data_prefix(step=step))
    delete_prefix(store, lease_prefix(step))  # expired by now: the step was checked unleased after its tombstone
    store.delete_many([pin_key(step), manifest_key(step)])


def forget_remote_step(store: ObjectStore, step: int) -> None:
    """Free a tombstoned, unleased step number only if no eval results would carry over to the next upload."""
    try:
        if store.list(f"{EVALS_PREFIX}{step_name(step)}/"):
            raise ValueError(
                f"Cannot reuse remote step {step} because its eval results would carry over to the new checkpoint. "
                "Upload to a new --save-upload-uri."
            )
    except BaseException:
        store.delete_many([tombstone_key(step)])
        raise
    _delete_remote_step(store, step)
    store.delete_many([tombstone_key(step)])
