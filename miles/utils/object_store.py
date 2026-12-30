from __future__ import annotations

import base64
import json
import logging
import os
from abc import ABC, abstractmethod
from argparse import Namespace
from collections.abc import Callable
from dataclasses import dataclass
from types import TracebackType
from typing import Annotated, Any, Literal

import ray

try:  # ray 2.59 removed the API that force-frees an object pinned by a serialized reference
    from ray._private.internal_api import free as _ray_free
except ImportError:
    _ray_free = None
from pydantic import AfterValidator, ConfigDict, Field, PlainSerializer

from miles.utils.object_store_config import MOONCAKE_HANDSHAKE_DEFAULTS
from miles.utils.object_store_config import ObjectStoreBackend as ObjectStoreBackend
from miles.utils.object_store_config import (
    apply_mooncake_handshake_defaults,
    compute_mooncake_store_config,
    retry_on_mooncake_bind_conflict,
)
from miles.utils.pydantic_utils import StrictBaseModel
from miles.utils.retry_utils import retry_until_deadline_sync
from miles.utils.workers.types import WorkerCommBackend

logger = logging.getLogger(__name__)

_MOONCAKE_HANDSHAKE_DEFAULTS = MOONCAKE_HANDSHAKE_DEFAULTS
_apply_mooncake_handshake_defaults = apply_mooncake_handshake_defaults

_MOONCAKE_AVAILABLE: bool | None = None
_MOONCAKE_IMPORT_ERROR: ImportError | None = None
MooncakeDistributedStore: Any = None
ReplicateConfig: Any = None
FieldSchema: Any = None
MooncakeBundleTransfer: Any = None
export_ref: Any = None
import_ref: Any = None


def _ensure_mooncake_imported() -> None:
    """Apply handshake defaults right before loading Mooncake, without polluting non-Mooncake processes."""
    global _MOONCAKE_AVAILABLE, _MOONCAKE_IMPORT_ERROR
    global MooncakeDistributedStore, ReplicateConfig, FieldSchema, MooncakeBundleTransfer, export_ref, import_ref

    _apply_mooncake_handshake_defaults()
    if _MOONCAKE_AVAILABLE is not None:
        return
    try:
        from mooncake.store import MooncakeDistributedStore as _Store
        from mooncake.store import ReplicateConfig as _ReplicateConfig
        from mooncake.structured_object_store import FieldSchema as _FieldSchema
        from mooncake.structured_object_store import MooncakeBundleTransfer as _BundleTransfer
        from mooncake.structured_object_store import export_ref as _export_ref
        from mooncake.structured_object_store import import_ref as _import_ref

        if MooncakeDistributedStore is None:
            MooncakeDistributedStore = _Store
        if ReplicateConfig is None:
            ReplicateConfig = _ReplicateConfig
        if FieldSchema is None:
            FieldSchema = _FieldSchema
        if MooncakeBundleTransfer is None:
            MooncakeBundleTransfer = _BundleTransfer
        if export_ref is None:
            export_ref = _export_ref
        if import_ref is None:
            import_ref = _import_ref
        _MOONCAKE_AVAILABLE = True
    except ImportError as exc:
        _MOONCAKE_AVAILABLE = False
        _MOONCAKE_IMPORT_ERROR = exc


# ============================== types ==============================


class _BaseStoreObjectRef(StrictBaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, arbitrary_types_allowed=True)


@dataclass(frozen=True)
class ValueSpec:
    codec: str
    dtype: str | None = None


class ObjectStoreGetResult:
    def __init__(self, value: Any, release_fn: Callable[[Any], None]) -> None:
        self._value = value
        self._release_fn = release_fn

    @property
    def value(self) -> Any:
        return self._value

    def __enter__(self) -> Any:
        return self._value

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self._release_fn(self._value)


# ============================ singleton ============================

_INSTANCE: BaseObjectStore | None = None


def init_instance(args: Namespace, *, contribute_segment: bool | None = None) -> BaseObjectStore:
    global _INSTANCE
    assert _INSTANCE is None, "object store instance is already initialized"
    _INSTANCE = _create_instance(args, contribute_segment=contribute_segment)
    return _INSTANCE


def get_instance() -> BaseObjectStore:
    assert _INSTANCE is not None, "object store instance is not initialized; call init_instance first"
    return _INSTANCE


def _create_instance(args: Namespace, *, contribute_segment: bool | None) -> BaseObjectStore:
    backend = ObjectStoreBackend(args.object_store_backend)
    if backend == ObjectStoreBackend.MOONCAKE:
        if contribute_segment is None:
            contribute_segment = _default_contribute_segment()
        return MooncakeObjectStore(args, contribute_segment=contribute_segment)
    return RayObjectStore(frees_objects=WorkerCommBackend(args.worker_comm_backend) == WorkerCommBackend.RPC)


def _default_contribute_segment() -> bool:
    local_rank = os.getenv("LOCAL_RANK")
    return local_rank is None or int(local_rank) == 0


# ============================ base class ===========================


class BaseObjectStore(ABC):
    @abstractmethod
    def put(self, value: Any, value_spec: dict[str, ValueSpec] | None = None) -> StoreObjectRef:
        raise NotImplementedError

    @abstractmethod
    def get(self, ref: StoreObjectRef) -> ObjectStoreGetResult:
        raise NotImplementedError

    @abstractmethod
    def remove(self, ref: StoreObjectRef) -> None:
        raise NotImplementedError


# ============================ ray backend ==========================


def _decode_ray_object_ref(payload: str) -> ray.ObjectRef:
    return ray.cloudpickle.loads(base64.b64decode(payload))


def _encode_ray_object_ref(payload: ray.ObjectRef) -> str:
    return base64.b64encode(ray.cloudpickle.dumps(payload)).decode()


class _RayStoreObjectRef(_BaseStoreObjectRef):
    backend: Literal[ObjectStoreBackend.RAY.value] = ObjectStoreBackend.RAY.value

    payload: Annotated[
        ray.ObjectRef | Annotated[str, AfterValidator(_decode_ray_object_ref)],
        PlainSerializer(_encode_ray_object_ref, return_type=str),
    ]


class RayObjectStore(BaseObjectStore):
    def __init__(self, *, frees_objects: bool) -> None:
        self._frees_objects = frees_objects

    def put(self, value: Any, value_spec: dict[str, ValueSpec] | None = None) -> StoreObjectRef:
        return _RayStoreObjectRef(payload=ray.put(value))

    def get(self, ref: StoreObjectRef) -> ObjectStoreGetResult:
        return ObjectStoreGetResult(value=ray.get(ref.payload), release_fn=_release_noop)

    def remove(self, ref: StoreObjectRef) -> None:
        if not self._frees_objects:
            return
        if _ray_free is None:
            raise RuntimeError(
                "this ray (>= 2.59) removed ray._private.internal_api.free, so an object pinned by a "
                "serialized reference cannot be released by hand; pin ray < 2.59 for the rpc object wire"
            )
        _ray_free([ref.payload])


def _release_noop(value: Any) -> None:
    pass


# ========================= mooncake backend ========================


class _MooncakeStoreObjectRef(_BaseStoreObjectRef):
    backend: Literal[ObjectStoreBackend.MOONCAKE.value] = ObjectStoreBackend.MOONCAKE.value

    payload: Any


# A segment whose client died stays allocatable and readable until Mooncake marks the client offline
# (10 s active plus 20 s suspected, the master's defaults), and a transfer to it waits out the 60 s
# transfer timeout; a put or a replicated read retries past both. Over TCP a transfer that first has to
# connect to the vanished peer waits out the kernel's SYN retries instead, minutes on its own, which the
# retry window outlasts because it opens at the first failure.
_TRANSFER_RETRY_SECONDS = 120.0

# The Mooncake master's pod can still be pulling its image when a process starts, so setup retries for 10 minutes.
_SETUP_RETRY_SECONDS = 600.0
_SETUP_FAILED = "Mooncake store setup failed: "


class MooncakeObjectStore(BaseObjectStore):
    def __init__(self, args: Namespace, *, contribute_segment: bool) -> None:
        _check_mooncake_available()

        self._init_kwargs: dict[str, Any] = args.mooncake_store_init_kwargs or {}
        self._replica_num: int = args.mooncake_replica_num
        if self._replica_num < 1:
            raise ValueError("--mooncake-replica-num must be >= 1")

        store_config = compute_mooncake_store_config(self._init_kwargs, contribute_segment=contribute_segment)
        store = retry_until_deadline_sync(
            lambda: retry_on_mooncake_bind_conflict(lambda: _setup_mooncake_store(store_config)),
            total_seconds=_SETUP_RETRY_SECONDS,
            retry_if=lambda error: str(error).startswith(_SETUP_FAILED),
        )
        self._transfer = MooncakeBundleTransfer(store, key_prefix="miles-object-store")

    def put(self, value: Any, value_spec: dict[str, ValueSpec] | None = None) -> StoreObjectRef:
        # A put that cannot reach its segment is revoked, and the retry allocates anew, so it retries
        # whatever the replica count.
        ref = retry_until_deadline_sync(
            lambda: self._transfer.put(
                value,
                type="dict",
                namespace="miles",
                chunk_bytes=self._init_kwargs.get("chunk_bytes"),
                config=self._replicate_config(),
                field_schemas=_field_schemas_for_value(value, value_spec),
            ),
            total_seconds=_TRANSFER_RETRY_SECONDS,
            retry_if=_is_mooncake_transfer_error,
        )
        return _MooncakeStoreObjectRef(payload=export_ref(ref))

    def get(self, ref: StoreObjectRef) -> ObjectStoreGetResult:
        remote_ref = import_ref(ref.payload)
        # A read retries only where another replica can serve it: a sole replica that is lost stays lost.
        value = retry_until_deadline_sync(
            lambda: self._transfer.get(remote_ref, type="dict"),
            total_seconds=_TRANSFER_RETRY_SECONDS,
            retry_if=lambda error: self._replica_num > 1 and _is_mooncake_transfer_error(error),
        )
        return ObjectStoreGetResult(value=value, release_fn=MooncakeBundleTransfer.release_result)

    def remove(self, ref: StoreObjectRef) -> None:
        self._transfer.cleanup_dataproto(import_ref(ref.payload))

    def _replicate_config(self) -> Any:
        if self._replica_num == 1:
            return None
        config = ReplicateConfig()
        config.replica_num = self._replica_num
        return config


def _setup_mooncake_store(store_config: dict[str, Any]) -> Any:
    _ensure_mooncake_imported()
    # Every attempt gets a fresh store, since a store whose setup failed is not known to be reusable.
    store = MooncakeDistributedStore()
    if setup_error := store.setup(store_config):
        raise RuntimeError(f"{_SETUP_FAILED}{setup_error}")
    return store


def _is_mooncake_transfer_error(error: Exception) -> bool:
    if isinstance(error, json.JSONDecodeError):
        return error.doc == ""
    if not isinstance(error, RuntimeError):
        return False
    message = str(error)
    return (
        message.startswith(("get_into_ranges failed for ", "batch_get_into failed for "))
        and message.endswith(("got -800", "got -703"))
    ) or (message.startswith(("put failed for ", "batch_put_from failed for ")) and message.endswith(": -800"))


def _check_mooncake_available() -> None:
    _ensure_mooncake_imported()
    if not _MOONCAKE_AVAILABLE:
        raise ImportError("object-store-backend='mooncake' requires the mooncake package") from _MOONCAKE_IMPORT_ERROR


def _field_schemas_for_value(value: Any, value_spec: dict[str, ValueSpec] | None) -> dict[str, Any] | None:
    if value_spec is None:
        return None
    _ensure_mooncake_imported()
    return {
        field: FieldSchema(
            codec=spec.codec,
            nullable=False,
            metadata={
                "section": "meta_info" if spec.codec == "auto" else "non_tensor_batch",
                **({"dtype": spec.dtype} if spec.dtype is not None else {}),
            },
        )
        for field, spec in value_spec.items()
        if field in value
    }


StoreObjectRef = Annotated[_RayStoreObjectRef | _MooncakeStoreObjectRef, Field(discriminator="backend")]
