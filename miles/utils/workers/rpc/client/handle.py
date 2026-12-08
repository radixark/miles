from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable, Iterator, Sequence
from typing import Any

import httpx

from miles.utils.retry_utils import retry_until_deadline
from miles.utils.workers.rpc.client.call import EncodedRpcQuery, RpcCall, encode_rpc_query
from miles.utils.workers.rpc.client.misc import (
    RETRY_INITIAL_DELAY_SECONDS,
    RETRYABLE_ERRORS,
    BootUuidPin,
    RpcTransport,
    ServerRestartedError,
)
from miles.utils.workers.rpc.common.metadata import (
    RpcMethodSpec,
    canonicalize_method_arguments,
    collect_rpc_method_specs,
)
from miles.utils.workers.rpc.common.protocol import (
    BOOT_UUID_HEADER,
    HEALTH_PATH,
    IN_FLIGHT_PATH,
    POD_UID_HEADER,
    HealthResponse,
    InFlightResponse,
    ServerHealth,
)
from miles.utils.workers.worker_handle import BaseWorkerHandle, WorkerStillBusyError, WorkerUnreachableError

DEFAULT_CALL_TIMEOUT_SECONDS = 3600.0
DEFAULT_READY_TIMEOUT_SECONDS = 600.0

_HEALTH_TIMEOUT_SECONDS = 5.0
_IDLE_POLL_INTERVAL_SECONDS = 5.0

logger = logging.getLogger(__name__)


class RpcWorkerHandle(BaseWorkerHandle):
    def __init__(
        self,
        worker_cls: type,
        *,
        server_url: str,
        require_stable_boot_uuid: bool = False,
        expected_boot_uuid: str | None = None,
        call_timeout_seconds: float = DEFAULT_CALL_TIMEOUT_SECONDS,
        ready_timeout_seconds: float = DEFAULT_READY_TIMEOUT_SECONDS,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._specs = collect_rpc_method_specs(worker_cls)
        shadowed = sorted(
            name for name in self._specs if hasattr(type(self), name)
        )  # config-access-exempt: attribute selected at runtime from name
        if shadowed:
            raise TypeError(f"{worker_cls.__name__} rpc methods shadow handle attributes: {shadowed}")

        self._worker_cls_name = worker_cls.__name__
        self._call_timeout_seconds = call_timeout_seconds
        self._ready_timeout_seconds = ready_timeout_seconds
        self._boot_uuid_pin = BootUuidPin(
            required=require_stable_boot_uuid,
            worker_cls_name=worker_cls.__name__,
            expected=expected_boot_uuid,
        )
        self._transport = RpcTransport(
            server_url=server_url, http_client=http_client, boot_uuid_pin=self._boot_uuid_pin
        )

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self._worker_cls_name})"

    def __getattr__(self, name: str) -> Callable[..., Awaitable[Any]]:
        if name.startswith("_"):
            raise AttributeError(name)
        spec = self._specs.get(name)
        if spec is None:
            raise AttributeError(f"{self._worker_cls_name} has no rpc method {name!r}")

        async def call(*args: Any, **kwargs: Any) -> Any:
            return await self._perform_call(
                spec=spec, kwargs=canonicalize_method_arguments(spec=spec, args=args, kwargs=kwargs)
            )

        return call

    async def submit_without_result(self, method_name: str, /, **kwargs: Any) -> None:
        spec = self._specs.get(method_name)
        if spec is None:
            raise AttributeError(f"{self._worker_cls_name} has no rpc method {method_name!r}")

        call = await self._prepare_call(
            spec=spec, kwargs=canonicalize_method_arguments(spec=spec, args=(), kwargs=kwargs)
        )
        await call.submit()

    async def wait_ready(self, *, timeout: float, allow_server_uuid_change: bool = False) -> None:
        pinned_before = self._boot_uuid_pin.unpin() if allow_server_uuid_change else None

        async def attempt(remaining: float) -> None:
            if allow_server_uuid_change:
                self._boot_uuid_pin.unpin()
            await self._transport.request(
                "GET",
                HEALTH_PATH,
                seconds=min(_HEALTH_TIMEOUT_SECONDS, remaining),
                response_model=HealthResponse,
                cache_url=True,
            )

        try:
            try:
                await retry_until_deadline(
                    attempt,
                    total_seconds=timeout,
                    retry_on=RETRYABLE_ERRORS,
                    initial_delay=RETRY_INITIAL_DELAY_SECONDS,
                    backoff_factor=1.0,
                )
            except RETRYABLE_ERRORS as e:
                raise WorkerUnreachableError(
                    f"{self._worker_cls_name} rpc server not ready within {timeout}s: {e!r}"
                ) from e

            if allow_server_uuid_change:
                assert (
                    not self._boot_uuid_pin.needs_handshake()
                ), "the readiness probe did not pin the answering process"
        except BaseException:
            if allow_server_uuid_change:
                self._boot_uuid_pin.repin(pinned_before)
            raise

    async def wait_idle(self, *, timeout: float) -> None:
        async def attempt(remaining: float) -> None:
            response = await self._transport.request(
                "GET",
                IN_FLIGHT_PATH,
                seconds=min(_HEALTH_TIMEOUT_SECONDS, remaining),
                response_model=InFlightResponse,
                cache_url=True,
            )
            if response.call_ids:
                raise WorkerStillBusyError(f"{self._worker_cls_name} is still running the calls {response.call_ids}")

        await retry_until_deadline(
            attempt,
            total_seconds=timeout,
            retry_on=(WorkerStillBusyError, *RETRYABLE_ERRORS),
            initial_delay=_IDLE_POLL_INTERVAL_SECONDS,
            backoff_factor=1.0,
            log_fields={"tag": "rpc", "op": "wait_idle", "target": self._worker_cls_name},
        )

    async def read_health(self) -> ServerHealth:
        response = await self._transport.send("GET", HEALTH_PATH, seconds=_HEALTH_TIMEOUT_SECONDS, cache_url=True)
        return ServerHealth(
            boot_uuid=response.headers.get(BOOT_UUID_HEADER), pod_uid=response.headers.get(POD_UID_HEADER)
        )

    async def probe_is_dead(self) -> bool:
        try:
            await self._transport.request(
                "GET", HEALTH_PATH, seconds=_HEALTH_TIMEOUT_SECONDS, response_model=HealthResponse, cache_url=True
            )
        except ServerRestartedError:
            return True
        except httpx.ConnectError as error:
            return any(isinstance(e, ConnectionRefusedError) for e in _traverse_error_chain(error))
        except RETRYABLE_ERRORS:
            return False
        return False

    async def _perform_call(self, *, spec: RpcMethodSpec, kwargs: dict[str, Any]) -> Any:
        call = await self._prepare_call(spec=spec, kwargs=kwargs)
        return await call.run()

    async def _prepare_call(self, *, spec: RpcMethodSpec, kwargs: dict[str, Any]) -> RpcCall:
        return await self._prepare_encoded_call(encoded_query=encode_rpc_query(spec, kwargs))

    async def _perform_encoded_call(self, *, encoded_query: EncodedRpcQuery) -> Any:
        call = await self._prepare_encoded_call(encoded_query=encoded_query)
        return await call.run()

    async def _prepare_encoded_call(self, *, encoded_query: EncodedRpcQuery) -> RpcCall:
        call = RpcCall(
            spec=encoded_query.spec,
            encoded_query=encoded_query,
            worker_cls_name=self._worker_cls_name,
            transport=self._transport,
            call_timeout_seconds=self._call_timeout_seconds,
        )

        if self._boot_uuid_pin.needs_handshake():
            await self.wait_ready(timeout=self._ready_timeout_seconds)

        return call


def try_build_shared_rpc_calls(
    handles: Sequence[BaseWorkerHandle],
    method_name: str,
    kwargs: dict[str, Any],
) -> list[Awaitable[Any]] | None:
    """If every handle is an unpatched RpcWorkerHandle sharing one method spec, encode the query once."""
    if not handles:
        return None
    first = handles[0]
    if type(first) is not RpcWorkerHandle or method_name in vars(first):
        return None
    spec = first._specs.get(method_name)
    if spec is None:
        return None
    if not all(
        type(h) is RpcWorkerHandle and method_name not in vars(h) and h._specs.get(method_name) is spec
        for h in handles[1:]
    ):
        return None
    encoded = encode_rpc_query(spec, canonicalize_method_arguments(spec=spec, args=(), kwargs=kwargs))
    return [h._perform_encoded_call(encoded_query=encoded) for h in handles]


def _traverse_error_chain(error: BaseException) -> Iterator[BaseException]:
    seen: set[int] = set()
    while id(error) not in seen:
        seen.add(id(error))
        yield error
        if (cause := error.__cause__ or error.__context__) is None:
            return
        error = cause
