from __future__ import annotations

import asyncio
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel

from miles.utils.http_utils import GeneralHttpClientProvider
from miles.utils.workers.rpc.common.protocol import (
    BOOT_UUID_HEADER,
    BOOT_UUID_MISMATCH_STATUS,
    EXPECTED_BOOT_UUID_HEADER,
)

_ResponseT = TypeVar("_ResponseT", bound=BaseModel)

RETRY_INITIAL_DELAY_SECONDS = 1.0
RETRY_MAX_DELAY_SECONDS = 10.0

_LOWEST_SERVER_ERROR_STATUS = 500

_ABORT_SLACK_SECONDS = 1.0


class ServerRestartedError(Exception):
    pass


class RpcProtocolError(Exception):
    def __init__(self, message: str, *, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code


class RpcWorkerCallError(Exception):
    def __init__(self, message: str, *, error_type: str | None = None) -> None:
        super().__init__(message)
        self.error_type = error_type


class RetryableResponseError(Exception):
    pass


RETRYABLE_ERRORS = (httpx.TransportError, TimeoutError, asyncio.TimeoutError, RetryableResponseError)

NEVER_REACHED_SERVER_ERRORS = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)


class RpcTransport:
    def __init__(self, *, server_url: str, http_client: httpx.AsyncClient | None, boot_uuid_pin: BootUuidPin) -> None:
        self._server_url = server_url.rstrip("/")
        self._base_url = httpx.URL(self._server_url)
        self._base_raw_path = self._base_url.raw_path.rstrip(b"/")
        self._static_urls: dict[str, httpx.URL] = {}
        self._http_client_override = http_client
        self._boot_uuid_pin = boot_uuid_pin

    def _build_url(self, path: str, *, cache: bool) -> httpx.URL | str:
        if cache and (cached := self._static_urls.get(path)) is not None:
            return cached
        url: httpx.URL | str = (
            self._base_url.copy_with(raw_path=self._base_raw_path + path.encode("ascii"))
            if path.isascii()
            else f"{self._server_url}{path}"
        )
        if cache and isinstance(url, httpx.URL):
            self._static_urls[path] = url
        return url

    async def request(
        self,
        method: str,
        path: str,
        *,
        seconds: float,
        response_model: type[_ResponseT],
        cache_url: bool = False,
        **kwargs: Any,
    ) -> _ResponseT:
        response = await self.send(method, path, seconds=seconds, cache_url=cache_url, **kwargs)
        return response_model.model_validate(response.json())

    async def send(
        self, method: str, path: str, *, seconds: float, cache_url: bool = False, **kwargs: Any
    ) -> httpx.Response:
        headers = kwargs.pop("headers", None)
        if (expected := self._boot_uuid_pin.expected) is not None:
            headers = {**(headers or {}), EXPECTED_BOOT_UUID_HEADER: expected}
        response = await asyncio.wait_for(
            self._client.request(
                method,
                self._build_url(path, cache=cache_url and "params" not in kwargs),
                timeout=seconds,
                headers=headers,
                follow_redirects=False,
                **kwargs,
            ),
            timeout=seconds + _ABORT_SLACK_SECONDS,
        )

        if response.status_code == BOOT_UUID_MISMATCH_STATUS:
            raise ServerRestartedError(f"rpc server restarted: {response.text}")
        if response.status_code >= _LOWEST_SERVER_ERROR_STATUS:
            raise RetryableResponseError(f"{method} {path} returned {response.status_code}")
        if response.status_code != 200:
            raise RpcProtocolError(
                f"{method} {path} rejected ({response.status_code}): {response.text}",
                status_code=response.status_code,
            )

        self._boot_uuid_pin.verify(response)
        return response

    @property
    def _client(self) -> httpx.AsyncClient:
        if self._http_client_override is not None:
            return self._http_client_override
        return GeneralHttpClientProvider.client()


class BootUuidPin:
    def __init__(self, *, required: bool, worker_cls_name: str, expected: str | None = None) -> None:
        self._required = required or expected is not None
        self._worker_cls_name = worker_cls_name
        self._fixed_value = expected
        self._value = expected

    @property
    def expected(self) -> str | None:
        return self._value if self._required else None

    def needs_handshake(self) -> bool:
        return self._required and self._value is None

    def unpin(self) -> str | None:
        if self._fixed_value is not None:
            raise ValueError("A handle targeting an observed boot UUID cannot follow a replacement")
        previous = self._value
        self._value = None
        return previous

    def repin(self, value: str | None) -> None:
        if self._fixed_value is not None and value != self._fixed_value:
            raise ValueError("Cannot change the observed boot UUID of a targeted handle")
        self._value = value

    def verify(self, response: httpx.Response) -> None:
        if not self._required:
            return

        boot_uuid = response.headers.get(BOOT_UUID_HEADER)
        if boot_uuid is None:
            raise ServerRestartedError(f"{self._worker_cls_name} response is missing the {BOOT_UUID_HEADER} header")
        if self._value is None:
            self._value = boot_uuid
        elif boot_uuid != self._value:
            raise ServerRestartedError(
                f"{self._worker_cls_name} response came from boot uuid {boot_uuid}, expected {self._value}"
            )
