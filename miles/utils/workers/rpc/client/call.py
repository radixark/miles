from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import math
import time
import uuid
from typing import Any

import httpx

from miles.utils.retry_utils import retry_until_deadline
from miles.utils.tracking_utils.structured_log import log_structured
from miles.utils.workers.rpc.client.misc import (
    NEVER_REACHED_SERVER_ERRORS,
    RETRY_INITIAL_DELAY_SECONDS,
    RETRY_MAX_DELAY_SECONDS,
    RETRYABLE_ERRORS,
    RetryableResponseError,
    RpcTransport,
    RpcWorkerCallError,
)
from miles.utils.workers.rpc.common.metadata import RpcMethodSpec
from miles.utils.workers.rpc.common.protocol import (
    CALL_STATUS_PATH,
    DEFAULT_POLL_TIMEOUT_SECONDS,
    SUBMIT_PATH,
    CallStatusResponse,
    SubmitResponse,
    encode_submit_request_body,
)
from miles.utils.workers.worker_handle import WorkerUnreachableError

logger = logging.getLogger(__name__)

SUBMIT_RETRY_WINDOW_SECONDS = 60.0
SUBMIT_ATTEMPT_TIMEOUT_SECONDS = 10.0
POLL_SLACK_SECONDS = 5.0

_JSON_CONTENT_TYPE_HEADER = {"Content-Type": "application/json"}


class _CallStillPendingError(Exception):
    pass


@dataclasses.dataclass(frozen=True)
class EncodedRpcQuery:
    """Validated, JSON-encoded RPC query reused across a fan-out or submit retries."""

    spec: RpcMethodSpec
    arg_names: tuple[str, ...]
    query_json_bytes: bytes

    def encode_submit_body(self, call_id: str) -> bytes:
        return encode_submit_request_body(call_id=call_id, query_json_bytes=self.query_json_bytes)


def encode_rpc_query(spec: RpcMethodSpec, kwargs: dict[str, Any]) -> EncodedRpcQuery:
    encoded = spec.serializer.encode_query(kwargs)
    query_json_bytes = json.dumps(encoded, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return EncodedRpcQuery(spec=spec, arg_names=tuple(sorted(kwargs)), query_json_bytes=query_json_bytes)


class RpcCall:
    def __init__(
        self,
        *,
        spec: RpcMethodSpec,
        kwargs: dict[str, Any] | None = None,
        encoded_query: EncodedRpcQuery | None = None,
        worker_cls_name: str,
        transport: RpcTransport,
        call_timeout_seconds: float,
    ) -> None:
        assert (
            math.isfinite(call_timeout_seconds) and call_timeout_seconds > 0
        ), f"call_timeout_seconds must be a positive finite number, got {call_timeout_seconds!r}"
        assert (kwargs is None) != (encoded_query is None), "RpcCall requires exactly one of kwargs or encoded_query"
        if encoded_query is not None:
            assert (
                encoded_query.spec is spec
            ), f"encoded_query for {encoded_query.spec.name!r} does not match method {spec.name!r}"
            self._encoded_query = encoded_query
        else:
            assert kwargs is not None
            self._encoded_query = encode_rpc_query(spec, kwargs)
        self._spec = spec
        self._worker_cls_name = worker_cls_name
        self._transport = transport
        self._call_timeout_seconds = call_timeout_seconds
        self._call_id = uuid.uuid4().hex

    async def run(self) -> Any:
        log_structured(
            logger.debug, op="call", phase="start", **self._log_fields, args=list(self._encoded_query.arg_names)
        )

        started_at = time.monotonic()
        await self.submit()
        outcome = await self._poll_until_done()
        elapsed = time.monotonic() - started_at

        ok = outcome.status != "failed"
        log_structured(logger.debug, op="call", phase="end", ok=ok, **self._log_fields, elapsed_s=round(elapsed, 3))
        if not ok:
            raise RpcWorkerCallError(
                f"{self._method_label} failed remotely:\n{outcome.error}", error_type=outcome.error_type
            )
        return self._spec.serializer.decode_result(outcome.result)

    async def submit(self) -> None:
        body = self._encoded_query.encode_submit_body(self._call_id)

        try:
            await retry_until_deadline(
                lambda remaining: self._submit_attempt(body=body, remaining=remaining),
                total_seconds=SUBMIT_RETRY_WINDOW_SECONDS,
                retry_on=NEVER_REACHED_SERVER_ERRORS,
                initial_delay=RETRY_INITIAL_DELAY_SECONDS,
                max_delay=RETRY_MAX_DELAY_SECONDS,
                log_fields={**self._log_fields, "op": "submit"},
            )
        except RETRYABLE_ERRORS as e:
            log_structured(logger.warning, op="submit", phase="gave_up", **self._log_fields, error=repr(e))
            raise WorkerUnreachableError(f"{self._method_label} submit failed: {e!r}") from e

    async def _submit_attempt(self, *, body: bytes, remaining: float) -> None:
        await self._transport.request(
            "POST",
            SUBMIT_PATH.format(method_name=self._spec.name),
            seconds=min(SUBMIT_ATTEMPT_TIMEOUT_SECONDS, remaining),
            response_model=SubmitResponse,
            content=body,
            headers=_JSON_CONTENT_TYPE_HEADER,
        )
        log_structured(logger.debug, op="submit", phase="accepted", **self._log_fields)

    async def _poll_until_done(self) -> CallStatusResponse:
        try:
            return await retry_until_deadline(
                self._poll_once,
                total_seconds=self._call_timeout_seconds,
                retry_on=_CallStillPendingError,
                initial_delay=0.0,
                log_fields={**self._log_fields, "op": "poll"},
            )
        except _CallStillPendingError:
            log_structured(
                logger.warning,
                op="poll",
                phase="still_pending",
                **self._log_fields,
                timeout_s=self._call_timeout_seconds,
            )
            raise TimeoutError(
                f"{self._method_label} (call id {self._call_id}) still pending after {self._call_timeout_seconds}s"
            ) from None

    async def _poll_once(self, remaining: float) -> CallStatusResponse:
        poll_seconds = min(DEFAULT_POLL_TIMEOUT_SECONDS, remaining)
        server_seconds = poll_seconds - min(POLL_SLACK_SECONDS, poll_seconds / 2)
        try:
            outcome = await self._transport.request(
                "GET",
                CALL_STATUS_PATH.format(call_id=self._call_id),
                seconds=poll_seconds,
                response_model=CallStatusResponse,
                params={"timeout": server_seconds},
            )
        except (TimeoutError, asyncio.TimeoutError) as e:
            raise _CallStillPendingError(f"long poll timed out after {poll_seconds:.1f}s") from e
        except (httpx.TransportError, RetryableResponseError) as e:
            await asyncio.sleep(min(RETRY_INITIAL_DELAY_SECONDS, remaining))
            raise _CallStillPendingError(f"poll attempt failed: {e!r}") from e

        if outcome.status == "pending":
            raise _CallStillPendingError("call still pending")
        return outcome

    @property
    def _log_fields(self) -> dict[str, Any]:
        return {"tag": "rpc", "worker": self._worker_cls_name, "method": self._spec.name, "call": self._call_id}

    @property
    def _method_label(self) -> str:
        return f"{self._worker_cls_name}.{self._spec.name}"
