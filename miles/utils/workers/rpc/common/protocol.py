from __future__ import annotations

import json
from typing import Any, Literal

from miles.utils.pydantic_utils import StrictBaseModel

EXPECTED_BOOT_UUID_HEADER = "x-miles-expected-boot-uuid"
BOOT_UUID_HEADER = "x-miles-boot-uuid"
POD_UID_HEADER = "x-miles-pod-uid"

BOOT_UUID_MISMATCH_STATUS = 412

HEALTH_PATH = "/v1/health"
IN_FLIGHT_PATH = "/v1/in-flight"
CALL_STATUS_PATH = "/v1/calls/{call_id}"
SUBMIT_PATH = "/v1/{method_name}"

DEFAULT_POLL_TIMEOUT_SECONDS = 30.0

MAX_POLL_TIMEOUT_SECONDS = 300.0


class SubmitRequest(StrictBaseModel):
    call_id: str
    query: dict[str, Any]


def encode_submit_request_body(*, call_id: str, query_json_bytes: bytes) -> bytes:
    """Build the UTF-8 JSON body for ``SubmitRequest`` from pre-encoded ``query`` JSON bytes."""
    if not isinstance(call_id, str):
        raise TypeError(f"call_id must be a str, got {type(call_id).__name__}")
    call_id_json = json.dumps(call_id, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return b'{"call_id":' + call_id_json + b',"query":' + query_json_bytes + b"}"


class SubmitResponse(StrictBaseModel):
    status: Literal["submitted"] = "submitted"


class CallStatusResponse(StrictBaseModel):
    status: Literal["pending", "success", "failed"]
    result: Any = None
    error: str | None = None
    error_type: str | None = None


def exception_type_name(exception_type: type[BaseException]) -> str:
    return f"{exception_type.__module__}.{exception_type.__qualname__}"


class HealthResponse(StrictBaseModel):
    status: Literal["ok"] = "ok"


class ServerHealth(StrictBaseModel):
    boot_uuid: str | None
    pod_uid: str | None


class InFlightResponse(StrictBaseModel):
    call_ids: list[str]
