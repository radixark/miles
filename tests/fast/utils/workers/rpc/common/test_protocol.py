import json
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from miles.utils.workers.rpc.common.protocol import (
    CallStatusResponse,
    HealthResponse,
    SubmitRequest,
    SubmitResponse,
    encode_submit_request_body,
)


@pytest.mark.parametrize("response_model", [SubmitResponse, CallStatusResponse, HealthResponse])
def test_response_models_reject_unknown_status_values(
    response_model: type[SubmitResponse] | type[CallStatusResponse] | type[HealthResponse],
) -> None:
    """Every response model rejects status values outside its protocol literal."""
    with pytest.raises(ValidationError):
        response_model.model_validate({"status": "unknown"})


@pytest.mark.parametrize(
    ("call_id", "query"),
    [
        ("abc123", {"a": 1, "b": "hello"}),
        ('id-with-"quotes"-and-\\slash-中文', {"nested": {"none": None, "big": 2**70, "unicode": "🚀"}}),
        ("empty-query", {}),
    ],
    ids=["plain", "special_chars_and_big_int", "empty_query"],
)
def test_encode_submit_request_body_matches_submit_request_json(call_id: str, query: dict[str, Any]) -> None:
    """Pre-encoded submit bodies must stay wire-identical to SubmitRequest serialized by httpx."""
    query_json_bytes = json.dumps(query, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    body = encode_submit_request_body(call_id=call_id, query_json_bytes=query_json_bytes)

    expected_request = httpx.Request(
        "POST",
        "http://testserver/v1/demo",
        json=SubmitRequest(call_id=call_id, query=query).model_dump(exclude_none=True),
    )
    assert body == expected_request.content
    assert SubmitRequest.model_validate_json(body) == SubmitRequest(call_id=call_id, query=query)


def test_encode_submit_request_body_rejects_non_string_call_id() -> None:
    """A non-string call id must fail locally rather than producing an invalid SubmitRequest envelope."""
    with pytest.raises(TypeError, match="call_id must be a str"):
        encode_submit_request_body(call_id=123, query_json_bytes=b"{}")  # type: ignore[arg-type]
