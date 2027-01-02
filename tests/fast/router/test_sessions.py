"""Integration tests for session HTTP routes (create / get / delete / proxy)."""

import asyncio
import base64
import json
import socket
import uuid
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import numpy as np
import pytest
import requests
from fastapi.responses import JSONResponse
from tests.fast.fixtures.session_fixtures import make_session_server_config

from miles.rollout.session import core as session_core
from miles.rollout.session.core import SessionCore
from miles.rollout.session.errors import FORCING_REFUSED_TURNS_KEY
from miles.rollout.session.samples.codec import decode_samples_and_merge_input_sample
from miles.rollout.session.server import SessionServer
from miles.utils.chat_template_utils import strict_message_matches
from miles.utils.chat_template_utils.tito_tokenizer import TITOTokenizer
from miles.utils.http_utils import NO_RETRY_HEADER, find_available_port
from miles.utils.output_store.plan import OUTPUT_STORE_REQUEST_KEY
from miles.utils.test_utils.mock_sglang_server import (
    MockSGLangServer,
    ProcessResult,
    ProcessResultMetaInfo,
    with_mock_server,
)
from miles.utils.test_utils.openai_stream_client import stream_chat_completions
from miles.utils.test_utils.uvicorn_thread_server import UvicornThreadServer
from miles.utils.types import Sample

_INSTANCE_ID = "0123456789abcdef-0"


def _create_session(
    url: str, *, extra_key: str | None = None, priority: int | None = None, max_seq_len: int | None = None
) -> str:
    body = {}
    if extra_key is not None:
        body["extra_key"] = extra_key
    if priority is not None:
        body["priority"] = priority
    if max_seq_len is not None:
        body["max_seq_len"] = max_seq_len
    return requests.post(f"{url}/sessions", json=body, timeout=5.0).json()["session_id"]


def _post_chat(url: str, session_id: str, payload: dict) -> requests.Response:
    return requests.post(f"{url}/sessions/{session_id}/v1/chat/completions", json=payload, timeout=10.0)


def _parse_sse(body: str) -> list[str]:
    """Return the data payload of each SSE event, in order."""
    return [block[len("data: ") :] for block in body.split("\n\n") if block.startswith("data: ")]


@pytest.fixture(scope="class")
def router_env():
    """Create a standalone SessionServer with session routes and a mock backend."""

    def process_fn(prompt: str) -> ProcessResult:
        return ProcessResult(text=f"echo: {prompt}", finish_reason="stop")

    original_chat_response = MockSGLangServer._compute_chat_completions_response

    def patched_chat_response(self, payload: dict) -> dict:
        response = original_chat_response(self, payload)
        choice = response["choices"][0]
        logprobs_content = choice["logprobs"]["content"]
        output_token_logprobs = [
            (item["logprob"], self.tokenizer.convert_tokens_to_ids(item["token"])) for item in logprobs_content
        ]
        choice["meta_info"] = {
            "output_token_logprobs": output_token_logprobs,
            "completion_tokens": len(output_token_logprobs),
            # Replay payloads stay in the record along with the rest of meta_info.
            "routed_experts": [[0, 1], [2, 3]],
            "indexer_topk": [[4], [5]],
        }
        return response

    with patch.object(MockSGLangServer, "_compute_chat_completions_response", new=patched_chat_response):
        with with_mock_server(process_fn=process_fn) as backend:
            config = make_session_server_config(
                backend_url=backend.url,
                hf_checkpoint="Qwen/Qwen3-0.6B",
                apply_chat_template_kwargs={"enable_thinking": False},
                tito_model="default",
                instance_id=_INSTANCE_ID,
                pause_generation_mode="retract",
            )
            server_obj = SessionServer(config)

            port = find_available_port(31000)
            server = UvicornThreadServer(server_obj.app, host="127.0.0.1", port=port)
            server.start()

            url = f"http://127.0.0.1:{port}"

            try:
                yield SimpleNamespace(url=url, backend=backend)
            finally:
                server.stop()


class TestSessionRoutes:
    def test_health_reports_stable_instance_id(self, router_env):
        first = requests.get(f"{router_env.url}/health", timeout=5.0)
        second = requests.get(f"{router_env.url}/health", timeout=5.0)

        assert first.status_code == 200
        assert second.status_code == 200
        first_body = first.json()
        second_body = second.json()
        assert first_body["status"] == "ok"
        assert second_body["status"] == "ok"
        assert first_body["session_server_instance_id"] == _INSTANCE_ID
        assert second_body["session_server_instance_id"] == first_body["session_server_instance_id"]

    def test_create_session(self, router_env):
        response = requests.post(f"{router_env.url}/sessions", timeout=5.0)
        assert response.status_code == 200
        data = response.json()
        assert "session_id" in data
        assert len(data["session_id"]) == 32

    def test_get_session_initial_state(self, router_env):
        session_id = requests.post(f"{router_env.url}/sessions", timeout=5.0).json()["session_id"]

        get_resp = requests.get(f"{router_env.url}/sessions/{session_id}", timeout=5.0)
        assert get_resp.status_code == 200
        data = get_resp.json()
        assert data["session_id"] == session_id
        assert data["records"] == []

    def test_get_session_not_found(self, router_env):
        response = requests.get(f"{router_env.url}/sessions/nonexistent", timeout=5.0)
        assert response.status_code == 404
        assert response.json()["error"] == "session not found: session_id=nonexistent"

    def test_delete_session(self, router_env):
        session_id = requests.post(f"{router_env.url}/sessions", timeout=5.0).json()["session_id"]

        delete_resp = requests.delete(f"{router_env.url}/sessions/{session_id}", timeout=5.0)
        assert delete_resp.status_code == 204
        assert delete_resp.text == ""

        assert requests.delete(f"{router_env.url}/sessions/{session_id}", timeout=5.0).status_code == 404

    def test_delete_session_not_found(self, router_env):
        response = requests.delete(f"{router_env.url}/sessions/nonexistent", timeout=5.0)
        assert response.status_code == 404
        assert response.json()["error"] == "session not found: session_id=nonexistent"


class TestSessionProxy:
    def test_proxy_chat_appends_record(self, router_env):
        session_id = requests.post(f"{router_env.url}/sessions", timeout=5.0).json()["session_id"]

        payload = {
            "messages": [{"role": "user", "content": "What is 1+2?"}],
            "return_logprob": True,
        }
        resp = requests.post(
            f"{router_env.url}/sessions/{session_id}/v1/chat/completions",
            json=payload,
            timeout=10.0,
        )
        assert resp.status_code == 200
        body = resp.json()
        assert "choices" in body
        assert body["choices"]

        get_resp = requests.get(f"{router_env.url}/sessions/{session_id}", timeout=5.0)
        records = get_resp.json()["records"]

        assert isinstance(records, list)
        assert len(records) == 1
        record = records[0]
        assert record["path"] == "/v1/chat/completions"
        assert record["status_code"] == 200

    def test_proxy_chat_postprocesses_completion_once(self, router_env, monkeypatch):
        calls = []
        original = TITOTokenizer.postprocess_completion

        def tracked_postprocess(self, *, choice, assistant_message, completion_token_ids, template_args):
            calls.append((choice, assistant_message, completion_token_ids, template_args))
            return original(
                self,
                choice=choice,
                assistant_message=assistant_message,
                completion_token_ids=completion_token_ids,
                template_args=template_args,
            )

        monkeypatch.setattr(TITOTokenizer, "postprocess_completion", tracked_postprocess)
        session_id = _create_session(router_env.url)

        response = _post_chat(
            router_env.url,
            session_id,
            {"messages": [{"role": "user", "content": "hook once"}]},
        )

        assert response.status_code == 200
        assert len(calls) == 1
        choice, assistant_message, completion_token_ids, template_args = calls[0]
        assert choice["message"] is assistant_message
        assert completion_token_ids
        assert template_args == {"enable_thinking": False}

    def test_proxy_chat_response_has_no_duplicate_server_or_date_header(self, router_env):
        # Both the backend and this server run under uvicorn, so each emits its own
        # server/date. Echoing upstream's copy puts two of each on the wire, and
        # aiohttp (the transport litellm uses) then refuses to read the body at all.
        session_id = requests.post(f"{router_env.url}/sessions", timeout=5.0).json()["session_id"]
        host, port = router_env.url.removeprefix("http://").split(":")
        body = json.dumps({"messages": [{"role": "user", "content": "hi"}], "return_logprob": True})
        request = (
            f"POST /sessions/{session_id}/v1/chat/completions HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            "Content-Type: application/json\r\n"
            f"Content-Length: {len(body)}\r\n"
            "Connection: close\r\n\r\n"
            f"{body}"
        )

        with socket.create_connection((host, int(port)), timeout=10.0) as sock:
            sock.sendall(request.encode())
            raw = b""
            while b"\r\n\r\n" not in raw:
                chunk = sock.recv(4096)
                assert chunk, "connection closed before response headers were complete"
                raw += chunk

        head = raw.split(b"\r\n\r\n", 1)[0].decode()
        assert head.splitlines()[0].endswith("200 OK")
        names = [line.split(":", 1)[0].lower() for line in head.splitlines()[1:]]
        assert names.count("server") == 1
        assert names.count("date") == 1

    def test_chat_malformed_json_body_returns_400(self, router_env):
        session_id = requests.post(f"{router_env.url}/sessions", timeout=5.0).json()["session_id"]

        resp = requests.post(
            f"{router_env.url}/sessions/{session_id}/v1/chat/completions",
            data=b"{not json",
            headers={"Content-Type": "application/json"},
            timeout=10.0,
        )
        assert resp.status_code == 400
        assert resp.json()["error"].startswith("invalid JSON body:")

    def test_chat_template_kwargs_override_reaches_render_and_backend(self, router_env):
        """A request response-mode kwarg wins over the launch default in both
        the locally rendered input_ids and the outbound backend request."""
        default_session = requests.post(f"{router_env.url}/sessions", timeout=5.0).json()["session_id"]
        resp = requests.post(
            f"{router_env.url}/sessions/{default_session}/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}]},
            timeout=10.0,
        )
        assert resp.status_code == 200
        default_payload = router_env.backend.request_log[-1]
        assert default_payload["chat_template_kwargs"] == {"enable_thinking": False}

        override_session = requests.post(f"{router_env.url}/sessions", timeout=5.0).json()["session_id"]
        resp = requests.post(
            f"{router_env.url}/sessions/{override_session}/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "hi"}],
                "chat_template_kwargs": {"enable_thinking": True},
            },
            timeout=10.0,
        )
        assert resp.status_code == 200
        override_payload = router_env.backend.request_log[-1]
        assert override_payload["chat_template_kwargs"] == {"enable_thinking": True}
        assert override_payload["input_ids"] != default_payload["input_ids"]

    def test_chat_upstream_null_message_returns_502(self, router_env):
        session_id = requests.post(f"{router_env.url}/sessions", timeout=5.0).json()["session_id"]

        fixture_response = MockSGLangServer._compute_chat_completions_response

        def null_message_response(self, payload: dict) -> dict:
            response = fixture_response(self, payload)
            response["choices"][0]["message"] = None
            return response

        with patch.object(MockSGLangServer, "_compute_chat_completions_response", new=null_message_response):
            resp = requests.post(
                f"{router_env.url}/sessions/{session_id}/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "hi"}]},
                timeout=10.0,
            )
        assert resp.status_code == 502
        assert "assistant message content is None" in resp.json()["error"]

    def test_chat_response_omits_meta_info_but_record_keeps_it(self, router_env):
        session_id = requests.post(f"{router_env.url}/sessions", timeout=5.0).json()["session_id"]

        payload = {
            "messages": [{"role": "user", "content": "What is 2+2?"}],
            "logprobs": True,
            "return_meta_info": True,
        }
        resp = requests.post(
            f"{router_env.url}/sessions/{session_id}/v1/chat/completions",
            json=payload,
            timeout=10.0,
        )
        assert resp.status_code == 200
        client_response = resp.json()
        client_choice = client_response["choices"][0]
        assert "meta_info" not in client_choice

        record = requests.get(f"{router_env.url}/sessions/{session_id}", timeout=5.0).json()["records"][0]
        record_meta = record["response"]["choices"][0]["meta_info"]
        assert record_meta["routed_experts"] == [[0, 1], [2, 3]]
        assert record_meta["indexer_topk"] == [[4], [5]]
        assert record_meta["output_token_logprobs"]
        assert record_meta["completion_tokens"] == len(record_meta["output_token_logprobs"])
        assert client_choice["message"] == record["response"]["choices"][0]["message"]
        assert client_choice["logprobs"] == record["response"]["choices"][0]["logprobs"]
        assert client_response["usage"] == record["response"]["usage"]

    @pytest.mark.parametrize(
        "client_flags, expect_logprobs",
        [({}, False), ({"logprobs": True}, True), ({"logprobs": False}, False)],
        ids=["omitted", "asked", "explicit-false"],
    )
    def test_chat_response_carries_logprobs_only_when_the_client_asked(
        self, router_env, client_flags, expect_logprobs
    ):
        session_id = _create_session(router_env.url)

        resp = _post_chat(
            router_env.url, session_id, {"messages": [{"role": "user", "content": "What is 3+3?"}], **client_flags}
        )

        assert resp.status_code == 200
        assert ("logprobs" in resp.json()["choices"][0]) is expect_logprobs
        # The record keeps logprobs for TITO and training, whatever the client asked for.
        record = requests.get(f"{router_env.url}/sessions/{session_id}", timeout=5.0).json()["records"][0]
        assert record["response"]["choices"][0]["logprobs"]["content"]


class TestChatFakeStreaming:
    """``stream: true`` is fake streaming: non-streaming backend call, single SSE chunk."""

    MESSAGES = [{"role": "user", "content": "What is 1+2?"}]

    def test_stream_single_chunk_matches_non_stream(self, router_env):
        non_stream_sid = _create_session(router_env.url)
        stream_sid = _create_session(router_env.url)

        non_stream = _post_chat(router_env.url, non_stream_sid, {"messages": self.MESSAGES}).json()

        resp = _post_chat(
            router_env.url,
            stream_sid,
            {"messages": self.MESSAGES, "stream": True, "stream_options": {"include_usage": True}},
        )
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")

        events = _parse_sse(resp.text)
        assert len(events) == 2
        assert events[1] == "[DONE]"

        chunk = json.loads(events[0])
        assert chunk["object"] == "chat.completion.chunk"
        assert chunk["model"] == "mock-model"
        [chunk_choice] = chunk["choices"]
        expected_choice = non_stream["choices"][0]
        assert chunk_choice["delta"]["role"] == "assistant"
        assert chunk_choice["delta"]["content"] == expected_choice["message"]["content"]
        assert chunk_choice["finish_reason"] == expected_choice["finish_reason"] == "stop"
        # Training payloads never reach the chunk; they live on the session record.
        assert "meta_info" not in chunk_choice
        assert "routed_experts" not in resp.text
        assert "indexer_topk" not in resp.text

        # Neither the backend nor the record sees the stream flags.
        backend_payload = router_env.backend.request_log[-1]
        assert "stream" not in backend_payload
        assert "stream_options" not in backend_payload

        stream_record = requests.get(f"{router_env.url}/sessions/{stream_sid}", timeout=5.0).json()["records"][0]
        non_stream_record = requests.get(f"{router_env.url}/sessions/{non_stream_sid}", timeout=5.0).json()["records"][
            0
        ]
        assert stream_record["request"] == non_stream_record["request"]
        assert (
            stream_record["response"]["choices"][0]["message"]
            == non_stream_record["response"]["choices"][0]["message"]
        )
        assert (
            stream_record["response"]["choices"][0]["meta_info"]
            == non_stream_record["response"]["choices"][0]["meta_info"]
        )

    def test_stream_tool_calls_single_chunk_with_index(self, router_env):
        session_id = _create_session(router_env.url)

        def tool_call_process_fn(prompt: str) -> ProcessResult:
            return ProcessResult(
                text=(
                    '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Beijing"}}\n</tool_call>\n<tool_call>\n{"name": "get_time", "arguments": {"timezone": "UTC"}}\n</tool_call>'
                )
            )

        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_time",
                    "parameters": {"type": "object", "properties": {"timezone": {"type": "string"}}},
                },
            },
        ]

        with patch.object(router_env.backend, "process_fn", new=tool_call_process_fn):
            resp = _post_chat(router_env.url, session_id, {"messages": self.MESSAGES, "tools": tools, "stream": True})

        assert resp.status_code == 200
        chunk = json.loads(_parse_sse(resp.text)[0])
        [chunk_choice] = chunk["choices"]
        assert chunk_choice["finish_reason"] == "tool_calls"
        tool_calls = chunk_choice["delta"]["tool_calls"]
        assert [tool_call["index"] for tool_call in tool_calls] == [0, 1]
        assert [tool_call["function"]["name"] for tool_call in tool_calls] == ["get_weather", "get_time"]
        for tool_call in tool_calls:
            json.loads(tool_call["function"]["arguments"])

    def test_stream_passes_through_usage_and_length_finish_reason(self, router_env):
        session_id = _create_session(router_env.url)
        fixture_response = MockSGLangServer._compute_chat_completions_response

        def length_with_usage(self, payload: dict) -> dict:
            response = fixture_response(self, payload)
            response["choices"][0]["finish_reason"] = "length"
            response["usage"] = {"prompt_tokens": 5, "completion_tokens": 7, "total_tokens": 12}
            return response

        with patch.object(MockSGLangServer, "_compute_chat_completions_response", new=length_with_usage):
            resp = _post_chat(router_env.url, session_id, {"messages": self.MESSAGES, "stream": True})

        assert resp.status_code == 200
        chunk = json.loads(_parse_sse(resp.text)[0])
        assert chunk["choices"][0]["finish_reason"] == "length"
        assert chunk["usage"] == {"prompt_tokens": 5, "completion_tokens": 7, "total_tokens": 12}

    def test_stream_backend_error_passes_through_json(self, router_env):
        session_id = _create_session(router_env.url)

        async def reject(self, request, compute_fn):
            return JSONResponse(content={"error": "context too long"}, status_code=400)

        with patch.object(MockSGLangServer, "_handle_generate_like_request", new=reject):
            resp = _post_chat(router_env.url, session_id, {"messages": self.MESSAGES, "stream": True})

        assert resp.status_code == 400
        assert resp.headers["content-type"].startswith("application/json")
        assert resp.json() == {"error": "context too long"}
        records = requests.get(f"{router_env.url}/sessions/{session_id}", timeout=5.0).json()["records"]
        assert records == []

    def test_stream_false_keeps_json_response(self, router_env):
        session_id = _create_session(router_env.url)
        resp = _post_chat(router_env.url, session_id, {"messages": self.MESSAGES, "stream": False})
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("application/json")
        assert resp.json()["choices"][0]["message"]["content"]

    def test_streaming_client_multi_turn_passes_prefix_check(self, router_env):
        """The rebuilt assistant message must survive the next turn's TITO prefix check."""
        session_id = _create_session(router_env.url)
        url = f"{router_env.url}/sessions/{session_id}/v1/chat/completions"

        async def run():
            async with httpx.AsyncClient(timeout=10) as client:
                first = await stream_chat_completions(client, url, {"messages": self.MESSAGES}, label="turn 1")
                messages = [
                    *self.MESSAGES,
                    first["choices"][0]["message"],
                    {"role": "tool", "content": "ok", "tool_call_id": "t0"},
                ]
                second = await stream_chat_completions(client, url, {"messages": messages}, label="turn 2")
                return first, second

        first, second = asyncio.run(run())
        assert first["choices"][0]["message"]["content"]
        assert second["choices"][0]["message"]["content"]
        # Turn 2 extended (not rolled back) the session: both records are kept.
        records = requests.get(f"{router_env.url}/sessions/{session_id}", timeout=5.0).json()["records"]
        assert len(records) == 2

    def test_streaming_client_rebuilt_tool_calls_match_stored(self, router_env):
        """Rebuilt tool_calls must match the stored assistant under strict_message_matches.

        The stored message keeps SGLang's wire shape (tool_calls carry
        ``index``); a protocol-faithful streaming client drops that
        streaming-only key when rebuilding.  The server's own comparison
        (``strict_message_matches``) must treat the two as equal — dict equality is
        deliberately NOT the contract."""
        session_id = _create_session(router_env.url)
        url = f"{router_env.url}/sessions/{session_id}/v1/chat/completions"

        def tool_call_process_fn(prompt: str) -> ProcessResult:
            return ProcessResult(
                text=(
                    '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Beijing"}}\n</tool_call>\n'
                    '<tool_call>\n{"name": "get_time", "arguments": {"timezone": "UTC"}}\n</tool_call>'
                )
            )

        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_time",
                    "parameters": {"type": "object", "properties": {"timezone": {"type": "string"}}},
                },
            },
        ]

        async def run():
            async with httpx.AsyncClient(timeout=10) as client:
                return await stream_chat_completions(
                    client, url, {"messages": self.MESSAGES, "tools": tools}, label="tool turn"
                )

        with patch.object(router_env.backend, "process_fn", new=tool_call_process_fn):
            response = asyncio.run(run())

        rebuilt_message = response["choices"][0]["message"]
        record = requests.get(f"{router_env.url}/sessions/{session_id}", timeout=5.0).json()["records"][0]
        stored_message = record["response"]["choices"][0]["message"]
        # Mock fidelity guard: the stored wire shape carries index, the rebuilt drops it.
        assert all("index" in tool_call for tool_call in stored_message["tool_calls"])
        assert all("index" not in tool_call for tool_call in rebuilt_message["tool_calls"])
        assert strict_message_matches(stored_message, rebuilt_message)
        # Template-relevant substance survives the round-trip exactly.
        assert [tool_call["function"] for tool_call in rebuilt_message["tool_calls"]] == [
            tool_call["function"] for tool_call in stored_message["tool_calls"]
        ]
        assert [tool_call["id"] for tool_call in rebuilt_message["tool_calls"]] == [
            tool_call["id"] for tool_call in stored_message["tool_calls"]
        ]

    def test_streaming_client_tool_call_turn_then_tool_result_continues(self, router_env):
        """Regression: a streamed tool-call turn must not roll back the next turn.

        This is the CPU incarnation of the stage-c multi-role e2e failure: the
        stored assistant carries SGLang-shaped tool_calls (with ``index``), the
        client replays the SSE-rebuilt message (without it), and the follow-up
        tool_result request must extend the session instead of dying with
        HTTP 400 ``rollback failed``."""
        session_id = _create_session(router_env.url)
        url = f"{router_env.url}/sessions/{session_id}/v1/chat/completions"

        def tool_then_text_process_fn(prompt: str) -> ProcessResult:
            if "TOOL_SENTINEL_42" in prompt:
                return ProcessResult(text="Final answer after tool.")
            return ProcessResult(
                text='<tool_call>\n{"name": "get_weather", "arguments": {"city": "Beijing"}}\n</tool_call>'
            )

        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                },
            },
        ]

        async def run():
            async with httpx.AsyncClient(timeout=10) as client:
                first = await stream_chat_completions(
                    client, url, {"messages": self.MESSAGES, "tools": tools}, label="tool turn"
                )
                assistant = first["choices"][0]["message"]
                messages = [
                    *self.MESSAGES,
                    assistant,
                    {
                        "role": "tool",
                        "content": "TOOL_SENTINEL_42",
                        "tool_call_id": assistant["tool_calls"][0]["id"],
                    },
                ]
                second = await stream_chat_completions(
                    client, url, {"messages": messages, "tools": tools}, label="tool_result turn"
                )
                return first, second

        with patch.object(router_env.backend, "process_fn", new=tool_then_text_process_fn):
            first, second = asyncio.run(run())

        assert first["choices"][0]["finish_reason"] == "tool_calls"
        assert second["choices"][0]["message"]["content"] == "Final answer after tool."
        # Turn 2 extended (not rolled back) the session: both records are kept.
        records = requests.get(f"{router_env.url}/sessions/{session_id}", timeout=5.0).json()["records"]
        assert len(records) == 2

    def test_openai_sdk_accumulates_fake_stream(self, router_env):
        openai = pytest.importorskip("openai")

        non_stream_sid = _create_session(router_env.url)
        stream_sid = _create_session(router_env.url)

        expected = _post_chat(router_env.url, non_stream_sid, {"messages": self.MESSAGES}).json()
        expected_content = expected["choices"][0]["message"]["content"]

        client = openai.OpenAI(
            base_url=f"{router_env.url}/sessions/{stream_sid}/v1", api_key="not-used", max_retries=0
        )
        stream = client.chat.completions.create(model="mock-model", messages=self.MESSAGES, stream=True)
        content = ""
        finish_reason = None
        for chunk in stream:
            [choice] = chunk.choices
            if choice.delta.content:
                content += choice.delta.content
            if choice.finish_reason:
                finish_reason = choice.finish_reason
        assert content == expected_content
        assert finish_reason == "stop"


# ── additional R3: request offsets and retained routing ──


@contextmanager
def _serve_router(extra_args: dict | None = None):
    """A dedicated v1 SessionServer for tests that flip args router_env's
    class-scoped fixture pins (routing replay, pause_generation_mode)."""

    def process_fn(prompt: str) -> ProcessResult:
        return ProcessResult(text="ok", finish_reason="stop")

    with with_mock_server(process_fn=process_fn) as backend:
        defaults = {
            "hf_checkpoint": "Qwen/Qwen3-0.6B",
            "apply_chat_template_kwargs": {"enable_thinking": False},
            "tito_model": "default",
            "allow_stop_token_replace": False,
            "allow_truncated_continuation": False,
            "pause_generation_mode": "retract",
        }
        config = make_session_server_config(
            backend_url=backend.url,
            timeout=30,
            instance_id=uuid.uuid4().hex,
            **(defaults | (extra_args or {})),
        )
        server_obj = SessionServer(config)
        port = find_available_port(31000)
        server = UvicornThreadServer(server_obj.app, host="127.0.0.1", port=port)
        server.start()
        try:
            yield SimpleNamespace(url=f"http://127.0.0.1:{port}", backend=backend)
        finally:
            server.stop()


class TestUseAdditionR3:
    @pytest.mark.parametrize("mode", ["abort", "in_place", "retract"])
    def test_all_pause_modes_use_addition_r3(self, mode):
        config = make_session_server_config(hf_checkpoint=None, pause_generation_mode=mode)
        assert SessionServer(config).use_addition_r3 is True


class TestAdditionR3RequestOffset:
    MESSAGES = [{"role": "user", "content": "hi"}]

    def _accumulated(self, url: str, session_id: str) -> list[int]:
        data = requests.get(f"{url}/sessions/{session_id}", timeout=5.0).json()
        return data["metadata"]["accumulated_token_ids"]

    def _turn2_messages(self, first_response: dict, tool_content: str) -> list[dict]:
        return [
            *self.MESSAGES,
            first_response["choices"][0]["message"],
            {"role": "tool", "content": tool_content, "tool_call_id": "t0"},
        ]

    @pytest.mark.parametrize("mode", ["abort", "in_place", "retract"])
    def test_incremental_offsets_across_turns_and_rollback(self, mode):
        with _serve_router({"use_rollout_routing_replay": True, "pause_generation_mode": mode}) as env:
            session_id = _create_session(env.url)

            first = _post_chat(env.url, session_id, {"messages": self.MESSAGES})
            assert first.status_code == 200
            turn1_body = env.backend.request_log[-1]
            assert turn1_body["return_routed_experts"] is True
            assert turn1_body["routed_experts_start_len"] == 0
            checkpoint1 = self._accumulated(env.url, session_id)

            second = _post_chat(env.url, session_id, {"messages": self._turn2_messages(first.json(), "ok")})
            assert second.status_code == 200
            turn2_body = env.backend.request_log[-1]
            # The turn-1 checkpoint's prefix is stable, so only its last row is new.
            assert turn2_body["routed_experts_start_len"] == len(checkpoint1) - 1
            checkpoint2 = self._accumulated(env.url, session_id)
            assert len(checkpoint2) > len(checkpoint1)

            # Retrying turn 2 rolls back to checkpoint 1: the offset moves backward.
            retry = _post_chat(env.url, session_id, {"messages": self._turn2_messages(first.json(), "different")})
            assert retry.status_code == 200
            retry_body = env.backend.request_log[-1]
            assert retry_body["routed_experts_start_len"] == len(checkpoint1) - 1
            assert len(checkpoint1) - 1 < len(checkpoint2) - 1

            # The exact offset each successful turn used is persisted on its record.
            records = requests.get(f"{env.url}/sessions/{session_id}", timeout=5.0).json()["records"]
            assert [r["request"]["routed_experts_start_len"] for r in records] == [0, len(checkpoint1) - 1]

    @pytest.mark.parametrize("mode", ["abort", "in_place", "retract"])
    def test_without_replay_sends_false_flag_and_no_start_len(self, mode):
        with _serve_router({"pause_generation_mode": mode}) as env:
            session_id = _create_session(env.url)
            assert _post_chat(env.url, session_id, {"messages": self.MESSAGES}).status_code == 200
            body = env.backend.request_log[-1]
            # The launch flag is authoritative: off means an explicit False, never a client-provided value.
            assert body["return_routed_experts"] is False
            assert "routed_experts_start_len" not in body


class TestRoutingReplayForcing:
    """Routing replay forcing keys each turn by its session and fails closed on a refused or unforced turn."""

    MESSAGES = [{"role": "user", "content": "hi"}]
    FORCING = {"use_rollout_routing_replay": True, "use_rollout_routing_replay_forcing": True}

    @staticmethod
    def _collect(url: str, session_id: str):
        response = requests.post(f"{url}/sessions/{session_id}/samples", json={}, timeout=10.0)
        assert response.status_code == 200, response.text
        return decode_samples_and_merge_input_sample(response.content, Sample())

    def test_every_turn_sends_its_session_key_and_the_engine_counters_reach_the_sample(self):
        def retracted_process_fn(prompt: str) -> ProcessResult:
            return ProcessResult(text="ok", meta_info=ProcessResultMetaInfo(num_retractions=1))

        with _serve_router(self.FORCING) as env, patch.object(env.backend, "process_fn", new=retracted_process_fn):
            session_id = _create_session(env.url)
            first = _post_chat(env.url, session_id, {"messages": self.MESSAGES})
            tool_turn = {"role": "tool", "content": "ok", "tool_call_id": "t0"}
            messages = [*self.MESSAGES, first.json()["choices"][0]["message"], tool_turn]
            assert _post_chat(env.url, session_id, {"messages": messages}).status_code == 200

            bodies = env.backend.request_log[-2:]
            assert [body["routed_experts_session_key"] for body in bodies] == [session_id, session_id]
            # Turn 2 asks only for new rows (addition R3), and the held prefix is what forcing keys on.
            held_tokens = bodies[1]["routed_experts_start_len"]
            assert held_tokens > 0
            [sample] = self._collect(env.url, session_id).samples
            segments = sample.metadata["lifecycle"]
            assert [segment["routed_experts_forcing"]["held_tokens"] for segment in segments] == [0, held_tokens]
            assert [segment["num_retractions"] for segment in segments] == [1, 1]

    @staticmethod
    def _engine_reply(abort_message, counters):
        original_reply = MockSGLangServer._compute_chat_completions_response

        def broken_reply(self, payload: dict) -> dict:
            response = original_reply(self, payload)
            choice = response["choices"][0]
            if abort_message is not None:
                choice.update(finish_reason="abort", meta_info={"finish_reason": {"message": abort_message}})
            elif counters is None:
                del choice["meta_info"]["routed_experts_forcing"]
            else:
                choice["meta_info"]["routed_experts_forcing"] = counters
            return response

        return patch.object(MockSGLangServer, "_compute_chat_completions_response", new=broken_reply)

    @pytest.mark.parametrize(
        ("abort_message", "counters"),
        [
            ("routed_experts_forcing_disabled: start the server with forcing", None),
            ("routed_experts_forcing_requires_return_routed_experts: set return_routed_experts", None),
            (None, None),  # the key never reached a forcing engine, e.g. a router that drops it
            (None, {"held_tokens": 0, "forced_tokens": 0}),
        ],
    )
    def test_forcing_that_never_reached_the_engine_stops_the_rollout(self, abort_message, counters):
        """Every session would be refused the same way, so the turn and /samples answer 424 and the rollout stops."""
        with self._engine_reply(abort_message, counters), _serve_router(self.FORCING) as env:
            session_id = _create_session(env.url)
            assert _post_chat(env.url, session_id, {"messages": self.MESSAGES}).status_code == 424
            num_engine_requests = len(env.backend.request_log)
            assert _post_chat(env.url, session_id, {"messages": self.MESSAGES}).status_code == 424
            assert len(env.backend.request_log) == num_engine_requests
            response = requests.post(f"{env.url}/sessions/{session_id}/samples", json={}, timeout=10.0)
            assert response.status_code == 424
            assert "routed_experts" in response.text

    @pytest.mark.parametrize(
        ("abort_message", "counters", "refused"),
        [
            ("routed_experts_missing: held=0 requested=5", None, True),
            (None, {"held_tokens": 4, "forced_tokens": 2, "unforced_tokens": 2}, True),
            ("Abort by the scheduler", None, False),
        ],
    )
    def test_an_unforced_or_refused_turn_fails_closed(self, abort_message, counters, refused):
        with self._engine_reply(abort_message, counters), _serve_router(self.FORCING) as env:
            session_id = _create_session(env.url)
            assert _post_chat(env.url, session_id, {"messages": self.MESSAGES}).status_code == 503
            # A retry cannot revive a refused session, so it is answered without reaching the engine.
            num_engine_requests = len(env.backend.request_log)
            assert _post_chat(env.url, session_id, {"messages": self.MESSAGES}).status_code == 503
            assert (len(env.backend.request_log) == num_engine_requests) is refused
            reply = self._collect(env.url, session_id)
            assert reply.samples == []
            assert (reply.empty_reason == "routing_replay_forcing_refused") is refused
            assert reply.session_metadata.get(FORCING_REFUSED_TURNS_KEY) == (1 if refused else None)


class TestSessionExtraKey:
    MESSAGES = [{"role": "user", "content": "partition me"}]
    KEY = "train:-:7"

    def test_v1_refuses_a_session_carrying_a_kv_cache_namespace(self, router_env):
        """Only session server v2 stamps the namespace, so v1 must refuse it rather than silently drop it."""
        response = requests.post(f"{router_env.url}/sessions", json={"extra_key": self.KEY}, timeout=5.0)

        assert response.status_code == 500

    @pytest.mark.parametrize(
        ("client_body", "expected_extra_key"),
        [({"extra_key": "mine"}, "mine"), ({}, None)],
        ids=["client_key_untouched", "nothing_injected"],
    )
    def test_an_unkeyed_session_proxies_the_client_key_as_is(self, router_env, client_body, expected_extra_key):
        """With the partition off the session is unkeyed, so the server neither rewrites nor injects extra_key."""
        session_id = _create_session(router_env.url)

        response = _post_chat(router_env.url, session_id, {"messages": self.MESSAGES, **client_body})

        assert response.status_code == 200
        assert router_env.backend.request_log[-1].get("extra_key") == expected_extra_key

    def test_an_empty_body_still_creates_a_session(self, router_env):
        """POST /sessions with no body at all is the unkeyed create."""
        response = requests.post(f"{router_env.url}/sessions", data=b"", timeout=5.0)

        assert response.status_code == 200
        assert len(response.json()["session_id"]) == 32


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_retract_samples_preserve_decode_time_routing(version, monkeypatch):
    original_response = MockSGLangServer._compute_chat_completions_response
    turn = 0

    def response_with_routing(self, payload):
        nonlocal turn
        turn += 1
        response = original_response(self, payload)
        meta = response["choices"][0]["meta_info"]
        rows = len(payload["input_ids"]) + len(meta["output_token_logprobs"]) - 1
        # Later prefills route the same prefix differently; retained decode rows must win.
        routing = np.full((rows, 2, 2), turn, dtype=np.int32)
        patch_rows = routing[payload.get("routed_experts_start_len", 0) :]
        meta["routed_experts"] = base64.b64encode(patch_rows.tobytes()).decode("ascii")
        return response

    monkeypatch.setattr(MockSGLangServer, "_compute_chat_completions_response", response_with_routing)
    with _serve_router(
        {
            "use_session_server": version,
            "use_rollout_routing_replay": True,
            "pause_generation_mode": "retract",
            "num_layers": 2,
            "moe_router_topk": 2,
            "session_sample_picker_path": "miles.rollout.session.v2.picker_hub.drop_same_prompt_retries",
            "session_sample_postprocessor_path": "miles.rollout.session.v2.postprocessor_hub.default_postprocess",
        }
    ) as env:
        env.backend.process_fn = lambda prompt: ProcessResult(text="one two three", finish_reason="stop")
        session_id = _create_session(env.url)
        endpoint = f"{env.url}/sessions/{session_id}"
        messages = [{"role": "user", "content": "hi"}]
        first = _post_chat(env.url, session_id, {"messages": messages})
        assert first.status_code == 200, first.text
        checkpoint = requests.get(endpoint, timeout=5.0).json()["metadata"]["accumulated_token_ids"]
        first_rows = len(checkpoint) - 1

        messages.extend([first.json()["choices"][0]["message"], {"role": "user", "content": "continue"}])
        second = _post_chat(env.url, session_id, {"messages": messages})
        assert second.status_code == 200, second.text
        final_tokens = requests.get(endpoint, timeout=5.0).json()["metadata"]["accumulated_token_ids"]
        response = requests.post(f"{endpoint}/samples", json={"max_seq_len": None}, timeout=5.0)
        assert response.status_code == 200, response.text
        (sample,) = decode_samples_and_merge_input_sample(response.content, Sample()).samples

        expected = np.full((len(final_tokens) - 1, 2, 2), 2, dtype=np.int32)
        expected[:first_rows] = 1
        assert sample.tokens == final_tokens
        np.testing.assert_array_equal(sample.rollout_routed_experts, expected)


def _fake_502(body: bytes, *, transport_error: str | None = "other", error: str = "lost") -> dict:
    return {
        "request_body": body,
        "response_body": json.dumps({"error": error}).encode(),
        "status_code": 502,
        "headers": {"content-type": "application/json"},
        "transport_error": transport_error,
    }


def test_a_turn_lost_in_transport_is_retried_and_recorded_once(router_env):
    proxy, lost = SessionServer.do_proxy, []

    async def lose_the_first_turn(self, request, path, *, body, headers):
        if path == "v1/chat/completions" and not lost:
            lost.append(path)
            return _fake_502(body)
        return await proxy(self, request, path, body=body, headers=headers)

    session_id = _create_session(router_env.url)
    with (
        patch.object(SessionServer, "do_proxy", lose_the_first_turn),
        patch.object(session_core, "_PROXY_TURN_RETRY_DELAY", 0),
    ):
        response = _post_chat(router_env.url, session_id, {"messages": [{"role": "user", "content": "hi"}]})

    records = requests.get(f"{router_env.url}/sessions/{session_id}", timeout=5.0).json()["records"]
    assert (response.status_code, len(lost), len(records)) == (200, 1, 1)


@pytest.mark.parametrize(
    ("result_extra", "expected_no_retry"),
    [({"transport_error": None}, "false"), ({}, None)],
    ids=["local_timeout_marks_no_retry", "upstream_502_stays_retryable"],
)
def test_non_retryable_502_sets_no_retry_only_for_local_transport_errors(router_env, result_extra, expected_no_retry):
    calls = []

    async def respond_502(self, request, path, *, body, headers):
        calls.append(path)
        return {
            "request_body": body,
            "response_body": b'{"error": "bad gateway"}',
            "status_code": 502,
            "headers": {"content-type": "application/json"},
            **result_extra,
        }

    session_id = _create_session(router_env.url)
    with patch.object(SessionServer, "do_proxy", respond_502):
        failed = _post_chat(router_env.url, session_id, {"messages": [{"role": "user", "content": "hi"}]})
    assert (failed.status_code, len(calls), failed.headers.get(NO_RETRY_HEADER)) == (502, 1, expected_no_retry)


@pytest.mark.asyncio
async def test_openai_sdk_does_not_retry_502_with_no_retry_header(router_env):
    openai = pytest.importorskip("openai")
    calls = []

    async def respond_502(self, request, path, *, body, headers):
        calls.append(path)
        return _fake_502(body, transport_error=None, error="timed out")

    session_id = _create_session(router_env.url)
    client = openai.AsyncOpenAI(base_url=f"{router_env.url}/sessions/{session_id}/v1", api_key="test")
    assert client.max_retries > 0
    try:
        with patch.object(SessionServer, "do_proxy", respond_502):
            with pytest.raises(openai.InternalServerError):
                await client.chat.completions.create(model="mock-model", messages=[{"role": "user", "content": "hi"}])
    finally:
        await client.close()

    assert len(calls) == 1


def test_exhausted_transport_retries_sets_no_retry_header(router_env):
    calls = []

    async def always_lost(self, request, path, *, body, headers):
        calls.append(path)
        return _fake_502(body, error="backend lost")

    session_id = _create_session(router_env.url)
    with (
        patch.object(SessionServer, "do_proxy", always_lost),
        patch.object(session_core, "_PROXY_TURN_RETRY_DELAY", 0),
    ):
        failed = _post_chat(router_env.url, session_id, {"messages": [{"role": "user", "content": "hi"}]})
    assert (failed.status_code, len(calls), failed.headers.get(NO_RETRY_HEADER)) == (502, 60, "false")


@pytest.mark.asyncio
async def test_proxy_turn_stops_retrying_when_session_closes_during_sleep():
    calls = 0

    async def always_lost(request, path, *, body, headers):
        nonlocal calls
        calls += 1
        return _fake_502(body)

    core = SessionCore(SimpleNamespace(do_proxy=always_lost), registry=None, config=None)
    session = SimpleNamespace(closing=False)

    async def close_on_sleep(_delay):
        session.closing = True

    try:
        with patch.object(session_core.asyncio, "sleep", close_on_sleep):
            result = await core._proxy_turn(
                session, method="POST", query="", body=b"{}", headers={}, request_body={}, max_retries=5
            )
    finally:
        await core.close()

    assert (result["status_code"], calls, result["headers"].get(NO_RETRY_HEADER)) == (502, 1, "false")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("transport_error", "expected_status", "expected_calls", "expected_no_retry"),
    [("other", 502, 1, "false"), ("connect", 200, 2, None)],
    ids=["post_dispatch_not_retried", "connect_error_retried"],
)
@pytest.mark.parametrize("request_body", [{OUTPUT_STORE_REQUEST_KEY: True}, {"routed_experts_session_key": "s"}])
async def test_stateful_turn_retries_only_connect_errors(
    transport_error, expected_status, expected_calls, expected_no_retry, request_body
):
    calls = 0

    async def fake_proxy(request, path, *, body, headers):
        nonlocal calls
        calls += 1
        if calls == 1:
            return _fake_502(body, transport_error=transport_error)
        return {"status_code": 200, "headers": {}, "response_body": b"{}"}

    core = SessionCore(SimpleNamespace(do_proxy=fake_proxy), registry=None, config=None)
    try:
        with patch.object(session_core, "_PROXY_TURN_RETRY_DELAY", 0):
            result = await core._proxy_turn(
                SimpleNamespace(closing=False),
                method="POST",
                query="",
                body=b"{}",
                headers={},
                request_body=request_body,
            )
    finally:
        await core.close()

    assert (result["status_code"], calls, result["headers"].get(NO_RETRY_HEADER)) == (
        expected_status,
        expected_calls,
        expected_no_retry,
    )


class TestSessionMaxSeqLen:
    def test_v1_refuses_a_session_carrying_a_max_seq_len(self, router_env):
        """Only session server v2 fits turns to the limit, so v1 must refuse it rather than silently drop it."""
        response = requests.post(f"{router_env.url}/sessions", json={"max_seq_len": 4096}, timeout=5.0)

        assert response.status_code == 500


class TestSessionPriority:
    MESSAGES = [{"role": "user", "content": "prioritize me"}]

    @pytest.mark.parametrize(
        ("session_priority", "client_body", "expected"),
        [
            (0, {}, 0),
            (3, {"priority": 99}, 3),
            (None, {"priority": 99}, 99),
        ],
        ids=["absent", "overrides_client", "session_unset"],
    )
    def test_session_priority_is_forwarded_and_overrides_client_priority(
        self, router_env, session_priority, client_body, expected
    ):
        session_id = _create_session(router_env.url, priority=session_priority)

        response = _post_chat(router_env.url, session_id, {"messages": self.MESSAGES, **client_body})

        assert response.status_code == 200
        assert router_env.backend.request_log[-1]["priority"] == expected
