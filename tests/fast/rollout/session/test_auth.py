"""Authentication and route isolation for the standalone session server."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest
import requests
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from tests.fast.fixtures.session_fixtures import make_session_server_config
from tests.fast.fixtures.sglang_config_fixtures import make_sglang_config

from miles.rollout.base_types import GenerateFnInput
from miles.rollout.generate_hub import agentic_tool_call
from miles.rollout.session.auth import (
    SESSION_AUTH_TOKEN_ENV,
    SESSION_AUTH_TOKEN_FILE_ENV,
    _resolve_control_token_cached,
    extract_request_token,
    resolve_control_token,
    resolve_control_token_cached,
    tokens_match,
)
from miles.rollout.session.server import SessionServer
from miles.rollout.session.types import SessionServerInstance
from miles.utils.http_utils import find_available_port
from miles.utils.test_utils.mock_sglang_server import MockSGLangServer, ProcessResult, with_mock_server
from miles.utils.test_utils.uvicorn_thread_server import UvicornThreadServer
from miles.utils.types import Sample

_CONTROL_TOKEN = "control-token-secret-123"


@pytest.fixture(autouse=True)
def _isolate_session_auth_env(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv(SESSION_AUTH_TOKEN_ENV, raising=False)
    monkeypatch.delenv(SESSION_AUTH_TOKEN_FILE_ENV, raising=False)
    _resolve_control_token_cached.cache_clear()


class TestTokenResolution:
    def test_precedence_prefers_explicit_file_over_env_and_env_file(self, tmp_path, monkeypatch):
        """An explicit CLI token file must win over ambient env vars."""
        explicit_file = tmp_path / "explicit"
        explicit_file.write_text("from-flag\n")
        env_file = tmp_path / "env_file"
        env_file.write_text("from-env-file\n")
        monkeypatch.setenv(SESSION_AUTH_TOKEN_ENV, "from-env")
        monkeypatch.setenv(SESSION_AUTH_TOKEN_FILE_ENV, str(env_file))

        assert resolve_control_token(str(explicit_file)) == "from-flag"
        assert resolve_control_token() == "from-env"

        monkeypatch.delenv(SESSION_AUTH_TOKEN_ENV)
        assert resolve_control_token() == "from-env-file"

    def test_missing_explicit_file_fails_closed_even_when_env_is_set(self, tmp_path, monkeypatch):
        """A broken --session-server-auth-token-file must not silently fall back to an env token."""
        monkeypatch.setenv(SESSION_AUTH_TOKEN_ENV, "from-env")
        with pytest.raises(ValueError, match="--session-server-auth-token-file"):
            resolve_control_token(str(tmp_path / "missing"))

    @pytest.mark.parametrize("bad_value", ["", "   \n", "line1\nline2", "tok\rinjected", "non-ascii-\u00ff"])
    def test_empty_multiline_or_non_ascii_tokens_are_rejected(self, tmp_path, bad_value: str):
        """Empty, CR/LF, or non-ASCII tokens cannot form valid Authorization headers."""
        token_file = tmp_path / "bad_token"
        token_file.write_text(bad_value, encoding="utf-8")
        with pytest.raises(ValueError):
            resolve_control_token(str(token_file))

    def test_cached_resolution_avoids_rereading_token_file(self, tmp_path):
        """Rollout loops reuse the resolved control token without per-sample filesystem I/O."""
        token_file = tmp_path / "cached_token"
        token_file.write_text("cached-secret\n")
        assert resolve_control_token_cached(str(token_file)) == "cached-secret"
        token_file.unlink()
        assert resolve_control_token_cached(str(token_file)) == "cached-secret"

    def test_missing_token_raises_actionable_error(self):
        with pytest.raises(ValueError, match="MILES_SESSION_SERVER_AUTH_TOKEN"):
            resolve_control_token()


class TestExtractRequestToken:
    @pytest.mark.parametrize(
        ("headers", "expected"),
        [
            ({"Authorization": "Bearer tok-1"}, "tok-1"),
            ({"authorization": "bearer   tok-2  "}, "tok-2"),
            ({"x-api-key": "tok-3"}, "tok-3"),
            ({"X-API-Key": "tok-4", "Authorization": "Bearer tok-4"}, "tok-4"),
            ({"Authorization": "Basic abc", "x-api-key": "tok-5"}, "tok-5"),
            ({"Authorization": "Bearer tok-a", "x-api-key": "tok-b"}, None),
            ({"Authorization": "Bearer   "}, None),
            ({}, None),
        ],
        ids=[
            "bearer",
            "case-insensitive-bearer",
            "x-api-key",
            "matching-both",
            "non-bearer-falls-back-to-api-key",
            "conflicting-headers-rejected",
            "blank-bearer",
            "missing",
        ],
    )
    def test_extracts_or_rejects_headers(self, headers: dict[str, str], expected: str | None):
        assert extract_request_token(headers) == expected

    def test_non_ascii_credentials_do_not_raise(self):
        """Latin-1 header bytes above 0x7f must fail comparison cleanly instead of raising TypeError."""
        assert extract_request_token({"Authorization": "Bearer \xff", "x-api-key": "other"}) is None
        assert extract_request_token({"Authorization": "Bearer \xff", "x-api-key": "\xff"}) == "\xff"
        assert tokens_match("\xff", "expected-ascii-token") is False


def _start_session_server(*, version: str, auth: bool, token_file: str | None = None):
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
        }
        return response

    seen_backend_headers: list[dict[str, str]] = []
    original_do_proxy = SessionServer.do_proxy

    async def recording_do_proxy(self, request, path, *, body, headers):
        seen_backend_headers.append(dict(headers))
        return await original_do_proxy(self, request, path, body=body, headers=headers)

    patch_chat = patch.object(MockSGLangServer, "_compute_chat_completions_response", new=patched_chat_response)
    patch_proxy = patch.object(SessionServer, "do_proxy", new=recording_do_proxy)
    patch_chat.start()
    patch_proxy.start()
    backend_cm = with_mock_server(process_fn=process_fn)
    backend = backend_cm.__enter__()
    config = make_session_server_config(
        backend_url=backend.url,
        hf_checkpoint="Qwen/Qwen3-0.6B",
        apply_chat_template_kwargs={"enable_thinking": False},
        tito_model="default",
        use_session_server=version,
        session_server_auth=auth,
        session_server_auth_token_file=token_file,
        session_sample_picker_path=(
            "miles.rollout.session.v2.picker_hub.drop_same_prompt_retries" if version == "v2" else None
        ),
        session_sample_postprocessor_path=(
            "miles.rollout.session.v2.postprocessor_hub.default_postprocess" if version == "v2" else None
        ),
    )
    server_obj = SessionServer(config)
    port = find_available_port(31400)
    http_server = UvicornThreadServer(server_obj.app, host="127.0.0.1", port=port)
    http_server.start()

    def stop():
        http_server.stop()
        backend_cm.__exit__(None, None, None)
        patch_proxy.stop()
        patch_chat.stop()

    return SimpleNamespace(url=f"http://127.0.0.1:{port}", seen_headers=seen_backend_headers, stop=stop)


def test_session_server_fails_closed_at_startup_when_auth_token_missing():
    """Starting an authenticated server without a control token must fail immediately."""
    with pytest.raises(ValueError, match="no control token"):
        SessionServer(make_session_server_config(session_server_auth=True))


def test_raw_proxy_rejects_unknown_session_even_without_auth():
    """SessionCore.proxy must not forward requests for nonexistent sessions to the inference backend."""
    upstream_hits: list[str] = []
    backend_app = FastAPI()

    @backend_app.api_route("/{path:path}", methods=["GET", "POST"])
    async def catch_all(request: Request, path: str):
        upstream_hits.append(path)
        return JSONResponse({"forwarded": path})

    backend_port = find_available_port(31600)
    backend = UvicornThreadServer(backend_app, host="127.0.0.1", port=backend_port)
    backend.start()
    try:
        config = make_session_server_config(
            backend_url=f"http://127.0.0.1:{backend_port}",
            hf_checkpoint="Qwen/Qwen3-0.6B",
            apply_chat_template_kwargs={"enable_thinking": False},
        )
        session_port = find_available_port(31700)
        session_srv = UvicornThreadServer(SessionServer(config).app, host="127.0.0.1", port=session_port)
        session_srv.start()
        try:
            url = f"http://127.0.0.1:{session_port}"
            resp = requests.post(f"{url}/sessions/nonexistent/v1/completions", json={"prompt": "hi"}, timeout=5.0)
            assert resp.status_code == 404
            assert upstream_hits == []

            sid = requests.post(f"{url}/sessions", json={}, timeout=5.0).json()["session_id"]
            proxy_reply = requests.get(f"{url}/sessions/{sid}/v1/models", timeout=5.0)
            assert proxy_reply.status_code == 200
            assert upstream_hits == ["v1/models"]
        finally:
            session_srv.stop()
    finally:
        backend.stop()


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_authenticated_server_separates_control_and_per_session_inference(tmp_path, version: str):
    """Control routes require the control token; inference routes require that specific session's api_key."""
    token_file = tmp_path / "control_token"
    token_file.write_text(f"{_CONTROL_TOKEN}\n")
    env = _start_session_server(version=version, auth=True, token_file=str(token_file))
    control_headers = {"Authorization": f"Bearer {_CONTROL_TOKEN}"}
    try:
        for doc_path in ("/docs", "/redoc", "/openapi.json"):
            assert requests.get(f"{env.url}{doc_path}", timeout=5.0).status_code == 404

        assert requests.get(f"{env.url}/health", timeout=5.0).status_code == 401
        assert requests.post(f"{env.url}/sessions", json={}, timeout=5.0).status_code == 401

        assert requests.get(f"{env.url}/health", headers=control_headers, timeout=5.0).status_code == 200
        session_a = requests.post(f"{env.url}/sessions", json={}, headers=control_headers, timeout=5.0).json()
        session_b = requests.post(f"{env.url}/sessions", json={}, headers=control_headers, timeout=5.0).json()
        assert session_a["api_key"] and session_b["api_key"] and session_a["api_key"] != session_b["api_key"]

        session_a_headers = {"Authorization": f"Bearer {session_a['api_key']}"}
        session_b_headers = {"x-api-key": session_b["api_key"]}

        # A per-session api_key cannot touch any control route or raw session_proxy.
        for method, path in (
            ("GET", "/health"),
            ("POST", "/sessions"),
            ("GET", f"/sessions/{session_a['session_id']}"),
            ("DELETE", f"/sessions/{session_a['session_id']}"),
            ("POST", f"/sessions/{session_a['session_id']}/samples"),
            ("GET", f"/sessions/{session_a['session_id']}/v1/models"),
            ("POST", f"/sessions/{session_a['session_id']}/v1/completions"),
        ):
            control_reply = requests.request(
                method, f"{env.url}{path}", headers=session_a_headers, json={}, timeout=5.0
            )
            assert control_reply.status_code == 401, f"{method} {path} should reject per-session api_key"
            assert control_reply.headers.get("www-authenticate") == "Bearer"

        chat_body = {"model": "test", "messages": [{"role": "user", "content": "hello"}]}

        for bad_headers in (None, {"Authorization": "Bearer wrong"}, control_headers, session_b_headers):
            rejected_reply = requests.post(
                f"{env.url}/sessions/{session_a['session_id']}/v1/chat/completions",
                headers=bad_headers,
                json=chat_body,
                timeout=5.0,
            )
            assert rejected_reply.status_code == 401

        # Unknown session_id returns 401 so callers cannot enumerate live sessions.
        unknown_reply = requests.post(
            f"{env.url}/sessions/nonexistent/v1/chat/completions",
            headers=session_a_headers,
            json=chat_body,
            timeout=5.0,
        )
        assert unknown_reply.status_code == 401

        anthropic_rejected = requests.post(
            f"{env.url}/sessions/{session_a['session_id']}/v1/messages",
            headers=session_b_headers,
            json={"model": "test", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]},
            timeout=5.0,
        )
        assert anthropic_rejected.status_code == 401
        assert anthropic_rejected.json()["type"] == "error"

        bearer_reply = requests.post(
            f"{env.url}/sessions/{session_a['session_id']}/v1/chat/completions",
            headers=session_a_headers,
            json=chat_body,
            timeout=10.0,
        )
        assert bearer_reply.status_code == 200
        api_key_reply = requests.post(
            f"{env.url}/sessions/{session_b['session_id']}/v1/chat/completions",
            headers=session_b_headers,
            json=chat_body,
            timeout=10.0,
        )
        assert api_key_reply.status_code == 200
        assert len(env.seen_headers) == 2
        for forwarded in env.seen_headers:
            lowered = {k.lower() for k in forwarded}
            assert "authorization" not in lowered
            assert "x-api-key" not in lowered

        # Non-ASCII obs-text bytes in credential headers must return 401, never 500.
        non_ascii_resp = requests.get(f"{env.url}/health", headers={"x-api-key": "\xff"}, timeout=5.0)
        assert non_ascii_resp.status_code == 401
        assert (
            requests.post(
                f"{env.url}/sessions/{session_a['session_id']}/v1/chat/completions",
                headers={"Authorization": "Bearer \xff", "x-api-key": "other"},
                json=chat_body,
                timeout=5.0,
            ).status_code
            == 401
        )

        # Deleting a session immediately invalidates its api_key.
        assert (
            requests.delete(
                f"{env.url}/sessions/{session_a['session_id']}", headers=control_headers, timeout=5.0
            ).status_code
            == 204
        )
        after_delete = requests.post(
            f"{env.url}/sessions/{session_a['session_id']}/v1/chat/completions",
            headers=session_a_headers,
            json=chat_body,
            timeout=5.0,
        )
        assert after_delete.status_code == 401
    finally:
        env.stop()


def test_agentic_tool_call_wires_control_token_and_per_session_api_key_end_to_end(tmp_path, monkeypatch):
    """OpenAIEndpointTracer authenticates control ops and passes the per-session api_key without leaking it into metadata."""
    token_file = tmp_path / "control_token"
    token_file.write_text(f"{_CONTROL_TOKEN}\n")
    env = _start_session_server(version="v2", auth=True, token_file=str(token_file))
    received_keys: list[str | None] = []
    received_models: list[dict] = []

    async def fake_agent(base_url, prompt, request_kwargs, metadata, models, api_key=None, **kwargs):
        received_keys.append(api_key)
        received_models.append(models)
        assert "api_key" not in metadata
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(
                f"{base_url}/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json={"model": "test", "messages": [{"role": "user", "content": "hello"}]},
            )
            resp.raise_for_status()
        return {"agent_ok": True}

    monkeypatch.setattr(agentic_tool_call, "load_function", lambda _path: fake_agent)
    addr = env.url.removeprefix("http://")
    args = SimpleNamespace(
        session_server_instances=[SessionServerInstance(addr=addr)],
        custom_agent_function_path="fake.agent",
        custom_agent_function_mode="inline",
        max_seq_len=None,
        session_fit_max_seq_len=False,
        partial_rollout=False,
        use_session_server="v2",
        use_sampling_support_replay=False,
        rollout_temperature=1.0,
        rollout_top_p=1.0,
        rollout_top_k=-1,
        session_server_auth=True,
        session_server_auth_token_file=str(token_file),
        sglang=make_sglang_config(speculative_algorithm=None),
    )
    sample = Sample(
        group_index=0,
        index=0,
        prompt=[{"role": "user", "content": "hello"}],
        label="label",
        metadata={"source": "test"},
    )
    try:
        output = asyncio.run(
            agentic_tool_call.generate(
                GenerateFnInput(state=SimpleNamespace(args=args), sample=sample, sampling_params={}, evaluation=False)
            )
        )
        assert received_models == [{}]
        assert len(received_keys) == 1 and received_keys[0]
        assert len(output.samples) == 1
        assert "api_key" not in output.samples[0].metadata
        # Session was deleted by collect_samples; its key no longer works.
        sid = output.samples[0].metadata["session_id"]
        resp = requests.post(
            f"{env.url}/sessions/{sid}/v1/chat/completions",
            headers={"Authorization": f"Bearer {received_keys[0]}"},
            json={"model": "test", "messages": [{"role": "user", "content": "again"}]},
            timeout=5.0,
        )
        assert resp.status_code == 401
    finally:
        env.stop()
