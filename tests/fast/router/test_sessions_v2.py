"""HTTP tests for session server v2 (tree serving, --use-session-server v2).

The v1 HTTP surface keeps its own modules (test_sessions.py untouched at
base + test_sessions_v1_pins.py); everything here runs against a v2-flagged
server. The rollback pin classes mirror test_sessions_v1_pins.py so v1/v2
behavior stays byte-comparable.
"""

import asyncio
import base64
import json
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import requests
import safetensors.numpy
from fastapi.responses import JSONResponse
from tests.fast.fixtures.args_fixtures import sglang_router_args
from tests.fast.fixtures.sglang_config_fixtures import make_sglang_config
from tests.fast.router.test_sessions import _create_session, _post_chat

from miles.backends.megatron_utils.megatron_config import MegatronConfig
from miles.ray.rollout.metrics import _compute_r3_metrics
from miles.rollout.session.config import compute_session_server_config
from miles.rollout.session.errors import FORCING_REFUSED_TURNS_KEY
from miles.rollout.session.samples.codec import decode_samples_and_merge_input_sample
from miles.rollout.session.server import SessionServer
from miles.rollout.session.v2 import core as session_core_v2
from miles.utils.chat_template_utils.tito_tokenizer import TITOTokenizer
from miles.utils.function_registry import function_registry
from miles.utils.http_utils import find_available_port
from miles.utils.lora.utils import LORA_ADAPTER_NAME
from miles.utils.test_utils.mock_sglang_server import (
    MockSGLangServer,
    ProcessResult,
    ProcessResultMetaInfo,
    with_mock_server,
)
from miles.utils.test_utils.uvicorn_thread_server import UvicornThreadServer
from miles.utils.types import Sample, WeightVersionSpan


@contextmanager
def _serve_router(extra_args: dict | None = None):
    """A standalone v2 SessionServer with arg overrides."""

    def process_fn(prompt: str) -> ProcessResult:
        return ProcessResult(text=f"echo: {prompt}", finish_reason="stop")

    with with_mock_server(process_fn=process_fn) as backend:
        args_values = {
            "miles_router_timeout": 30,
            "hf_checkpoint": "Qwen/Qwen3-0.6B",
            "chat_template_path": None,
            "apply_chat_template_kwargs": {"enable_thinking": False},
            "tito_model": "default",
            "allow_stop_token_replace": False,
            "allow_truncated_continuation": False,
            "use_rollout_routing_replay": False,
            "use_rollout_routing_replay_forcing": False,
            "use_rollout_indexer_replay": False,
            "rollout_indexer_topk_num_streams": None,
            "replay_layer_splits": [],
            "use_sampling_support_replay": False,
            "use_output_store": False,
            "multimodal_token_space_processing": False,
            "shared_media_dir": None,
            "inline_media": False,
            "rollout_top_logprobs_num": 0,
            "rollout_sampling_logprobs_mode": "selected",
            "sglang": make_sglang_config(speculative_algorithm=None),
            "num_layers": None,
            "raw_megatron": MegatronConfig(trainers=[], base_args={}),
            "save_debug_trajectory_data": None,
            "lora_rank": 0,
            "lora_adapter_path": None,
            "lora_train_only": False,
            "use_session_server": "v2",
            "session_server_auth": False,
            "session_server_auth_token_file": None,
            "session_message_matcher": "strict",
            "session_server_instance_id": uuid.uuid4().hex,
            "pause_generation_mode": "retract",
            "session_sample_picker_path": "miles.rollout.session.v2.picker_hub.drop_same_prompt_retries",
            "session_sample_postprocessor_path": "miles.rollout.session.v2.postprocessor_hub.default_postprocess",
            **sglang_router_args("manual"),
        }
        args_values.update(extra_args or {})
        args = SimpleNamespace(**args_values)
        port = find_available_port(31000)
        config = compute_session_server_config(
            args,
            host="127.0.0.1",
            port=port,
            instance_id=args.session_server_instance_id,
            backend_url=backend.url,
        )
        server_obj = SessionServer(config)
        server = UvicornThreadServer(server_obj.app, host="127.0.0.1", port=port)
        server.start()
        try:
            yield SimpleNamespace(url=f"http://127.0.0.1:{port}", backend=backend, server=server_obj)
        finally:
            server.stop()


@pytest.fixture(scope="class")
def router_env():
    """v2 twin of test_sessions.router_env: same mock backend + R3 payloads,
    tree serving enabled."""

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
        with _serve_router() as env:
            yield env


class TestRequestChatTemplateKwargs:
    def test_override_reaches_render_and_backend(self, router_env):
        default_session = _create_session(router_env.url)
        resp = _post_chat(router_env.url, default_session, {"messages": [{"role": "user", "content": "hi"}]})
        assert resp.status_code == 200
        default_payload = router_env.backend.request_log[-1]
        assert default_payload["chat_template_kwargs"] == {"enable_thinking": False}

        override_session = _create_session(router_env.url)
        resp = _post_chat(
            router_env.url,
            override_session,
            {
                "messages": [{"role": "user", "content": "hi"}],
                "chat_template_kwargs": {"enable_thinking": True},
            },
        )
        assert resp.status_code == 200
        override_payload = router_env.backend.request_log[-1]
        assert override_payload["chat_template_kwargs"] == {"enable_thinking": True}
        assert override_payload["input_ids"] != default_payload["input_ids"]


def test_lora_adapter_reaches_backend():
    with _serve_router({"lora_rank": 8}) as env:
        session_id = _create_session(env.url)
        response = _post_chat(env.url, session_id, {"messages": [{"role": "user", "content": "hi"}]})

        assert response.status_code == 200
        assert env.backend.request_log[-1]["lora_path"] == LORA_ADAPTER_NAME


def test_proxy_chat_postprocesses_completion_before_commit(router_env, monkeypatch):
    calls = []
    committed_messages = []
    original_commit = session_core_v2.commit_generation

    def postprocess(self, *, choice, assistant_message, completion_token_ids, template_args):
        calls.append((choice, assistant_message, completion_token_ids, template_args))
        choice["message"] = {**assistant_message, "reasoning_content": "parsed"}
        return {**choice["message"], "_server_state": "stored"}

    def commit(*args, **kwargs):
        committed_messages.append(kwargs["assistant_message"])
        return original_commit(*args, **kwargs)

    monkeypatch.setattr(TITOTokenizer, "postprocess_completion", postprocess)
    monkeypatch.setattr(session_core_v2, "commit_generation", commit)
    session_id = _create_session(router_env.url)

    response = _post_chat(
        router_env.url,
        session_id,
        {"messages": [{"role": "user", "content": "hook once"}]},
    )

    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["reasoning_content"] == "parsed"
    assert "meta_info" not in response.json()["choices"][0]
    assert len(calls) == 1
    assert calls[0][2]
    assert committed_messages == [{**calls[0][1], "reasoning_content": "parsed", "_server_state": "stored"}]
    record = requests.get(f"{router_env.url}/sessions/{session_id}", timeout=5.0).json()["records"][0]
    assert record["response"]["choices"][0]["meta_info"] == calls[0][0]["meta_info"]


class TestHealth:
    def test_health_reports_configured_instance_id(self):
        """The v2 core is built with config.instance_id, so /health echoes the configured identity."""
        with _serve_router({"session_server_instance_id": "v2-instance-under-test"}) as env:
            response = requests.get(f"{env.url}/health", timeout=5.0)

        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "ok"
        assert body["session_server_instance_id"] == "v2-instance-under-test"


class TestIndexerReplayWiring:
    def test_indexer_replay_config_requests_indexer_topk_from_backend(self):
        """With indexer replay enabled, the upstream chat request asks for indexer topk."""
        with _serve_router({"use_rollout_indexer_replay": True}) as env:
            session_id = _create_session(env.url)
            response = _post_chat(env.url, session_id, {"messages": [{"role": "user", "content": "hi"}]})

            assert response.status_code == 200
            assert env.backend.request_log[-1]["return_indexer_topk"] is True

    def test_without_indexer_replay_the_backend_request_sends_false_indexer_topk(self, router_env):
        """The flag comes from config rather than being hardcoded: a plain server sends an explicit False."""
        session_id = _create_session(router_env.url)
        response = _post_chat(router_env.url, session_id, {"messages": [{"role": "user", "content": "hi"}]})

        assert response.status_code == 200
        assert router_env.backend.request_log[-1]["return_indexer_topk"] is False


def _keep_all_picker(leaf_samples, _session_metadata):
    return list(leaf_samples)


def test_concurrent_requests_from_same_parent_commit_siblings():
    """Successful concurrent generations from one parent are both collected."""
    picker_path = "miles.rollout.session.v2.picker_hub.drop_same_prompt_retries"
    with function_registry.temporary(picker_path, _keep_all_picker):
        with _serve_router() as env:
            session_id = _create_session(env.url)
            first = _post_chat(env.url, session_id, {"messages": [{"role": "user", "content": "start"}]})
            assert first.status_code == 200
            assistant = first.json()["choices"][0]["message"]
            payload = {
                "messages": [
                    {"role": "user", "content": "start"},
                    assistant,
                    {"role": "user", "content": "branch"},
                ]
            }

            arrivals = 0
            release = None

            async def wait_for_pair(self, request, compute_fn):
                nonlocal arrivals, release
                payload = await request.json()
                self.request_log.append(payload)
                if release is None:
                    release = asyncio.Event()
                arrivals += 1
                if arrivals == 2:
                    release.set()
                await asyncio.wait_for(release.wait(), timeout=5.0)
                return JSONResponse(content=compute_fn(payload))

            with patch.object(MockSGLangServer, "_handle_generate_like_request", new=wait_for_pair):
                with ThreadPoolExecutor(max_workers=2) as pool:
                    futures = [pool.submit(_post_chat, env.url, session_id, payload) for _ in range(2)]
                    responses = [future.result(timeout=10.0) for future in futures]

            assert all(response.status_code == 200 for response in responses)
            response_ids = {response.json()["id"] for response in responses}
            tree = requests.get(f"{env.url}/sessions/{session_id}", timeout=5.0).json()["metadata"]["tree"]
            parent_id = tree["nodes"][0]["id"]
            children = tree["nodes"][1:]
            assert len(children) == 2
            assert {child["parent"] for child in children} == {parent_id}
            assert {child["response_id"] for child in children} == response_ids

            samples = requests.post(f"{env.url}/sessions/{session_id}/samples", json={}, timeout=10.0)
            assert samples.status_code == 200
            sample_meta = _decode_samples_meta(samples.content)
            assert {sample["metadata"]["leaf"]["response_id"] for sample in sample_meta["samples"]} == response_ids


class TestRollbackPins:
    """HTTP-level pins for the rollback dispatch surface (retry semantics).

    These lock today's behavior before the classify/apply split rewires the
    internals: the unit-level TestRollback suite is legitimately rewritten by
    that split, so byte-level fidelity must live at this layer. Every 400 text
    is asserted exactly, including interpolated numbers.
    """

    U1 = {"role": "user", "content": "What is 1+2?"}
    T1 = {"role": "tool", "content": "tool-result-1", "tool_call_id": "t0"}
    T1_DIFF = {"role": "tool", "content": "tool-result-DIFFERENT", "tool_call_id": "t0"}

    def _turn(self, url: str, session_id: str, messages: list) -> dict:
        resp = _post_chat(url, session_id, {"messages": messages})
        assert resp.status_code == 200
        return resp.json()["choices"][0]["message"]

    def _get(self, url: str, session_id: str) -> dict:
        return requests.get(f"{url}/sessions/{session_id}", timeout=5.0).json()

    def _two_turn_session(self, env) -> tuple[str, dict, dict]:
        """Stored history after this: [U1, a1, T1, a2] with 2 records."""
        session_id = _create_session(env.url)
        a1 = self._turn(env.url, session_id, [self.U1])
        a2 = self._turn(env.url, session_id, [self.U1, a1, self.T1])
        assert len(self._get(env.url, session_id)["records"]) == 2
        return session_id, a1, a2

    def test_pure_drop_retry_rolls_back_and_regenerates(self, router_env):
        session_id, a1, _ = self._two_turn_session(router_env)

        retry = _post_chat(router_env.url, session_id, {"messages": [self.U1, a1, self.T1]})

        assert retry.status_code == 200
        records = self._get(router_env.url, session_id)["records"]
        assert len(records) == 2
        assert records[-1]["request"]["messages"][-1] == self.T1

    def test_divergent_retry_rolls_back_and_continues(self, router_env):
        session_id, a1, _ = self._two_turn_session(router_env)

        retry = _post_chat(router_env.url, session_id, {"messages": [self.U1, a1, self.T1_DIFF]})

        assert retry.status_code == 200
        records = self._get(router_env.url, session_id)["records"]
        assert len(records) == 2
        assert records[-1]["request"]["messages"][-1] == self.T1_DIFF

    def test_a_keyed_session_stamps_every_turn_of_a_divergent_retry(self, router_env):
        """The turns before a branch, and the branch itself, all go out under the session key, not the client's."""
        session_id = _create_session(router_env.url, extra_key=TestSessionExtraKey.KEY)
        client_body = {"extra_key": "mine"}
        marker = len(router_env.backend.request_log)

        first = _post_chat(router_env.url, session_id, {"messages": [self.U1], **client_body})
        a1 = first.json()["choices"][0]["message"]
        second = _post_chat(router_env.url, session_id, {"messages": [self.U1, a1, self.T1], **client_body})
        retry = _post_chat(router_env.url, session_id, {"messages": [self.U1, a1, self.T1_DIFF], **client_body})

        assert [first.status_code, second.status_code, retry.status_code] == [200, 200, 200]
        proxied = router_env.backend.request_log[marker:]
        assert len(proxied) == 3
        assert [body["extra_key"] for body in proxied] == [TestSessionExtraKey.KEY] * 3

    def test_deep_divergence_branches_and_keeps_both_lines(self, router_env):
        """Was the deep-rollback 400 pin: a divergence beyond one generation now
        branches at the deep anchor (200), the abandoned deep line stays in the
        tree, and the samples op emits BOTH lines (deep abandons are data)."""
        with _clean_r3_meta():
            session_id, a1, a2 = self._two_turn_session(router_env)
            t2 = {"role": "tool", "content": "tool-result-2", "tool_call_id": "t1"}
            self._turn(router_env.url, session_id, [self.U1, a1, self.T1, a2, t2])
            assert len(self._get(router_env.url, session_id)["records"]) == 3

            resp = _post_chat(router_env.url, session_id, {"messages": [self.U1, a1, self.T1_DIFF]})

            assert resp.status_code == 200
            after = self._get(router_env.url, session_id)
            # The view follows the new branch: anchor turn + the fresh generation.
            assert len(after["records"]) == 2
            tree = after["metadata"]["tree"]
            assert len(tree["nodes"]) == 4
            assert sorted(len(leaf["path_node_ids"]) for leaf in tree["leaves"]) == [2, 3]

            samples = requests.post(f"{router_env.url}/sessions/{session_id}/samples", json={}, timeout=10.0)
            assert samples.status_code == 200
            meta = _decode_samples_meta(samples.content)
            assert len(meta["samples"]) == 2  # the deep abandoned line still trains
            for wire_sample in meta["samples"]:
                # v2 serving fills SessionRecord.request_timestamp like v1 does
                # (folding collects per-turn segments into a list).
                lifecycle = wire_sample["metadata"]["lifecycle"]
                segments = lifecycle if isinstance(lifecycle, list) else [lifecycle]
                assert segments and all(seg["req_ts"] is not None for seg in segments)

    def test_root_divergence_opens_new_root(self, router_env):
        """Was the no-anchor 400 pin: divergence inside the root delta now opens
        a second root (200); both roots produce samples."""
        with _clean_r3_meta():
            session_id = _create_session(router_env.url)
            self._turn(router_env.url, session_id, [self.U1])

            resp = _post_chat(
                router_env.url, session_id, {"messages": [{"role": "user", "content": "a different opening"}]}
            )

            assert resp.status_code == 200
            after = self._get(router_env.url, session_id)
            assert len(after["records"]) == 1  # view follows the new root
            tree = after["metadata"]["tree"]
            assert [n["parent"] for n in tree["nodes"]] == [None, None]

            samples = requests.post(f"{router_env.url}/sessions/{session_id}/samples", json={}, timeout=10.0)
            assert samples.status_code == 200
            assert len(_decode_samples_meta(samples.content)["samples"]) == 2

    def test_failed_first_turn_then_different_first_request_accepted(self, router_env):
        """A failed first turn records nothing, so a completely different first
        request is a fresh first turn and must be accepted — the empty-session
        accept-anything semantics that later dispatch rewrites must preserve."""
        session_id = _create_session(router_env.url)

        async def reject(self, request, compute_fn):
            return JSONResponse(content={"error": "context too long"}, status_code=400)

        with patch.object(MockSGLangServer, "_handle_generate_like_request", new=reject):
            failed = _post_chat(router_env.url, session_id, {"messages": [self.U1]})
        assert failed.status_code == 400
        assert self._get(router_env.url, session_id)["records"] == []

        other_first = {"role": "user", "content": "a completely different opening"}
        resp = _post_chat(router_env.url, session_id, {"messages": [other_first]})
        assert resp.status_code == 200
        records = self._get(router_env.url, session_id)["records"]
        assert len(records) == 1
        assert records[0]["request"]["messages"] == [other_first]

    def test_degenerate_extension_resend_exact_history(self, router_env):
        session_id = _create_session(router_env.url)
        a1 = self._turn(router_env.url, session_id, [self.U1])

        resend = _post_chat(router_env.url, session_id, {"messages": [self.U1, a1]})

        assert resend.status_code == 200
        assert len(self._get(router_env.url, session_id)["records"]) == 2

    def test_disallowed_append_role_400_has_no_side_effect(self, router_env):
        session_id, a1, _ = self._two_turn_session(router_env)

        resp = _post_chat(
            router_env.url, session_id, {"messages": [self.U1, a1, {"role": "developer", "content": "another"}]}
        )

        assert resp.status_code == 400
        error = resp.json()["error"]
        assert error.endswith("; the selected TITO fixed template does not support appending this role")
        # Attaching is a pure lookup and nothing committed, so the served chain
        # still ends at the second generation (v1's destructive rollback differs;
        # see the same pin in test_sessions.py).
        assert len(self._get(router_env.url, session_id)["records"]) == 2

    def test_collect_samples_after_rollback_single_sample(self, router_env):
        from miles.rollout.session.samples.codec import decode_samples_and_merge_input_sample
        from miles.utils.types import Sample

        # The class fixture plants fake R3 replay payloads that only the
        # records path tolerates; assembly would try to decode them. This pin
        # is about rollback x assembly, so run it with clean meta_info.
        fixture_response = MockSGLangServer._compute_chat_completions_response

        def clean_meta_response(mock_self, payload: dict) -> dict:
            response = fixture_response(mock_self, payload)
            meta = response["choices"][0]["meta_info"]
            meta.pop("routed_experts", None)
            meta.pop("indexer_topk", None)
            return response

        with patch.object(MockSGLangServer, "_compute_chat_completions_response", new=clean_meta_response):
            session_id, a1, _ = self._two_turn_session(router_env)
            retry = _post_chat(router_env.url, session_id, {"messages": [self.U1, a1, self.T1]})
            assert retry.status_code == 200

            resp = requests.post(f"{router_env.url}/sessions/{session_id}/samples", json={}, timeout=10.0)

        assert resp.status_code == 200
        reply = decode_samples_and_merge_input_sample(resp.content, Sample())
        assert reply.empty_reason is None
        assert len(reply.samples) == 1
        [sample] = reply.samples
        assert sample.response_length > 0
        assert len(sample.loss_mask) == sample.response_length

    def test_few_shot_first_request_divergent_retry_rolls_back_cleanly(self, router_env):
        """Assistants carried by the first request are prompt, not checkpoints.

        Historically the rollback anchor math counted the few-shot assistant
        as a checkpoint, so this divergent retry computed discard_count=0,
        kept the stale second checkpoint, and answered 200 with a corrupted
        token stream (records grew to 3). With ``prompt_assistant_count`` the
        anchor is the generated assistant: one-step rollback + regenerate,
        records land at 2."""
        few_shot = [
            {"role": "user", "content": "Q-few-shot"},
            {"role": "assistant", "content": "A-few-shot"},
            {"role": "user", "content": "Q-real"},
        ]
        session_id = _create_session(router_env.url)
        a1 = self._turn(router_env.url, session_id, few_shot)
        self._turn(router_env.url, session_id, [*few_shot, a1, self.T1])
        assert len(self._get(router_env.url, session_id)["records"]) == 2

        retry = _post_chat(router_env.url, session_id, {"messages": [*few_shot, a1, self.T1_DIFF]})

        assert retry.status_code == 200
        assert len(self._get(router_env.url, session_id)["records"]) == 2


@contextmanager
def _clean_r3_meta():
    """The class fixture plants fake R3 replay payloads that only the records
    path tolerates; assembly would try to decode them. Samples-op tests run
    with clean meta_info."""
    fixture_response = MockSGLangServer._compute_chat_completions_response

    def clean_meta_response(mock_self, payload: dict) -> dict:
        response = fixture_response(mock_self, payload)
        meta = response["choices"][0]["meta_info"]
        meta.pop("routed_experts", None)
        meta.pop("indexer_topk", None)
        return response

    with patch.object(MockSGLangServer, "_compute_chat_completions_response", new=clean_meta_response):
        yield


def _decode_samples_meta(payload: bytes) -> dict:
    tensors = safetensors.numpy.load(payload)
    return json.loads(tensors["_samples_meta"].tobytes().decode("utf-8"))


class TestPrefillWeightVersions:
    def test_prefill_weight_versions_reach_the_collected_sample(self):
        """Prompt KV version spans the engine reports for a chat turn land on that turn's call in the assembled sample."""
        fixture_response = MockSGLangServer._compute_chat_completions_response

        def stamped_response(mock_self, payload: dict) -> dict:
            response = fixture_response(mock_self, payload)
            meta = response["choices"][0]["meta_info"]
            num_prompt_tokens = len(payload["input_ids"])
            meta["weight_versions"] = [{"version": "4", "start": 0, "end": meta["completion_tokens"]}]
            meta["prefill_weight_versions"] = [
                {"version": "1", "start": 0, "end": 2},
                {"version": "4", "start": 2, "end": num_prompt_tokens},
            ]
            return response

        with patch.object(MockSGLangServer, "_compute_chat_completions_response", new=stamped_response):
            with _serve_router() as env:
                session_id = _create_session(env.url)
                resp = _post_chat(env.url, session_id, {"messages": [{"role": "user", "content": "What is 1+2?"}]})
                assert resp.status_code == 200
                num_prompt_tokens = len(env.backend.request_log[-1]["input_ids"])

                resp = requests.post(f"{env.url}/sessions/{session_id}/samples", json={}, timeout=10.0)

        assert resp.status_code == 200
        [sample] = decode_samples_and_merge_input_sample(resp.content, Sample()).samples
        [call] = sample.weight_versions
        assert call.spans == [WeightVersionSpan("4", num_prompt_tokens, len(sample.tokens))]
        assert call.prefill_spans == [WeightVersionSpan("1", 0, 2), WeightVersionSpan("4", 2, num_prompt_tokens)]


class TestTruncationAndCompaction:
    U1 = {"role": "user", "content": "What is 1+2?"}
    T1 = {"role": "tool", "content": "tool-result-1", "tool_call_id": "t0"}

    def test_extending_truncated_generation_is_409(self, router_env):
        session_id = _create_session(router_env.url)
        fixture_response = MockSGLangServer._compute_chat_completions_response

        def length_finish(self, payload: dict) -> dict:
            response = fixture_response(self, payload)
            response["choices"][0]["finish_reason"] = "length"
            return response

        with patch.object(MockSGLangServer, "_compute_chat_completions_response", new=length_finish):
            first = _post_chat(router_env.url, session_id, {"messages": [self.U1]})
        assert first.status_code == 200
        a1 = first.json()["choices"][0]["message"]

        extend = _post_chat(router_env.url, session_id, {"messages": [self.U1, a1, self.T1]})
        assert extend.status_code == 409
        assert "truncated generation cannot be extended" in extend.json()["error"]

        # Branching BEFORE the cut still works: a different opening opens a new root.
        reroot = _post_chat(router_env.url, session_id, {"messages": [{"role": "user", "content": "fresh"}]})
        assert reroot.status_code == 200

    def test_compaction_branch_with_carried_assistant(self, router_env):
        """A branch delta carrying a client assistant (compaction) is accepted:
        the carried assistant is prompt (loss 0 comes from assembly), and the
        suffix render appends onto the inherited snapshot."""
        session_id = _create_session(router_env.url)
        first = _post_chat(router_env.url, session_id, {"messages": [self.U1]})
        a1 = first.json()["choices"][0]["message"]

        carried = {"role": "assistant", "content": "compacted summary of earlier work"}
        resp = _post_chat(
            router_env.url,
            session_id,
            {"messages": [self.U1, a1, self.T1, carried, {"role": "tool", "content": "go", "tool_call_id": "t1"}]},
        )
        assert resp.status_code == 200
        meta = requests.get(f"{router_env.url}/sessions/{session_id}", timeout=5.0).json()["metadata"]
        # Snapshot inheritance is unconditional: the carried-assistant branch
        # commits as a child of the first generation, never as a second root.
        nodes = meta["tree"]["nodes"]
        assert len(nodes) == 2
        assert nodes[1]["parent"] == nodes[0]["id"]


# ── additional R3: request offsets on the tree ──


class TestAdditionR3RequestOffsetV2:
    MESSAGES = [{"role": "user", "content": "hi"}]

    def _accumulated(self, url: str, session_id: str) -> list[int]:
        data = requests.get(f"{url}/sessions/{session_id}", timeout=5.0).json()
        return data["metadata"]["accumulated_token_ids"]

    @pytest.mark.parametrize("mode", ["abort", "in_place", "retract"])
    def test_incremental_offsets_across_turns_and_branches(self, mode):
        with _serve_router({"use_rollout_routing_replay": True, "pause_generation_mode": mode}) as env:
            session_id = _create_session(env.url)

            first = _post_chat(env.url, session_id, {"messages": self.MESSAGES})
            assert first.status_code == 200
            turn1_body = env.backend.request_log[-1]
            assert turn1_body["return_routed_experts"] is True
            assert turn1_body["routed_experts_start_len"] == 0
            checkpoint1 = self._accumulated(env.url, session_id)

            assistant = first.json()["choices"][0]["message"]
            second = _post_chat(
                env.url,
                session_id,
                {"messages": [*self.MESSAGES, assistant, {"role": "tool", "content": "ok", "tool_call_id": "t0"}]},
            )
            assert second.status_code == 200
            assert env.backend.request_log[-1]["routed_experts_start_len"] == len(checkpoint1) - 1
            checkpoint2 = self._accumulated(env.url, session_id)
            assert len(checkpoint2) > len(checkpoint1)

            # A divergent replay attaches at the turn-1 node (a sibling branch,
            # never a rollback): the offset returns to that ancestor snapshot.
            branch = _post_chat(
                env.url,
                session_id,
                {
                    "messages": [
                        *self.MESSAGES,
                        assistant,
                        {"role": "tool", "content": "different", "tool_call_id": "t0"},
                    ]
                },
            )
            assert branch.status_code == 200
            branch_body = env.backend.request_log[-1]
            assert branch_body["routed_experts_start_len"] == len(checkpoint1) - 1
            assert len(checkpoint1) - 1 < len(checkpoint2) - 1


class TestSessionExtraKey:
    MESSAGES = [{"role": "user", "content": "partition me"}]
    KEY = "train:-:7"

    @pytest.mark.parametrize(
        "client_body",
        [{}, {"extra_key": KEY}, {"extra_key": "mine"}, {"extra_key": None}],
        ids=["absent", "same", "different", "null"],
    )
    def test_a_keyed_session_stamps_its_key_on_every_chat_completion(self, router_env, client_body):
        """Every backend request of a keyed session carries the session key, whatever extra_key the client sent."""
        session_id = _create_session(router_env.url, extra_key=self.KEY)

        first = _post_chat(router_env.url, session_id, {"messages": self.MESSAGES, **client_body})
        assert first.status_code == 200
        assert router_env.backend.request_log[-1]["extra_key"] == self.KEY

        second_messages = [*self.MESSAGES, first.json()["choices"][0]["message"], {"role": "user", "content": "more"}]
        second = _post_chat(router_env.url, session_id, {"messages": second_messages, **client_body})
        assert second.status_code == 200
        assert router_env.backend.request_log[-1]["extra_key"] == self.KEY

    def test_a_keyed_session_stamps_a_failed_turn_and_its_retry(self, router_env):
        """A backend-rejected turn and the retry after it both go out under the session key, not the client's."""
        session_id = _create_session(router_env.url, extra_key=self.KEY)
        body = {"messages": self.MESSAGES, "extra_key": "mine"}

        async def log_and_reject(self, request, compute_fn):
            self.request_log.append(await request.json())
            return JSONResponse(content={"error": "context too long"}, status_code=400)

        with patch.object(MockSGLangServer, "_handle_generate_like_request", new=log_and_reject):
            failed = _post_chat(router_env.url, session_id, body)
        assert failed.status_code == 400
        assert router_env.backend.request_log[-1]["extra_key"] == self.KEY

        retry = _post_chat(router_env.url, session_id, body)
        assert retry.status_code == 200
        assert router_env.backend.request_log[-1]["extra_key"] == self.KEY

    def test_an_unkeyed_session_proxies_the_client_key_as_is(self, router_env):
        """With the partition off the session is unkeyed, so the server neither rewrites nor injects extra_key."""
        session_id = _create_session(router_env.url)

        response = _post_chat(router_env.url, session_id, {"messages": self.MESSAGES, "extra_key": "mine"})

        assert response.status_code == 200
        assert router_env.backend.request_log[-1]["extra_key"] == "mine"


class TestSessionPriority:
    def test_session_priority_overrides_client_priority(self, router_env):
        session_id = _create_session(router_env.url, priority=3)
        response = _post_chat(
            router_env.url, session_id, {"messages": [{"role": "user", "content": "hi"}], "priority": 99}
        )
        assert response.status_code == 200
        assert router_env.backend.request_log[-1]["priority"] == 3


class TestSessionFitMaxSeqLen:
    """A session created with max_seq_len fits each turn to it, and a prompt with no room is a 400."""

    USER = {"role": "user", "content": "hi"}

    def test_the_forwarded_max_tokens_fits_the_room_left(self, router_env):
        session_id = _create_session(router_env.url, max_seq_len=10_000)

        resp = _post_chat(router_env.url, session_id, {"messages": [self.USER], "max_tokens": 50_000})

        assert resp.status_code == 200
        forwarded = router_env.backend.request_log[-1]
        assert forwarded["max_tokens"] == 10_000 - len(forwarded["input_ids"])

    def test_a_session_without_a_limit_forwards_max_tokens_as_sent(self, router_env):
        session_id = _create_session(router_env.url)

        resp = _post_chat(router_env.url, session_id, {"messages": [self.USER], "max_tokens": 50_000})

        assert resp.status_code == 200
        assert router_env.backend.request_log[-1]["max_tokens"] == 50_000

    def test_a_prompt_with_no_room_is_refused_without_reaching_the_backend_or_the_session(self, router_env):
        session_id = _create_session(router_env.url, max_seq_len=1_000)
        first = _post_chat(router_env.url, session_id, {"messages": [self.USER]})
        assert first.status_code == 200
        a1 = first.json()["choices"][0]["message"]
        sent = len(router_env.backend.request_log)

        too_long = {"role": "user", "content": "word " * 2_000}
        refused = _post_chat(router_env.url, session_id, {"messages": [self.USER, a1, too_long]})

        assert refused.status_code == 400
        assert "Please reduce the length of the input messages" in refused.json()["error"]
        assert len(router_env.backend.request_log) == sent
        records = requests.get(f"{router_env.url}/sessions/{session_id}", timeout=5.0).json()["records"]
        assert len(records) == 1
        follow_up = _post_chat(
            router_env.url, session_id, {"messages": [self.USER, a1, {"role": "user", "content": "ok"}]}
        )
        assert follow_up.status_code == 200

    def test_a_reply_cut_at_the_limit_makes_the_next_turn_a_context_length_400_not_a_409(self, router_env):
        # The limit is exactly the first turn, so its cap is the whole reply and the reply ends by length.
        probe = _post_chat(router_env.url, _create_session(router_env.url), {"messages": [self.USER]})
        usage = probe.json()["usage"]
        session_id = _create_session(router_env.url, max_seq_len=usage["prompt_tokens"] + usage["completion_tokens"])
        fixture_response = MockSGLangServer._compute_chat_completions_response

        def length_finish(self, payload: dict) -> dict:
            response = fixture_response(self, payload)
            response["choices"][0]["finish_reason"] = "length"
            return response

        with patch.object(MockSGLangServer, "_compute_chat_completions_response", new=length_finish):
            first = _post_chat(router_env.url, session_id, {"messages": [self.USER]})
        assert first.status_code == 200
        assert router_env.backend.request_log[-1]["max_tokens"] == usage["completion_tokens"]
        a1 = first.json()["choices"][0]["message"]

        # The router fixture has no truncated continuation, so the render alone would answer 409.
        extend = _post_chat(
            router_env.url, session_id, {"messages": [self.USER, a1, {"role": "user", "content": "ok"}]}
        )

        assert extend.status_code == 400
        assert "Please reduce the length of the input messages" in extend.json()["error"]


class TestRoutingReplayForcingV2:
    """Session server v2 keys each turn by its session, coexists with extra_key, and fails closed on refusals."""

    MESSAGES = [{"role": "user", "content": "hi"}]
    FORCING = {"use_rollout_routing_replay": True, "use_rollout_routing_replay_forcing": True}

    @staticmethod
    def _collect(url: str, session_id: str):
        response = requests.post(f"{url}/sessions/{session_id}/samples", json={}, timeout=10.0)
        assert response.status_code == 200, response.text
        return decode_samples_and_merge_input_sample(response.content, Sample())

    def test_every_turn_sends_session_key_with_extra_key_and_counters_reach_sample(self):
        def retracted_process_fn(prompt: str) -> ProcessResult:
            return ProcessResult(text="ok", meta_info=ProcessResultMetaInfo(num_retractions=1))

        with _serve_router(self.FORCING) as env, patch.object(env.backend, "process_fn", new=retracted_process_fn):
            session_id = _create_session(env.url, extra_key="train:-:7")
            first = _post_chat(env.url, session_id, {"messages": self.MESSAGES})
            assert first.status_code == 200
            tool_turn = {"role": "tool", "content": "ok", "tool_call_id": "t0"}
            messages = [*self.MESSAGES, first.json()["choices"][0]["message"], tool_turn]
            assert _post_chat(env.url, session_id, {"messages": messages}).status_code == 200

            bodies = env.backend.request_log[-2:]
            assert [body["routed_experts_session_key"] for body in bodies] == [session_id, session_id]
            assert [body["extra_key"] for body in bodies] == ["train:-:7", "train:-:7"]
            held_tokens = bodies[1]["routed_experts_start_len"]
            assert held_tokens > 0
            [sample] = self._collect(env.url, session_id).samples
            segments = sample.metadata["lifecycle"]
            assert [segment["routed_experts_forcing"]["held_tokens"] for segment in segments] == [0, held_tokens]
            assert [segment["num_retractions"] for segment in segments] == [1, 1]

    def test_branching_retry_sends_session_key_and_parent_start_len(self):
        with _serve_router(self.FORCING) as env:
            session_id = _create_session(env.url)
            first = _post_chat(env.url, session_id, {"messages": self.MESSAGES})
            assert first.status_code == 200
            a1 = first.json()["choices"][0]["message"]
            t1 = {"role": "tool", "content": "ok", "tool_call_id": "t0"}
            turn2 = _post_chat(env.url, session_id, {"messages": [*self.MESSAGES, a1, t1]})
            assert turn2.status_code == 200
            # Branch off turn 1 (sibling of turn 2).
            t1_alt = {"role": "tool", "content": "alt", "tool_call_id": "t0"}
            turn2_alt = _post_chat(env.url, session_id, {"messages": [*self.MESSAGES, a1, t1_alt]})
            assert turn2_alt.status_code == 200
            bodies = env.backend.request_log[-3:]
            assert [body["routed_experts_session_key"] for body in bodies] == [session_id] * 3
            assert bodies[1]["routed_experts_start_len"] == bodies[2]["routed_experts_start_len"] > 0

            samples = self._collect(env.url, session_id).samples
            assert len(samples) == 2
            metrics = _compute_r3_metrics(SimpleNamespace(**self.FORCING), samples)
            assert metrics["r3/forced_turn_frac"] == pytest.approx(2 / 3)

    def test_resuming_a_root_after_a_same_prompt_retry_uses_its_own_routes(self):
        replies = iter(["yes", "yes, but ...", "done"])
        original = MockSGLangServer._compute_chat_completions_response
        held = {}
        forced = []

        def reply(server, payload):
            response = original(server, payload)
            meta = response["choices"][0]["meta_info"]
            key = payload["routed_experts_session_key"]
            start = payload["routed_experts_start_len"]
            end = len(payload["input_ids"]) + meta["completion_tokens"] - 1
            if start:
                forced.append(held[key][:start])
            # A and B share the token prefix but use different expert IDs.
            rows = np.full(end - start, len(server.request_log), dtype=np.int32)
            held[key] = np.concatenate([held[key][:start], rows]) if start else rows
            meta["routed_experts"] = base64.b64encode(rows).decode()
            return response

        with (
            _serve_router({**self.FORCING, "num_layers": 1}) as env,
            patch.object(env.backend, "process_fn", new=lambda _: ProcessResult(text=next(replies))),
            patch.object(MockSGLangServer, "_compute_chat_completions_response", new=reply),
        ):
            session_id = _create_session(env.url)
            first = _post_chat(env.url, session_id, {"messages": self.MESSAGES})
            retry = _post_chat(env.url, session_id, {"messages": self.MESSAGES})
            assert first.status_code == retry.status_code == 200
            messages = [*self.MESSAGES, first.json()["choices"][0]["message"], {"role": "user", "content": "go on"}]
            assert _post_chat(env.url, session_id, {"messages": messages}).status_code == 200
            a, b, resumed = env.backend.request_log[-3:]
            key = a["routed_experts_session_key"]
            assert key == resumed["routed_experts_session_key"] != b["routed_experts_session_key"]
            assert len(forced) == 1 and len(forced[0]) > 0
            assert forced[0][0] != held[b["routed_experts_session_key"]][0]
            samples = self._collect(env.url, session_id).samples
            sample = next(s for s in samples if len(s.metadata["leaf"]["path_node_ids"]) == 2)
            np.testing.assert_array_equal(sample.rollout_routed_experts[: len(forced[0]), 0, 0], forced[0])

    def test_overwritten_sibling_is_refused_before_dispatch(self):
        with _serve_router(self.FORCING) as env:
            session_id = _create_session(env.url)
            first = _post_chat(env.url, session_id, {"messages": self.MESSAGES})
            root = [*self.MESSAGES, first.json()["choices"][0]["message"]]
            branch = [*root, {"role": "user", "content": "a"}]
            a = _post_chat(env.url, session_id, {"messages": branch})
            sibling = [*root, {"role": "user", "content": "b"}]
            assert _post_chat(env.url, session_id, {"messages": sibling}).status_code == 200
            resume = [*branch, a.json()["choices"][0]["message"], {"role": "user", "content": "continue"}]
            assert _post_chat(env.url, session_id, {"messages": resume}).status_code == 503
            assert len(env.backend.request_log) == 3
            result = self._collect(env.url, session_id)
            assert result.samples == []
            assert result.session_metadata[FORCING_REFUSED_TURNS_KEY] == 1

    @staticmethod
    def _engine_status(status: int):
        async def log_and_fail(self, request, compute_fn):
            self.request_log.append(await request.json())
            return JSONResponse(content={"error": "context too long"}, status_code=status)

        return patch.object(MockSGLangServer, "_handle_generate_like_request", new=log_and_fail)

    def test_a_continuation_rejected_before_generation_keeps_its_confirmed_tip(self):
        """An agent retrying a context-overflow 400 on the same history keeps its confirmed held-route tip."""
        with _serve_router(self.FORCING) as env:
            session_id = _create_session(env.url)
            first = _post_chat(env.url, session_id, {"messages": self.MESSAGES})
            messages = [*self.MESSAGES, first.json()["choices"][0]["message"], {"role": "user", "content": "go on"}]
            with self._engine_status(400):
                assert _post_chat(env.url, session_id, {"messages": messages, "max_tokens": 64}).status_code == 400
            retry = _post_chat(env.url, session_id, {"messages": messages, "max_tokens": 8})
            assert retry.status_code == 200, retry.text
            rejected, accepted = env.backend.request_log[-2:]
            assert rejected["routed_experts_session_key"] == accepted["routed_experts_session_key"] == session_id
            assert rejected["routed_experts_start_len"] == accepted["routed_experts_start_len"] > 0
            result = self._collect(env.url, session_id)
            assert len(result.samples) == 1
            assert FORCING_REFUSED_TURNS_KEY not in result.session_metadata

    def test_a_first_turn_rejected_before_generation_keeps_the_session_key(self):
        with _serve_router(self.FORCING) as env:
            session_id = _create_session(env.url)
            with self._engine_status(400):
                assert _post_chat(env.url, session_id, {"messages": self.MESSAGES}).status_code == 400
            assert _post_chat(env.url, session_id, {"messages": self.MESSAGES}).status_code == 200
            assert [body["routed_experts_session_key"] for body in env.backend.request_log] == [session_id] * 2

    def test_a_continuation_with_an_unknown_outcome_is_refused_before_dispatch(self):
        """A 5xx after dispatch may have written the held routes, so the root's tip stays unconfirmed."""
        with _serve_router(self.FORCING) as env:
            session_id = _create_session(env.url)
            first = _post_chat(env.url, session_id, {"messages": self.MESSAGES})
            messages = [*self.MESSAGES, first.json()["choices"][0]["message"], {"role": "user", "content": "go on"}]
            with self._engine_status(500):
                assert _post_chat(env.url, session_id, {"messages": messages}).status_code == 500
            num_engine_requests = len(env.backend.request_log)
            assert _post_chat(env.url, session_id, {"messages": messages}).status_code == 503
            assert len(env.backend.request_log) == num_engine_requests
            result = self._collect(env.url, session_id)
            assert result.samples == []
            assert result.session_metadata[FORCING_REFUSED_TURNS_KEY] == 1

    def test_compaction_handoff_isolates_roots_after_context_overflow(self):
        """Reactive compaction (400 overflow -> summary on root 0 -> questions on root 1 -> answers on root 0 -> handoff on root 1) preserves both roots' routes."""
        replies = iter(["step1", "step2", "summary", "questions", "answers", "done"])
        original = MockSGLangServer._compute_chat_completions_response
        held = {}
        forced_by_key: dict[str, list] = {}

        def reply(server, payload):
            response = original(server, payload)
            meta = response["choices"][0]["meta_info"]
            key = payload["routed_experts_session_key"]
            start = payload["routed_experts_start_len"]
            end = len(payload["input_ids"]) + meta["completion_tokens"] - 1
            if start:
                forced_by_key.setdefault(key, []).append(held[key][:start].copy())
            rows = np.full(end - start, len(server.request_log), dtype=np.int32)
            held[key] = np.concatenate([held[key][:start], rows]) if start else rows
            meta["routed_experts"] = base64.b64encode(rows).decode()
            return response

        picker_path = "miles.rollout.session.v2.picker_hub.drop_same_prompt_retries"
        with (
            function_registry.temporary(picker_path, _keep_all_picker),
            _serve_router({**self.FORCING, "num_layers": 1}) as env,
            patch.object(env.backend, "process_fn", new=lambda _: ProcessResult(text=next(replies))),
            patch.object(MockSGLangServer, "_compute_chat_completions_response", new=reply),
        ):
            session_id = _create_session(env.url)
            sys_msg = {"role": "system", "content": "you are an agent"}
            u1 = {"role": "user", "content": "solve task"}
            t1_resp = _post_chat(env.url, session_id, {"messages": [sys_msg, u1]})
            assert t1_resp.status_code == 200
            a1 = t1_resp.json()["choices"][0]["message"]

            u2 = {"role": "user", "content": "next step"}
            t2_resp = _post_chat(env.url, session_id, {"messages": [sys_msg, u1, a1, u2]})
            assert t2_resp.status_code == 200
            a2 = t2_resp.json()["choices"][0]["message"]

            # Next turn hits context-window 400, triggering reactive unwind back to a1 + summary prompt.
            with self._engine_status(400):
                overflow = _post_chat(
                    env.url,
                    session_id,
                    {"messages": [sys_msg, u1, a1, u2, a2, {"role": "user", "content": "too long"}]},
                )
            assert overflow.status_code == 400

            sum_req = {"role": "user", "content": "summarize"}
            sum_resp = _post_chat(env.url, session_id, {"messages": [sys_msg, u1, a1, sum_req]})
            assert sum_resp.status_code == 200
            sum_msg = sum_resp.json()["choices"][0]["message"]

            # Compaction questions start a second root [sys, questions] without overwriting root 0.
            q_req = {"role": "user", "content": "ask questions about summary"}
            q_resp = _post_chat(env.url, session_id, {"messages": [sys_msg, q_req]})
            assert q_resp.status_code == 200
            q_msg = q_resp.json()["choices"][0]["message"]

            # Compaction answers resume root 0 from sum_msg.
            ans_req = {"role": "user", "content": "answer questions"}
            ans_resp = _post_chat(env.url, session_id, {"messages": [sys_msg, u1, a1, sum_req, sum_msg, ans_req]})
            assert ans_resp.status_code == 200

            # Post-compaction work resumes root 1 from q_msg.
            handoff_req = {"role": "user", "content": "continue from answers"}
            handoff_resp = _post_chat(env.url, session_id, {"messages": [sys_msg, q_req, q_msg, handoff_req]})
            assert handoff_resp.status_code == 200

            q_key = env.backend.request_log[-3]["routed_experts_session_key"]
            ans_key = env.backend.request_log[-2]["routed_experts_session_key"]
            handoff_key = env.backend.request_log[-1]["routed_experts_session_key"]
            assert ans_key == session_id
            assert q_key == handoff_key != session_id
            assert len(forced_by_key[session_id]) == 3
            assert len(forced_by_key[q_key]) == 1

            reply_samples = self._collect(env.url, session_id)
            assert reply_samples.empty_reason is None
            assert len(reply_samples.samples) == 3

    def test_snapshot_and_remove_session_release_forcing_tips_and_closed_restore_is_noop(self):
        from miles.rollout.session.errors import SessionNotFoundError
        from miles.rollout.session.v2.core import _never_generated
        from miles.rollout.session.v2.session_state import SessionStateV2
        from miles.rollout.session.v2.tree_trajectory import TrajectoryNode

        assert _never_generated({"status_code": 400}) is True
        assert _never_generated({"status_code": 422}) is True
        for ambiguous in (
            {"status_code": 408},
            {"status_code": 499},
            {"status_code": 500},
            {"status_code": 502, "transport_error": "timeout"},
            {"status_code": 400, "transport_error": "other"},
        ):
            assert _never_generated(ambiguous) is False

        state = SessionStateV2()
        tip = TrajectoryNode(
            seq=0,
            parent=None,
            delta_messages=[],
            token_ids=[1, 2],
            completion_span=(1, 2),
            committed_at=0.0,
            response_id="r0",
            record=None,
            finish_reason="stop",
        )
        key, restore_root = state.reserve_forcing_key("sid-1", None, 0)
        assert key == "sid-1"
        state.forcing_tips.clear()
        restore_root()
        assert state.forcing_tips == {}

        state.forcing_tips[key] = tip
        snap = state.snapshot()
        assert snap.forcing_tips == {}
        assert state.forcing_tips[key] is tip

        with _serve_router(self.FORCING) as env:
            session_id = _create_session(env.url)
            assert _post_chat(env.url, session_id, {"messages": self.MESSAGES}).status_code == 200
            live_session = env.server._core.registry.get_session(session_id)
            assert live_session.forcing_tips[session_id] is not None
            assert requests.delete(f"{env.url}/sessions/{session_id}", timeout=5.0).status_code == 204
            assert live_session.forcing_tips == {}
            with pytest.raises(SessionNotFoundError):
                env.server._core.registry.remove_session(session_id)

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
            (None, None),
            (None, {"held_tokens": 0, "forced_tokens": 0}),
        ],
    )
    def test_forcing_that_never_reached_the_engine_stops_the_rollout(self, abort_message, counters):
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
            num_engine_requests = len(env.backend.request_log)
            assert _post_chat(env.url, session_id, {"messages": self.MESSAGES}).status_code == 503
            assert (len(env.backend.request_log) == num_engine_requests) is refused
            reply = self._collect(env.url, session_id)
            assert reply.samples == []
            assert (reply.empty_reason == "routing_replay_forcing_refused") is refused
            assert reply.session_metadata.get(FORCING_REFUSED_TURNS_KEY) == (1 if refused else None)
