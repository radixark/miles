"""Contract and ground-truth parity tests for `examples.geo3k_vlm.multi_turn.session_rollout`.

Test strategy and case map:

    prompt (HF image) ─▶ [1] generate() wrapper ─▶ [2] run_agent() ─▶ Session Server v2 ─▶ Sample
                              │                          │
                              ├─ --apply-chat-template   ├─ HF image (+ PIL + detail) -> OpenAI image_url
                              │    rejected              │    validated against SGLang ChatCompletionRequest
                              └─ _geo3k_* injected on    ├─ inline <tool_call> & parsed tool_calls
                                   copy, stripped after  ├─ 3-turn calc_score loop & verbatim TITO replay
                                                         ├─ finish_reason="length" stops + env.close()
                                                         ├─ HTTP 400: real SessionCoreV2 max_seq_len stops,
                                                         │    unrelated 400 raises
                                                         └─ [3] real SessionCoreV2 + qwen3.5_fixed.jinja + R3
                                                                cross-checked against ground-truth rollout.py

    [1] test_generate_injects_and_strips_transient_metadata          wrapper isolates & cleans _geo3k_* (v1/v2)
        test_generate_rejects_apply_chat_template                    fails loudly when prompt would be pre-rendered
    [2] test_normalize_media_parts_matches_sglang_chat_request_schema
                                                                     HF image + PIL + detail -> OpenAI image_url; video untouched
        test_extract_env_response_text_supports_inline_and_structured_tool_calls
                                                                     inline <tool_call>, prose mention, and parsed tool_calls
        test_run_agent_multi_turn_geo3k_loop_with_tool_feedback      3-turn loop, auth, verbatim assistant replay
        test_run_agent_stops_on_length_and_closes_env                length cutoff skips env.step and closes env
        test_run_agent_normalizes_pil_image_observation              PIL image in observation -> base64 image_url
        test_run_agent_raises_on_unrelated_400_even_with_exceeds     prevents silent swallow of non-context 400s
        test_run_agent_rejects_string_prompt                         fails loudly on pre-rendered string prompts
    [3] test_session_v2_max_seq_len_refusal_keeps_completed_first_turn
                                                                     real SessionCoreV2 assert_room_for_reply 400 keeps Turn 1
        test_session_v2_trajectory_matches_token_space_rollout_ground_truth
                                                                     ground-truth parity: SessionCoreV2 + qwen35 vs rollout.py
"""

from __future__ import annotations

import base64
import json
import uuid
from pathlib import Path
from types import SimpleNamespace

import httpx
import jinja2
import numpy as np
import pytest
from examples.geo3k_vlm.multi_turn import rollout as ground_truth_rollout
from examples.geo3k_vlm.multi_turn import session_rollout
from examples.geo3k_vlm.multi_turn.base_env import BaseInteractionEnv
from PIL import Image
from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest
from tests.fast.fixtures.session_fixtures import make_session_server_config

from miles.rollout.base_types import GenerateFnInput, GenerateFnOutput
from miles.rollout.rm_hub import grade_answer_verl
from miles.rollout.session.errors import SessionError
from miles.rollout.session.samples.codec import COMPUTED_FIELDS_V2, decode_samples_and_merge_input_sample
from miles.rollout.session.v2.core import SessionCoreV2
from miles.rollout.session.v2.session_state import SessionRegistryV2
from miles.utils.chat_template_utils import TEMPLATE_DIR, get_tito_tokenizer
from miles.utils.retry_utils import NonRetryableError
from miles.utils.types import Sample

_GEO3K_AGENT_PATH = "examples.geo3k_vlm.multi_turn.session_rollout.run_agent"


def _json_clone(value):
    return json.loads(json.dumps(value))


def _make_stub_post(responses: list[tuple[int, dict | str]], recorded_calls: list[dict]):
    iterator = iter(responses)

    async def fake_post(
        url: str, payload: dict, *, max_retries: int | None = None, headers: dict | None = None, **_: object
    ) -> dict:
        recorded_calls.append(
            {"url": url, "payload": _json_clone(payload), "max_retries": max_retries, "headers": headers}
        )
        status_code, body = next(iterator)
        request = httpx.Request("POST", url)
        if status_code >= 400:
            response = httpx.Response(status_code, text=str(body), request=request)
            raise httpx.HTTPStatusError(f"HTTP {status_code}", request=request, response=response)
        assert isinstance(body, dict)
        return body

    return fake_post


class _FakeEnv(BaseInteractionEnv):
    def __init__(self, step_result=None):
        self.step_result = step_result or ({"obs_str": ""}, True, {})
        self.step_calls: list[str] = []
        self.closed = False

    def reset(self):
        return {}, {}

    def step(self, response_text: str):
        self.step_calls.append(response_text)
        return self.step_result

    def close(self):
        self.closed = True


class _Qwen35SyntheticTokenizer:
    """Deterministic byte-level tokenizer backed by the real `qwen3.5_fixed.jinja` template."""

    _SPECIAL_TOKENS = (
        "<|im_start|>",
        "<|im_end|>",
        "<|vision_start|>",
        "<|image_pad|>",
        "<|vision_end|>",
        "\n",
    )

    def __init__(self) -> None:
        self.bos_token_id = None
        self.chat_template = (TEMPLATE_DIR / "qwen3.5_fixed.jinja").read_text(encoding="utf-8")
        self._compiled = jinja2.Environment().from_string(self.chat_template)
        self._id_by_special = {token: 256 + offset for offset, token in enumerate(self._SPECIAL_TOKENS)}
        self._special_by_id = {token_id: token for token, token_id in self._id_by_special.items()}
        self.image_pad_id = self._id_by_special["<|image_pad|>"]
        self.im_end_id = self._id_by_special["<|im_end|>"]
        self.all_special_ids = [token_id for token, token_id in self._id_by_special.items() if token != "\n"]
        self.added_tokens_encoder: dict[str, int] = {}
        self.name_or_path = ""

    def convert_tokens_to_ids(self, token: str) -> int:
        return self._id_by_special[token]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        tokens: list[int] = []
        cursor = 0
        while cursor < len(text):
            matched = None
            for special in self._SPECIAL_TOKENS:
                if text.startswith(special, cursor):
                    matched = special
                    break
            if matched is not None:
                tokens.append(self._id_by_special[matched])
                cursor += len(matched)
            else:
                tokens.extend(text[cursor].encode("utf-8"))
                cursor += 1
        return tokens

    def decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str:
        parts: list[str] = []
        byte_buffer = bytearray()
        for token_id in token_ids:
            if token_id in self._special_by_id:
                if byte_buffer:
                    parts.append(byte_buffer.decode("utf-8", errors="replace"))
                    byte_buffer.clear()
                if not skip_special_tokens or self._special_by_id[token_id] == "\n":
                    parts.append(self._special_by_id[token_id])
            else:
                byte_buffer.append(token_id)
        if byte_buffer:
            parts.append(byte_buffer.decode("utf-8", errors="replace"))
        return "".join(parts)

    def apply_chat_template(
        self,
        messages: list[dict],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        **kwargs,
    ) -> str | list[int]:
        rendered = self._compiled.render(
            messages=messages,
            add_generation_prompt=add_generation_prompt,
            **kwargs,
        )
        return self.encode(rendered, add_special_tokens=False) if tokenize else rendered


def _expand_image_placeholders(
    input_ids: list[int], *, image_pad_id: int, start_len: int, patch_count: int
) -> list[int]:
    expanded = list(input_ids[:start_len])
    for token_id in input_ids[start_len:]:
        if token_id == image_pad_id:
            expanded.extend([image_pad_id] * patch_count)
        else:
            expanded.append(token_id)
    return expanded


def _encode_routed_experts(total_tokens: int, start_row: int, *, num_layers: int, topk: int) -> str:
    rows = np.arange(start_row, total_tokens - 1, dtype=np.int32)[:, None, None]
    experts = np.broadcast_to(rows, (total_tokens - 1 - start_row, num_layers, topk)).copy()
    return base64.b64encode(experts.tobytes()).decode("ascii")


def _make_session_v2_core(
    *,
    tokenizer: _Qwen35SyntheticTokenizer,
    turn_replies: list[str],
    turn_token_ids: list[list[int]],
    turn_logprobs: list[list[float]],
    media_dir: Path,
    template_kwargs: dict,
    patch_count: int,
    num_layers: int,
    topk: int,
) -> tuple[SessionCoreV2, SessionRegistryV2]:
    session_turn = 0

    class _StubTokenSpaceChatEngine:
        async def do_proxy(self, request, path, *, body: bytes, headers):
            nonlocal session_turn
            payload = json.loads(body)
            expanded_prompt = _expand_image_placeholders(
                payload["input_ids"],
                image_pad_id=tokenizer.image_pad_id,
                start_len=payload.get("mm_token_expansion_start_len", 0),
                patch_count=patch_count,
            )
            output_ids = turn_token_ids[session_turn]
            output_logprobs = turn_logprobs[session_turn]
            reply_text = turn_replies[session_turn]
            session_turn += 1
            total_len = len(expanded_prompt) + len(output_ids)
            choice = {
                "index": 0,
                "message": {"role": "assistant", "content": reply_text},
                "finish_reason": "stop",
                "meta_info": {
                    "prompt_tokens": len(expanded_prompt),
                    "completion_tokens": len(output_ids),
                    "output_token_logprobs": [
                        [logprob, token_id] for logprob, token_id in zip(output_logprobs, output_ids, strict=True)
                    ],
                    "routed_experts": _encode_routed_experts(
                        total_len, payload.get("routed_experts_start_len", 0), num_layers=num_layers, topk=topk
                    ),
                },
            }
            if payload.get("return_prompt_token_ids"):
                choice["prompt_token_ids"] = expanded_prompt
            response_body = json.dumps(
                {
                    "id": f"chat-{session_turn}",
                    "object": "chat.completion",
                    "choices": [choice],
                    "usage": {"prompt_tokens": len(expanded_prompt), "completion_tokens": len(output_ids)},
                }
            )
            return {
                "status_code": 200,
                "response_body": response_body,
                "headers": {"content-type": "application/json"},
            }

    tito_tokenizer = get_tito_tokenizer(tokenizer, tokenizer_type="qwen35", chat_template_kwargs=template_kwargs)
    config = make_session_server_config(
        use_session_server="v2",
        hf_checkpoint="Qwen/Qwen3.5-35B-A3B",
        tito_model="qwen35",
        apply_chat_template_kwargs=template_kwargs,
        instance_id=uuid.uuid4().hex,
        session_sample_picker_path="miles.rollout.session.v2.picker_hub.drop_same_prompt_retries",
        session_sample_postprocessor_path="miles.rollout.session.v2.postprocessor_hub.default_postprocess",
        multimodal_token_space_processing=True,
        shared_media_dir=str(media_dir),
        use_rollout_routing_replay=True,
        num_layers=num_layers,
        moe_router_topk=topk,
    )
    registry = SessionRegistryV2(tokenizer, tito_tokenizer=tito_tokenizer)
    core = SessionCoreV2(_StubTokenSpaceChatEngine(), registry, config, config.instance_id, use_addition_r3=True)
    return core, registry


def _make_in_process_session_post(core: SessionCoreV2, session_id: str):
    async def in_process_post(url: str, payload: dict, *, headers: dict | None = None, **_: object) -> dict:
        ChatCompletionRequest.model_validate(payload)
        request = httpx.Request("POST", url)
        try:
            starlette_response = await core.chat_completions(
                session_id,
                method="POST",
                query="",
                headers=headers or {},
                body=json.dumps(payload).encode("utf-8"),
            )
        except SessionError as exc:
            # Mirrors miles/rollout/session/sessions.py:session_error_handler.
            response = httpx.Response(exc.status_code, json={"error": str(exc)}, request=request)
            raise httpx.HTTPStatusError(f"HTTP {exc.status_code}", request=request, response=response) from exc
        if starlette_response.status_code >= 400:
            response = httpx.Response(starlette_response.status_code, content=starlette_response.body, request=request)
            raise httpx.HTTPStatusError(f"HTTP {starlette_response.status_code}", request=request, response=response)
        return json.loads(starlette_response.body)

    return in_process_post


async def _run_ground_truth_rollout(
    monkeypatch: pytest.MonkeyPatch,
    *,
    tokenizer: _Qwen35SyntheticTokenizer,
    hf_prompt: list[dict],
    image_path: Path,
    media_dir: Path,
    template_kwargs: dict,
    turn_replies: list[str],
    turn_token_ids: list[list[int]],
    turn_logprobs: list[list[float]],
    patch_count: int,
    num_layers: int,
    topk: int,
) -> Sample:
    ground_truth_turn = 0

    async def fake_generate_post(url: str, payload: dict) -> dict:
        nonlocal ground_truth_turn
        expanded_prompt = _expand_image_placeholders(
            payload["input_ids"],
            image_pad_id=tokenizer.image_pad_id,
            start_len=payload["mm_token_expansion_start_len"],
            patch_count=patch_count,
        )
        output_ids = turn_token_ids[ground_truth_turn]
        output_logprobs = turn_logprobs[ground_truth_turn]
        reply_text = turn_replies[ground_truth_turn]
        ground_truth_turn += 1
        total_len = len(expanded_prompt) + len(output_ids)
        return {
            "text": reply_text,
            "prompt_token_ids": expanded_prompt,
            "meta_info": {
                "prompt_tokens": len(expanded_prompt),
                "completion_tokens": len(output_ids),
                "output_token_logprobs": [
                    [logprob, token_id] for logprob, token_id in zip(output_logprobs, output_ids, strict=True)
                ],
                "finish_reason": {"type": "stop"},
                "routed_experts": _encode_routed_experts(
                    total_len, payload["routed_experts_start_len"], num_layers=num_layers, topk=topk
                ),
            },
        }

    monkeypatch.setattr(ground_truth_rollout, "post", fake_generate_post)
    rendered_prompt = tokenizer.apply_chat_template(
        hf_prompt, tokenize=False, add_generation_prompt=True, **template_kwargs
    )
    ground_truth_sample = Sample(
        prompt=rendered_prompt,
        label="42",
        multimodal_inputs={"images": [str(image_path)]},
    )
    ground_truth_args = SimpleNamespace(
        partial_rollout=False,
        rollout_interaction_env_path="examples.geo3k_vlm.multi_turn.env_geo3k",
        max_turns=3,
        sglang_router_ip="127.0.0.1",
        sglang_router_port=30000,
        multimodal_token_space_processing=True,
        shared_media_dir=str(media_dir),
        inline_media=False,
        apply_chat_template=True,
        apply_chat_template_kwargs=template_kwargs,
        max_seq_len=None,
        use_rollout_routing_replay=True,
        num_layers=num_layers,
        moe_router_topk=topk,
    )
    ground_truth_output = await ground_truth_rollout.generate(
        GenerateFnInput(
            state=SimpleNamespace(args=ground_truth_args, tokenizer=tokenizer, processor=None),
            sample=ground_truth_sample,
            sampling_params={"temperature": 1.0, "max_new_tokens": 4096},
            evaluation=False,
        )
    )
    return ground_truth_output.samples


def test_normalize_media_parts_matches_sglang_chat_request_schema() -> None:
    """Prevents SGLang HTTP 422 / dropped `detail` / `qwen3.5_fixed.jinja` video errors on chat requests."""
    pil_image = Image.new("RGB", (4, 4), color=(12, 34, 56))
    original = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": "/shared/a.png"},
                {"type": "image", "image": {"url": "data:image/png;base64,AAAA"}, "detail": "high"},
                {"type": "image", "image": pil_image},
                {"type": "image_url", "image_url": {"url": "/shared/already_openai.png"}},
                {"type": "text", "text": "Solve for x."},
            ],
        },
        {"role": "assistant", "content": "plain string"},
    ]

    normalized = session_rollout._to_openai_messages(original)

    assert normalized[0]["content"][0] == {"type": "image_url", "image_url": {"url": "/shared/a.png"}}
    assert normalized[0]["content"][1] == {
        "type": "image_url",
        "image_url": {"url": "data:image/png;base64,AAAA", "detail": "high"},
    }
    assert normalized[0]["content"][2]["type"] == "image_url"
    assert normalized[0]["content"][2]["image_url"]["url"].startswith("data:image/png;base64,")
    assert normalized[0]["content"][3] == {"type": "image_url", "image_url": {"url": "/shared/already_openai.png"}}
    assert normalized[0]["content"][4] == {"type": "text", "text": "Solve for x."}
    assert normalized[1] == {"role": "assistant", "content": "plain string"}
    assert original[0]["content"][0] == {"type": "image", "image": "/shared/a.png"}

    # Validate normalized OpenAI chat payload against SGLang's real Pydantic schema.
    validated = ChatCompletionRequest.model_validate({"model": "default", "messages": normalized})
    assert validated.messages[0].content[1].image_url.detail == "high"

    # Non-image HF parts (e.g., video) stay untouched so qwen3.5_fixed.jinja still renders them.
    video_part = {"type": "video", "video": "/shared/clip.mp4"}
    assert session_rollout._normalize_media_part(video_part) == video_part


def test_extract_env_response_text_supports_inline_and_structured_tool_calls() -> None:
    """Ensures `env_geo3k` parses inline `<tool_call>` and treats structured `tool_calls` as authoritative."""
    inline_message = {
        "role": "assistant",
        "content": 'Let me check. <tool_call>{"name": "calc_score", "arguments": {"answer": "42"}}</tool_call>',
    }
    assert session_rollout._extract_env_response_text(inline_message) == inline_message["content"]

    parsed_message = {
        "role": "assistant",
        "content": (
            'Prose mentions <tool_call>{"name": "calc_score", "arguments": {"answer": "999"}}</tool_call> '
            'and even unclosed <tool_call>{"broken'
        ),
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "calc_score", "arguments": '{"answer": "42"}'},
            }
        ],
    }
    extracted = session_rollout._extract_env_response_text(parsed_message)
    assert extracted == '<tool_call>{"name": "calc_score", "arguments": {"answer": "42"}}</tool_call>'
    from examples.geo3k_vlm.multi_turn.env_geo3k import Geo3kEnv

    env = Geo3kEnv(ground_truth="42", max_turns=3)
    env.reset()
    _, done, outcome = env.step(extracted)
    assert done is False
    assert outcome["tool_executed"] is True
    assert outcome["score"] == 1.0


@pytest.mark.parametrize("v2_list_return", [False, True], ids=["v1-sample", "v2-list"])
async def test_generate_injects_and_strips_transient_metadata(
    monkeypatch: pytest.MonkeyPatch, v2_list_return: bool
) -> None:
    """Prevents `_geo3k_*` keys from mutating caller-owned `Sample` or leaking into trained metadata."""
    sample = Sample(
        prompt=[{"role": "user", "content": [{"type": "image", "image": "/shared/q.png"}]}],
        label="42",
        metadata={"source": "geo3k", session_rollout._GEO3K_EPISODE_VALID_KEY: True},
    )
    args = SimpleNamespace(
        apply_chat_template=False,
        max_turns=3,
        rollout_interaction_env_path="examples.geo3k_vlm.multi_turn.env_geo3k",
        custom_agent_function_path=_GEO3K_AGENT_PATH,
    )
    seen: dict[str, object] = {}

    async def fake_agentic_generate(fn_input: GenerateFnInput) -> GenerateFnOutput:
        seen["metadata"] = dict(fn_input.sample.metadata)
        returned_sample = Sample(
            prompt=fn_input.sample.prompt,
            label="42",
            status=Sample.Status.COMPLETED,
            metadata={
                **fn_input.sample.metadata,
                session_rollout._GEO3K_EPISODE_VALID_KEY: True,
                session_rollout._GEO3K_CONTEXT_REFUSED_KEY: False,
            },
        )
        return GenerateFnOutput(samples=[returned_sample] if v2_list_return else returned_sample)

    monkeypatch.setattr(session_rollout.agentic_tool_call, "generate", fake_agentic_generate)

    output = await session_rollout.generate(
        GenerateFnInput(state=SimpleNamespace(args=args), sample=sample, sampling_params={}, evaluation=False)
    )

    assert seen["metadata"][session_rollout._GEO3K_GROUND_TRUTH_KEY] == "42"
    assert seen["metadata"][session_rollout._GEO3K_MAX_TURNS_KEY] == 3
    assert seen["metadata"][session_rollout._GEO3K_ENV_PATH_KEY] == "examples.geo3k_vlm.multi_turn.env_geo3k"
    assert session_rollout._GEO3K_EPISODE_VALID_KEY not in seen["metadata"]
    assert sample.metadata == {"source": "geo3k", session_rollout._GEO3K_EPISODE_VALID_KEY: True}
    returned_samples = output.samples if isinstance(output.samples, list) else [output.samples]
    for returned_sample in returned_samples:
        assert returned_sample.metadata == {"source": "geo3k"}
        assert returned_sample.status == Sample.Status.COMPLETED


@pytest.mark.parametrize(
    ("args_overrides", "sample_kwargs", "expected_match"),
    [
        ({"apply_chat_template": True}, {"prompt": "rendered"}, "--apply-chat-template"),
        ({"max_turns": 0}, {}, "--max-turns"),
        ({"custom_agent_function_path": None}, {}, "--custom-agent-function-path"),
        ({"custom_agent_function_path": "nonexistent.module.fn"}, {}, "Failed to load custom agent function"),
        ({"custom_agent_function_path": "math.pi"}, {}, "not callable"),
        ({}, {"prompt": "already rendered string"}, "message-list prompts"),
        ({"rollout_interaction_env_path": "nonexistent.env.mod"}, {}, "Failed to load rollout interaction env"),
        ({"rollout_interaction_env_path": "json"}, {}, "no callable `build_env`"),
    ],
)
async def test_generate_rejects_invalid_config_as_non_retryable(
    args_overrides: dict, sample_kwargs: dict, expected_match: str
) -> None:
    """Config and contract errors must raise `NonRetryableError` so the rollout loop stops instead of spinning."""
    args = SimpleNamespace(
        **(
            dict(
                apply_chat_template=False,
                max_turns=3,
                rollout_interaction_env_path="examples.geo3k_vlm.multi_turn.env_geo3k",
                custom_agent_function_path=_GEO3K_AGENT_PATH,
            )
            | args_overrides
        )
    )
    sample = Sample(
        prompt=sample_kwargs.get("prompt", [{"role": "user", "content": "Solve for x."}]),
        label="42",
    )
    with pytest.raises(NonRetryableError, match=expected_match):
        await session_rollout.generate(
            GenerateFnInput(
                state=SimpleNamespace(args=args),
                sample=sample,
                sampling_params={},
                evaluation=False,
            )
        )


async def test_generate_marks_failed_partial_episode_aborted_and_context_refusal_truncated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies the positive handshake: mid-episode failures become ABORTED; max_seq_len refusals become TRUNCATED."""
    args = SimpleNamespace(
        apply_chat_template=False,
        max_turns=3,
        rollout_interaction_env_path="examples.geo3k_vlm.multi_turn.env_geo3k",
        custom_agent_function_path=_GEO3K_AGENT_PATH,
    )
    prompt = [{"role": "user", "content": "Solve for x."}]

    # Case 1: Turn 1 committed, Turn 2 raised -> agent_metadata is None -> missing handshake -> ABORTED
    # Even if input.sample.metadata tried to smuggle _geo3k_episode_valid=True, it must be stripped before delegation.
    async def fake_failed_after_turn1(fn_input: GenerateFnInput) -> GenerateFnOutput:
        assert session_rollout._GEO3K_EPISODE_VALID_KEY not in fn_input.sample.metadata
        partial_sample = Sample(
            prompt=prompt,
            label="42",
            status=Sample.Status.COMPLETED,
            metadata=dict(fn_input.sample.metadata),
        )
        return GenerateFnOutput(samples=[partial_sample])

    monkeypatch.setattr(session_rollout.agentic_tool_call, "generate", fake_failed_after_turn1)
    aborted_out = await session_rollout.generate(
        GenerateFnInput(
            state=SimpleNamespace(args=args),
            sample=Sample(prompt=prompt, label="42", metadata={session_rollout._GEO3K_EPISODE_VALID_KEY: True}),
            sampling_params={},
            evaluation=False,
        )
    )
    assert aborted_out.samples[0].status == Sample.Status.ABORTED
    assert aborted_out.samples[0].metadata == {}

    # Case 2: Turn 2 refused by --session-fit-max-seq-len -> valid episode + context_refused -> TRUNCATED
    async def fake_context_refused(fn_input: GenerateFnInput) -> GenerateFnOutput:
        refused_sample = Sample(
            prompt=prompt,
            label="42",
            status=Sample.Status.COMPLETED,
            metadata={
                **fn_input.sample.metadata,
                session_rollout._GEO3K_EPISODE_VALID_KEY: True,
                session_rollout._GEO3K_CONTEXT_REFUSED_KEY: True,
            },
        )
        return GenerateFnOutput(samples=[refused_sample])

    monkeypatch.setattr(session_rollout.agentic_tool_call, "generate", fake_context_refused)
    truncated_out = await session_rollout.generate(
        GenerateFnInput(
            state=SimpleNamespace(args=args),
            sample=Sample(prompt=prompt, label="42"),
            sampling_params={},
            evaluation=False,
        )
    )
    assert truncated_out.samples[0].status == Sample.Status.TRUNCATED
    assert truncated_out.samples[0].metadata == {}


async def test_generate_advertises_sample_agent_fields_and_skips_handshake_for_other_agents(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mixed datasets that override `Sample.agent_function_path` must be accepted without requiring geo3k handshake."""
    assert getattr(session_rollout.generate, "reads_sample_agent_fields", False) is True

    async def other_agent(**_kwargs):
        return {"custom": 1}

    monkeypatch.setattr(session_rollout, "load_function", lambda path: other_agent)

    seen_delegate: dict[str, object] = {}

    async def fake_other_generate(fn_input: GenerateFnInput) -> GenerateFnOutput:
        seen_delegate["metadata"] = dict(fn_input.sample.metadata)
        return GenerateFnOutput(
            samples=[Sample(prompt=fn_input.sample.prompt, status=Sample.Status.COMPLETED, metadata={"custom": 1})]
        )

    monkeypatch.setattr(session_rollout.agentic_tool_call, "generate", fake_other_generate)
    args = SimpleNamespace(
        apply_chat_template=False,
        max_turns=3,
        rollout_interaction_env_path="examples.geo3k_vlm.multi_turn.env_geo3k",
        custom_agent_function_path=_GEO3K_AGENT_PATH,
    )
    output = await session_rollout.generate(
        GenerateFnInput(
            state=SimpleNamespace(args=args),
            sample=Sample(
                prompt="other agent prompt",
                label="secret-answer",
                metadata={"source": "other"},
                agent_function_path="custom.other.agent",
            ),
            sampling_params={},
            evaluation=False,
        )
    )
    assert seen_delegate["metadata"] == {"source": "other"}
    assert output.samples[0].status == Sample.Status.COMPLETED
    assert output.samples[0].metadata == {"custom": 1}


async def test_run_agent_forwards_dataset_tools_and_normalizes_before_building_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dataset `metadata['tools']` must reach `/v1/chat/completions`, and bad prompts must not leak an unclosed env."""
    recorded: list[dict] = []
    tool_schema = [{"type": "function", "function": {"name": "calc_score", "parameters": {"type": "object"}}}]
    monkeypatch.setattr(
        session_rollout,
        "_post_session_chat",
        _make_stub_post(
            [
                (
                    200,
                    {
                        "choices": [
                            {"message": {"role": "assistant", "content": r"\boxed{42}"}, "finish_reason": "stop"}
                        ]
                    },
                )
            ],
            recorded,
        ),
    )
    await session_rollout.run_agent(
        base_url="http://127.0.0.1:30000/sessions/tools",
        prompt=[{"role": "user", "content": "Solve for x."}],
        request_kwargs={"temperature": 0.7},
        metadata={
            session_rollout._GEO3K_GROUND_TRUTH_KEY: "42",
            session_rollout._GEO3K_MAX_TURNS_KEY: 2,
            session_rollout._GEO3K_ENV_PATH_KEY: "examples.geo3k_vlm.multi_turn.env_geo3k",
            "tools": tool_schema,
        },
    )
    assert recorded[0]["payload"]["tools"] == tool_schema

    built = False

    def fail_if_built(**_kwargs):
        nonlocal built
        built = True
        return _FakeEnv()

    monkeypatch.setattr(session_rollout, "load_env_module", lambda _path: SimpleNamespace(build_env=fail_if_built))
    with pytest.raises(FileNotFoundError):
        await session_rollout.run_agent(
            base_url="http://127.0.0.1:30000/sessions/bad-img",
            prompt=[{"role": "user", "content": [{"type": "image", "image": {"path": "/nonexistent/img.png"}}]}],
            request_kwargs={},
            metadata={session_rollout._GEO3K_MAX_TURNS_KEY: 2},
        )
    assert built is False


async def test_run_agent_multi_turn_geo3k_loop_with_tool_feedback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verifies 3-turn `calc_score` feedback, OpenAI `image_url` payloads, auth header, and verbatim assistant replay."""
    recorded: list[dict] = []
    responses = [
        (
            200,
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": 'Try 10. <tool_call>{"name": "calc_score", "arguments": {"answer": "10"}}</tool_call>',
                            "reasoning_content": "initial guess",
                        },
                        "finish_reason": "stop",
                    }
                ]
            },
        ),
        (
            200,
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": 'Check 42. <tool_call>{"name": "calc_score", "arguments": {"answer": "42"}}</tool_call>',
                        },
                        "finish_reason": "stop",
                    }
                ]
            },
        ),
        (
            200,
            {
                "choices": [
                    {
                        "message": {"role": "assistant", "content": r"Final answer: \boxed{42}"},
                        "finish_reason": "stop",
                    }
                ]
            },
        ),
    ]
    monkeypatch.setattr(session_rollout, "_post_session_chat", _make_stub_post(responses, recorded))

    prompt = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": "/shared/geo_001.png"},
                {"type": "text", "text": "Find angle x."},
            ],
        }
    ]
    agent_metadata = await session_rollout.run_agent(
        base_url="http://127.0.0.1:30000/sessions/abc",
        prompt=prompt,
        request_kwargs={"temperature": 1.0, "max_tokens": 512},
        metadata={
            session_rollout._GEO3K_GROUND_TRUTH_KEY: "42",
            session_rollout._GEO3K_MAX_TURNS_KEY: 3,
            session_rollout._GEO3K_ENV_PATH_KEY: "examples.geo3k_vlm.multi_turn.env_geo3k",
        },
        api_key="secret-token",
    )

    assert len(recorded) == 3
    assert recorded[0]["url"] == "http://127.0.0.1:30000/sessions/abc/v1/chat/completions"
    assert recorded[0]["headers"] == {"Authorization": "Bearer secret-token"}
    assert recorded[0]["payload"]["stream"] is False
    assert recorded[0]["payload"]["messages"] == [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "/shared/geo_001.png"}},
                {"type": "text", "text": "Find angle x."},
            ],
        }
    ]
    assert recorded[1]["payload"]["messages"][1]["reasoning_content"] == "initial guess"
    assert "calc_score result: 0.0" in recorded[1]["payload"]["messages"][2]["content"][0]["text"]
    assert "calc_score result: 1.0" in recorded[2]["payload"]["messages"][4]["content"][0]["text"]

    assert agent_metadata["turns_completed"] == 3
    assert agent_metadata["tool_calls_executed"] == 2
    assert agent_metadata["last_tool_score"] == 1.0
    assert agent_metadata["last_finish_reason"] == "stop"
    assert agent_metadata["agent_metrics"]["total_tool_time"] >= 0.0


async def test_run_agent_stops_on_length_and_closes_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevents issuing extra turns after `finish_reason='length'` and guarantees `env.close()` runs."""
    recorded: list[dict] = []
    responses = [
        (
            200,
            {
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "truncated output"},
                        "finish_reason": "length",
                    }
                ]
            },
        )
    ]
    env = _FakeEnv()
    monkeypatch.setattr(session_rollout, "_post_session_chat", _make_stub_post(responses, recorded))
    monkeypatch.setattr(session_rollout, "load_env_module", lambda _path: SimpleNamespace(build_env=lambda **_: env))

    agent_metadata = await session_rollout.run_agent(
        base_url="http://127.0.0.1:30000/sessions/abc",
        prompt=[{"role": "user", "content": "hi"}],
        request_kwargs={},
        metadata={session_rollout._GEO3K_MAX_TURNS_KEY: 3},
    )

    assert len(recorded) == 1
    assert agent_metadata["turns_completed"] == 1
    assert agent_metadata["last_finish_reason"] == "length"
    assert agent_metadata[session_rollout._GEO3K_EPISODE_VALID_KEY] is True
    assert agent_metadata[session_rollout._GEO3K_CONTEXT_REFUSED_KEY] is False
    assert env.step_calls == []
    assert env.closed is True


async def test_run_agent_normalizes_pil_image_observation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevents JSON serialization crashes when an interaction environment returns a PIL image observation."""
    crop = Image.new("RGB", (6, 6), color=(200, 100, 50))
    env = _FakeEnv(
        step_result=(
            {"obs_str": "Zoomed crop.", "multi_modal_data": {"image": [crop]}},
            False,
            {"tool_executed": True},
        )
    )
    recorded: list[dict] = []
    responses = [
        (200, {"choices": [{"message": {"role": "assistant", "content": "zoom"}, "finish_reason": "stop"}]}),
        (200, {"choices": [{"message": {"role": "assistant", "content": r"\boxed{42}"}, "finish_reason": "stop"}]}),
    ]
    monkeypatch.setattr(session_rollout, "_post_session_chat", _make_stub_post(responses, recorded))
    monkeypatch.setattr(session_rollout, "load_env_module", lambda _path: SimpleNamespace(build_env=lambda **_: env))

    agent_metadata = await session_rollout.run_agent(
        base_url="http://127.0.0.1:30000/sessions/abc",
        prompt=[{"role": "user", "content": [{"type": "image", "image": "/shared/orig.png"}]}],
        request_kwargs={},
        metadata={session_rollout._GEO3K_MAX_TURNS_KEY: 2},
    )

    observation_message = recorded[1]["payload"]["messages"][2]
    assert observation_message["role"] == "user"
    assert observation_message["content"][0]["type"] == "image_url"
    assert observation_message["content"][0]["image_url"]["url"].startswith("data:image/png;base64,")
    assert observation_message["content"][1] == {"type": "text", "text": "Zoomed crop."}
    ChatCompletionRequest.model_validate(recorded[1]["payload"])
    assert agent_metadata["turns_completed"] == 2
    assert env.closed is True


async def test_run_agent_raises_on_unrelated_400_even_with_exceeds(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevents silently swallowing unrelated HTTP 400 validation errors as context-length cutoffs."""
    recorded: list[dict] = []
    responses = [
        (
            200,
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": '<tool_call>{"name": "calc_score", "arguments": {"answer": "10"}}</tool_call>',
                        },
                        "finish_reason": "stop",
                    }
                ]
            },
        ),
        (400, "temperature exceeds allowed range"),
    ]
    monkeypatch.setattr(session_rollout, "_post_session_chat", _make_stub_post(responses, recorded))

    with pytest.raises(httpx.HTTPStatusError):
        await session_rollout.run_agent(
            base_url="http://127.0.0.1:30000/sessions/abc",
            prompt=[{"role": "user", "content": "Find x."}],
            request_kwargs={},
            metadata={
                session_rollout._GEO3K_GROUND_TRUTH_KEY: "42",
                session_rollout._GEO3K_MAX_TURNS_KEY: 3,
                session_rollout._GEO3K_ENV_PATH_KEY: "examples.geo3k_vlm.multi_turn.env_geo3k",
            },
        )


async def test_run_agent_rejects_string_prompt() -> None:
    """Fails fast if a pre-rendered string prompt reaches `run_agent` instead of message dicts."""
    with pytest.raises(ValueError, match="--apply-chat-template"):
        await session_rollout.run_agent(
            base_url="http://127.0.0.1:30000/sessions/abc",
            prompt="already rendered",  # type: ignore[arg-type]
            request_kwargs={},
            metadata={session_rollout._GEO3K_MAX_TURNS_KEY: 3},
        )


async def test_session_v2_max_seq_len_refusal_keeps_completed_first_turn(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verifies real `SessionCoreV2` `assert_room_for_reply` HTTP 400 ends the loop cleanly and keeps Turn 1."""
    image_path = tmp_path / "geo_problem.png"
    image_path.write_bytes(b"\x89PNG\r\n\x1a\nfake-png-payload")
    media_dir = tmp_path / "media"
    media_dir.mkdir()

    tokenizer = _Qwen35SyntheticTokenizer()
    template_kwargs = {"enable_thinking": False, "preserve_thinking": True}
    turn_replies = ['Try 10. <tool_call>{"name": "calc_score", "arguments": {"answer": "10"}}</tool_call>']
    turn_token_ids = [tokenizer.encode(turn_replies[0], add_special_tokens=False) + [tokenizer.im_end_id]]
    turn_logprobs = [[-0.1] * len(turn_token_ids[0])]

    core, registry = _make_session_v2_core(
        tokenizer=tokenizer,
        turn_replies=turn_replies,
        turn_token_ids=turn_token_ids,
        turn_logprobs=turn_logprobs,
        media_dir=media_dir,
        template_kwargs=template_kwargs,
        patch_count=4,
        num_layers=2,
        topk=2,
    )
    hf_prompt = [
        {
            "role": "user",
            "content": [{"type": "image", "image": str(image_path)}, {"type": "text", "text": "Find x."}],
        }
    ]
    # Pick a max_seq_len large enough for Turn 1 + expanded image + reply, but smaller than Turn 1 + obs1
    # so Turn 2 hits SessionCoreV2's assert_room_for_reply HTTP 400.
    turn1_prompt_len = (
        len(tokenizer.apply_chat_template(hf_prompt, tokenize=True, add_generation_prompt=True, **template_kwargs)) + 3
    )
    max_seq_len = turn1_prompt_len + len(turn_token_ids[0]) + 10
    session_id = registry.create_session(sampling_defaults={"temperature": 1.0}, max_seq_len=max_seq_len)

    monkeypatch.setattr(session_rollout, "_post_session_chat", _make_in_process_session_post(core, session_id))

    agent_metadata = await session_rollout.run_agent(
        base_url=f"http://127.0.0.1:30000/sessions/{session_id}",
        prompt=hf_prompt,
        request_kwargs={"temperature": 1.0, "max_tokens": 512},
        metadata={
            session_rollout._GEO3K_GROUND_TRUTH_KEY: "42",
            session_rollout._GEO3K_MAX_TURNS_KEY: 3,
            session_rollout._GEO3K_ENV_PATH_KEY: "examples.geo3k_vlm.multi_turn.env_geo3k",
        },
    )

    assert agent_metadata["turns_completed"] == 1
    assert agent_metadata["last_finish_reason"] == "length"
    assert agent_metadata[session_rollout._GEO3K_EPISODE_VALID_KEY] is True
    assert agent_metadata[session_rollout._GEO3K_CONTEXT_REFUSED_KEY] is True
    collect_reply = await core.collect_samples(session_id, max_seq_len=max_seq_len, agent_metadata=agent_metadata)
    assert collect_reply.status_code == 200, collect_reply.body
    decoded = decode_samples_and_merge_input_sample(
        collect_reply.body, Sample(prompt=hf_prompt, label="42"), fields=COMPUTED_FIELDS_V2
    )
    assert len(decoded.samples) == 1
    assert len(decoded.samples[0].tokens) <= max_seq_len


async def test_session_v2_trajectory_matches_token_space_rollout_ground_truth(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Cross-checks real `SessionCoreV2` + `qwen35` TITO + `session_rollout.run_agent` against ground-truth `rollout.py`."""
    image_path = tmp_path / "geo_problem.png"
    image_path.write_bytes(b"\x89PNG\r\n\x1a\nfake-png-payload")
    media_dir = tmp_path / "media"
    media_dir.mkdir()

    tokenizer = _Qwen35SyntheticTokenizer()
    num_layers, topk, patch_count = 2, 2, 4
    turn_replies = [
        'Try 10. <tool_call>{"name": "calc_score", "arguments": {"answer": "10"}}</tool_call>',
        'Check 42. <tool_call>{"name": "calc_score", "arguments": {"answer": "42"}}</tool_call>',
        r"Final answer: \boxed{42}",
    ]
    turn_token_ids = [
        tokenizer.encode(reply, add_special_tokens=False) + [tokenizer.im_end_id] for reply in turn_replies
    ]
    turn_logprobs = [[-0.1 * (turn_index + 1)] * len(ids) for turn_index, ids in enumerate(turn_token_ids)]
    hf_prompt = [
        {
            "role": "user",
            "content": [{"type": "image", "image": str(image_path)}, {"type": "text", "text": "Find angle x."}],
        }
    ]
    template_kwargs = {"enable_thinking": False, "preserve_thinking": True}

    ground_truth_sample = await _run_ground_truth_rollout(
        monkeypatch,
        tokenizer=tokenizer,
        hf_prompt=hf_prompt,
        image_path=image_path,
        media_dir=media_dir,
        template_kwargs=template_kwargs,
        turn_replies=turn_replies,
        turn_token_ids=turn_token_ids,
        turn_logprobs=turn_logprobs,
        patch_count=patch_count,
        num_layers=num_layers,
        topk=topk,
    )

    core, registry = _make_session_v2_core(
        tokenizer=tokenizer,
        turn_replies=turn_replies,
        turn_token_ids=turn_token_ids,
        turn_logprobs=turn_logprobs,
        media_dir=media_dir,
        template_kwargs=template_kwargs,
        patch_count=patch_count,
        num_layers=num_layers,
        topk=topk,
    )
    session_id = registry.create_session(sampling_defaults={"temperature": 1.0})
    monkeypatch.setattr(session_rollout, "_post_session_chat", _make_in_process_session_post(core, session_id))

    agent_metadata = await session_rollout.run_agent(
        base_url=f"http://127.0.0.1:30000/sessions/{session_id}",
        prompt=hf_prompt,
        request_kwargs={"temperature": 1.0, "max_tokens": 512},
        metadata={
            session_rollout._GEO3K_GROUND_TRUTH_KEY: "42",
            session_rollout._GEO3K_MAX_TURNS_KEY: 3,
            session_rollout._GEO3K_ENV_PATH_KEY: "examples.geo3k_vlm.multi_turn.env_geo3k",
        },
    )
    collect_reply = await core.collect_samples(session_id, max_seq_len=None, agent_metadata=agent_metadata)
    assert collect_reply.status_code == 200, collect_reply.body
    decoded = decode_samples_and_merge_input_sample(
        collect_reply.body, Sample(prompt=hf_prompt, label="42"), fields=COMPUTED_FIELDS_V2
    )
    assert len(decoded.samples) == 1
    session_sample = decoded.samples[0]

    # Exact canonical template match (fixes missing '\n' after '<|im_end|>' from rollout.py's DUMMY_MESSAGES trim).
    assert decoded.session_metadata["tito_session_mismatch"] == []
    full_conversation = core.registry.get_session(session_id).latest().path_messages()
    canonical_ids = _expand_image_placeholders(
        tokenizer.apply_chat_template(
            full_conversation, tokenize=True, add_generation_prompt=False, **template_kwargs
        ),
        image_pad_id=tokenizer.image_pad_id,
        start_len=0,
        patch_count=patch_count,
    )
    assert session_sample.tokens == canonical_ids[:-1]

    # Exact RL training-target parity against legacy rollout.py.
    session_prompt_len = len(session_sample.tokens) - session_sample.response_length
    ground_truth_prompt_len = len(ground_truth_sample.tokens) - ground_truth_sample.response_length
    assert session_sample.tokens[:session_prompt_len] == ground_truth_sample.tokens[:ground_truth_prompt_len]

    session_trainable = [
        (token_id, logprob)
        for token_id, logprob, mask in zip(
            session_sample.tokens[session_prompt_len:],
            session_sample.rollout_log_probs,
            session_sample.loss_mask,
            strict=True,
        )
        if mask == 1
    ]
    ground_truth_trainable = [
        (token_id, logprob)
        for token_id, logprob, mask in zip(
            ground_truth_sample.tokens[ground_truth_prompt_len:],
            ground_truth_sample.rollout_log_probs,
            ground_truth_sample.loss_mask,
            strict=True,
        )
        if mask == 1
    ]
    assert session_trainable == ground_truth_trainable
    assert session_sample.multimodal_inputs == ground_truth_sample.multimodal_inputs
    expected_routed_experts = np.broadcast_to(
        np.arange(len(session_sample.tokens) - 1, dtype=np.int32)[:, None, None],
        (len(session_sample.tokens) - 1, num_layers, topk),
    )
    assert np.array_equal(session_sample.rollout_routed_experts, expected_routed_experts)
    assert grade_answer_verl(session_sample.response, "42") is True
    assert grade_answer_verl(ground_truth_sample.response, "42") is True


async def test_run_agent_disables_http_retries_and_distributed_post_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Aborted 503 turns and disconnects must execute once directly without retry or distributed-post replay."""
    from miles.utils import http_utils

    seen: list[dict] = []
    fake_client = object()

    async def fake_direct_post(client, url, payload, max_retries=60, *, headers=None, **_kwargs):
        seen.append({"client": client, "url": url, "payload": _json_clone(payload), "max_retries": max_retries})
        request = httpx.Request("POST", url)
        response = httpx.Response(
            503, text='{"error":"upstream generation aborted before completion"}', request=request
        )
        raise httpx.HTTPStatusError("HTTP 503", request=request, response=response)

    async def forbidden_distributed_post(*_args, **_kwargs):
        raise AssertionError("session_rollout must not route session chat POSTs through http_utils.post()")

    monkeypatch.setattr(session_rollout, "_rollout_client", lambda: fake_client)
    monkeypatch.setattr(session_rollout, "_post", fake_direct_post)
    monkeypatch.setattr(http_utils, "post", forbidden_distributed_post)

    with pytest.raises(httpx.HTTPStatusError) as exc_info:
        await session_rollout.run_agent(
            base_url="http://127.0.0.1:30000/sessions/sess-503",
            prompt=[{"role": "user", "content": [{"type": "text", "text": "Solve for x."}]}],
            request_kwargs={"temperature": 0.8, "max_tokens": 512},
            metadata={
                session_rollout._GEO3K_GROUND_TRUTH_KEY: "42",
                session_rollout._GEO3K_MAX_TURNS_KEY: 3,
                session_rollout._GEO3K_ENV_PATH_KEY: "examples.geo3k_vlm.multi_turn.env_geo3k",
            },
        )

    assert exc_info.value.response.status_code == 503
    assert len(seen) == 1
    assert seen[0]["client"] is fake_client
    assert seen[0]["max_retries"] == 1


async def test_run_agent_emits_tool_messages_for_structured_tool_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Structured `tool_calls` must be answered with `role='tool'` to satisfy TITO `roles_after_tool_call`."""
    from miles.rollout.session.linear_trajectory import assert_continuation_roles
    from miles.utils.chat_template_utils.tito_tokenizer import DeepSeekV41TITOTokenizer

    recorded_calls: list[dict] = []
    responses = [
        (
            200,
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "Checking answers.",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {"name": "calc_score", "arguments": '{"answer": "10"}'},
                                },
                                {
                                    "id": "call_2",
                                    "type": "function",
                                    "function": {"name": "calc_score", "arguments": '{"answer": "12"}'},
                                },
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ]
            },
        ),
        (
            200,
            {
                "choices": [
                    {
                        "message": {"role": "assistant", "content": r"Final answer: \boxed{42}"},
                        "finish_reason": "stop",
                    }
                ]
            },
        ),
    ]
    monkeypatch.setattr(session_rollout, "_post_session_chat", _make_stub_post(responses, recorded_calls))

    agent_metadata = await session_rollout.run_agent(
        base_url="http://127.0.0.1:30000/sessions/sess-tool",
        prompt=[{"role": "user", "content": [{"type": "text", "text": "Solve for x."}]}],
        request_kwargs={"temperature": 0.8, "max_tokens": 512},
        metadata={
            session_rollout._GEO3K_GROUND_TRUTH_KEY: "42",
            session_rollout._GEO3K_MAX_TURNS_KEY: 3,
            session_rollout._GEO3K_ENV_PATH_KEY: "examples.geo3k_vlm.multi_turn.env_geo3k",
        },
    )

    assert agent_metadata["turns_completed"] == 2
    assert agent_metadata["tool_calls_executed"] == 1
    assert agent_metadata[session_rollout._GEO3K_EPISODE_VALID_KEY] is True
    assert agent_metadata[session_rollout._GEO3K_CONTEXT_REFUSED_KEY] is False
    assert len(recorded_calls) == 2

    turn2_messages = recorded_calls[1]["payload"]["messages"]
    assert [msg["role"] for msg in turn2_messages] == ["user", "assistant", "tool", "tool"]
    assert turn2_messages[2] == {"role": "tool", "tool_call_id": "call_1", "content": ""}
    assert turn2_messages[3]["role"] == "tool"
    assert turn2_messages[3]["tool_call_id"] == "call_2"
    assert isinstance(turn2_messages[3]["content"], list) and turn2_messages[3]["content"][0]["type"] == "text"
    ChatCompletionRequest.model_validate(recorded_calls[1]["payload"])
    assert_continuation_roles(
        turn2_messages,
        appended_from=2,
        fixed_template=DeepSeekV41TITOTokenizer.FIXED_TEMPLATE,
    )


@pytest.mark.parametrize(
    ("first_gen", "second_gen"),
    [
        (
            "miles.rollout.generate_hub.agentic_tool_call.generate",
            "examples.geo3k_vlm.multi_turn.session_rollout.generate",
        ),
        (
            "examples.geo3k_vlm.multi_turn.session_rollout.generate",
            "miles.rollout.generate_hub.agentic_tool_call.generate",
        ),
    ],
    ids=["generic-first", "geo3k-first"],
)
def test_mixed_dataset_hook_registration_succeeds_in_either_order(
    monkeypatch: pytest.MonkeyPatch, first_gen: str, second_gen: str
) -> None:
    """Splitting `generate.add_arguments` and `run_agent.config_class` avoids partial-overlap errors in mixed runs."""
    import argparse

    from miles.utils.args.custom_function import (
        CustomFunctionConfig,
        add_user_provided_function_arguments,
        resolve_custom_function_configs,
    )
    from miles.utils.args.schema import BaseConfig

    class _MixedRunConfig(BaseConfig):
        first: CustomFunctionConfig
        second: CustomFunctionConfig
        agent: CustomFunctionConfig

    parser = argparse.ArgumentParser()
    parser.add_argument("--first", required=True)
    parser.add_argument("--second", required=True)
    parser.add_argument("--agent", required=True)
    monkeypatch.setattr(
        "sys.argv",
        [
            "test",
            "--first",
            first_gen,
            "--second",
            second_gen,
            "--agent",
            _GEO3K_AGENT_PATH,
            "--custom-agent-function-mode",
            "inline",
            "--max-turns",
            "4",
            "--rollout-interaction-env-path",
            "examples.geo3k_vlm.multi_turn.env_geo3k",
        ],
    )
    add_user_provided_function_arguments(parser, config_class=_MixedRunConfig)
    parsed = parser.parse_args()
    resolve_custom_function_configs(parsed, config_class=_MixedRunConfig)

    assert dict(parsed.first.config)["custom_agent_function_mode"] == "inline"
    assert dict(parsed.second.config)["custom_agent_function_mode"] == "inline"
    assert dict(parsed.agent.config) == {
        "max_turns": 4,
        "rollout_interaction_env_path": "examples.geo3k_vlm.multi_turn.env_geo3k",
    }


async def test_generate_honors_per_dataset_agent_config_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    """YAML per-dataset `agent:` config overrides CLI `max_turns` while invalid overrides fail non-retryably."""
    args = SimpleNamespace(
        apply_chat_template=False,
        max_turns=3,
        rollout_interaction_env_path="examples.geo3k_vlm.multi_turn.env_geo3k",
        custom_agent_function_path=_GEO3K_AGENT_PATH,
    )
    seen: dict[str, object] = {}

    async def fake_agentic_generate(fn_input: GenerateFnInput) -> GenerateFnOutput:
        seen["metadata"] = dict(fn_input.sample.metadata)
        return GenerateFnOutput(
            samples=[
                Sample(
                    prompt=fn_input.sample.prompt,
                    label="42",
                    status=Sample.Status.COMPLETED,
                    metadata={
                        **fn_input.sample.metadata,
                        session_rollout._GEO3K_EPISODE_VALID_KEY: True,
                        session_rollout._GEO3K_CONTEXT_REFUSED_KEY: False,
                    },
                )
            ]
        )

    monkeypatch.setattr(session_rollout.agentic_tool_call, "generate", fake_agentic_generate)
    prompt = [{"role": "user", "content": "Solve for x."}]
    output = await session_rollout.generate(
        GenerateFnInput(
            state=SimpleNamespace(args=args),
            sample=Sample(prompt=prompt, label="42", metadata={"agent_config": {"max_turns": 5}}),
            sampling_params={},
            evaluation=False,
        )
    )
    assert seen["metadata"][session_rollout._GEO3K_MAX_TURNS_KEY] == 5
    assert output.samples[0].status == Sample.Status.COMPLETED

    for bad_agent_config in ({"max_turns": True}, {"max_turns": 0}, "not-a-dict"):
        with pytest.raises(NonRetryableError):
            await session_rollout.generate(
                GenerateFnInput(
                    state=SimpleNamespace(args=args),
                    sample=Sample(prompt=prompt, label="42", metadata={"agent_config": bad_agent_config}),
                    sampling_params={},
                    evaluation=False,
                )
            )
