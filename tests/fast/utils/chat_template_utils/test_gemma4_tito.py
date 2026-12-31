"""Real-tokenizer CPU tests for the Gemma 4 TITO family."""

from __future__ import annotations

import json
from copy import deepcopy
from typing import Any

import pytest
from tests.ci.ci_register import register_cpu_ci
from tests.fast.utils.chat_template_utils.tito_families import load_family_tito

from miles.utils.chat_template_utils.tito_tokenizer import (
    Gemma4TITOTokenizer,
    TITOTokenizerType,
    extract_template_args,
)
from miles.utils.chat_template_utils.token_seq_comparator import MismatchType

register_cpu_ci(est_time=40, suite="stage-b-cpu", labels=["rollout"])

_HARD_MISMATCHES = {MismatchType.SPECIAL_TOKEN_COUNT, MismatchType.SPECIAL_TOKEN_TYPE, MismatchType.NON_ASSISTANT_TEXT}

_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Look up weather.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_date",
            "description": "Look up date.",
            "parameters": {
                "type": "object",
                "properties": {"timezone": {"type": "string"}},
                "required": ["timezone"],
            },
        },
    },
]
_SYSTEM = {"role": "system", "content": "You are a helpful assistant."}
_USER = {"role": "user", "content": "What is the weather in Paris, and the date in UTC?"}
_NEXT_USER = {"role": "user", "content": "Thanks. And tomorrow?"}
_MID_SYSTEM = {"role": "system", "content": "Keep replies to one sentence."}
_REASONING = "The user asks for the weather and the date, so I need both tools."
_CALLS = [
    {
        "id": "call_0",
        "type": "function",
        "function": {"name": "get_weather", "arguments": json.dumps({"city": "Paris"})},
    },
    {
        "id": "call_1",
        "type": "function",
        "function": {"name": "get_date", "arguments": json.dumps({"timezone": "UTC"})},
    },
]
_TOOL_RESULTS = [
    {"role": "tool", "tool_call_id": "call_0", "content": "Sunny, 21 degrees."},
    {"role": "tool", "tool_call_id": "call_1", "content": "2026-10-10"},
]


def _assistant(content: str, *, reasoning: str | None = _REASONING, tool_calls=None) -> dict[str, Any]:
    msg: dict[str, Any] = {"role": "assistant", "content": content}
    if reasoning is not None:
        msg["reasoning_content"] = reasoning
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return msg


@pytest.fixture(scope="module")
def gemma4_tito() -> Gemma4TITOTokenizer:
    tito = load_family_tito(TITOTokenizerType.GEMMA4)
    assert isinstance(tito, Gemma4TITOTokenizer)
    return tito


def _encode(tito: Gemma4TITOTokenizer, text: str) -> list[int]:
    return tito.tokenizer.encode(text, add_special_tokens=False)


def _simulate_model_stop_ids(
    tito: Gemma4TITOTokenizer, messages: list[dict[str, Any]], template_args: dict
) -> list[int]:
    ids = list(
        tito.apply_chat_template(messages, add_generation_prompt=False, tokenize=True, template_args=template_args)
    )
    while ids and ids[-1] in tito.trailing_token_ids:
        ids.pop()
    return ids


def _assert_merge_roundtrip(
    tito: Gemma4TITOTokenizer, prefix: list[dict[str, Any]], appended: list[dict[str, Any]], *, tools=_TOOLS
) -> list[int]:
    template_args = tito.default_template_args(tools)
    full = prefix + appended
    prefix_ids = _simulate_model_stop_ids(tito, prefix, template_args)
    merged = tito.merge_tokens(prefix, full, prefix_ids, template_args=template_args)
    expected_text = tito.apply_chat_template(full, add_generation_prompt=True, template_args=template_args)
    assert tito.tokenizer.decode(merged) == expected_text
    return merged


# ---------------------------------------------------------------------------
# TITO merge roundtrips (injected assistant, content+tool_calls, open tool turns)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("prefix", "appended"),
    [
        pytest.param(
            [_SYSTEM, _USER, _assistant("It is sunny in Paris.")],
            [{"role": "assistant", "content": "Injected follow-up."}],
            id="assistant_after_answer",
        ),
        pytest.param(
            [_SYSTEM, _USER, _assistant("It is sunny in Paris.")],
            [
                {"role": "assistant", "content": "First injected."},
                {"role": "assistant", "content": "Second injected."},
                _NEXT_USER,
            ],
            id="consecutive_assistants_then_user",
        ),
        pytest.param(
            [_SYSTEM, _USER, _assistant("", tool_calls=_CALLS[:1])],
            [{"role": "assistant", "content": "Injected after unanswered tool call."}],
            id="assistant_after_unanswered_tool_call",
        ),
        pytest.param(
            [_SYSTEM, _USER, _assistant("", tool_calls=_CALLS[:1])],
            [_TOOL_RESULTS[0], {"role": "assistant", "content": "Injected after tool result."}],
            id="tool_then_injected_assistant",
        ),
        pytest.param(
            [_SYSTEM, _USER, _assistant("Let me check both.", tool_calls=_CALLS)],
            _TOOL_RESULTS,
            id="content_plus_tool_calls_then_tools",
        ),
        pytest.param(
            [_SYSTEM, _USER, _assistant("", tool_calls=_CALLS), *_TOOL_RESULTS, _assistant("Sunny on 2026-10-10.")],
            [_NEXT_USER],
            id="post_tool_answer_then_user_preserves_thinking",
        ),
        pytest.param(
            [_SYSTEM, _USER, _assistant("", tool_calls=_CALLS), *_TOOL_RESULTS, _assistant("Sunny on 2026-10-10.")],
            [_MID_SYSTEM],
            id="post_tool_answer_then_mid_system",
        ),
        pytest.param(
            [
                _SYSTEM,
                _USER,
                _assistant("", tool_calls=_CALLS[:1]),
                _TOOL_RESULTS[0],
                _assistant("", tool_calls=_CALLS[1:]),
            ],
            [_TOOL_RESULTS[1]],
            id="chained_tool_call_then_second_tool",
        ),
        pytest.param(
            [_SYSTEM, _USER, _assistant("", tool_calls=_CALLS[:1]), _TOOL_RESULTS[0]],
            [_NEXT_USER],
            id="open_tool_response_turn_closed_by_user",
        ),
        pytest.param(
            [_SYSTEM, _USER, _assistant("", tool_calls=_CALLS), _TOOL_RESULTS[0]],
            [_TOOL_RESULTS[1]],
            id="open_tool_response_turn_continued_by_second_tool",
        ),
    ],
)
def test_actual_tito_roundtrip(gemma4_tito, prefix, appended):
    _assert_merge_roundtrip(gemma4_tito, deepcopy(prefix), deepcopy(appended))


def test_orphan_tool_message_raises(gemma4_tito):
    messages = [_SYSTEM, _USER, _assistant("Done."), _TOOL_RESULTS[0]]
    with pytest.raises(ValueError, match="no previous assistant message with a tool call"):
        gemma4_tito.apply_chat_template(
            messages, add_generation_prompt=True, template_args=gemma4_tito.default_template_args()
        )
    with pytest.raises(ValueError):
        gemma4_tito.apply_chat_template(
            messages, add_generation_prompt=True, template_args=gemma4_tito.default_template_args(_TOOLS)
        )


# ---------------------------------------------------------------------------
# Comparator segmentation: pre- and post-<tool_response|> assistant spans vs non-assistant
# ---------------------------------------------------------------------------


def test_comparator_classifies_pre_and_post_tool_response_assistant_spans(gemma4_tito):
    template_args = gemma4_tito.default_template_args(_TOOLS)
    messages = [
        _SYSTEM,
        _USER,
        _assistant("", reasoning="First thought.", tool_calls=_CALLS[:1]),
        _TOOL_RESULTS[0],
        _assistant("Paris is sunny.", reasoning="Second thought."),
        _NEXT_USER,
    ]
    canonical = gemma4_tito.apply_chat_template(messages, add_generation_prompt=True, template_args=template_args)
    # Simulate real model emissions: empty thought before tool call and trailing
    # newline inside post-tool reasoning.
    sampled = canonical.replace("First thought.<channel|>", "<channel|>").replace(
        "Second thought.<channel|>", "Second thought.\n<channel|>"
    )
    mismatches = gemma4_tito.create_comparator().compare_sequences(
        _encode(gemma4_tito, canonical), _encode(gemma4_tito, sampled)
    )
    assert mismatches
    assert all(m.type == MismatchType.ASSISTANT_TEXT for m in mismatches), [m.to_dict() for m in mismatches]


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("What is the weather in Paris", "What is the weather in Lyon"),
        ("Sunny, 21 degrees.", "Rainy, 12 degrees."),
        ("You are a helpful assistant.", "You are a terse assistant."),
    ],
)
def test_comparator_flags_non_assistant_drift_as_hard(gemma4_tito, old, new):
    template_args = gemma4_tito.default_template_args(_TOOLS)
    messages = [
        _SYSTEM,
        _USER,
        _assistant("", tool_calls=_CALLS[:1]),
        _TOOL_RESULTS[0],
        _assistant("Paris is sunny."),
    ]
    canonical = gemma4_tito.apply_chat_template(messages, add_generation_prompt=False, template_args=template_args)
    corrupted = canonical.replace(old, new, 1)
    mismatches = gemma4_tito.create_comparator().compare_sequences(
        _encode(gemma4_tito, canonical), _encode(gemma4_tito, corrupted)
    )
    assert [m.type for m in mismatches] == [MismatchType.NON_ASSISTANT_TEXT]


# ---------------------------------------------------------------------------
# Truncation closing: every token cut across answer, reasoning, tool calls, and post-tool turns
# ---------------------------------------------------------------------------


_TRUNCATION_FIXTURES: dict[str, tuple[list[dict[str, Any]], dict[str, Any]]] = {
    "answer": ([_SYSTEM, _USER], _assistant("It is sunny in Paris.")),
    "reasoning_only": ([_SYSTEM, _USER], _assistant("")),
    "one_call": ([_SYSTEM, _USER], _assistant("Checking.", tool_calls=_CALLS[:1])),
    "two_calls": ([_SYSTEM, _USER], _assistant("Let me check both.", tool_calls=_CALLS)),
    "calls_only": ([_SYSTEM, _USER], _assistant("", tool_calls=_CALLS)),
    "call_in_reasoning": (
        [_SYSTEM, _USER],
        _assistant(
            "Done.",
            reasoning='Draft: <|tool_call>call:get_weather{city:<|"|>Paris<|"|>}<tool_call|> Then answer.',
        ),
    ),
    "after_tool_turn": (
        [_SYSTEM, _USER, _assistant("", tool_calls=_CALLS), *_TOOL_RESULTS],
        _assistant("Sunny, on 2026-10-10."),
    ),
}


@pytest.mark.parametrize("fixture", list(_TRUNCATION_FIXTURES))
def test_close_at_every_cut(gemma4_tito, fixture):
    messages, assistant = _TRUNCATION_FIXTURES[fixture]
    request = {"chat_template_kwargs": {}, "tools": _TOOLS}
    template_args = extract_template_args(gemma4_tito.resolve_request_args(request, turn_args=None))

    history = gemma4_tito.apply_chat_template(messages, add_generation_prompt=False, template_args=template_args)
    prompt = gemma4_tito.apply_chat_template(messages, add_generation_prompt=True, template_args=template_args)
    with_turn = gemma4_tito.apply_chat_template(
        messages + [assistant], add_generation_prompt=False, template_args=template_args
    )
    assert prompt.startswith(history) and with_turn.startswith(prompt)

    prompt_ids = _encode(gemma4_tito, prompt)
    completion = with_turn[len(prompt) :].rstrip()
    sampled = _encode(gemma4_tito, completion)
    start = len(prompt_ids)
    comparator = gemma4_tito.create_comparator()

    # Cut before every token of the reply (excluding the sampled end-of-turn token).
    for cut in range(len(sampled)):
        token_ids = prompt_ids + sampled[:cut]
        closer = gemma4_tito.close_truncated_turn(token_ids, start)
        closed = token_ids + closer
        assert (
            gemma4_tito.check_turn_structure(closed, (start, len(closed))) == []
        ), f"{fixture} cut={cut} after {gemma4_tito.tokenizer.decode(sampled[:cut])!r}"

        # Match the stored assistant message SGLang's parser would produce for this cut.
        closed_ends_with_tool_resp = closed[-1] == gemma4_tito.tokenizer.convert_tokens_to_ids("<|tool_response>")
        stored_assistant = (
            assistant if (closed_ends_with_tool_resp and assistant.get("tool_calls")) else _assistant("partial")
        )
        old_msgs = messages + [stored_assistant]
        appended = (
            _TOOL_RESULTS[: len(stored_assistant["tool_calls"])]
            if stored_assistant.get("tool_calls")
            else [_NEXT_USER]
        )
        new_msgs = old_msgs + appended
        merged = gemma4_tito.merge_tokens(old_msgs, new_msgs, closed, template_args=template_args)
        assert merged[: len(closed)] == closed
        expected = _encode(
            gemma4_tito,
            gemma4_tito.apply_chat_template(new_msgs, add_generation_prompt=True, template_args=template_args),
        )
        hard = [m for m in comparator.compare_sequences(expected, merged) if m.type in _HARD_MISMATCHES]
        assert not hard, [m.to_dict() for m in hard]


@pytest.mark.parametrize(
    ("completion", "expected_cut_kind", "expected_closer"),
    [
        ("<|channel>thought\nThinking", "reasoning", "<channel|><turn|>"),
        ("<|channel>thought\nThinking\n", "reasoning", "<channel|><turn|>"),
        (
            '<|channel>thought\nOk<channel|><|tool_call>call:get_weather{city:<|"|>Par',
            "tool_call",
            "<tool_call|><turn|>",
        ),
        (
            '<|channel>thought\nOk<channel|><|tool_call>call:get_weather{city:<|"|>Paris<|"|>}',
            "tool_call",
            "<tool_call|><|tool_response>",
        ),
        (
            '<|channel>thought\nOk<channel|><|tool_call>call:get_weather{city:<|"|>Paris<|"|>}<tool_call|>',
            "answer",
            "<|tool_response>",
        ),
        (
            '<|channel>thought\nOk<channel|><|tool_call>call:get_weather{city:<|"|>Paris<|"|>}<tool_call|>'
            '<|tool_call>call:get_date{timezone:<|"|>U',
            "tool_call",
            "<tool_call|><|tool_response>",
        ),
        ("<|channel>thought\nOk<channel|>It is sunny", "answer", "<turn|>"),
    ],
)
def test_truncation_cut_kinds_and_exact_closers(gemma4_tito, completion, expected_cut_kind, expected_closer):
    prompt_ids = _encode(gemma4_tito, "<bos><|turn>user\nQ<turn|>\n<|turn>model\n")
    token_ids = prompt_ids + _encode(gemma4_tito, completion)
    assert gemma4_tito.cut_kind(token_ids, len(prompt_ids)) == expected_cut_kind
    closer = gemma4_tito.close_truncated_turn(token_ids, len(prompt_ids))
    assert gemma4_tito.tokenizer.decode(closer) == expected_closer
    closed = token_ids + closer
    assert gemma4_tito.check_turn_structure(closed, (len(prompt_ids), len(closed))) == []


def test_truncation_post_tool_prompt_opens_reasoning(gemma4_tito):
    prompt_ids = _encode(
        gemma4_tito,
        '<bos><|turn>user\nQ<turn|>\n<|turn>model\n<|tool_call>call:get_weather{city:<|"|>Paris<|"|>}<tool_call|>'
        '<|tool_response>response:get_weather{value:<|"|>sunny<|"|>}<tool_response|><|channel>thought\n',
    )
    token_ids = prompt_ids + _encode(gemma4_tito, "The weather is")
    assert gemma4_tito.cut_kind(token_ids, len(prompt_ids)) == "reasoning"
    closer = gemma4_tito.close_truncated_turn(token_ids, len(prompt_ids))
    assert gemma4_tito.tokenizer.decode(closer) == "<channel|><turn|>"
    closed = token_ids + closer
    assert gemma4_tito.check_turn_structure(closed, (len(prompt_ids), len(closed))) == []


@pytest.mark.parametrize(
    ("completion", "problem"),
    [
        ("<|channel>thought\nR<channel|>C", "turn does not end with '<turn|>'"),
        ("<|channel>thought\nR<turn|>", "unclosed: '<channel|>'"),
        ("<|channel>thought\nR<channel|><|tool_call>call:f{a:1}<turn|>", "unclosed: '<tool_call|>'"),
        (
            "<|channel>thought\nR<channel|><|tool_call>call:f{a:1}<tool_call|><turn|>",
            "turn does not end with '<|tool_response>'",
        ),
        ("<|channel>thought\n<|tool_call><channel|>C<turn|>", "'<channel|>' at offset"),
    ],
)
def test_check_turn_structure_reports_problems(gemma4_tito, completion, problem):
    prompt_ids = _encode(gemma4_tito, "<bos><|turn>user\nQ<turn|>\n<|turn>model\n")
    token_ids = prompt_ids + _encode(gemma4_tito, completion)
    problems = gemma4_tito.check_turn_structure(token_ids, (len(prompt_ids), len(token_ids)))
    assert any(p.startswith(problem) for p in problems), problems
