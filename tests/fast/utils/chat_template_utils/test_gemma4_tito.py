"""Real-tokenizer CPU tests for Gemma 4 TITO edge cases, comparator spans, and truncation."""

from __future__ import annotations

import json
from copy import deepcopy
from typing import Any

import pytest
from tests.ci.ci_register import register_cpu_ci
from tests.fast.utils.chat_template_utils.tito_families import load_family_tito

from miles.utils.chat_template_utils.tito_tokenizer import Gemma4TITOTokenizer, TITOTokenizerType
from miles.utils.chat_template_utils.token_seq_comparator import MismatchType

register_cpu_ci(est_time=15, suite="stage-b-cpu", labels=["rollout"])

_HARD_MISMATCHES = {MismatchType.SPECIAL_TOKEN_COUNT, MismatchType.SPECIAL_TOKEN_TYPE, MismatchType.NON_ASSISTANT_TEXT}
_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": name,
            "description": f"Look up {param}.",
            "parameters": {"type": "object", "properties": {param: {"type": "string"}}, "required": [param]},
        },
    }
    for name, param in (("get_weather", "city"), ("get_date", "timezone"))
]
_SYSTEM = {"role": "system", "content": "You are a helpful assistant."}
_USER = {"role": "user", "content": "What is the weather in Paris, and the date in UTC?"}
_NEXT_USER = {"role": "user", "content": "Thanks. And tomorrow?"}
_REASONING = "I need the weather and date tools."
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


@pytest.mark.parametrize(
    ("prefix", "appended"),
    [
        pytest.param(
            [_SYSTEM, _USER, _assistant("Let me check both.", tool_calls=_CALLS)],
            _TOOL_RESULTS,
            id="content_plus_tool_calls_then_tools",
        ),
        pytest.param(
            [_SYSTEM, _USER, _assistant("", tool_calls=_CALLS[:1])],
            [_TOOL_RESULTS[0], {"role": "assistant", "content": "Injected after tool result."}],
            id="tool_then_injected_assistant",
        ),
        pytest.param(
            [_SYSTEM, _USER, _assistant("", tool_calls=_CALLS), _TOOL_RESULTS[0]],
            [_TOOL_RESULTS[1]],
            id="open_tool_turn_continued_by_second_tool",
        ),
    ],
)
def test_gemma4_merge_edge_cases(gemma4_tito, prefix, appended):
    """Covers Gemma 4 merge paths outside the shared continuation and trajectory suites."""
    template_args = gemma4_tito.default_template_args(_TOOLS)
    full = deepcopy(prefix) + deepcopy(appended)
    prefix_ids = list(
        gemma4_tito.apply_chat_template(
            prefix, add_generation_prompt=False, tokenize=True, template_args=template_args
        )
    )
    while prefix_ids and prefix_ids[-1] in gemma4_tito.trailing_token_ids:
        prefix_ids.pop()
    merged = gemma4_tito.merge_tokens(prefix, full, prefix_ids, template_args=template_args)
    expected = gemma4_tito.apply_chat_template(full, add_generation_prompt=True, template_args=template_args)
    assert gemma4_tito.tokenizer.decode(merged) == expected


def test_comparator_pre_and_post_tool_response_spans(gemma4_tito):
    """Both `<|turn>model` and `<tool_response|>` spans classify as assistant; other spans stay hard."""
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
    comparator = gemma4_tito.create_comparator()

    sampled = canonical.replace("First thought.<channel|>", "<channel|>").replace(
        "Second thought.<channel|>", "Second thought.\n<channel|>"
    )
    assistant_diffs = comparator.compare_sequences(_encode(gemma4_tito, canonical), _encode(gemma4_tito, sampled))
    assert len(assistant_diffs) == 2 and all(m.type == MismatchType.ASSISTANT_TEXT for m in assistant_diffs)

    for old, new in (
        ("You are a helpful assistant.", "You are a terse assistant."),
        ("What is the weather in Paris", "What is the weather in Lyon"),
        ("Sunny, 21 degrees.", "Rainy, 12 degrees."),
    ):
        corrupted = canonical.replace(old, new, 1)
        diffs = comparator.compare_sequences(_encode(gemma4_tito, canonical), _encode(gemma4_tito, corrupted))
        assert [m.type for m in diffs] == [MismatchType.NON_ASSISTANT_TEXT]


_TRUNCATION_FIXTURES: dict[str, tuple[list[dict[str, Any]], dict[str, Any]]] = {
    "answer": ([_SYSTEM, _USER], _assistant("It is sunny in Paris.")),
    "two_calls": ([_SYSTEM, _USER], _assistant("Checking.", tool_calls=_CALLS)),
    "call_in_reasoning": (
        [_SYSTEM, _USER],
        _assistant("Done.", reasoning='Draft: <|tool_call>call:get_weather{city:<|"|>Paris<|"|>}<tool_call|> ok.'),
    ),
    "after_tool_turn": (
        [_SYSTEM, _USER, _assistant("", tool_calls=_CALLS), *_TOOL_RESULTS],
        _assistant("Sunny, on 2026-10-10."),
    ),
}


_COMPLETE_CALL_BODIES = (
    'call:get_weather{city:<|"|>Paris<|"|>}',
    'call:get_date{timezone:<|"|>UTC<|"|>}',
)


def _expected_cut_state(prompt: str, prefix_text: str, *, has_real_calls: bool) -> tuple[str, str, int]:
    """Independent oracle for ``(cut_kind, closer, completed_calls)`` on ``_TRUNCATION_FIXTURES``."""
    prompt_opens_think = prompt.rfind("<|channel>") > prompt.rfind("<channel|>")
    in_think = (prompt_opens_think or "<|channel>" in prefix_text) and "<channel|>" not in prefix_text
    if in_think:
        in_inner_call = prefix_text.count("<|tool_call>") > prefix_text.count("<tool_call|>")
        if in_inner_call:
            return "tool_call", "<tool_call|><channel|><turn|>", 0
        return "reasoning", "<channel|><turn|>", 0
    if not has_real_calls:
        return "answer", "<turn|>", 0
    after_think = prefix_text.split("<channel|>", 1)[1] if "<channel|>" in prefix_text else prefix_text
    completed_calls = sum(body in after_think for body in _COMPLETE_CALL_BODIES)
    in_call = after_think.count("<|tool_call>") > after_think.count("<tool_call|>")
    cut_kind = "tool_call" if in_call else "answer"
    closer = ("<tool_call|>" if in_call else "") + ("<|tool_response>" if completed_calls else "<turn|>")
    return cut_kind, closer, completed_calls


@pytest.mark.parametrize("fixture", list(_TRUNCATION_FIXTURES))
def test_close_at_every_cut(gemma4_tito, fixture):
    """Every cut token matches the independent closer oracle and merges with zero hard mismatches."""
    messages, assistant = _TRUNCATION_FIXTURES[fixture]
    template_args = gemma4_tito.default_template_args(_TOOLS)
    prompt = gemma4_tito.apply_chat_template(messages, add_generation_prompt=True, template_args=template_args)
    with_turn = gemma4_tito.apply_chat_template(
        messages + [assistant], add_generation_prompt=False, template_args=template_args
    )
    assert with_turn.startswith(prompt)

    prompt_ids = _encode(gemma4_tito, prompt)
    sampled = _encode(gemma4_tito, with_turn[len(prompt) :].rstrip())
    start = len(prompt_ids)
    comparator = gemma4_tito.create_comparator()
    has_real_calls = bool(assistant.get("tool_calls"))

    for cut in range(len(sampled)):
        token_ids = prompt_ids + sampled[:cut]
        prefix_text = gemma4_tito.tokenizer.decode(sampled[:cut])
        expected_cut_kind, expected_closer, completed_calls = _expected_cut_state(
            prompt, prefix_text, has_real_calls=has_real_calls
        )
        closer = gemma4_tito.close_truncated_turn(token_ids, start)
        assert gemma4_tito.cut_kind(token_ids, start) == expected_cut_kind
        assert gemma4_tito.tokenizer.decode(closer) == expected_closer
        closed = token_ids + closer
        assert gemma4_tito.check_turn_structure(closed, (start, len(closed))) == []

        stored = (
            _assistant(assistant["content"], tool_calls=_CALLS[:completed_calls])
            if completed_calls
            else _assistant("partial")
        )
        old_msgs = messages + [stored]
        appended = _TOOL_RESULTS[:completed_calls] if completed_calls else [_NEXT_USER]
        new_msgs = old_msgs + appended
        merged = gemma4_tito.merge_tokens(old_msgs, new_msgs, closed, template_args=template_args)
        assert merged[: len(closed)] == closed
        expected = _encode(
            gemma4_tito,
            gemma4_tito.apply_chat_template(new_msgs, add_generation_prompt=True, template_args=template_args),
        )
        assert not [m for m in comparator.compare_sequences(expected, merged) if m.type in _HARD_MISMATCHES]


@pytest.mark.parametrize(
    ("prompt", "completion", "expected_cut_kind", "expected_closer"),
    [
        ("<bos><|turn>user\nQ<turn|>\n<|turn>model\n", "<|channel>thought\nWork", "reasoning", "<channel|><turn|>"),
        (
            "<bos><|turn>user\nQ<turn|>\n<|turn>model\n",
            '<|channel>thought\nOk<channel|><|tool_call>call:get_weather{city:<|"|>a}b',
            "tool_call",
            "<tool_call|><turn|>",
        ),
        (
            "<bos><|turn>user\nQ<turn|>\n<|turn>model\n",
            '<|channel>thought\nOk<channel|><|tool_call>call:get_weather{city:<|"|>a}b<|"|>}',
            "tool_call",
            "<tool_call|><|tool_response>",
        ),
        ("<bos><|turn>user\nQ<turn|>\n<|turn>model\n", "<|channel>thought\nOk<channel|>Ans", "answer", "<turn|>"),
        (
            '<bos><|turn>user\nQ<turn|>\n<|turn>model\n<|tool_call>call:get_weather{city:<|"|>Paris<|"|>}<tool_call|>'
            '<|tool_response>response:get_weather{value:<|"|>sunny<|"|>}<tool_response|><|channel>thought\n',
            "The weather is",
            "reasoning",
            "<channel|><turn|>",
        ),
    ],
)
def test_truncation_cut_kinds_and_closers(gemma4_tito, prompt, completion, expected_cut_kind, expected_closer):
    prompt_ids = _encode(gemma4_tito, prompt)
    token_ids = prompt_ids + _encode(gemma4_tito, completion)
    assert gemma4_tito.cut_kind(token_ids, len(prompt_ids)) == expected_cut_kind
    closer = gemma4_tito.close_truncated_turn(token_ids, len(prompt_ids))
    assert gemma4_tito.tokenizer.decode(closer) == expected_closer
    assert gemma4_tito.check_turn_structure(token_ids + closer, (len(prompt_ids), len(token_ids) + len(closer))) == []


@pytest.mark.parametrize(
    ("completion", "problem"),
    [
        ("<|channel>thought\nR<turn|>", "unclosed: '<channel|>'"),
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
