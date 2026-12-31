"""Google Gemma 4 TITO tokenizer."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from miles.utils.chat_template_utils.message_matcher_hub import assert_messages_append_only_with_allowed_role
from miles.utils.chat_template_utils.tito_tokenizer.base import (
    _DUMMY_SYSTEM,
    FixedTemplate,
    TITOTokenizer,
    _build_dummy_assistant,
)
from miles.utils.chat_template_utils.truncation import MarkerPair, _decode_turn
from miles.utils.reasoning import REASONING_DELIMITERS

_THINK_OPEN, _THINK_CLOSE = REASONING_DELIMITERS["gemma4"]
_TOOL_CALL_OPEN, _TOOL_CALL_CLOSE = "<|tool_call>", "<tool_call|>"
_STRING_DELIM = '<|"|>'
_TURN_END, _TOOL_RESPONSE_OPEN = "<turn|>", "<|tool_response>"

_THINK_PAIR = MarkerPair(_THINK_OPEN, _THINK_CLOSE)
_TOOL_CALL_PAIR = MarkerPair(_TOOL_CALL_OPEN, _TOOL_CALL_CLOSE)
_MARKER_ROLES: dict[str, tuple[MarkerPair, bool]] = {
    _THINK_PAIR.open: (_THINK_PAIR, True),
    _THINK_PAIR.close_marker: (_THINK_PAIR, False),
    _TOOL_CALL_PAIR.open: (_TOOL_CALL_PAIR, True),
    _TOOL_CALL_PAIR.close_marker: (_TOOL_CALL_PAIR, False),
}
_MARKER_RE = re.compile("|".join(re.escape(marker) for marker in sorted(_MARKER_ROLES, key=len, reverse=True)))

# gemma4 marks intra-turn control tokens special=True; restrict segment boundaries to message/tool delimiters
_GEMMA4_BOUNDARY_TOKENS = (
    "<bos>",
    "<eos>",
    "<|turn>",
    "<turn|>",
    "<|tool_response>",
    "<tool_response|>",
)


def _gemma4_segment_special_token_ids(tokenizer: Any) -> set[int]:
    return {tokenizer.convert_tokens_to_ids(token) for token in _GEMMA4_BOUNDARY_TOKENS}


def _skip_delimited_string(text: str, pos: int) -> int:
    previous = pos - 1
    while previous >= 0 and text[previous].isspace():
        previous -= 1
    start = pos + len(_STRING_DELIM)
    # <|"|> opens a string only in value position; elsewhere it closes an earlier string
    if previous >= 0 and text[previous] not in ":[,{":
        return start
    end = text.find(_STRING_DELIM, start)
    return len(text) if end == -1 else end + len(_STRING_DELIM)


def _find_matching_brace(text: str) -> int:
    depth = 1
    pos = 0
    while pos < len(text) and depth > 0:
        if text.startswith(_STRING_DELIM, pos):
            pos = _skip_delimited_string(text, pos)
            continue
        if text[pos] == "{":
            depth += 1
        elif text[pos] == "}":
            depth -= 1
        pos += 1
    return (pos - 1) if depth == 0 else -1


# match SGLang Gemma4Detector: balanced call:name{...} outside reasoning
def _has_complete_tool_call(text: str) -> bool:
    if _TOOL_CALL_OPEN not in text:
        return False
    search_from = 0
    while (start := text.find(_TOOL_CALL_OPEN, search_from)) != -1:
        end = text.find(_TOOL_CALL_CLOSE, start + len(_TOOL_CALL_OPEN))
        inner = text[start + len(_TOOL_CALL_OPEN) : end if end != -1 else None].lstrip(" \n\t")
        if inner.startswith("call:"):
            brace = inner.find("{")
            if brace != -1 and _find_matching_brace(inner[brace + 1 :]) != -1:
                return True
        if end == -1:
            break
        search_from = end + len(_TOOL_CALL_CLOSE)
    return False


def _scan_gemma4_turn(prompt_text: str, completion_text: str) -> tuple[list[MarkerPair], list[str], bool]:
    stack: list[MarkerPair] = [_THINK_PAIR] if prompt_text.rfind(_THINK_OPEN) > prompt_text.rfind(_THINK_CLOSE) else []
    problems: list[str] = []
    non_reasoning_chunks: list[str] = []
    pos = 0

    for match in _MARKER_RE.finditer(completion_text):
        in_reasoning = _THINK_PAIR in stack
        if not in_reasoning:
            non_reasoning_chunks.append(completion_text[pos : match.start()])
        pair, is_open = _MARKER_ROLES[match.group()]
        if is_open:
            if not in_reasoning and pair == _TOOL_CALL_PAIR:
                non_reasoning_chunks.append(match.group())
            stack.append(pair)
        elif stack and stack[-1] == pair:
            stack.pop()
            if not in_reasoning and pair == _TOOL_CALL_PAIR:
                non_reasoning_chunks.append(match.group())
        else:
            problems.append(f"{pair.close_marker!r} at offset {match.start()} does not close the innermost structure")
            if pair in stack:
                del stack[len(stack) - 1 - stack[::-1].index(pair) :]
        pos = match.end()

    if _THINK_PAIR not in stack:
        non_reasoning_chunks.append(completion_text[pos:])

    return stack, problems, _has_complete_tool_call("".join(non_reasoning_chunks))


@dataclass(frozen=True)
class Gemma4Truncation:
    """Close a Gemma 4 assistant turn cut by ``finish_reason='length'`` (``TruncationCloser``).

    Normal turns end with ``<turn|>``; turns with a complete tool call outside
    reasoning end with ``<|tool_response>`` so tool results follow inside the
    same ``<|turn>model`` block.
    """

    @property
    def reasoning_answer_delimiter(self) -> str:
        return _THINK_CLOSE

    def close_truncated_turn(
        self, token_ids: list[int], completion_start: int, *, tokenizer: Any, message_boundary_ids: set[int]
    ) -> list[int]:
        prompt_text, completion_text = _decode_turn(tokenizer, token_ids, completion_start, message_boundary_ids)
        stack, _, has_complete_call = _scan_gemma4_turn(prompt_text, completion_text)
        closer = "".join(pair.close for pair in reversed(stack))
        closer += _TOOL_RESPONSE_OPEN if has_complete_call else _TURN_END
        return tokenizer.encode(closer, add_special_tokens=False)

    def check_turn_structure(
        self, token_ids: list[int], span: tuple[int, int], *, tokenizer: Any, message_boundary_ids: set[int]
    ) -> list[str]:
        start, end = span
        prompt_text, turn_text = _decode_turn(tokenizer, token_ids[:end], start, message_boundary_ids)
        stack, problems, has_complete_call = _scan_gemma4_turn(prompt_text, turn_text)
        if stack:
            problems.append("unclosed: " + ", ".join(repr(pair.close_marker) for pair in reversed(stack)))
        expected_end = _TOOL_RESPONSE_OPEN if has_complete_call else _TURN_END
        expected_end_ids = tokenizer.encode(expected_end, add_special_tokens=False)
        if token_ids[start:end][-len(expected_end_ids) :] != expected_end_ids:
            problems.append(f"turn does not end with {expected_end!r}")
        return problems

    def cut_kind(
        self, token_ids: list[int], completion_start: int, *, tokenizer: Any, message_boundary_ids: set[int]
    ) -> str:
        prompt_text, completion_text = _decode_turn(tokenizer, token_ids, completion_start, message_boundary_ids)
        stack, _, _ = _scan_gemma4_turn(prompt_text, completion_text)
        if _TOOL_CALL_PAIR in stack:
            return "tool_call"
        return "reasoning" if stack else "answer"


class Gemma4TITOTokenizer(TITOTokenizer):
    """Google Gemma 4 family (26B-A4B-it, 31B-it, E2B/E4B-it).

    Tool calls, tool responses, and follow-up replies share one
    ``<|turn>model\\n...<turn|>\\n`` block: normal turns stop at ``<turn|>``
    (``merge_tokens`` appends ``\\n``), tool-call turns stop at
    ``<|tool_response>``, and post-tool replies resume after
    ``<tool_response|>``. ``enable_thinking=True`` is pinned because
    ``enable_thinking=False`` prefills an empty thinking block that
    re-rendering drops.
    """

    reasoning_parser = "gemma4"
    tool_call_parser = "gemma4"

    FIXED_TEMPLATE = FixedTemplate(
        template="gemma4_fixed.jinja",
        extra_kwargs={"preserve_thinking": True, "enable_thinking": True},
        roles_after_no_tool_call=frozenset({"user", "system", "assistant"}),
        truncation_closer=Gemma4Truncation(),
    )

    _default_assistant_start_str: tuple[str, ...] = ("<|turn>model", "<tool_response|>")

    def __init__(
        self,
        tokenizer: Any,
        chat_template_kwargs: dict[str, Any] | None = None,
        assistant_start_str: str | tuple[str, ...] | None = None,
    ):
        super().__init__(
            tokenizer,
            chat_template_kwargs=chat_template_kwargs,
            assistant_start_str=assistant_start_str or self._default_assistant_start_str,
            special_token_ids=_gemma4_segment_special_token_ids(tokenizer),
        )
        newline_ids = tokenizer.encode("\n", add_special_tokens=False)
        assert len(newline_ids) == 1, f"Expected single newline token, got {newline_ids}"
        self._newline_id: int = newline_ids[0]
        self._turn_end_id: int = tokenizer.convert_tokens_to_ids(_TURN_END)
        self.trailing_token_ids = frozenset({self._newline_id})

    def tokenize_additional_messages(
        self,
        old_messages: list[dict[str, Any]],
        new_messages: list[dict[str, Any]],
        *,
        template_args: dict[str, Any] | None = None,
    ) -> list[int]:
        assert_messages_append_only_with_allowed_role(old_messages, new_messages, self.allowed_append_roles)
        appended_messages = new_messages[len(old_messages) :]
        # keep trailing tool responses with the dummy assistant so a following user/system emits <turn|>\n
        last_assistant = max(
            (i for i, msg in enumerate(old_messages) if msg.get("role") == "assistant"),
            default=None,
        )
        if last_assistant is None:
            base_messages = list(old_messages)
        else:
            base_messages = [
                _DUMMY_SYSTEM,
                _build_dummy_assistant(old_messages[last_assistant]),
                *old_messages[last_assistant + 1 :],
            ]
        return self._tokenize_rendered_suffix(
            base_messages,
            appended_messages,
            template_args=template_args,
            add_generation_prompt=True,
        )

    def merge_tokens(
        self,
        old_messages: list[dict[str, Any]],
        new_messages: list[dict[str, Any]],
        pretokenized_token_ids: list[int],
        *,
        template_args: dict[str, Any] | None = None,
    ) -> list[int]:
        incremental = self.tokenize_additional_messages(old_messages, new_messages, template_args=template_args)
        prefix = list(pretokenized_token_ids)
        if prefix and prefix[-1] == self._turn_end_id:
            prefix.append(self._newline_id)
        return prefix + incremental
