"""Moonshot Kimi TITO tokenizers for K2.5, K2.6, K3 and K3.1."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from miles.utils.chat_template_utils import template
from miles.utils.chat_template_utils.tito_tokenizer.base import FixedTemplate, TITOTokenizer
from miles.utils.chat_template_utils.token_seq_comparator import Mismatch, TokenSeqComparator
from miles.utils.chat_template_utils.truncation import MarkerPair, TruncationGrammar
from miles.utils.reasoning import REASONING_DELIMITERS


def _kimi_segment_special_token_ids(tokenizer: Any) -> set[int]:
    """Kimi specials minus ``<|im_middle|>`` (intra-turn role-name/body
    separator, not a role boundary; must not be a segment boundary)."""
    return TokenSeqComparator.collect_special_ids(tokenizer) - {tokenizer.convert_tokens_to_ids("<|im_middle|>")}


# ``<|tool_call_argument_begin|>`` separates a call's id from its arguments and
# closes nothing, so it is not tracked.
_KIMI_TRUNCATION = TruncationGrammar(
    think=MarkerPair(*REASONING_DELIMITERS["think"]),
    tool_blocks=(
        MarkerPair("<|tool_calls_section_begin|>", "<|tool_calls_section_end|>"),
        MarkerPair("<|tool_call_begin|>", "<|tool_call_end|>"),
    ),
    end_of_turn="<|im_end|>",
)


class Kimi25TITOTokenizer(TITOTokenizer):
    """Moonshot Kimi K2.5: ``<|im_end|>`` boundary (no trailing newline).

    K2.5 has no kwarg escape hatch for the "drop reasoning of prior assistants
    once a new non-tool-call assistant arrives" behavior.  Ships a
    bundled fixed jinja that wraps the ``last_non_tool_call_assistant_msg``
    loop in ``{%- if not preserve_thinking -%}`` so multi-user-turn rollout
    can pass ``preserve_thinking=True`` to keep history append-only.  Only the
    ``{tool, user}`` surface is registered (per current onboarding scope).
    """

    FIXED_TEMPLATE = FixedTemplate(
        template="kimi_k25_fixed.jinja",
        extra_kwargs={"preserve_thinking": True},
        consistant_kwargs=["thinking", "tools_ts_str"],
        truncation_closer=_KIMI_TRUNCATION,
    )

    _default_assistant_start_str: str = "<|im_assistant|>"

    def __init__(
        self,
        tokenizer: Any,
        chat_template_kwargs: dict[str, Any] | None = None,
        assistant_start_str: str | None = None,
    ):
        super().__init__(
            tokenizer,
            chat_template_kwargs,
            assistant_start_str or self._default_assistant_start_str,
            special_token_ids=_kimi_segment_special_token_ids(tokenizer),
        )


class Kimi26TITOTokenizer(TITOTokenizer):
    """Moonshot Kimi K2.6: same boundary as K2.5 + native ``preserve_thinking`` kwarg.

    K2.6's HF-native template already carries the ``preserve_thinking`` gate
    that K2.5 needs patched in.  No bundled fixed
    template required; ``{tool, user}`` row registers ``template=None`` and
    auto-merges ``preserve_thinking=True`` for multi-user-turn rollout.

    Tool-call parser is bound to ``kimi_k2_raw_id`` rather than ``kimi_k2``:
    RL trajectories need the model-emitted ``tool_call_id`` to round-trip
    verbatim across turns (no ``history_tool_calls_cnt`` renumbering), and
    miles is the primary consumer of this TITO family.
    """

    reasoning_parser = "kimi_k2"
    tool_call_parser = "kimi_k2_raw_id"

    FIXED_TEMPLATE = FixedTemplate(
        template=None,
        extra_kwargs={"preserve_thinking": True},
        consistant_kwargs=["tools_ts_str"],
        truncation_closer=_KIMI_TRUNCATION,
    )

    _default_assistant_start_str: str = "<|im_assistant|>"

    def __init__(
        self,
        tokenizer: Any,
        chat_template_kwargs: dict[str, Any] | None = None,
        assistant_start_str: str | None = None,
    ):
        super().__init__(
            tokenizer,
            chat_template_kwargs,
            assistant_start_str or self._default_assistant_start_str,
            special_token_ids=_kimi_segment_special_token_ids(tokenizer),
        )


_K3_OPEN, _K3_CLOSE, _K3_SEP, _K3_END = "<|open|>", "<|close|>", "<|sep|>", "<|end_of_msg|>"
_K3_TOOL_TAGS = frozenset({"tools", "call", "argument", "json"})
_K3_FALLBACK_OPEN_TAG = {"message": "response", "tools": "call", "call": "argument"}


@dataclass(frozen=True)
class _K3TurnScan:
    state: str  # "body", "open_tag", "close_tag", "ended"
    stack: tuple[str, ...]
    tag_ids: tuple[int, ...]
    problems: tuple[str, ...]


def _k3_turn_ids(token_ids: list[int], completion_start: int, message_boundary_ids: set[int]) -> list[int]:
    """Slice *token_ids* from the start of the current assistant message (after the prior ``<|end_of_msg|>``)."""
    boundary = (
        next(
            (i for i in range(completion_start - 1, -1, -1) if token_ids[i] in message_boundary_ids),
            -1,
        )
        + 1
    )
    return token_ids[boundary:]


def _scan_k3_turn(tokenizer: Any, turn_ids: list[int]) -> _K3TurnScan:
    """Scan a Kimi K3 XTML assistant turn at its atomic control tokens."""
    open_id, close_id, sep_id, end_id = tokenizer.convert_tokens_to_ids([_K3_OPEN, _K3_CLOSE, _K3_SEP, _K3_END])
    state = "body"
    stack: list[str] = []
    tag_ids: list[int] = []
    problems: list[str] = []

    for offset, token_id in enumerate(turn_ids):
        if state == "body":
            if token_id == open_id:
                state, tag_ids = "open_tag", []
            elif token_id == close_id:
                state, tag_ids = "close_tag", []
            elif token_id == end_id:
                if stack:
                    problems.append("unclosed: " + ", ".join(repr(tag) for tag in reversed(stack)))
                state = "ended"
            elif token_id == sep_id:
                problems.append(f"unexpected {_K3_SEP!r} in body at token {offset}")
        elif state == "open_tag":
            if token_id == sep_id:
                header = tokenizer.decode(tag_ids)
                tag_name = header.split(None, 1)[0] if header.strip() else ""
                if not tag_name:
                    problems.append(f"empty opening tag at token {offset}")
                else:
                    if header.count('"') % 2 == 1:
                        problems.append(f"unclosed attribute quote in opening tag {tag_name!r} at token {offset}")
                    stack.append(tag_name)
                state, tag_ids = "body", []
            elif token_id in (open_id, close_id, end_id):
                problems.append(f"unterminated opening tag at token {offset}")
                if token_id == end_id:
                    if stack:
                        problems.append("unclosed: " + ", ".join(repr(tag) for tag in reversed(stack)))
                    state, tag_ids = "ended", []
                else:
                    state, tag_ids = ("open_tag" if token_id == open_id else "close_tag"), []
            else:
                tag_ids.append(token_id)
        elif state == "close_tag":
            if token_id == sep_id:
                tag_name = tokenizer.decode(tag_ids).strip()
                if stack and stack[-1] == tag_name:
                    stack.pop()
                else:
                    problems.append(f"{tag_name!r} at token {offset} does not close the innermost tag")
                    if tag_name in stack:
                        del stack[len(stack) - 1 - stack[::-1].index(tag_name) :]
                state, tag_ids = "body", []
            elif token_id in (open_id, close_id, end_id):
                problems.append(f"unterminated closing tag at token {offset}")
                if token_id == end_id:
                    if stack:
                        problems.append("unclosed: " + ", ".join(repr(tag) for tag in reversed(stack)))
                    state, tag_ids = "ended", []
                else:
                    state, tag_ids = ("open_tag" if token_id == open_id else "close_tag"), []
            else:
                tag_ids.append(token_id)
        else:
            problems.append(f"unexpected token after {_K3_END!r} at token {offset}")
            break

    return _K3TurnScan(state=state, stack=tuple(stack), tag_ids=tuple(tag_ids), problems=tuple(problems))


def _encode_k3_plain(tokenizer: Any, text: str) -> list[int]:
    if not text:
        return []
    return tokenizer.encode(text, allow_special_tokens=False)


@dataclass(frozen=True)
class KimiK3Truncation:
    """Closes a Kimi K3 / K3.1 XTML assistant turn cut by ``finish_reason='length'`` (``TruncationCloser``).

    Every assistant turn is one XTML ``message`` element containing ``think`` (when
    thinking is on), ``response``, and optional ``tools``/``call``/``argument`` or
    ``json`` blocks, terminated by ``<|close|>message<|sep|><|end_of_msg|>``.
    """

    @property
    def reasoning_answer_delimiter(self) -> str:
        return REASONING_DELIMITERS["kimi_k3"][1]

    def close_truncated_turn(
        self, token_ids: list[int], completion_start: int, *, tokenizer: Any, message_boundary_ids: set[int]
    ) -> list[int]:
        turn_ids = _k3_turn_ids(token_ids, completion_start, message_boundary_ids)
        scan = _scan_k3_turn(tokenizer, turn_ids)
        if scan.state == "ended":
            return []

        close_id, sep_id, end_id = tokenizer.convert_tokens_to_ids([_K3_CLOSE, _K3_SEP, _K3_END])
        stack = list(scan.stack)
        closer: list[int] = []

        if scan.state == "open_tag":
            header = tokenizer.decode(list(scan.tag_ids))
            parts = header.split(None, 1)
            tag_name = parts[0] if parts else ""
            has_attrs = len(parts) > 1
            suffix = ""
            if not tag_name:
                suffix = _K3_FALLBACK_OPEN_TAG.get(stack[-1], "text") if stack else "message"
            elif header.count('"') % 2 == 1:
                # Cut mid-attribute value (e.g. `call tool="ping`): close the open quote before `<|sep|>`.
                suffix = '"'
            elif has_attrs and header.rstrip().endswith("="):
                suffix = '""'
            elif has_attrs and re.search(r"\s\w+$", header):
                suffix = '=""'
            if suffix:
                closer.extend(_encode_k3_plain(tokenizer, suffix))
                tag_name = (header + suffix).split(None, 1)[0]
            closer.append(sep_id)
            stack.append(tag_name)
        elif scan.state == "close_tag":
            partial = tokenizer.decode(list(scan.tag_ids))
            stripped = partial.strip()
            if stack and stripped == stack[-1]:
                closer.append(sep_id)
                stack.pop()
            elif stack and not (stripped and partial[-1].isspace()) and stack[-1].startswith(stripped):
                closer.extend(_encode_k3_plain(tokenizer, stack[-1][len(stripped) :]))
                closer.append(sep_id)
                stack.pop()
            else:
                closer.append(sep_id)
                if stripped in stack:
                    del stack[len(stack) - 1 - stack[::-1].index(stripped) :]

        for tag in reversed(stack):
            closer.append(close_id)
            closer.extend(_encode_k3_plain(tokenizer, tag))
            closer.append(sep_id)
        closer.append(end_id)
        return closer

    def check_turn_structure(
        self, token_ids: list[int], span: tuple[int, int], *, tokenizer: Any, message_boundary_ids: set[int]
    ) -> list[str]:
        start, end = span
        turn_ids = _k3_turn_ids(token_ids[:end], start, message_boundary_ids)
        scan = _scan_k3_turn(tokenizer, turn_ids)
        problems = list(scan.problems)
        if scan.state == "open_tag":
            problems.append("unclosed: opening tag header")
        elif scan.state == "close_tag":
            problems.append("unclosed: closing tag header")
        if scan.state != "ended":
            if scan.stack:
                problems.append("unclosed: " + ", ".join(repr(tag) for tag in reversed(scan.stack)))
            problems.append(f"turn does not end with {_K3_END!r}")
        return problems

    def cut_kind(
        self, token_ids: list[int], completion_start: int, *, tokenizer: Any, message_boundary_ids: set[int]
    ) -> str:
        turn_ids = _k3_turn_ids(token_ids, completion_start, message_boundary_ids)
        scan = _scan_k3_turn(tokenizer, turn_ids)
        if any(tag in _K3_TOOL_TAGS for tag in scan.stack):
            return "tool_call"
        if scan.state == "open_tag":
            header = tokenizer.decode(list(scan.tag_ids))
            tag = header.split(None, 1)[0] if header.strip() else ""
            if tag and any(tool_tag.startswith(tag) for tool_tag in _K3_TOOL_TAGS):
                return "tool_call"
            if tag and "think".startswith(tag):
                return "reasoning"
        if "think" in scan.stack:
            return "reasoning"
        return "answer"


class KimiK3TITOTokenizer(TITOTokenizer):
    """Moonshot Kimi K3 / K3.1: XTML messages from the checkpoint's own encoder.

    The tokenizer's ``apply_chat_template`` (``encoding_k3.build_chat_segments``)
    is the native renderer; the checkpoint ships no Jinja template.  Every
    message is ``<|open|>message ...<|sep|> ... <|close|>message<|sep|><|end_of_msg|>``,
    and ``<|end_of_msg|>`` is the only tokenizer special token among them, so
    comparator segments are whole messages.  ``thinking`` and
    ``thinking_effort`` render once at the top of the prompt, so a continued
    turn keeps the recorded values.

    The encoder tokenizes segment by segment and keeps user and tool text as
    plain text, so appended messages are diffed as token IDs, never re-encoded
    from rendered text.  A text turn stops at the eos ``<|end_of_msg|>``; a
    tool-call turn stops at ``<|close|>tools<|sep|>``, which SGLang adds as a
    stop string for the ``kimi_k3`` encoding whenever tools are active, so
    ``merge_tokens`` appends the message closer the encoder renders after it.
    """

    reasoning_parser = "kimi_k3"
    tool_call_parser = "kimi_k3"

    FIXED_TEMPLATE = FixedTemplate(
        template=None,
        consistant_kwargs=["thinking", "thinking_effort"],
        roles_after_no_tool_call=frozenset({"user", "system", "assistant"}),
        truncation_closer=KimiK3Truncation(),
    )

    # A message segment starts after the previous message's <|end_of_msg|>.
    _default_assistant_start_str: str = '<|end_of_msg|><|open|>message role="assistant"'

    def __init__(
        self,
        tokenizer: Any,
        chat_template_kwargs: dict[str, Any] | None = None,
        assistant_start_str: str | None = None,
    ):
        super().__init__(
            tokenizer,
            chat_template_kwargs,
            assistant_start_str or self._default_assistant_start_str,
        )
        self._message_closer_ids: list[int] = tokenizer.encode("<|close|>message<|sep|><|end_of_msg|>")

    def _normalize_tools(self, tools: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
        return template.extract_tool_dicts(tools, exclude_unset=True, by_alias=True)

    def request_arg_rules(self) -> list[Callable[..., None]]:
        rules = super().request_arg_rules()
        rules.append(self.reject_trailing_system_instructions)
        return rules

    def reject_trailing_system_instructions(
        self,
        request_args: dict[str, Any],
        *,
        request_source: dict[str, Any],
        turn_args: dict[str, Any] | None,
    ) -> None:
        """K3's encoder renders ``tool_choice`` required/none and a JSON ``response_format`` as a system message
        after the whole history, which an append-only session prompt cannot carry."""
        tool_choice = request_source.get("tool_choice")
        if tool_choice in ("required", "none"):
            raise ValueError(
                f"tool_choice={tool_choice!r} is not supported by the kimi_k3 TITO session: the K3 encoder renders it "
                "as a trailing system message, which an append-only prompt cannot hold"
            )
        response_format = request_source.get("response_format")
        response_type = response_format.get("type") if isinstance(response_format, dict) else response_format
        if response_type in ("json_object", "json_schema"):
            raise ValueError(
                f"response_format type {response_type!r} is not supported by the kimi_k3 TITO session: the K3 "
                "encoder renders it as a trailing system message, which an append-only prompt cannot hold"
            )

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        *,
        add_generation_prompt: bool,
        tokenize: bool = False,
        template_args: dict[str, Any] | None = None,
    ) -> str | list[int]:
        args = dict(self.chat_template_kwargs if template_args is None else template_args)
        tools = args.pop("tools", None)
        # Keep string tool-call arguments verbatim (matching SGLang's history_tool_call_arguments="as_sent")
        # so K3's native XTML encoder preserves literal JSON bytes and malformed-JSON fallbacks.
        normalized = template.normalize_tool_arguments(messages, "json")
        # Match SGLang's serving_kimi_k3 adapter: map developer -> system and omit unset tool fields.
        normalized = [{**msg, "role": "system"} if msg.get("role") == "developer" else msg for msg in normalized]
        return self.tokenizer.apply_chat_template(
            normalized,
            tokenize=tokenize,
            tools=self._normalize_tools(tools),
            return_dict=False,
            add_generation_prompt=add_generation_prompt,
            **args,
        )

    def _tokenize_rendered_suffix(
        self,
        base_messages: list[dict[str, Any]],
        appended_messages: list[dict[str, Any]],
        *,
        template_args: dict[str, Any] | None = None,
        add_generation_prompt: bool = False,
    ) -> list[int]:
        ids_without = self.apply_chat_template(
            base_messages, add_generation_prompt=False, tokenize=True, template_args=template_args
        )
        ids_with = self.apply_chat_template(
            base_messages + appended_messages,
            add_generation_prompt=add_generation_prompt,
            tokenize=True,
            template_args=template_args,
        )
        if ids_with[: len(ids_without)] != ids_without:
            roles = [msg["role"] for msg in appended_messages] if appended_messages else ["generation_prompt"]
            raise ValueError(f"rendered suffix diff failed for {roles}")
        return ids_with[len(ids_without) :]

    def _close_tool_call_stop(self, token_ids: list[int]) -> list[int]:
        """Append the message closer when *token_ids* end at the text stop ``<|close|>tools<|sep|>``.

        SGLang matches the stop string on decoded text, so any tokenization that decodes
        to a ``<|close|>tools<|sep|>`` suffix (21 ASCII bytes) must keep the sampled IDs
        verbatim and append the message closer.
        """
        if token_ids and self.tokenizer.decode(token_ids[-24:]).endswith(f"{_K3_CLOSE}tools{_K3_SEP}"):
            return [*token_ids, *self._message_closer_ids]
        return list(token_ids)

    def merge_tokens(
        self,
        old_messages: list[dict[str, Any]],
        new_messages: list[dict[str, Any]],
        pretokenized_token_ids: list[int],
        *,
        template_args: dict[str, Any] | None = None,
    ) -> list[int]:
        incremental = self.tokenize_additional_messages(old_messages, new_messages, template_args=template_args)
        return self._close_tool_call_stop(pretokenized_token_ids) + incremental

    def create_comparator(self) -> TokenSeqComparator:
        return _KimiK3SessionComparator(
            self.tokenizer,
            assistant_start_str=self._assistant_start_str,
            special_token_ids=self.special_token_ids,
            trim_trailing_ids={self._message_closer_ids[-1]},
            close_tool_call_stop=self._close_tool_call_stop,
        )


class _KimiK3SessionComparator(TokenSeqComparator):
    """Compare a K3 session as the next turn would continue it.

    A session can end on a tool-call turn, for example when the policy's token
    budget runs out right after the call, so its tokens stop at
    ``<|close|>tools<|sep|>`` and no later ``merge_tokens`` adds the closer that
    the canonical render has; the actual side gets that same closer here.  A
    last turn cut by ``max_tokens`` never reaches the eos ``<|end_of_msg|>``
    that closes the canonical render, so the trailing ``<|end_of_msg|>`` is
    trimmed from both sides (``trim_trailing_ids``) and the cut message reports
    as ``assistant_text``, not as a structural mismatch.
    """

    def __init__(self, *args: Any, close_tool_call_stop: Callable[[list[int]], list[int]], **kwargs: Any):
        super().__init__(*args, **kwargs)
        self._close_tool_call_stop = close_tool_call_stop

    def compare_sequences(
        self,
        expected_ids: list[int],
        actual_ids: list[int],
        trim_trailing_ids: set[int] | None = None,
    ) -> list[Mismatch]:
        return super().compare_sequences(expected_ids, self._close_tool_call_stop(actual_ids), trim_trailing_ids)
