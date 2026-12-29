"""Qwen4 distinguishes protocol IDs from identical text encoded as ordinary data."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from typing import Any

from miles.utils.chat_template_utils.tito_tokenizer.qwen import Qwen38SmallTITOTokenizer
from miles.utils.chat_template_utils.token_seq_comparator import Mismatch, Segment, TokenSeqComparator
from miles.utils.chat_template_utils.truncation import MarkerPair, TruncationGrammar
from miles.utils.reasoning import REASONING_DELIMITERS

_THINK_OPEN, _THINK_CLOSE = REASONING_DELIMITERS["think"]
_QWEN38 = Qwen38SmallTITOTokenizer.FIXED_TEMPLATE
_TOOL = _QWEN38.truncation_closer.tool_blocks[0]


class _Qwen4Truncation(TruncationGrammar):
    def _decode_turn(
        self, tokenizer: Any, token_ids: list[int], completion_start: int, message_boundary_ids: set[int]
    ) -> tuple[str, str]:
        # Only actual control IDs open reasoning or tool calls. Keep the XML inside
        # a call for the inherited function/parameter grammar. Never edit sampled IDs.
        controls = {
            tokenizer.convert_tokens_to_ids(tag): tag
            for tag in (self.think.open, self.think.close_marker, _TOOL.open, _TOOL.close_marker)
        }
        prompt = controls.get(token_ids[completion_start - 1], "") if completion_start else ""
        parts = []
        start = completion_start
        for pos in range(start, len(token_ids) + 1):
            if pos != len(token_ids) and token_ids[pos] not in controls:
                continue
            if start < pos:
                text = tokenizer.decode(token_ids[start:pos], skip_special_tokens=False)
                for tag in controls.values():
                    text = text.replace(tag, " " * len(tag))
                parts.append(text)
            if pos < len(token_ids):
                parts.append(controls[token_ids[pos]])
            start = pos + 1
        return prompt, "".join(parts)


class _Qwen4Comparator(TokenSeqComparator):
    """Compare Qwen4's historical assistant render against the retained generation."""

    def __init__(self, tokenizer: Any, assistant_start_str: str, trim_trailing_ids: frozenset[int]):
        super().__init__(tokenizer, assistant_start_str, trim_trailing_ids=trim_trailing_ids)
        self._start = tokenizer.convert_tokens_to_ids("<|im_start|>")
        self._end = tokenizer.convert_tokens_to_ids("<|im_end|>")
        self._open = tokenizer.convert_tokens_to_ids(_THINK_OPEN)
        self._close = tokenizer.convert_tokens_to_ids(_THINK_CLOSE)
        self._header = tokenizer.tokenize_segment(assistant_start_str + "\n" + _THINK_OPEN, allow_special=True)
        self._literal_ids = {
            tokenizer.convert_tokens_to_ids(tag) for tag in (_THINK_CLOSE, _TOOL.open, _TOOL.close_marker)
        }

    def _assistant_spans(self, ids: list[int]) -> Iterator[tuple[int, int]]:
        start = None
        for pos, tid in enumerate(ids):
            if tid == self._start:
                end = pos + len(self._header)
                start = end if ids[pos:end] == self._header else None
            elif tid == self._end and start is not None:
                yield start, pos
                start = None

    def _data(self, text: str) -> list[int]:
        # Qwen4ChatEncoder trims the two data fields separately, with special
        # token recognition disabled. Do not strip whitespace within a field.
        return self.tokenizer.tokenize_segment(text.strip(), allow_special=False)

    def _assistant_renders(self, body: list[int]) -> Iterator[list[int]]:
        """Possible data-only history renders of the retained assistant IDs."""
        if self._close not in body:
            return
        close = body.index(self._close)
        reasoning, content = body[:close], body[close + 1 :]
        if not self._special_ids.isdisjoint(reasoning):
            return
        if not self._special_ids.intersection(content) <= self._literal_ids:
            return
        text = self._decode(content)
        yield self._data(self._decode(reasoning)) + [self._close] + self._data(text)

        # Histories served with qwen4exp's Qwen3 text parser can have a literal
        # unclosed <think> split into reasoning up to the first tool call or EOF.
        if not reasoning and _THINK_OPEN in text and _THINK_CLOSE not in text:
            before, sep, after = text.partition(_TOOL.open)
            if _THINK_OPEN in before:
                yield self._data(before) + [self._close] + self._data(sep + after)

    def compare_sequences(
        self, expected_ids: list[int], actual_ids: list[int], trim_trailing_ids: set[int] | None = None
    ) -> list[Mismatch]:
        result = super().compare_sequences(expected_ids, actual_ids, trim_trailing_ids)
        if not result:
            return result
        # Resolve only proven equivalent assistant bodies. Leave message boundaries,
        # media, tool results, and every other difference to the strict comparator.
        normalized = []
        offset = 0
        for (es, ee), (start, end) in zip(
            self._assistant_spans(expected_ids), self._assistant_spans(actual_ids), strict=False
        ):
            expected, actual = expected_ids[es:ee], actual_ids[start:end]
            if expected == actual:
                continue
            for rendered in self._assistant_renders(actual):
                if rendered == expected:
                    normalized.extend(actual_ids[offset:start])
                    normalized.extend(rendered)
                    offset = end
                    break
        if not offset:
            return result
        normalized.extend(actual_ids[offset:])
        return super().compare_sequences(expected_ids, normalized, trim_trailing_ids)

    def _is_assistant_content(self, segments: list[Segment], idx: int) -> bool:
        if idx and segments[idx - 1].token_ids in ([self._open], [self._close]):
            for i in range(idx - 1, -1, -1):
                if segments[i].token_ids == [self._start]:
                    return super()._is_assistant_content(segments, i + 1)
                if segments[i].token_ids == [self._end]:
                    return False
        return super()._is_assistant_content(segments, idx)


class Qwen4TITOTokenizer(Qwen38SmallTITOTokenizer):
    """Qwen4 uses the checkpoint's segment encoder and matching SGLang parsers."""

    reasoning_parser = "qwen4"
    tool_call_parser = "qwen4"

    FIXED_TEMPLATE = replace(
        _QWEN38,
        template=None,
        truncation_closer=_Qwen4Truncation(
            think=MarkerPair(_THINK_OPEN, _THINK_CLOSE),
            tool_blocks=_QWEN38.truncation_closer.tool_blocks,
            end_of_turn=_QWEN38.truncation_closer.end_of_turn,
        ),
    )

    def create_comparator(self) -> TokenSeqComparator:
        return _Qwen4Comparator(self.tokenizer, self._assistant_start_str, self.trailing_token_ids)

    def _tokenize_rendered_suffix(
        self,
        base_messages: list[dict[str, Any]],
        appended_messages: list[dict[str, Any]],
        *,
        template_args: dict[str, Any] | None = None,
        add_generation_prompt: bool = False,
    ) -> list[int]:
        # Diff the native encoder's IDs. Re-encoding a rendered string promotes
        # literal tags in user and tool text to control IDs.
        prefix = self.apply_chat_template(
            base_messages, add_generation_prompt=False, tokenize=True, template_args=template_args
        )
        full = self.apply_chat_template(
            base_messages + appended_messages,
            add_generation_prompt=add_generation_prompt,
            tokenize=True,
            template_args=template_args,
        )
        if full[: len(prefix)] != prefix:
            raise ValueError("Qwen4 rendered token suffix is not append-only")
        return full[len(prefix) :]
