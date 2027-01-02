"""Qwen4 distinguishes protocol IDs from identical text encoded as ordinary data."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from miles.utils.chat_template_utils.tito_tokenizer.qwen import Qwen38SmallTITOTokenizer
from miles.utils.chat_template_utils.token_seq_comparator import Mismatch, MismatchType, Segment, TokenSeqComparator
from miles.utils.chat_template_utils.truncation import MarkerPair, TruncationGrammar
from miles.utils.reasoning import REASONING_DELIMITERS

_THINK_OPEN, _THINK_CLOSE = REASONING_DELIMITERS["think"]
_QWEN38 = Qwen38SmallTITOTokenizer.FIXED_TEMPLATE
_TOOL = _QWEN38.truncation_closer.tool_blocks[0]
_EFFORTS = ("off", "low", "high", "xhigh")
# Names SGLang's Qwen4 endpoint accepts and the checkpoint encoder does not.
_EFFORT_ALIASES = {"none": "off", "minimal": "low", "medium": "high", "ultra": "xhigh", "max": "xhigh"}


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
    """Outside assistant turns, text spelled like a control token must not become that token."""

    def _compare_single_segment(
        self, idx: int, exp: Segment, act: Segment, *, is_assistant_content: bool
    ) -> Mismatch | None:
        mismatch = super()._compare_single_segment(idx, exp, act, is_assistant_content=is_assistant_content)
        if mismatch is not None or is_assistant_content or exp.token_ids == act.token_ids:
            return mismatch
        return Mismatch(
            type=MismatchType.NON_ASSISTANT_TEXT,
            segment_index=idx,
            expected_text=self._decode(exp.token_ids),
            actual_text=self._decode(act.token_ids),
            detail="same text, different token IDs",
        )


class Qwen4TITOTokenizer(Qwen38SmallTITOTokenizer):
    """Qwen4 uses the checkpoint's segment encoder and matching SGLang parsers."""

    reasoning_parser = "qwen4"
    tool_call_parser = "qwen4"
    comparator_class = _Qwen4Comparator

    FIXED_TEMPLATE = replace(
        _QWEN38,
        template=None,
        truncation_closer=_Qwen4Truncation(
            think=MarkerPair(_THINK_OPEN, _THINK_CLOSE),
            tool_blocks=_QWEN38.truncation_closer.tool_blocks,
            end_of_turn=_QWEN38.truncation_closer.end_of_turn,
        ),
    )

    def __init__(self, tokenizer: Any, *args: Any, **kwargs: Any):
        super().__init__(tokenizer, *args, **kwargs)
        # Qwen4 marks the tags inside an assistant turn special=True; they are not message boundaries.
        self.special_token_ids = TokenSeqComparator.collect_special_ids(tokenizer) - {
            tokenizer.convert_tokens_to_ids(tag) for tag in (_THINK_OPEN, _THINK_CLOSE, _TOOL.open, _TOOL.close_marker)
        }

    def resolve_template_kwargs(
        self,
        request_args: dict[str, Any],
        *,
        request_source: dict[str, Any],
        turn_args: dict[str, Any] | None,
    ) -> None:
        super().resolve_template_kwargs(request_args, request_source=request_source, turn_args=turn_args)
        kwargs = request_args["chat_template_kwargs"]
        requested = request_source.get("chat_template_kwargs") or {}
        enable, effort = requested.get("enable_thinking"), requested.get("reasoning_effort")
        top_level = request_args.pop("reasoning_effort", None)
        # As in SGLang, chat_template_kwargs wins over the top-level field.
        if effort is None and enable is not False:
            effort = top_level
        # Both keys are one setting: a request that sets one replaces an inherited value that contradicts it.
        if effort is not None:
            kwargs["reasoning_effort"] = effort
            if enable is None:
                kwargs.pop("enable_thinking", None)
        elif enable is not None and (kwargs.get("reasoning_effort") in ("off", "none")) == enable:
            kwargs.pop("reasoning_effort", None)
        self._check_thinking(kwargs)

    @staticmethod
    def _check_thinking(kwargs: dict[str, Any]) -> None:
        """Canonicalize the effort in place; raise here, where the session server answers 400."""
        effort = kwargs.get("reasoning_effort")
        if effort is None:
            return
        effort = _EFFORT_ALIASES.get(effort, effort)
        if effort not in _EFFORTS:
            raise ValueError(f"Qwen4 reasoning_effort must be one of {[*_EFFORTS, *_EFFORT_ALIASES]}, got {effort!r}")
        enable = kwargs.get("enable_thinking")
        if enable is not None and enable != (effort != "off"):
            raise ValueError(f"Qwen4 enable_thinking={enable!r} contradicts reasoning_effort={effort!r}")
        kwargs["reasoning_effort"] = effort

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
