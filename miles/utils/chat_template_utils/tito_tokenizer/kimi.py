"""Moonshot Kimi TITO tokenizers for K2.5, K2.6, K3 and K3.1."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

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
        self._tool_call_stop_ids: list[int] = tokenizer.encode("<|close|>tools<|sep|>")
        self._message_closer_ids: list[int] = tokenizer.encode("<|close|>message<|sep|><|end_of_msg|>")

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
        """Append the message closer when *token_ids* end at the tool-call stop."""
        if token_ids[-len(self._tool_call_stop_ids) :] == self._tool_call_stop_ids:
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
