"""Amazon Ergo TITO tokenizer."""

from __future__ import annotations

from typing import Any

from miles.utils.chat_template_utils import template
from miles.utils.chat_template_utils.tito_tokenizer.base import FixedTemplate, TITOTokenizer
from miles.utils.chat_template_utils.truncation import MarkerPair, TruncationGrammar
from miles.utils.reasoning import REASONING_DELIMITERS

_OPEN, _CLOSE = "<ctrl0>", "<ctrl100>"


class _ErgoTruncation(TruncationGrammar):
    def _turn_text(
        self, tokenizer: Any, token_ids: list[int], completion_start: int, message_boundary_ids: set[int]
    ) -> tuple[str, str]:
        # The generation prompt ends with the reasoning opener or closer. Only CONTROL IDs
        # change the parser state; ordinary text can spell the same markers.
        prompt = token_ids[completion_start - 1 : completion_start]
        controls = [tid for tid in token_ids[completion_start:] if tid in tokenizer.control_token_ids]
        return tokenizer.decode(prompt), tokenizer.decode(controls)


class ErgoTITOTokenizer(TITOTokenizer):
    """Amazon Ergo: messages framed by CONTROL ids from SGLang's own encoder.

    Every message is ``label<ctrl0>body<ctrl100>``, and a newline separates two messages.  The checkpoint's
    ``chat_template.jinja`` renders text, in which a message that spells a CONTROL piece would tokenize to the CONTROL
    id; ``ErgoTrainTokenizer.apply_chat_template`` calls the encoder the engine serves with instead.  Both a text turn
    and a tool-call turn stop at ``<ctrl100>``, so a stored turn is already closed and the next message follows it.

    User and tool text that spells a CONTROL piece stays text, so appended messages are diffed as token IDs, never
    re-encoded from rendered text.  ``thinking`` changes only the generation prompt, so a continued turn may change it.
    """

    reasoning_parser = "ergo"
    tool_call_parser = "ergo"

    FIXED_TEMPLATE = FixedTemplate(
        template=None,
        # The encoder writes its default system prompt and the tools at the top only while no message is a system
        # message, so a system message appended to such a history would change the start of the prompt.
        allowed_append_roles=frozenset({"tool", "user", "assistant"}),
        # The encoder requires one result for each call directly after the calls.
        roles_after_tool_call=frozenset({"tool"}),
        roles_after_no_tool_call=frozenset({"user", "assistant"}),
        truncation_closer=_ErgoTruncation(
            think=MarkerPair(*REASONING_DELIMITERS["ergo"]),
            tool_blocks=(MarkerPair("<ctrl3>", "<ctrl4>"),),
            end_of_turn=_CLOSE,
        ),
    )

    # A message segment starts after the previous message's <ctrl100>.
    _default_assistant_start_str: str = f"{_CLOSE}\nAssistant{_OPEN}"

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
            special_token_ids={tokenizer.control_protocol.close_id, tokenizer.eos_token_id},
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
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=tokenize,
            add_generation_prompt=add_generation_prompt,
            tools=template.extract_tool_dicts(args.pop("tools", None)),
            **args,
        )

    _tokenize_rendered_suffix = TITOTokenizer._token_id_suffix
