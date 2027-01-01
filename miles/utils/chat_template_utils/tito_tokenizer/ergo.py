"""Amazon Ergo TITO tokenizer."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from miles.rollout.session.errors import MessageValidationError
from miles.utils.chat_template_utils import template
from miles.utils.chat_template_utils.tito_tokenizer.base import FixedTemplate, TITOTokenizer
from miles.utils.reasoning import REASONING_DELIMITERS

_OPEN, _CLOSE = "<ctrl0>", "<ctrl100>"


@dataclass(frozen=True)
class ErgoTruncation:
    """Like SGLang's ErgoOutputParser, only the matching CONTROL ID ends reasoning or a tool payload."""

    reasoning_answer_delimiter = REASONING_DELIMITERS["ergo"][1]

    def cut_kind(
        self, token_ids: list[int], completion_start: int, *, tokenizer: Any, message_boundary_ids: set[int]
    ) -> str:
        ctrl = tokenizer.control_protocol
        # The generation prompt ends in reasoning_open_id, or reasoning_close_id with thinking off.
        thinking = completion_start > 0 and token_ids[completion_start - 1] == ctrl.reasoning_open_id
        kind = "reasoning" if thinking else "answer"
        for token_id in token_ids[completion_start:]:
            if token_id in message_boundary_ids:
                break
            if kind == "reasoning":
                if token_id == ctrl.reasoning_close_id:
                    kind = "answer"
            elif kind == "tool_call":
                if token_id == ctrl.function_close_id:
                    kind = "answer"
            elif token_id == ctrl.reasoning_open_id:
                kind = "reasoning"
            elif token_id == ctrl.function_open_id:
                kind = "tool_call"
        return kind

    def close_truncated_turn(
        self, token_ids: list[int], completion_start: int, *, tokenizer: Any, message_boundary_ids: set[int]
    ) -> list[int]:
        kind = self.cut_kind(
            token_ids, completion_start, tokenizer=tokenizer, message_boundary_ids=message_boundary_ids
        )
        ctrl = tokenizer.control_protocol
        if kind == "reasoning":
            return [ctrl.reasoning_close_id, ctrl.close_id]
        if kind == "tool_call":
            return [ctrl.function_close_id, ctrl.close_id]
        return [ctrl.close_id]

    def check_turn_structure(
        self, token_ids: list[int], span: tuple[int, int], *, tokenizer: Any, message_boundary_ids: set[int]
    ) -> list[str]:
        start, end = span
        if end <= start or token_ids[end - 1] != tokenizer.control_protocol.close_id:
            return [f"turn does not end with {_CLOSE!r}"]
        if any(token_id in message_boundary_ids for token_id in token_ids[start : end - 1]):
            return ["unexpected message boundary inside an Ergo turn"]
        kind = self.cut_kind(token_ids[:end], start, tokenizer=tokenizer, message_boundary_ids=message_boundary_ids)
        return [] if kind == "answer" else [f"unclosed {kind}"]


class ErgoTITOTokenizer(TITOTokenizer):
    """Amazon Ergo: messages framed by CONTROL ids from SGLang's own encoder.

    Every message is ``label<ctrl0>body<ctrl100>``, and a newline separates two messages.  The checkpoint's
    ``chat_template.jinja`` renders text, in which a message that spells a CONTROL piece would tokenize to the CONTROL
    id; ``ErgoTrainTokenizer.apply_chat_template`` calls the encoder the engine serves with instead.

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
        truncation_closer=ErgoTruncation(),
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

    def request_arg_rules(self) -> list[Callable[..., None]]:
        return [*super().request_arg_rules(), self.validate_turn_boundaries]

    def validate_turn_boundaries(
        self, request_args: dict[str, Any], *, request_source: dict[str, Any], turn_args: dict[str, Any] | None
    ) -> None:
        kwargs = request_args["chat_template_kwargs"]
        if request_args.get("continue_final_message") or kwargs.get("continue_final_message"):
            raise ValueError("Ergo TITO starts a new assistant turn; continue_final_message is unsupported")
        if request_args.get("ignore_eos"):
            raise ValueError("Ergo TITO requires the engine to stop at message boundaries; ignore_eos is unsupported")
        stop_ids = request_args.get("stop_token_ids") or []
        custom_stop = request_args.get("stop") or request_args.get("stop_regex")
        if custom_stop or any(tid not in self.special_token_ids for tid in stop_ids):
            raise ValueError("Ergo TITO requires a message boundary; custom stop sequences are unsupported")

    def resolve_tools(
        self, request_args: dict[str, Any], *, request_source: dict[str, Any], turn_args: dict[str, Any] | None
    ) -> None:
        """SGLang selects definitions at the root. A per-turn choice cannot rewrite an existing system prompt."""
        choice = request_source.get("tool_choice")
        tools = request_source.get("tools")
        if turn_args is not None and tools and (choice == "none" or isinstance(choice, dict)):
            # A repeated list can include unused tools. Keep the prefix if it still contains every enabled
            # tool and the client still supplies all definitions that were rendered.
            offered = self._normalize_tools(tools)
            recorded = self._normalize_tools(turn_args.get("tools")) or []
            enabled = _selected_tools(tools, choice) or []
            if all(tool in offered for tool in recorded) and all(tool in recorded for tool in enabled):
                request_source = {**request_source, "tools": None}
        super().resolve_tools(request_args, request_source=request_source, turn_args=turn_args)
        if turn_args is None:
            request_args["tools"] = _selected_tools(request_args["tools"], choice)

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        *,
        add_generation_prompt: bool,
        tokenize: bool = False,
        template_args: dict[str, Any] | None = None,
    ) -> str | list[int]:
        args = dict(self.chat_template_kwargs if template_args is None else template_args)
        try:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=tokenize,
                add_generation_prompt=add_generation_prompt,
                tools=template.extract_tool_dicts(args.pop("tools", None)),
                **args,
            )
        except ValueError as exc:
            # Ergo's native encoder validates tool-result counts and IDs as it orders the messages.
            raise MessageValidationError(str(exc)) from exc

    _tokenize_rendered_suffix = TITOTokenizer._token_id_suffix


def _selected_tools(tools: list[dict] | None, choice: Any) -> list[dict] | None:
    if choice == "none":
        return None
    if isinstance(choice, dict):
        name = (choice.get("function") or {}).get("name")
        selected = [tool for tool in template.extract_tool_dicts(tools) or [] if tool["function"]["name"] == name]
        if not selected:
            raise ValueError(f"tool_choice names an unavailable tool: {name!r}")
        return selected
    return tools
