"""Core chat template operations: load from HuggingFace and render from string.

``load_hf_chat_template`` fetches original (unmodified) chat templates via
``hf_hub_download``.  Files are cached locally after the first download —
subsequent calls read from disk without network access.

``apply_chat_template_from_str`` renders a Jinja2 chat template string
without depending on a HuggingFace tokenizer, equivalent to
``tokenizer.apply_chat_template(..., tokenize=False)``.

``apply_chat_template`` applies via an HF tokenizer object (returns
``str`` or ``list[int]``).  Both functions normalize tool arguments,
canonicalize tool definitions, and fall back between tool dict formats.
"""

from __future__ import annotations

import copy
import json
from typing import Literal

from huggingface_hub import hf_hub_download
from jinja2 import TemplateError
from pydantic import TypeAdapter
from sglang.srt.entrypoints.openai.protocol import Tool
from transformers.utils.chat_template_utils import render_jinja_template

from miles.utils.chat_template_utils import deepseek, inkling

# Message matching moved to message_matcher_hub; direct aliases keep the
# established import surface working without a second implementation.
from miles.utils.chat_template_utils.message_matcher_hub import (  # noqa: F401
    assert_messages_append_only_with_allowed_role,
    strict_message_matches,
)


def load_hf_chat_template(model_id: str) -> str:
    """Load an original chat template from HuggingFace (cached locally).

    Handles two layouts:
    - ``chat_template`` field in ``tokenizer_config.json`` (most models)
    - Separate ``chat_template.jinja`` file (e.g. GLM-5)
    """
    config_path = hf_hub_download(model_id, "tokenizer_config.json")
    with open(config_path) as f:
        config = json.load(f)
    template = config.get("chat_template", "")
    if template:
        if isinstance(template, list):
            for t in template:
                if t.get("name") == "default" or not t.get("name"):
                    return t["template"]
            return template[0]["template"]
        return template

    jinja_path = hf_hub_download(model_id, "chat_template.jinja")
    with open(jinja_path) as f:
        return f.read()


def _dict_arguments(args: object) -> dict:
    """Keep malformed arguments renderable by templates that iterate a mapping."""
    if args is None or (isinstance(args, str) and not args):
        return {}
    if isinstance(args, dict):
        return args
    if isinstance(args, str):
        try:
            decoded = json.loads(args)
        except (ValueError, RecursionError):
            return {"_raw_arguments": args}
        if isinstance(decoded, dict):
            return decoded
    return {"_raw_arguments": args}


def normalize_tool_arguments(messages: list[dict], format: Literal["dict", "json"]) -> list[dict]:
    """Deep-copy *messages*, normalize assistant ``content: None`` -> "", and coerce
    tool_call ``arguments`` to the form the downstream renderer needs (``format`` picks
    the direction; never mutates the input):
    - ``"dict"``: JSON string -> dict, for HF-Jinja templates (they index args as objects).
    - ``"json"``: dict -> JSON string, for encoders that consume JSON strings directly (DeepSeek DSML, Kimi K3 XTML).
    """
    normalized = copy.deepcopy(messages)
    for msg in normalized:
        if msg.get("role") == "assistant":
            if msg.get("content") is None:
                msg["content"] = ""
            if isinstance(msg.get("tool_calls"), list):
                for item in msg["tool_calls"]:
                    func = item.get("function")
                    if not func:
                        continue
                    args = func.get("arguments")
                    if format == "dict" and "arguments" in func:
                        func["arguments"] = _dict_arguments(args)
                    elif format == "json" and isinstance(args, dict):
                        func["arguments"] = json.dumps(args, ensure_ascii=False)
    return normalized


# Building the adapter generates its schema; every turn canonicalizes tools, so build it once.
_TOOLS_ADAPTER = TypeAdapter(list[Tool])


def extract_tool_dicts(
    tools: list[dict] | None, *, exclude_unset: bool = False, by_alias: bool = False
) -> list[dict] | None:
    """Canonicalize tools via Pydantic, returning full Tool model dumps.

    Matches SGLang's ``_process_messages`` (``serving_chat.py`` lines 343-344):
    ``tools = [item.model_dump() for item in request.tools]`` — each tool is
    a full ``Tool`` model dump (``{"type": "function", "function": {...}}``).
    Pass ``exclude_unset=True, by_alias=True`` for chat encoders such as Kimi K3
    whose serving adapter omits unset optional fields.
    """
    if not tools:
        return None

    wrapped = [t if isinstance(t, dict) and "function" in t else {"type": "function", "function": t} for t in tools]
    validated = _TOOLS_ADAPTER.validate_python(wrapped)
    return [tool.model_dump(exclude_unset=exclude_unset, by_alias=by_alias) for tool in validated]


def apply_chat_template_from_str(
    chat_template: str,
    messages: list[dict],
    add_generation_prompt: bool = True,
    tools: list[dict] | None = None,
    **kwargs,
) -> str:
    """Render a Jinja2 chat template string (tokenize=False, no tokenizer needed).

    Calls HF transformers' ``render_jinja_template`` directly — the same
    function that ``tokenizer.apply_chat_template`` uses internally.  Both
    SGLang and our ``apply_chat_template`` go through that same HF code path.

    Applies SGLang-style normalizations (tool argument parsing, tool dict
    canonicalization, tool format fallback).
    """

    def _render(tool_defs):
        rendered, _ = render_jinja_template(
            conversations=[messages],
            chat_template=chat_template,
            add_generation_prompt=add_generation_prompt,
            tools=tool_defs,
            **kwargs,
        )
        return rendered[0]

    messages = normalize_tool_arguments(messages, "dict")
    tool_defs = extract_tool_dicts(tools)
    try:
        return _render(tool_defs)
    except TemplateError as e:
        if tool_defs is not None:
            try:
                return _render([t["function"] if "function" in t else t for t in tool_defs])
            except TemplateError as te:
                raise ValueError(f"Chat template rendering failed (tool format fallback): {te}") from te
        raise ValueError(f"Chat template rendering failed: {e}") from e


def apply_chat_template(
    messages: list[dict],
    *,
    tokenizer,
    tools: list[dict] | None = None,
    add_generation_prompt: bool = True,
    tokenize: bool = False,
    **kwargs,
) -> str | list[int]:
    """Apply chat template via HF tokenizer in SGLang style.

    Passes ``return_dict=False`` to match SGLang's ``serving_chat.py``,
    ensuring the result is ``str`` (tokenize=False) or ``list[int]``
    (tokenize=True), not a ``BatchEncoding`` or ``dict``.
    """
    if deepseek.model_type(tokenizer) is not None:
        return deepseek.apply_chat_template(
            normalize_tool_arguments(messages, "json"),
            tokenizer,
            tools=tools,
            tokenize=tokenize,
            add_generation_prompt=add_generation_prompt,
            **kwargs,
        )

    inkling2 = inkling.is_inkling2(tokenizer)
    if inkling.is_inkling(tokenizer) or inkling2:
        # the fixed template needs parsed tool-call arguments and handles the
        # thinking-effort line, tool_calls, and the end-sampling token itself;
        # Inkling2 renders no generation prefix (the model emits its own message header)
        # and, like SGLang's Inkling2 renderer, no inferred function name on tool-call or tool-result headers
        kwargs.setdefault("tool_name_headers", not inkling2)
        return tokenizer.apply_chat_template(
            normalize_tool_arguments(messages, "dict"),
            chat_template=inkling.fixed_chat_template(),
            tokenize=tokenize,
            tools=extract_tool_dicts(tools),
            return_dict=False,
            add_generation_prompt=add_generation_prompt and not inkling2,
            **kwargs,
        )

    messages = normalize_tool_arguments(messages, "dict")
    tool_defs = extract_tool_dicts(tools)
    render_kwargs = dict(add_generation_prompt=add_generation_prompt, **kwargs)

    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=tokenize, tools=tool_defs, return_dict=False, **render_kwargs
        )
    except TemplateError as e:
        if tool_defs is not None:
            try:
                return tokenizer.apply_chat_template(
                    messages,
                    tokenize=tokenize,
                    tools=[t["function"] if "function" in t else t for t in tool_defs],
                    return_dict=False,
                    **render_kwargs,
                )
            except TemplateError as te:
                raise ValueError(f"Chat template rendering failed (tool format fallback): {te}") from te
        raise ValueError(f"Chat template rendering failed: {e}") from e
