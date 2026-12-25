"""
Utils to handle tool calls.
"""

import json
import uuid
from collections.abc import Callable
from typing import Any

import numpy as np
from openai.types.chat import ChatCompletionMessageToolCall
from pydantic import TypeAdapter
from sglang.srt.entrypoints.openai.protocol import Tool
from sglang.srt.function_call.core_types import ToolCallItem
from sglang.srt.function_call.function_call_parser import FunctionCallParser

from miles.rollout.generate_utils.rollout_topk_logprobs import pad_rollout_topk_logprobs
from miles.rollout.generate_utils.sampling_mask import append_forced_sampling_tokens
from miles.utils.types import Sample

_DUMMY_USER = {"role": "user", "content": "dummy"}


def create_tool_call_parser(tool_specs, tool_call_parser):
    return FunctionCallParser(
        tools=TypeAdapter(list[Tool]).validate_python(tool_specs),
        tool_call_parser=tool_call_parser,
    )


async def execute_tool_calls(
    tool_calls: list[ToolCallItem | ChatCompletionMessageToolCall],
    execute_one: Callable,
) -> list[dict[str, Any]]:
    tool_messages = []
    for call in tool_calls:
        tool_messages.append(await _execute_tool_call(call, execute_one))
    return tool_messages


async def _execute_tool_call(
    call: ToolCallItem | ChatCompletionMessageToolCall, execute_one: Callable
) -> dict[str, Any]:
    if isinstance(call, ChatCompletionMessageToolCall):
        name = call.function.name
        params = json.loads(call.function.arguments) if call.function.arguments else {}
        tool_call_id = call.id
    elif isinstance(call, ToolCallItem):
        name = call.name
        params = json.loads(call.parameters) if call.parameters else {}
        tool_call_id = f"call_{uuid.uuid4().hex[:24]}"
    else:
        raise TypeError(f"Unsupported tool call type: {type(call)}")

    result = await execute_one(name, params)
    assert isinstance(result, str)

    return {"role": "tool", "tool_call_id": tool_call_id, "content": result, "name": name}


def update_sample_with_tool_responses(sample: Sample, tool_messages: list[dict[str, Any]], tokenizer):
    token_ids = tokenize_tool_responses(tool_messages, tokenizer=tokenizer, last_token_id=sample.tokens[-1])
    append_observation_tokens(sample, token_ids, tokenizer=tokenizer)


def append_observation_tokens(sample: Sample, token_ids: list[int], *, tokenizer) -> None:
    """Append tokens the engine did not sample, keeping every per-token rollout field aligned."""
    if sample.rollout_sampling_mask is not None:
        append_forced_sampling_tokens(sample, token_ids)
    if sample.rollout_store_plan is not None:
        sample.rollout_store_plan = sample.rollout_store_plan.insert_tokens(len(token_ids))
    pad_rollout_topk_logprobs(sample, len(token_ids))
    for field in ("rollout_routed_experts", "rollout_indexer_topk"):
        # No forward ran the inserted tokens: -1 rows, which the next turn's forward replaces.
        rows = getattr(sample, field)  # config-access-exempt: sample field name is selected from the replay fields
        if rows is not None:
            # signed, so -1 fits rows kept in zstd's narrow uint8 dtype
            padding = np.full((len(token_ids), *rows.shape[1:]), -1, dtype=np.result_type(rows.dtype, np.int8))
            setattr(sample, field, np.concatenate((rows, padding)))
    sample.response += tokenizer.decode(token_ids)
    sample.response_length += len(token_ids)
    sample.tokens += token_ids
    sample.loss_mask += [0] * len(token_ids)
    sample.rollout_log_probs += [0.0] * len(token_ids)


# TODO: very naive implementation, need the to-be-implemented e2e test to validate.
def tokenize_tool_responses(
    tool_messages: list[dict[str, Any]],
    tokenizer,
    *,
    last_token_id: int | None = None,
) -> list[int]:
    """Tokens the chat template appends after an assistant tool-call turn.

    The engine stops on the token that closes an assistant turn (Qwen: ``<|im_end|>``), so a
    sampled turn lacks what the template writes after it (Qwen: ``\\n``). When ``last_token_id``
    is that closing token, the result starts with those template tokens.
    """
    return _tokenize_postfix_messages(tool_messages, tokenizer, last_token_id=last_token_id)


def _tokenize_postfix_messages(
    postfix_messages: list[dict[str, Any]],
    tokenizer,
    *,
    last_token_id: int | None = None,
) -> list[int]:
    dummy_assistant = _build_dummy_assistant(postfix_messages)
    base_messages = [_DUMMY_USER, dummy_assistant]

    messages_without = base_messages
    messages_with = base_messages + postfix_messages

    tokens_with = tokenizer.apply_chat_template(
        messages_with, tokenize=True, add_generation_prompt=True, return_dict=False
    )
    tokens_without = tokenizer.apply_chat_template(
        messages_without, tokenize=True, add_generation_prompt=False, return_dict=False
    )

    assert tokens_with[: len(tokens_without)] == tokens_without, (
        f"Fail to tokenize_tool_responses caused by token prefix mismatch. "
        f"This can happen for thinking model or models with special chat template, "
        f"and this simple example does not support it yet, "
        f"since this means we cannot have a append-only token id list. "
        f"{tokens_with=} {tokens_without=} "
        f"{tokenizer.decode(tokens_with)=} {tokenizer.decode(tokens_without)=} "
    )
    turn_close = _last_special_token_index(tokens_without, tokenizer)
    if turn_close is not None and tokens_without[turn_close] == last_token_id:
        return tokens_with[turn_close + 1 :]
    return tokens_with[len(tokens_without) :]


def _last_special_token_index(token_ids: list[int], tokenizer) -> int | None:
    special_ids = set(tokenizer.all_special_ids)
    return next((i for i in reversed(range(len(token_ids))) if token_ids[i] in special_ids), None)


def _build_dummy_assistant(tool_responses: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": "",
        "reasoning_content": " ",
        "tool_calls": [
            {
                "id": resp.get("tool_call_id", f"call0000{i}"),
                "type": "function",
                "function": {
                    "name": resp.get("name", "dummy_func"),
                    "arguments": {},
                },
            }
            for i, resp in enumerate(tool_responses)
        ],
    }
