"""Media on the TITO session path with ``--multimodal-token-space-processing``.

The chat template renders one placeholder per media item. SGLang's token-space processor expands each
placeholder to the item's tokens and returns the expanded prompt (``return_prompt_token_ids``).

A session stores checkpoints in this expanded form only, as ``/generate`` does; only the TITO mismatch
check needs placeholders (``rebuild_placeholder_token_ids``).
The messages carry every media item of the conversation as a reference, a shared path or with
``--inline-media`` a data URL (``miles.utils.media_refs``); the trainer rebuilds the processor inputs from them.
"""

from typing import Any

from miles.rollout.generate_utils.generate_endpoint_utils import token_space_request_fields
from miles.rollout.session.errors import MessageValidationError, UpstreamResponseError
from miles.rollout.session.types import SessionRecord
from miles.utils.media_refs import has_message_media, materialize_message_media

# Request fields only the session server sets.
MM_TOKEN_EXPANSION_START_LEN = "mm_token_expansion_start_len"
# Kept in the stored request only, never sent: the request is serialized before the engine answers.
MM_PLACEHOLDER_SUFFIX = "mm_placeholder_suffix"


def store_message_media(
    client_args: dict[str, Any], *, token_space: bool, media_dir: str | None, inline: bool
) -> dict[str, Any]:
    """The request with every media source of its messages replaced by its reference.

    Without ``--multimodal-token-space-processing`` the session server carries no media: a request with
    media is a 400. Text requests pass through unchanged.

    A run of tool results that carries media is stored in the order its calls were issued
    (``order_media_tool_runs``), so the rendered labels and the media the engine expands agree.
    """
    messages = client_args.get("messages")
    if not isinstance(messages, list) or not has_message_media(messages):
        return client_args
    if not token_space:
        raise MessageValidationError(
            "the session server carries images, audio or video only with --multimodal-token-space-processing"
        )
    try:
        ordered = order_media_tool_runs(messages)
        return {**client_args, "messages": materialize_message_media(ordered, media_dir, inline=inline)}
    except (TypeError, ValueError, OSError) as e:
        raise MessageValidationError(f"cannot store the request's media: {e}") from e


def _tool_call_positions(message: dict[str, Any]) -> dict[str, int]:
    """Where each tool call id an assistant message issued first appears."""
    positions: dict[str, int] = {}
    for position, call in enumerate(message.get("tool_calls") or []):
        if not isinstance(call, dict) or call.get("id") is None:
            continue
        positions.setdefault(str(call["id"]), position)
    return positions


def order_media_tool_runs(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The messages with every media-carrying run of tool results in the order its calls were issued.

    A chat template may render a run of consecutive tool results in the order the preceding assistant
    message issued the calls (Qwen4's ``_reorder_tool_results`` does), while the engine's media extraction
    and ``stored_media_refs`` walk the messages as they arrived. A run delivered out of call order then
    renders its labels in one order and expands its media in another, so the model and the trainer see a
    picture under another result's label. Ordering such a run here, before the render, makes both orders
    the same: a template that reorders finds the order it wants, one that does not renders the run exactly
    as the engine receives it.

    Only runs that hold media are touched, and only when every result resolves to a call of the preceding
    assistant message; a run with an unknown or missing id keeps the order it arrived in, which is also what
    such a template does. Repeated ids keep their relative order. A result's own parts are never reordered,
    and a text-only run is returned as it came.
    """
    out: list[dict[str, Any]] = []
    positions: dict[str, int] = {}
    index, total = 0, len(messages)
    while index < total:
        message = messages[index]
        if message.get("role") == "assistant":
            positions = _tool_call_positions(message)
            out.append(message)
            index += 1
            continue
        if message.get("role") != "tool":
            out.append(message)
            index += 1
            continue
        run: list[dict[str, Any]] = []
        while index < total and messages[index].get("role") == "tool":
            run.append(messages[index])
            index += 1
        if not has_message_media(run):
            out.extend(run)
            continue
        order = [positions.get(str(result.get("tool_call_id"))) for result in run]
        if any(position is None for position in order):
            out.extend(run)
            continue
        out.extend(result for _, result in sorted(zip(order, run, strict=True), key=lambda pair: pair[0]))
    return out


def prepare_token_space_request(
    request_body: dict[str, Any], *, checkpoint_token_ids: list[int], token_space: bool
) -> None:
    """Ask the engine to expand only the placeholders after the checkpoint prefix this prompt keeps."""
    if not (token_space and has_message_media(request_body.get("messages") or [])):
        return
    start_len = lcp_len(checkpoint_token_ids, request_body["input_ids"])
    request_body.update(token_space_request_fields(start_len))


def adopt_token_space_prompt(request_body: dict[str, Any], choice: dict[str, Any]) -> None:
    """Store the prompt the engine ran as ``input_ids``, keeping the placeholder suffix that was sent."""
    if MM_TOKEN_EXPANSION_START_LEN not in request_body:
        return
    returned = choice.get("prompt_token_ids")
    start = request_body[MM_TOKEN_EXPANSION_START_LEN]
    sent = request_body["input_ids"]
    if not isinstance(returned, list) or returned[:start] != sent[:start]:
        raise UpstreamResponseError(
            "the engine did not return the expanded prompt it ran, starting with the "
            f"{start} expanded tokens it was sent; it needs --enable-token-space-processor"
        )
    request_body[MM_PLACEHOLDER_SUFFIX] = sent[start:]
    request_body["input_ids"] = returned


def rebuild_placeholder_token_ids(token_ids: list[int], records: list[SessionRecord]) -> list[int]:
    """The stored checkpoint with one placeholder per media item, rebuilt from the records that committed it."""
    if not any(MM_TOKEN_EXPANSION_START_LEN in record.request for record in records):
        return token_ids
    token_ids: list[int] = []
    expanded_len = 0
    for record in records:
        request = record.request
        if MM_TOKEN_EXPANSION_START_LEN in request:
            if dropped := expanded_len - request[MM_TOKEN_EXPANSION_START_LEN]:
                del token_ids[-dropped:]
            token_ids.extend(request[MM_PLACEHOLDER_SUFFIX])
        else:
            token_ids = list(request["input_ids"])
        output = record.response["choices"][0]["meta_info"]["output_token_logprobs"]
        token_ids.extend(item[1] for item in output)
        expanded_len = len(request["input_ids"]) + len(output)
    return token_ids


def lcp_len(a: list[int], b: list[int]) -> int:
    """Length of the longest common prefix of two token-ID lists."""
    n = min(len(a), len(b))
    # Slices compare in C and settle the usual turns: one list extends the other, or the last token is re-rendered.
    if a[:n] == b[:n]:
        return n
    if a[: n - 1] == b[: n - 1]:
        return n - 1
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n
