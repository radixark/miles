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
    """
    messages = client_args.get("messages")
    if not isinstance(messages, list) or not has_message_media(messages):
        return client_args
    if not token_space:
        raise MessageValidationError(
            "the session server carries images, audio or video only with --multimodal-token-space-processing"
        )
    try:
        return {**client_args, "messages": materialize_message_media(messages, media_dir, inline=inline)}
    except (TypeError, ValueError, OSError) as e:
        raise MessageValidationError(f"cannot store the request's media: {e}") from e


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
