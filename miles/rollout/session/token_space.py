"""Media on the TITO session path with ``--multimodal-token-space-processing``.

The chat template renders one placeholder per media item. SGLang's token-space processor expands each
placeholder to the item's tokens and returns the expanded prompt (``return_prompt_token_ids``).

A session stores each checkpoint once, expanded: the prompt the engine ran plus the completion, as
the ``/generate`` path does (``adopt_expanded_prompt_ids``). TITO merges a new turn straight onto it,
so a request is the stored checkpoint followed by the new part with one placeholder per new media
item, and ``mm_token_expansion_start_len`` is their common prefix (``request_expansion``). The prompt
the engine returns becomes the turn's ``input_ids`` (``adopt_engine_prompt``), so the code after it
sees an ordinary prompt. Only the TITO mismatch check needs placeholders (``placeholder_token_ids``).
The messages carry every media item of the conversation as a shared path
(``miles.utils.media_refs``); the trainer rebuilds the processor inputs from those paths.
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


def store_message_media(client_args: dict[str, Any], *, token_space: bool, media_dir: str | None) -> dict[str, Any]:
    """The request with every media source of its messages replaced by a shared path.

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
        return {**client_args, "messages": materialize_message_media(messages, media_dir)}
    except (TypeError, ValueError, OSError) as e:
        raise MessageValidationError(f"cannot store the request's media: {e}") from e


def request_expansion(request_body: dict[str, Any], *, checkpoint_token_ids: list[int], token_space: bool) -> None:
    """Ask the engine to expand the placeholders after the part of the checkpoint this prompt keeps.

    ``request_body["input_ids"]`` is the checkpoint (expanded, as stored) followed by the new turn as
    rendered, one placeholder per new media item. A text request is left as is.
    """
    if not (token_space and has_message_media(request_body.get("messages") or [])):
        return
    start_len = lcp_len(checkpoint_token_ids, request_body["input_ids"])
    request_body.update(token_space_request_fields(start_len))


def adopt_engine_prompt(request_body: dict[str, Any], choice: dict[str, Any]) -> None:
    """Make the prompt the engine ran the request's ``input_ids``, as it already is for a text turn.

    The engine must return its prompt and keep the expanded prefix it was sent. The placeholder-form
    suffix that was sent is kept beside it, for ``placeholder_token_ids``.
    """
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


def placeholder_token_ids(token_ids: list[int], records: list[SessionRecord]) -> list[int]:
    """A checkpoint with one placeholder per media item, as the chat template renders it.

    ``token_ids`` is the checkpoint as stored and ``records`` the chain that committed it. Only the TITO
    mismatch check needs this form. A chain without media is ``token_ids`` itself; otherwise it is rebuilt
    from what each turn sent after its expanded prefix.
    """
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
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n
