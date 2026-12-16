"""Resolve chat arguments before rendering or forwarding a request.

``prepare_chat_request`` owns a copy of the client's input, except ``messages``,
which it shares read-only. Config rules apply Session server constraints and
retain what the client asked the response to carry. The session's sampling
defaults fill the fields the client omitted. The TITO tokenizer then applies
model rules to the same full request.

After rendering and a successful generation, the session records the complete
resolved request as ``turn_args``. A continuation supplies that history to the
model resolver, which decides which fields inherit or must stay compatible.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import orjson
from jinja2 import TemplateError

from miles.rollout.generate_utils.rollout_topk_logprobs import configure_rollout_topk_logprobs_request
from miles.rollout.generate_utils.sampling_mask import (
    configure_sampling_mask_request,
    validate_sampling_support_request,
)
from miles.rollout.session.config import SessionServerConfig
from miles.rollout.session.errors import MessageValidationError
from miles.utils.chat_template_utils.tito_tokenizer import TITOTokenizer, extract_template_args
from miles.utils.lora.utils import LORA_ADAPTER_NAME, lora_rollout_enabled
from miles.utils.output_store.plan import FIELDS, OUTPUT_STORE_REQUEST_KEY, REPLAY_LAYER_SPLITS_KEY

DEFAULT_TURN_ARGS_DROP_KEYS = ("input_ids", "messages", "mm_placeholder_suffix")


def filter_turn_args(
    turn_args: dict[str, Any], *, drop_keys: tuple[str, ...] = DEFAULT_TURN_ARGS_DROP_KEYS
) -> dict[str, Any]:
    """Copy turn args for metadata, omitting payloads before copying their values."""
    return deepcopy({key: value for key, value in turn_args.items() if key not in drop_keys})


def parse_chat_request(body: bytes) -> dict[str, Any]:
    """Decode the JSON request body, treating an empty body as an empty dict."""
    try:
        # Reject invalid Unicode before tokenization or session rollback, matching the proxy encoder.
        return orjson.loads(body) if body else {}
    except orjson.JSONDecodeError as e:
        raise MessageValidationError(f"invalid JSON body: {e}") from e


@contextmanager
def chat_template_errors_as_validation_errors() -> Iterator[None]:
    try:
        yield
    except (TypeError, TemplateError, ValueError) as e:
        if isinstance(e, ValueError) and not isinstance(e.__cause__, TemplateError):
            raise
        raise MessageValidationError(f"the chat template cannot render this request: {e}") from e


@dataclass(frozen=True)
class ClientResponseIntent:
    """What the client's own request asked the response to carry.

    The backend request always asks for ``logprobs`` and never streams, because
    TITO and the session record need a complete response. The reply to the client
    streams and carries ``logprobs`` only when the client asked for it.
    """

    stream: bool
    logprobs: bool
    # The server asks for the expanded prompt of a request with media (token_space).
    return_prompt_token_ids: bool = False


@dataclass
class PreparedChatRequest:
    """Outbound body before adding ``input_ids``, template args to render them,
    and what the client asked the response to carry."""

    body: dict[str, Any]
    template_args: dict[str, Any]
    response_intent: ClientResponseIntent


def prepare_chat_request(
    client_args: dict[str, Any],
    tito_tokenizer: TITOTokenizer,
    *,
    config: SessionServerConfig,
    turn_args: dict[str, Any] | None,
    evaluation: bool = False,
    sampling_defaults: dict[str, Any] | None = None,
    sampling_support_replay: bool = False,
) -> PreparedChatRequest:
    """Resolve an owned request using server rules, session defaults, model rules, and prior turn args.

    ``turn_args`` is the continued turn's full request; ``None`` starts a root.
    ``sampling_defaults`` are the session's values for sampling fields the client omits.
    Client input and recorded history remain unchanged: every field is copied, so rules may
    edit nested values in place, except ``messages``. They are most of the request, no rule
    resolves them, and they become the turn's recorded history, so they are shared read-only.
    """
    if client_args.get("n") not in (None, 1):
        raise MessageValidationError(
            f"n={client_args['n']!r} is not supported: a session records one choice per request, "
            "so send separate requests instead"
        )
    owned_args = {key: value if key == "messages" else deepcopy(value) for key, value in client_args.items()}
    request_args, response_intent = resolve_request_args_by_config(owned_args, config, evaluation=evaluation)
    apply_session_sampling_defaults(request_args, sampling_defaults or {}, evaluation=evaluation)
    try:
        request_args = tito_tokenizer.resolve_request_args(request_args, turn_args=turn_args)
    except ValueError as e:
        raise MessageValidationError(str(e)) from e
    # The rollout args own the sampling log-prob mode; training requests get it from them below.
    request_args.pop("sampling_logprobs_mode", None)
    if evaluation:
        # Model rules must not re-enable training replay outputs for evaluation.
        request_args.update(return_sampling_mask=False, return_routed_experts=False, return_indexer_topk=False)
        request_args.pop("routed_experts_start_len", None)
    else:
        try:
            configure_rollout_topk_logprobs_request(config, request_args, openai=True)
            return_sampling_mask = validate_sampling_support_request(
                request_args,
                replay_enabled=sampling_support_replay,
                expected_temperature=(sampling_defaults or {}).get("temperature"),
            )
        except ValueError as e:
            raise MessageValidationError(str(e)) from e
        if return_sampling_mask:
            request_args["return_sampling_mask"] = True
        else:
            request_args.pop("return_sampling_mask", None)
    # The launch flag owns the output store, as it owns the replay outputs, and the run's pipeline layout owns the
    # layer splits: a client's values are replaced.
    request_args.pop(OUTPUT_STORE_REQUEST_KEY, None)
    request_args.pop(REPLAY_LAYER_SPLITS_KEY, None)
    if (
        config.output_store_backend_config is not None
        and not evaluation
        and any(request_args.get(field.request_key) for field in FIELDS)
    ):
        request_args[OUTPUT_STORE_REQUEST_KEY] = True
        if config.replay_layer_splits:
            request_args[REPLAY_LAYER_SPLITS_KEY] = list(config.replay_layer_splits)
    configure_sampling_mask_request(request_args)
    return PreparedChatRequest(
        body=request_args, template_args=extract_template_args(request_args), response_intent=response_intent
    )


def fit_reply_to_max_seq_len(request_args: dict[str, Any], *, prompt_len: int, max_seq_len: int | None) -> None:
    """Cap the rendered request's reply in place so prompt and reply fit the session's ``max_seq_len``.

    ``None`` leaves the request as sent. A prompt that leaves no room for a reply is refused.
    """
    if max_seq_len is None:
        return
    assert_room_for_reply(prompt_len=prompt_len, max_seq_len=max_seq_len)
    room = max_seq_len - prompt_len
    caps = [key for key in ("max_tokens", "max_completion_tokens") if request_args.get(key) is not None]
    # The session's limit wins over a larger client cap. A client that sent none gets the room left.
    for key in caps:
        request_args[key] = min(request_args[key], room)
    if not caps:
        request_args["max_tokens"] = room
    # The limit lowers a client floor above the room too, as SGLang refuses a min_tokens over max_tokens.
    if request_args.get("min_tokens") is not None:
        request_args["min_tokens"] = min(request_args["min_tokens"], room)


def assert_room_for_reply(*, prompt_len: int, max_seq_len: int) -> None:
    """Refuse a prompt of ``prompt_len`` tokens that leaves no room for a reply within ``max_seq_len``."""
    if prompt_len >= max_seq_len:
        # OpenAI's context-length wording, which agent clients such as litellm match on.
        raise MessageValidationError(
            f"This model's maximum context length is {max_seq_len} tokens. However, your request has "
            f"{prompt_len} input tokens. Please reduce the length of the input messages."
        )


def apply_session_sampling_defaults(
    request_args: dict[str, Any], sampling_defaults: dict[str, Any], *, evaluation: bool = False
) -> None:
    """Fill in place the sampling fields the client left unset from the session's defaults.

    ``None`` counts as unset. Explicit values are kept, except a training temperature
    mismatch raises ``MessageValidationError`` to keep rollout and training aligned.
    """
    for key, value in sampling_defaults.items():
        if request_args.get(key) is None:
            request_args[key] = value
        elif not evaluation and key == "temperature" and request_args[key] != value:
            raise MessageValidationError(
                f"temperature={request_args[key]!r} does not match the training session temperature={value!r}"
            )


def resolve_request_args_by_config(
    request_args: dict[str, Any], config: SessionServerConfig, *, evaluation: bool = False
) -> tuple[dict[str, Any], ClientResponseIntent]:
    """Apply server constraints in place and return the same request and the client's response intent.

    The caller owns ``request_args``; this function does not copy it.
    """
    # the client's own value decides whether its reply carries logprobs
    client_logprobs = bool(request_args.get("logprobs"))
    client_return_prompt_token_ids = bool(request_args.get("return_prompt_token_ids"))
    # TITO needs these on every request: agent-side overrides would break token accumulation.
    request_args["logprobs"] = True
    request_args["return_meta_info"] = True

    # Must be False so stop-token text is trimmed from assistant content;
    # token IDs still come from logprobs below.
    request_args["no_stop_trim"] = False
    # Training replay follows the launch flags; eval never requests replay outputs.
    request_args["return_routed_experts"] = not evaluation and bool(config.use_rollout_routing_replay)
    request_args["return_indexer_topk"] = not evaluation and bool(config.use_rollout_indexer_replay)

    # The served adapter is selected by training; SGLang lets a ``base:adapter``
    # model parameter beat ``lora_path``, so that spelling is refused too.
    lora_path = LORA_ADAPTER_NAME if lora_rollout_enabled(config) else None
    if (value := request_args.get("lora_path")) is not None and value != lora_path:
        raise MessageValidationError(
            f"lora_path={value!r} is not accepted: the served adapter is selected by training"
        )
    if lora_path is None:
        request_args.pop("lora_path", None)
    else:
        request_args["lora_path"] = lora_path
    if lora_path is not None and ":" in str(request_args.get("model") or ""):
        raise MessageValidationError(
            "model must not name a LoRA adapter; the session server serves the trained adapter"
        )

    # A client setting these has passed out-of-scope information: fail loud.
    if (value := request_args.get("input_ids")) is not None:
        raise MessageValidationError(
            f"input_ids={value!r} is not accepted: TITO token ids are rendered by the session server"
        )
    request_args.pop("input_ids", None)
    if not evaluation and (value := request_args.get("routed_experts_start_len")) is not None:
        raise MessageValidationError(
            f"routed_experts_start_len={value!r} is not accepted: R3 offsets are computed by the session server"
        )
    request_args.pop("routed_experts_start_len", None)
    # The session server sets this key in training; eval engines run without forcing, so eval drops a client key.
    if not evaluation and (value := request_args.get("routed_experts_session_key")) is not None:
        raise MessageValidationError(
            f"routed_experts_session_key={value!r} is not accepted: routing replay forcing keys are set by "
            "the session server"
        )
    request_args.pop("routed_experts_session_key", None)
    for key in ("mm_token_expansion_start_len", "mm_placeholder_suffix"):
        if (value := request_args.get(key)) is not None:
            raise MessageValidationError(
                f"{key}={value!r} is not accepted: media expansion fields are set by the session server"
            )
        request_args.pop(key, None)
    if (value := request_args.get("logprob_start_len")) is not None:
        raise MessageValidationError(
            f"logprob_start_len={value!r} is not accepted: not supported on the session chat path"
        )
    request_args.pop("logprob_start_len", None)
    # TITO needs a complete backend response with meta_info. Preserve the client's
    # streaming intent for the response, but keep the backend request non-streaming.
    client_stream = bool(request_args.pop("stream", False))
    request_args.pop("stream_options", None)
    kwargs = request_args.get("chat_template_kwargs")
    if kwargs is not None and not isinstance(kwargs, dict):
        raise MessageValidationError("chat_template_kwargs must be an object")
    if kwargs is not None and "tools" in kwargs:
        raise MessageValidationError("tools belongs at the top level of the request, not in chat_template_kwargs")
    return request_args, ClientResponseIntent(
        stream=client_stream, logprobs=client_logprobs, return_prompt_token_ids=client_return_prompt_token_ids
    )
