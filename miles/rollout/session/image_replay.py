"""Tensor-backed image replay for opt-in v2 sessions.

The adapter owns preprocessing and expanded image positions. The session keeps
model-produced text IDs and carries the adapter's CPU tensors on the samples wire.
"""

from typing import Any, Protocol

import torch

from miles.rollout.session.errors import TokenizationError, UpstreamResponseError
from miles.utils.function_registry import load_function


class SessionImageAdapter(Protocol):
    def expand_images(self, text: str, messages: list[dict]) -> str: ...

    def backend_request_args(self, messages: list[dict]) -> dict: ...

    def validate_backend_tokens(self, messages: list[dict], expected_ids: list[int], response: dict) -> None: ...

    def train_inputs(self, messages: list[dict], tokens: list[int]) -> dict[str, torch.Tensor] | None: ...


def create_image_adapter(
    path: str | None, *, hf_checkpoint: str, tokenizer: Any, version: str | bool
) -> SessionImageAdapter | None:
    if path is None:
        return None
    if version != "v2":
        raise ValueError("--session-multimodal-adapter-path requires --use-session-server v2")
    factory = load_function(path, sync_required=True)
    return factory(hf_checkpoint, tokenizer)


def validate_image_response(adapter, *, messages: list[dict], tokens: list[int], response: dict) -> None:
    if adapter is None:
        return
    try:
        adapter.validate_backend_tokens(messages, tokens, response)
    except ValueError as exc:
        # A backend that ignored image tensors must never commit a successful text-only turn.
        raise UpstreamResponseError(str(exc)) from exc


def attach_image_tensors(sample, records, adapter) -> None:
    if adapter is None:
        return
    included = [
        record
        for record in records
        if len(record.request["input_ids"]) <= len(sample.tokens)
        and sample.tokens[: len(record.request["input_ids"])] == record.request["input_ids"]
    ]
    if not included:
        raise TokenizationError("Image replay could not identify the sample's retained prompt")
    # Assembly can truncate before a leaf. Only the last retained prompt owns its images.
    sample.multimodal_train_inputs = adapter.train_inputs(included[-1].request["messages"], sample.tokens)
