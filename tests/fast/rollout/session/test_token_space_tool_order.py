"""Tool results that carry media are stored in the order the calls they answer were issued.

Qwen4's template renders a run of tool results in call order while the engine extracts media in arrival
order, which pairs a picture with another result's label. These tests pin the order the session server
stores and sends, without a model.
"""

from __future__ import annotations

import base64
import io

from PIL import Image

from miles.rollout.session.token_space import order_media_tool_runs, store_message_media
from miles.utils.media_refs import stored_media_refs


def _url(call_id: str) -> str:
    """A distinct image per call id; the bytes only have to differ."""
    stream = io.BytesIO()
    Image.new("RGB", (8, 8), (ord(call_id[0]) * 37 % 256, 64, 128)).save(stream, format="PNG")
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode()


def _assistant(*call_ids: str) -> dict:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"id": call_id, "type": "function", "function": {"name": "Read", "arguments": "{}"}}
            for call_id in call_ids
        ],
    }


def _result(call_id: str, *, media: bool = True, parts: list[dict] | None = None) -> dict:
    if parts is None:
        parts = [{"type": "text", "text": call_id}]
        if media:
            parts.append({"type": "image_url", "image_url": {"url": _url(call_id)}})
    return {"role": "tool", "tool_call_id": call_id, "content": parts}


def _ids(messages: list[dict]) -> list[str | None]:
    return [message.get("tool_call_id") for message in messages if message.get("role") == "tool"]


def test_run_in_call_order_is_unchanged():
    messages = [{"role": "user", "content": "read"}, _assistant("a", "b"), _result("a"), _result("b")]
    assert order_media_tool_runs(messages) == messages


def test_reversed_media_run_follows_call_order():
    messages = [{"role": "user", "content": "read"}, _assistant("a", "b"), _result("b"), _result("a")]
    ordered = order_media_tool_runs(messages)
    assert _ids(ordered) == ["a", "b"]
    assert [
        part["image_url"]["url"]
        for message in ordered
        if message["role"] == "tool"
        for part in message["content"]
        if part["type"] == "image_url"
    ] == [_url("a"), _url("b")]


def test_unknown_id_keeps_arrival_order():
    messages = [_assistant("a", "b"), _result("b"), _result("other"), _result("a")]
    assert order_media_tool_runs(messages) == messages


def test_missing_id_keeps_arrival_order():
    messages = [_assistant("a", "b"), _result("b"), {"role": "tool", "content": []}, _result("a")]
    assert order_media_tool_runs(messages) == messages


def test_repeated_ids_keep_relative_order():
    messages = [_assistant("a", "b"), _result("b"), _result("a"), _result("b")]
    assert _ids(order_media_tool_runs(messages)) == ["a", "b", "b"]


def test_text_between_results_ends_the_run():
    messages = [
        _assistant("a", "b"),
        _result("b"),
        {"role": "user", "content": [{"type": "text", "text": "context"}]},
        _result("a"),
    ]
    assert order_media_tool_runs(messages) == messages


def test_text_only_run_is_untouched():
    messages = [_assistant("a", "b"), _result("b", media=False), _result("a", media=False)]
    assert order_media_tool_runs(messages) == messages


def test_parts_inside_a_result_keep_their_order():
    parts = [
        {"type": "text", "text": "a"},
        {"type": "image_url", "image_url": {"url": _url("a")}},
        {"type": "text", "text": "b"},
        {"type": "image_url", "image_url": {"url": _url("b")}},
    ]
    messages = [_assistant("a", "b"), _result("a", parts=parts), _result("b")]
    ordered = order_media_tool_runs(messages)
    assert ordered[1]["content"] == parts


def test_run_without_a_preceding_assistant_is_untouched():
    messages = [{"role": "user", "content": "read"}, _result("b"), _result("a")]
    assert order_media_tool_runs(messages) == messages


def test_store_message_media_orders_and_stores():
    messages = [{"role": "user", "content": "read"}, _assistant("a", "b"), _result("b"), _result("a")]
    stored = store_message_media({"model": "m", "messages": messages}, token_space=True, media_dir=None, inline=True)
    assert _ids(stored["messages"]) == ["a", "b"]
    assert len(stored_media_refs(stored["messages"])["images"]) == 2


def test_store_message_media_leaves_a_text_request_alone():
    messages = [_assistant("a", "b"), _result("b", media=False), _result("a", media=False)]
    client_args = {"model": "m", "messages": messages}
    assert store_message_media(client_args, token_space=True, media_dir=None, inline=True) is client_args
