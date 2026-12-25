"""Verify the Coder/Miles boundary without importing any simulator package."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from examples.robot_use import agent
from examples.robot_use.agent import success_reward
from examples.robot_use.session import ChatModel, ModelServerError

TOOLS = [{"type": "function", "function": {"name": name}} for name in ("python", "finish")]
IMAGE = {"type": "image_url", "image_url": {"url": "data:image/png;base64,cG5n"}}
TASK = {"role": "user", "content": [{"type": "text", "text": "task card"}, IMAGE]}
OBSERVATION = {
    "role": "user",
    "content": [
        {"type": "text", "text": "<tool_response>\nprinted\n"},
        IMAGE,
        {"type": "text", "text": "\n</tool_response>"},
    ],
}


def completion(message, reason="stop"):
    return httpx.Response(
        200,
        json={
            "choices": [{"message": message, "finish_reason": reason}],
            "usage": {"completion_tokens": 12, "total_tokens": 24},
        },
    )


def play(events, responses, **limits):
    async def run():
        requests = []

        def answer(request):
            assert str(request.url) == "http://session/v1/chat/completions"
            assert request.headers["Authorization"] == "Bearer secret"
            requests.append(json.loads(request.content))
            return next(responses)

        stdout = asyncio.StreamReader()
        for event in events:
            stdout.feed_data(json.dumps(event).encode() + b"\n")
        stdout.feed_eof()
        stdin = SimpleNamespace(write=Mock(), drain=AsyncMock())
        worker = SimpleNamespace(stdin=stdin, stdout=stdout, wait=AsyncMock(return_value=1))
        model = ChatModel(
            "http://session",
            {"temperature": 0, "max_tokens": 64},
            api_key="secret",
            transport=httpx.MockTransport(answer),
            **limits,
        )
        try:
            result = await agent._play(worker, model, {"seed": 40})
        finally:
            await model.close()
        assert all(b"secret" not in call.args[0] for call in stdin.write.call_args_list)
        return result, requests

    return asyncio.run(run())


def event(message):
    return {"tools": TOOLS, "observation": message}


def test_coder_preserves_sampled_assistant_and_orders_images_in_tool_results():
    raw = {
        "role": "assistant",
        "content": "<tool_call>\n<function=python>\n<parameter=code>\nprint(1)\n</parameter>\n</function>\n</tool_call>",
    }
    claim = {"role": "assistant", "content": "success"}
    result, requests = play(
        [event(TASK), event(OBSERVATION), {"result": {"finish": "success", "goal_at_end": False, "success": False}}],
        iter([completion(raw), completion(claim)]),
        max_generated_tokens=70,
    )
    first, second = requests
    assert first["tools"] == second["tools"] == TOOLS
    assert first["messages"] == [TASK] and second["messages"][:2] == [TASK, raw]
    assert second["messages"][2] == {
        "role": "tool",
        "tool_call_id": "call_1_0",
        "content": [{"type": "text", "text": "printed\n"}, IMAGE],
    }
    assert first["max_tokens"] == 64 and second["max_tokens"] == 58
    assert result["images"] == 2
    assert asyncio.run(success_reward(None, SimpleNamespace(metadata=result))) == 0.0


def test_multiple_calls_and_plain_user_reminders():
    history = [TASK, {"role": "assistant", "content": "", "tool_calls": [{"id": "abc"}, {"id": "def"}]}]
    reminder = {"role": "user", "content": [{"type": "text", "text": "Please call a tool"}]}
    assert agent.observations(reminder, history) == [reminder]
    text = "<tool_response>\none\n</tool_response>\n<tool_response>\ntwo\n</tool_response>"
    result = agent.observations({"role": "user", "content": [{"type": "text", "text": text}]}, history)
    assert [(r["tool_call_id"], r["content"][0]["text"]) for r in result] == [("abc", "one"), ("def", "two")]


@pytest.mark.parametrize("max_seq_len,room", [(None, 28), (115, 15)])
def test_only_a_rejected_request_can_be_shortened(max_seq_len, room):
    error = httpx.Response(
        400,
        json={
            "message": "maximum context length of 128 tokens. You requested a total of 164 tokens: 100 tokens from the input messages"
        },
    )
    result, requests = play(
        [event(TASK)],
        iter([error, completion({"role": "assistant", "content": "partial"}, "length")]),
        max_seq_len=max_seq_len,
    )
    assert [r["max_tokens"] for r in requests] == [64, room]
    assert requests[0]["messages"] == requests[1]["messages"]
    assert not result["success"] and result["end_reason"] == "length"


@pytest.mark.parametrize("limits,reason", [({"max_seq_len": 24}, "context"), ({"max_generated_tokens": 12}, "tokens")])
def test_exhausted_budget_stops_before_next_request(limits, reason):
    result, requests = play(
        [event(TASK), event(OBSERVATION)], iter([completion({"role": "assistant", "content": "code"})]), **limits
    )
    assert len(requests) == 1 and result["end_reason"] == reason and not result["success"]


def test_overflowing_turn_cannot_execute_or_claim_success():
    result, _ = play(
        [event(TASK), {"result": {"success": True}}],
        iter([completion({"role": "assistant", "content": "finish"})]),
        max_seq_len=23,
    )
    assert result["end_reason"] == "context" and not result["success"]


def test_infrastructure_failure_is_not_a_model_failure():
    with pytest.raises(ModelServerError):
        play([event(TASK)], iter([httpx.Response(503, text="offline")]))
    with pytest.raises(RuntimeError, match="without a verdict"):
        play([], iter([]))
    assert asyncio.run(success_reward(None, SimpleNamespace(metadata={}))) is None


def test_coder_uses_exported_task_and_does_not_accept_legacy_episodes(monkeypatch, tmp_path):
    monkeypatch.setenv("LIBERO_BUNDLES", str(tmp_path))
    monkeypatch.setenv("ROBOT_USE_THINKING", "0")
    row = dict(
        interface="pyrua-coder",
        backend="mujoco",
        dataset="libero",
        scene="libero_spatial/2",
        seed=40,
        max_cells=24,
        max_turns=30,
        episode_timeout_s=900,
    )
    settings = agent._settings(row)
    assert settings["directory"] == str(tmp_path / "libero_spatial" / "2") and not settings["thinking"]
    for bad in (dict(interface="other"), dict(scene="../2"), dict(seed=-1)):
        with pytest.raises(ValueError):
            agent._settings({**row, **bad})


def test_visual_session_preserves_images_without_native_tools():
    action = {"role": "assistant", "content": "json action"}
    frames = {"role": "user", "content": [IMAGE, IMAGE]}
    event = {"system": "instructions", "observation": frames, "tools": None}
    result, requests = play(
        [event, {**event, "system": None}, {"result": {"success": True}}],
        iter([completion(action), completion(action)]),
    )
    assert all("tools" not in r for r in requests)
    assert requests[-1]["messages"] == [{"role": "system", "content": "instructions"}, frames, action, frames]
    assert result["images"] == 4
    assert asyncio.run(success_reward(None, SimpleNamespace(metadata=result))) == 1.0


@pytest.mark.parametrize("state,success", [("aborted", None), ("complete", None), ("aborted", False)])
def test_eval_rejects_incomplete_sessions(state, success):
    metadata = {"scene": "libero_goal/3", "seed": 40}
    sample = SimpleNamespace(
        metadata={**metadata, "success": success}, status=state, Status=SimpleNamespace(ABORTED="aborted")
    )
    with pytest.raises(RuntimeError, match="libero_goal/3 trial 40"):
        agent.check_evaluation(metadata, [sample])
    sample.status = "complete"
    sample.metadata["success"] = False
    agent.check_evaluation(metadata, [sample])


def test_fast_rua_keeps_native_tool_feedback_before_images(monkeypatch):
    monkeypatch.delenv("LIBERO_BUNDLES", raising=False)
    monkeypatch.setenv("ROBOT_USE_SAM3_ENDPOINT", "http://localhost:18300")
    row = dict(
        interface="fast-rua",
        backend="mujoco",
        dataset="libero",
        scene="libero_goal/8",
        seed=40,
        max_turns=3,
        episode_timeout_s=60,
    )
    assert agent._settings(row)["directory"] is None
    raw = {"role": "assistant", "content": "tool call"}
    feedback = [{"role": "tool", "tool_call_id": "a", "content": "state"}, TASK]
    result, requests = play(
        [event([TASK]), event(feedback), {"result": {"success": True}}],
        iter([completion(raw), completion(raw)]),
    )
    assert requests[1]["messages"] == [TASK, raw, *feedback]
    assert result == {"success": True, "images": 2}
