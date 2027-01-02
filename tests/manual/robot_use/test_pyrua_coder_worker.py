"""Exercise the real Coder subprocess and an exported LIBERO task without a policy or GPU."""

import asyncio
import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread
from types import SimpleNamespace

import pytest

from examples.robot_use import agent


pytestmark = pytest.mark.skipif(
    not {"ROBOT_USE_WORKER_PYTHON", "LIBERO_BUNDLES"} <= os.environ.keys(),
    reason="requires the Coder interpreter and exported LIBERO tasks",
)


@pytest.fixture
def metadata(monkeypatch, tmp_path):
    monkeypatch.setenv("AGENT_ENV_LOG_DIR", str(tmp_path))
    monkeypatch.setenv("AGENT_ENV_MAX_GENERATED_TOKENS", "8192")
    monkeypatch.setenv("ROBOT_USE_THINKING", "0")
    monkeypatch.setenv("ROBOT_USE_SAM3_ENDPOINT", "sim")
    return dict(
        backend="mujoco",
        dataset="libero",
        interface="pyrua-coder",
        scene="libero_spatial/2",
        seed=40,
        max_seq_len=34816,
        max_cells=4,
        max_turns=4,
        episode_timeout_s=120,
    )


def test_finish_cannot_award_success_to_an_unmoved_bowl(monkeypatch, tmp_path, metadata):
    async def reply(self, messages, *, tools):
        assert self.max_seq_len == metadata["max_seq_len"]
        assert [tool["function"]["name"] for tool in tools] == ["python", "finish"]
        if len(messages) == 1:
            assert sum(block["type"] == "image_url" for block in messages[0]["content"]) == 2
            call = "<function=python>\n<parameter=code>\nx = 6\n</parameter>"
        elif len(messages) == 3:
            call = "<function=python>\n<parameter=code>\nprint(x * 7)\n</parameter>"
        else:
            assert len(messages) == 5 and messages[-1]["role"] == "tool"
            assert "42" in messages[-1]["content"][0]["text"]
            call = (
                "<function=finish>\n<parameter=status>\nsuccess\n</parameter>\n<parameter=summary>\nDone\n</parameter>"
            )
        message = {"role": "assistant", "content": f"<tool_call>\n{call}\n</function>\n</tool_call>"}
        return {"choices": [{"message": message, "finish_reason": "stop"}]}

    monkeypatch.setattr(agent.ChatModel, "complete", reply)
    result = asyncio.run(agent.run_agent("http://unused", None, {}, metadata))
    assert result["python_calls"] == 2 and result["invalid_calls"] == 0
    assert result["finish"] == "success" and result["native_actions"] == 0
    assert result["goal_at_end"] is False and result["success"] is False
    assert asyncio.run(agent.success_reward(None, SimpleNamespace(metadata=result))) == 0.0
    [log] = tmp_path.glob("episodes_*.jsonl")
    assert json.loads(log.read_text())["scene"] == metadata["scene"]


@pytest.mark.parametrize("max_turns", [1, 4])
def test_sam3_outage_is_unscored_even_on_last_turn(monkeypatch, tmp_path, metadata, max_turns):
    queries = []

    class Offline(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            queries.append(self.path)
            self.send_error(503)

    async def reply(self, messages, *, tools):
        assert len(messages) == 1, "the service failure must not become policy feedback"
        code = 'robo.segment("black bowl")'
        call = f"<tool_call>\n<function=python>\n<parameter=code>\n{code}\n</parameter>\n</function>\n</tool_call>"
        return {"choices": [{"message": {"role": "assistant", "content": call}, "finish_reason": "stop"}]}

    monkeypatch.setattr(agent.ChatModel, "complete", reply)
    with HTTPServer(("127.0.0.1", 0), Offline) as server:
        monkeypatch.setenv("ROBOT_USE_SAM3_ENDPOINT", f"http://127.0.0.1:{server.server_port}")
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with pytest.raises(RuntimeError, match="MuJoCo worker failure"):
                asyncio.run(agent.run_agent("http://unused", None, {}, dict(metadata, max_turns=max_turns)))
        finally:
            server.shutdown()
            thread.join()
    [query] = queries
    assert query.startswith("/segment?")
    [log] = tmp_path.glob("episodes_*.jsonl")
    row = json.loads(log.read_text())
    assert row["end_reason"] == "infra_error" and row["success"] is None
    assert asyncio.run(agent.success_reward(None, SimpleNamespace(metadata=row))) is None
