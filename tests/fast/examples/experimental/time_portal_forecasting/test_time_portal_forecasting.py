"""The forecasting example against a fake Time Portal and a scripted policy: no key, network or GPU."""

import asyncio
import base64
import functools
import itertools
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from examples.experimental.time_portal_forecasting import agent, time_portal
from examples.experimental.time_portal_forecasting.make_forecast_data import to_row
from examples.experimental.time_portal_forecasting.reward import brier_reward, forecast_metrics, log_rollout, reward

EXAMPLE_DIR = Path(agent.__file__).parent
METADATA = {"question_id": "q1", "as_of": "2026-09-01T12:00:00Z", "max_seq_len": 65536}


class FakeEpochal:
    """Answers the sandbox and search endpoints, and records what it was asked."""

    def __init__(self) -> None:
        self.output = b"hello\n"
        self.exit = {"reason": "exited", "code": 0}
        self.results: list[dict[str, Any]] = []
        self.state = "live"
        self.refuse_creates = 0
        self.status_code = 200
        self.delete_status = 204
        self.scripts: list[str] = []
        self.as_of: list[str] = []
        self.deleted: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path.removeprefix("/v1/time-portal")
        if request.method == "DELETE":
            self.deleted.append(path)
            return httpx.Response(self.delete_status)
        if path == "/sandbox":
            if self.refuse_creates:
                self.refuse_creates -= 1
                return httpx.Response(429, json={})
            self.as_of.append(request.headers["accept-datetime"])
            return httpx.Response(202, json={"id": "sbx_1", "state": "creating"})
        if path == "/search":
            self.as_of.append(request.headers["accept-datetime"])
            return httpx.Response(200, json={"results": self.results})
        if path == "/sandbox/sbx_1":
            return httpx.Response(self.status_code, json={"state": self.state, "error": None})
        if path.endswith("/execs"):
            self.scripts.append(base64.b64decode(json.loads(request.content)["stdin_b64"]).decode())
            return httpx.Response(200, json={"id": "exec_1"})
        assert path.endswith("/output"), path
        # two polls, split inside the stream, so the client must continue from its offset
        start = int(request.url.params["stdout_offset"])
        chunk = self.output[start : start + 4]
        done = start + len(chunk) == len(self.output)
        frames = [{"stream": "stdout", "offset": start, "data_b64": base64.b64encode(chunk).decode()}]
        return httpx.Response(200, json={"frames": frames, "exit": self.exit if done else None})


class ScriptedPolicy:
    """Replies with the given turns in order and records the requests."""

    def __init__(self, *turns: dict[str, Any] | int) -> None:
        self.turns = list(turns)
        self.requests: list[dict[str, Any]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(json.loads(request.content))
        turn = self.turns.pop(0) if len(self.turns) > 1 else self.turns[0]
        if isinstance(turn, int):
            return httpx.Response(turn, json={"error": "refused"})
        return httpx.Response(200, json=turn)


def say(content: str, finish_reason: str = "stop") -> dict[str, Any]:
    message = {"role": "assistant", "content": content}
    return {"choices": [{"message": message, "finish_reason": finish_reason}], "usage": {"total_tokens": 100}}


def call(name: str, total_tokens: int = 100, **arguments: str) -> dict[str, Any]:
    tool_call = {"id": "c1", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}
    message = {"role": "assistant", "content": "", "tool_calls": [tool_call]}
    choice = {"message": message, "finish_reason": "tool_calls"}
    return {"choices": [choice], "usage": {"total_tokens": total_tokens}}


@pytest.fixture
def epochal(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> FakeEpochal:
    key = tmp_path / "key"
    key.write_text("test-key\n")
    monkeypatch.setenv(time_portal.KEY_FILE_ENV, str(key))

    async def no_sleep(seconds: float) -> None:
        return None

    monkeypatch.setattr(time_portal.asyncio, "sleep", no_sleep)
    fake = FakeEpochal()
    portal = functools.partial(time_portal.TimePortal, transport=httpx.MockTransport(fake))
    monkeypatch.setattr(agent, "TimePortal", portal)
    return fake


@pytest.fixture
def play(monkeypatch: pytest.MonkeyPatch, epochal: FakeEpochal):
    def _play(policy: ScriptedPolicy) -> dict[str, Any]:
        transport = httpx.MockTransport(policy)
        monkeypatch.setattr(agent, "_model_client", lambda api_key: httpx.AsyncClient(transport=transport))
        prompt = [{"role": "user", "content": "Will it?"}]
        return asyncio.run(agent.run("http://session/sessions/s1", prompt, {"max_tokens": 64}, METADATA))

    return _play


class TestEpisode:
    def test_researches_then_answers(self, play, epochal: FakeEpochal):
        epochal.results = [{"title": "T", "url": "https://news.example/a", "snippet": "It may rain."}]
        policy = ScriptedPolicy(
            call("web_search", query="rain"), call("bash", command="echo hello"), say("Probability: 30%")
        )
        result = play(policy)

        assert (result["forecast"], result["forecast_stop"], result["forecast_turns"]) == (0.3, "answered", 3)
        assert "It may rain." in policy.requests[1]["messages"][-1]["content"]
        assert policy.requests[2]["messages"][-1]["content"] == "hello"
        assert epochal.scripts == ["echo hello"]
        assert set(epochal.as_of) == {METADATA["as_of"]}
        assert epochal.deleted == ["/sandbox/sbx_1"]

    def test_a_cut_off_reply_gets_one_more_turn(self, play):
        policy = ScriptedPolicy(say("hmm", "length"), say("Probability: 60%"))
        result = play(policy)
        assert (result["forecast"], result["forecast_counts"]["cut_off"]) == (0.6, 1)
        assert policy.requests[1]["messages"][-1] == {"role": "user", "content": agent.CUT_OFF_NOTICE}

        result = play(ScriptedPolicy(say("Probability: 60%", "length")))
        assert (result["forecast"], result["forecast_stop"]) == (None, "reply_too_long")

    def test_a_refused_turn_ends_the_episode(self, play, epochal: FakeEpochal):
        result = play(ScriptedPolicy(400))
        assert (result["forecast"], result["forecast_stop"]) == (None, "context_full")
        assert epochal.deleted

    @pytest.mark.parametrize("total_tokens, requests_before_notice", [(60000, 1), (100, agent.MAX_TURNS - 1)])
    def test_tells_the_agent_when_its_budget_is_used(self, play, total_tokens: int, requests_before_notice: int):
        policy = ScriptedPolicy(call("bash", total_tokens, command="true"))
        result = play(policy)
        assert result["forecast_stop"] == "turn_limit"
        ends = [r["messages"][-1]["content"].endswith(agent.BUDGET_NOTICE) for r in policy.requests]
        assert ends.index(True) == requests_before_notice

    def test_a_server_error_still_deletes_the_sandbox(self, play, epochal: FakeEpochal):
        with pytest.raises(httpx.HTTPStatusError):
            play(ScriptedPolicy(500))
        assert epochal.deleted

    def test_a_failed_cleanup_keeps_the_forecast(self, play, epochal: FakeEpochal, monkeypatch: pytest.MonkeyPatch):
        epochal.delete_status = 503
        clock = itertools.count(step=30)
        monkeypatch.setattr(time_portal, "time", SimpleNamespace(monotonic=lambda: next(clock)))
        assert play(ScriptedPolicy(say("Probability: 30%")))["forecast"] == 0.3

    def test_an_unexpected_status_reply_is_reported(self, play, epochal: FakeEpochal):
        epochal.status_code = 404
        with pytest.raises(time_portal.TimePortalError, match="sandbox status: HTTP 404"):
            play(ScriptedPolicy(say("Probability: 1%")))

    def test_a_sandbox_that_fails_raises_before_any_model_call(self, play, epochal: FakeEpochal):
        epochal.state = "failed"
        policy = ScriptedPolicy(say("Probability: 1%"))
        with pytest.raises(time_portal.TimePortalError, match="sandbox failed"):
            play(policy)
        assert policy.requests == []


class TestTools:
    def _call(self, name: str, arguments: str) -> tuple[str, dict[str, int]]:
        counts = {"searches": 0, "bash": 0, "blocked": 0, "bad_calls": 0, "tool_errors": 0}

        async def main() -> str:
            async with agent.TimePortal(METADATA["as_of"]) as portal:
                return await agent.call_tool(portal, {"function": {"name": name, "arguments": arguments}}, counts)

        return asyncio.run(main()), counts

    def test_market_odds_are_removed_from_both_tools(self, epochal: FakeEpochal):
        epochal.results = [
            {"title": "Odds", "url": "https://odds.example/a", "snippet": "Yes\n96%\nNo\n4%\nVolume: $15.7K"},
            {"title": "Pot", "url": "https://odds.example/b", "snippet": "YES 52% 48% NO\n8 bettors"},
            {"title": "Market", "url": "https://polymarket.com/x", "snippet": "91%"},
            {"title": "Polymarket odds hit 91%", "url": "https://news.example/a", "snippet": "A race."},
            {
                "title": "Poll",
                "url": "https://polls.example/x",
                "snippet": "Lead: 4 points\nPrediction markets agree:\nSand\n91%",
            },
        ]
        output, _ = self._call("web_search", '{"query": "q"}')
        assert "Lead: 4 points" in output and "91%" not in output and "odds.example" not in output

        epochal.output = b"Lead: 4 points\nKalshi:\n89%\n"
        output, _ = self._call("bash", '{"command": "curl x"}')
        assert output == "Lead: 4 points"

    @pytest.mark.parametrize(
        "text",
        [
            "Referendum poll: Yes 51.6% No 48.4%",
            "Token price up 3%\nVolume: $15.7K",
            "Core inflation rose, yes 3% in May",
        ],
    )
    def test_polls_and_prices_are_kept(self, text: str):
        assert agent.drop_market_lines(text) == text

    def test_a_market_page_leaves_a_notice(self, epochal: FakeEpochal):
        epochal.output = b"Yes 96%\nNo 4%\nVolume: $15.7K\n"
        output, _ = self._call("bash", '{"command": "curl x"}')
        assert output == agent.MARKET_PAGE_NOTICE

    @pytest.mark.parametrize("site", ["Kalshi.com/m", "www.coinbase.com/predictions/x", "predictionmarketodds.com"])
    def test_market_sites_are_blocked(self, epochal: FakeEpochal, site: str):
        _, counts = self._call("bash", json.dumps({"command": f"curl https://{site}"}))
        assert counts["blocked"] == 1 and epochal.scripts == []

    @pytest.mark.parametrize("name, arguments", [("fly", "{}"), ("bash", "{"), ("bash", "[]"), ("bash", "{}")])
    def test_bad_calls_come_back_as_text(self, epochal: FakeEpochal, name: str, arguments: str):
        output, counts = self._call(name, arguments)
        assert output.startswith("Error") and counts["bad_calls"] == 1

    def test_a_failing_command_shows_its_exit_code(self, epochal: FakeEpochal):
        epochal.exit = {"reason": "exited", "code": 3}
        output, _ = self._call("bash", '{"command": "exit 3"}')
        assert "exit code 3" in output

    def test_waits_for_a_free_sandbox(self, epochal: FakeEpochal):
        epochal.refuse_creates = 3
        output, _ = self._call("bash", '{"command": "x"}')
        assert output == "hello"


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Probability: 37%", 0.37),
        ("**Probability:** 5.5 %", 0.055),
        ("Probability: 20%\nrevised\nprobability: 30%", 0.3),
        ("Probability: 0%", 0.0),
        ("Probability: 140%", None),
        ("It is likely.", None),
        (None, None),
    ],
)
def test_parse_probability(text: str | None, expected: float | None):
    assert agent.parse_probability(text) == (None if expected is None else pytest.approx(expected))


def test_reward():
    assert [brier_reward(p, 0) for p in (0.0, 0.5, 1.0, None)] == [1.0, 0.75, 0.0, 0.0]
    episode = [SimpleNamespace(metadata={"forecast": p}, label="1") for p in (1.0, 0.0)]
    assert asyncio.run(reward(None, episode)) == [1.0, 0.0]
    assert asyncio.run(reward(None, SimpleNamespace(metadata={}, label="1"))) == 0.0


def test_metrics_cover_real_and_failed_episodes(play):
    finished = play(ScriptedPolicy(say("Probability: 2%")))
    metrics = forecast_metrics([(finished, 1), ({}, 1)])
    assert metrics["forecast/answered_frac"] == 0.5
    assert metrics["forecast/confident_wrong_frac"] == 1.0
    assert metrics["forecast/turns"] == 1

    extra: dict[str, Any] = {}
    assert log_rollout(0, None, [SimpleNamespace(metadata=finished, label="1")], extra, 1.0) is False
    assert extra["forecast/brier"] == pytest.approx(0.98**2)


def test_example_questions_convert_without_showing_the_outcome():
    questions = [json.loads(line) for line in (EXAMPLE_DIR / "example_questions.jsonl").read_text().splitlines()]
    assert all(q["id"].startswith("made-up-") for q in questions)
    for question, row in zip(questions, map(to_row, questions), strict=True):
        assert row["label"] == str(question["outcome"])
        assert set(row["metadata"]) == {"question_id", "as_of"}


@pytest.mark.parametrize("change", [{"as_of": "2026-09-01T12:00:00"}, {"outcome": 0.5}])
def test_rejects_an_ambiguous_question(change: dict[str, Any]):
    question = {"id": "q", "as_of": "2026-09-01T12:00:00Z", "question": "Q?", "resolution": "R", "outcome": 1}
    with pytest.raises(ValueError, match="question q"):
        to_row(question | change)


def test_missing_key_names_the_setting(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv(time_portal.KEY_FILE_ENV, str(tmp_path / "absent"))
    with pytest.raises(time_portal.TimePortalError, match=time_portal.KEY_FILE_ENV):
        time_portal.read_key()
