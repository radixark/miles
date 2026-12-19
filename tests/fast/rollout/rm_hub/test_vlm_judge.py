from __future__ import annotations

import asyncio
import base64
import json
import logging
import socket
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from miles.rollout.filter_hub.common_filters import apply_missing_reward_filter
from miles.rollout.rm_hub.scorers import ClipMedia, SGLangScorer
from miles.rollout.rm_hub.vlm_judge import JudgeRefused, JudgeRubric, ScoreField, VlmJudgeClient, vlm_judge_client
from miles.utils.args.configs.scorer import RewardScorerConfig
from miles.utils.retry_utils import NonRetryableError
from miles.utils.types import Sample

_RUBRIC = JudgeRubric(
    instructions="Rate adherence and motion from 1 to 10. End with one JSON object.",
    fields={"adherence": ScoreField(1, 10, weight=0.06), "motion": ScoreField(1, 10, weight=0.04)},
    sampling={"temperature": 0.0, "max_tokens": 256},
)
_GOOD = 'The panda drinks slowly.\n```json\n{"adherence": 9, "motion": 4}\n```'
_NO_VERDICT = "JSON object"
_SCORES = '{"adherence": 9, "motion": 4}'
# Each holds a whole object with valid scores that is not the verdict, or cannot be told apart from one that is not.
_BROKEN_VERDICTS = {
    "draft-before-a-broken-verdict": f'Draft: {_SCORES}\nFinal: {{"adherence": 2, "motion": }}',
    "draft-before-a-cut-off-verdict": f'Draft: {_SCORES}\nFinal: {{"adherence": 2,',
    "draft-before-a-verdict-in-prose": f"Draft: {_SCORES}\nFinal: adherence 2, motion 2.",
    "draft-in-a-broken-verdict": f'{{"draft": {_SCORES}, "final": }}',
    "draft-in-a-verdict-broken-before-it": f'{{"final": , "draft": {_SCORES}}}',
    "draft-in-an-unclosed-verdict": f'{{"draft": {_SCORES}',
    "draft-in-an-unclosed-verdict-with-a-brace-in-a-string": f'{{"note": "}}", "draft": {_SCORES}',
    "draft-in-a-broken-verdict-with-a-stray-quote": f'{{"note": bad", "text": "}}", "draft": {_SCORES}',
    "draft-in-a-fenced-broken-verdict": f'```json\n{{"draft": {_SCORES}, "final": }}\n```',
    "a-list-of-verdicts": f"[{_SCORES}, {_SCORES}]",
    "an-unclosed-list-of-verdicts": f"[{_SCORES}, {_SCORES}",
    "in-an-unclosed-list-after-a-number": f"Final: [1, {_SCORES}",
    "in-an-unclosed-list-after-null": f"[null, {_SCORES}",
    "in-an-unclosed-list-after-null-and-a-draft": f"Draft: {_SCORES}\n[null, {_SCORES}",
    "in-an-unclosed-list-after-a-list": f"[[1], {_SCORES}",
    "in-an-unclosed-list-after-an-interval": f"[[0, 16), {_SCORES}",
    "in-an-unclosed-list-after-a-string-with-a-bracket": f'["a]", {_SCORES}',
    "in-an-unclosed-list-without-a-comma": f"[1 {_SCORES}",
    "the-value-of-a-key-without-its-braces": f'"adherence": 2, "draft": {_SCORES}',
    "after-an-interval-in-a-json-fence": f"```json\n[1, 2), {_SCORES}\n```",
    "after-a-number-in-a-json-fence": f"```json\n1, {_SCORES}\n```",
    "after-a-key-in-a-json-fence": f"It looks sharp.\n```json\ndraft: {_SCORES}\n```",
    "after-a-number-in-a-plain-fence": f"```\n1, {_SCORES}\n```",
    "after-a-number-in-an-unclosed-fence": f"```json\n1, {_SCORES}",
    "after-a-number-and-a-second-fence": f"```json\n1,\n```json\n{_SCORES}\n```",
    "after-a-number-in-a-box": f"<|begin_of_box|>1, {_SCORES}<|end_of_box|>",
    "after-a-number-before-a-closing-fence": f"1, {_SCORES}\n```",
    "after-a-number-before-the-end-of-a-box": f"1, {_SCORES}<|end_of_box|>",
    "after-a-number-in-an-unclosed-tilde-fence": f"~~~json\n1, {_SCORES}",
    "after-a-number-in-an-unclosed-tag": f"<answer>1, {_SCORES}",
    "after-a-number-and-one-open-backtick": f"`1, {_SCORES}",
    "after-a-number-and-two-open-backticks": f"``1, {_SCORES}",
    "after-a-number": f"1, {_SCORES}",
    "after-a-number-on-the-line-before": f"1,\n{_SCORES}",
    "after-an-unquoted-key": f"draft: {_SCORES}",
    "after-an-unquoted-key-on-the-line-before": f"draft:\n{_SCORES}",
    "after-an-interval-and-a-comma": f"[1, 2), {_SCORES}",
    "after-a-key-with-a-sentence-without-its-braces": f'"adherence": 2, "note": "Bad." {_SCORES}',
    "nan-in-another-field": '{"adherence": 9, "motion": 4, "confidence": NaN}',
    "minus-infinity-in-a-nested-field": '{"adherence": 9, "motion": 4, "detail": {"confidence": [-Infinity]}}',
    "an-extra-closing-brace": f"{_SCORES}}}",
    "a-broken-draft-before-it": f'{{"adherence": 1, motion}} {_SCORES}',
    "braces-in-prose-before-it": f"Braces {{like these}}. {_SCORES}",
    "a-whole-draft-before-it": f'A draft {{"adherence": 1, "motion": 1}} and the final {_SCORES}',
    "brackets-in-prose-before-it": f"It looks sharp [mostly]. {_SCORES}",
    "a-code-block-before-it": f"```\nnotes\n```\nIt looks sharp. {_SCORES}",
    "a-special-token-and-prose-before-it": f"<|assistant|>It looks sharp. {_SCORES}",
    "a-fence-with-another-label": f"```python\n{_SCORES}\n```",
    "prose-before-it-and-only-a-closing-fence": f"It looks sharp. {_SCORES}\n```",
    "a-label-before-it": f"It looks sharp.\nFinal: {_SCORES}",
    "a-tilde-in-prose-before-it": f"It lasts ~2 seconds. {_SCORES}",
    "a-tag-before-it": f"It looks sharp.</think>\n{_SCORES}",
    "an-unclosed-fence": f"```json\n{_SCORES}",
    "a-fence-closed-as-a-box": f"```json\n{_SCORES}<|end_of_box|>",
    "only-a-closing-fence": f"{_SCORES}\n```",
    "an-end-of-text-token-after-it": f"It looks sharp. {_SCORES}<|im_end|>",
}


@dataclass
class _Reply:
    content: str | None = _GOOD
    finish_reason: str = "stop"
    status: int = 200
    delay_secs: float = 0.0
    body: bytes | None = None  # sent in place of a chat completion


class _FakeJudge:
    """An SGLang stand-in that answers /v1/chat/completions from a script, repeating the last reply."""

    def __init__(self, replies: list[_Reply]) -> None:
        self.requests: list[dict] = []
        self.in_flight = 0
        self.max_in_flight = 0
        self._replies = replies
        self._lock = threading.Lock()
        judge = self

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                status, payload = judge._answer(request) if self.path == "/v1/chat/completions" else (404, b"{}")
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def log_message(self, *args) -> None:
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.port = self._server.server_address[1]
        threading.Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()

    def _answer(self, request: dict) -> tuple[int, bytes]:
        with self._lock:
            reply = self._replies[min(len(self.requests), len(self._replies) - 1)]
            self.requests.append(request)
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            time.sleep(reply.delay_secs)
            if reply.body is not None:
                return reply.status, reply.body
            choice = {"message": {"content": reply.content}, "finish_reason": reply.finish_reason}
            return reply.status, json.dumps({"choices": [choice]}).encode()
        finally:
            with self._lock:
                self.in_flight -= 1

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture
def judge_factory():
    judges: list[_FakeJudge] = []

    def make(*replies: _Reply) -> _FakeJudge:
        judges.append(_FakeJudge(list(replies) or [_Reply()]))
        return judges[-1]

    yield make
    for judge in judges:
        judge.close()


def _args(**routers: int) -> SimpleNamespace:
    return SimpleNamespace(sglang_model_routers={name: ("127.0.0.1", port) for name, port in routers.items()})


def _client(port: int, **kwargs) -> VlmJudgeClient:
    return vlm_judge_client(_args(policy=1, judge=port), "judge", **(dict(timeout_secs=5.0) | kwargs))


def _score(client: VlmJudgeClient, *, rubric: JudgeRubric = _RUBRIC):
    return asyncio.run(client.score_clip(video_path="/shared/clips/a b#1.mp4", text="A panda.", rubric=rubric))


def _scorer_score(port: int, *, zero_on_failure: bool, timeout_secs: float = 5.0) -> float | None:
    """The clip's reward through its scorer, which owns the retries and the failure setting."""
    scorer = RewardScorerConfig(
        name="judge",
        backend="sglang",
        target="judge",
        clip_rubric_path=f"{__name__}._RUBRIC",
        zero_on_failure=zero_on_failure,
        timeout_secs=timeout_secs,
        max_retries=2,
        retry_initial_delay_secs=0.01,
    )
    judge = SGLangScorer(scorer, args=_args(policy=1, judge=port))
    (reward,) = asyncio.run(judge.score([ClipMedia(path="/shared/clips/a b#1.mp4")], ["A panda."]))
    return reward


@pytest.mark.parametrize("zero_on_failure", [False, True])
class TestUnderBothFailureSettings:
    def test_a_good_answer_is_the_weighted_sum_of_its_scores(self, judge_factory, zero_on_failure):
        judge = judge_factory()
        assert _scorer_score(judge.port, zero_on_failure=zero_on_failure) == pytest.approx(0.06 * 9 + 0.04 * 4)
        verdict = _score(_client(judge.port))
        assert (verdict.scores, verdict.answer) == ({"adherence": 9.0, "motion": 4.0}, _GOOD)
        assert len(judge.requests) == 2

    @pytest.mark.parametrize(
        ("reply", "timeout_secs", "error"),
        [
            pytest.param(_Reply(content="I would give it a 7."), 5.0, _NO_VERDICT, id="malformed"),
            pytest.param(_Reply(content='{"adherence": 9, "motion": 4'), 5.0, _NO_VERDICT, id="cut-off"),
            *(
                pytest.param(_Reply(content=content), 5.0, _NO_VERDICT, id=name)
                for name, content in _BROKEN_VERDICTS.items()
            ),
            pytest.param(_Reply(content='{"adherence": 9}'), 5.0, "motion is None", id="missing-field"),
            pytest.param(_Reply(content='{"adherence": 9, "motion": 11}'), 5.0, "outside 1 to 10", id="out-of-range"),
            pytest.param(_Reply(content='{"adherence": 9, "motion": "4"}'), 5.0, "motion is '4'", id="a-string"),
            pytest.param(_Reply(content='{"adherence": true, "motion": 4}'), 5.0, "adherence is True", id="a-bool"),
            pytest.param(_Reply(content='{"adherence": NaN, "motion": 4}'), 5.0, "3 attempts failed", id="a-nan"),
            pytest.param(
                _Reply(content='{"adherence": 1e999, "motion": 4}'), 5.0, "outside 1 to 10", id="an-infinite-number"
            ),
            pytest.param(
                _Reply(content='{"adherence": 1%s, "motion": 4}' % ("0" * 400)), 5.0, "outside 1 to 10", id="huge-int"
            ),
            pytest.param(_Reply(finish_reason="length"), 5.0, "finish_reason 'length'", id="draft-then-cut-off"),
            pytest.param(_Reply(finish_reason="abort"), 5.0, "finish_reason 'abort'", id="aborted"),
            pytest.param(_Reply(content=None), 5.0, "has no text", id="no-text"),
            pytest.param(_Reply(body=b"[]"), 5.0, "no chat message", id="not-a-completion"),
            pytest.param(_Reply(status=500, body=b"boom"), 5.0, "HTTP 500: boom", id="5xx"),
            pytest.param(_Reply(status=429, body=b"slow down"), 5.0, "HTTP 429: slow down", id="too-many-requests"),
            pytest.param(_Reply(status=408, body=b""), 5.0, "HTTP 408", id="request-timeout"),
            pytest.param(_Reply(delay_secs=1.0), 0.1, "no answer within 0.1s", id="timeout"),
        ],
    )
    def test_a_failure_on_every_attempt_gets_what_the_setting_says(
        self, judge_factory, caplog, zero_on_failure, reply, timeout_secs, error
    ):
        judge = judge_factory(reply)
        with caplog.at_level(logging.WARNING, logger="miles.rollout.rm_hub.scorers"):
            reward = _scorer_score(judge.port, zero_on_failure=zero_on_failure, timeout_secs=timeout_secs)
        assert reward == (0.0 if zero_on_failure else None)
        assert error in caplog.text
        assert len(judge.requests) == 3

        group = [Sample(reward=reward), Sample(reward=1.0)]
        assert apply_missing_reward_filter(SimpleNamespace(reward_key=None), group).keep is zero_on_failure

    def test_a_judge_nobody_listens_for_is_a_failure(self, caplog, zero_on_failure):
        with socket.socket() as unused, caplog.at_level(logging.WARNING, logger="miles.rollout.rm_hub.scorers"):
            unused.bind(("127.0.0.1", 0))
            reward = _scorer_score(unused.getsockname()[1], zero_on_failure=zero_on_failure)
        assert reward == (0.0 if zero_on_failure else None)
        assert "ConnectError" in caplog.text

    def test_a_later_good_answer_replaces_the_failures_before_it(self, judge_factory, zero_on_failure):
        judge = judge_factory(_Reply(status=503, body=b""), _Reply(content="no idea"), _Reply())
        assert _scorer_score(judge.port, zero_on_failure=zero_on_failure) == pytest.approx(0.7)
        assert len(judge.requests) == 3

    def test_a_refused_item_fails_alone_without_a_retry(self, judge_factory, caplog, zero_on_failure):
        """A 400 fails the same way every time: the item fails, and the rollout goes on."""
        judge = judge_factory(_Reply(status=400, body=b"Could not decode video"))
        with caplog.at_level(logging.WARNING, logger="miles.rollout.rm_hub.scorers"):
            reward = _scorer_score(judge.port, zero_on_failure=zero_on_failure)
        assert reward == (0.0 if zero_on_failure else None)
        assert "refused the request with 400: Could not decode video" in caplog.text
        assert len(judge.requests) == 1
        with pytest.raises(JudgeRefused, match="400"):
            _score(_client(judge.port))

    def test_an_unexpected_status_stops_the_rollout(self, judge_factory, zero_on_failure):
        judge = judge_factory(_Reply(status=307, body=b"elsewhere"))
        with pytest.raises(NonRetryableError, match="307") as raised:
            _scorer_score(judge.port, zero_on_failure=zero_on_failure)
        assert not isinstance(raised.value, JudgeRefused) and len(judge.requests) == 1

    def test_an_unknown_model_name_is_an_error(self, zero_on_failure):
        """get_model_url would send this call to the policy's router."""
        with pytest.raises(NonRetryableError, match=r"'jugde'.*\['judge', 'policy'\]"):
            vlm_judge_client(_args(policy=1, judge=2), "jugde", timeout_secs=5.0)
        with pytest.raises(NonRetryableError, match="'judge'"):
            vlm_judge_client(SimpleNamespace(sglang_model_routers=None), "judge", timeout_secs=5.0)


class TestRequest:
    def test_the_clip_goes_as_a_path_after_the_rubric(self, judge_factory):
        judge = judge_factory()
        _score(_client(judge.port))
        assert judge.requests == [
            {
                "temperature": 0.0,
                "max_tokens": 256,
                "messages": [
                    {"role": "system", "content": _RUBRIC.instructions},
                    {
                        "role": "user",
                        "content": [
                            {"type": "video_url", "video_url": {"url": "file:///shared/clips/a%20b%231.mp4"}},
                            {"type": "text", "text": "A panda."},
                        ],
                    },
                ],
            }
        ]

    def test_an_image_goes_inline_as_a_data_url_after_the_rubric(self, judge_factory):
        judge = judge_factory()
        png = b"\x89PNG\r\n\x1a\nfake"
        verdict = asyncio.run(_client(judge.port).score_image(image=png, text="A panda.", rubric=_RUBRIC))
        assert verdict.reward == pytest.approx(0.7)
        (request,) = judge.requests
        image, text = request["messages"][1]["content"]
        assert request["messages"][0] == {"role": "system", "content": _RUBRIC.instructions}
        assert image == {
            "type": "image_url",
            "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()},
        }
        assert text == {"type": "text", "text": "A panda."}

    def test_concurrent_calls_stay_within_the_cap(self, judge_factory):
        judge = judge_factory(_Reply(delay_secs=0.05))
        client = _client(judge.port, max_concurrency=2)

        async def score_six():
            return await asyncio.gather(
                *[client.score_clip(video_path="/c.mp4", text="t", rubric=_RUBRIC) for _ in range(6)]
            )

        assert [round(v.reward, 6) for v in asyncio.run(score_six())] == [0.7] * 6
        assert judge.max_in_flight == 2

    @pytest.mark.parametrize("name", ["messages", "n", "stream"])
    def test_a_rubric_cannot_set_what_the_client_owns(self, name):
        with pytest.raises(AssertionError, match=name):
            JudgeRubric(instructions="", fields=_RUBRIC.fields, sampling={name: 1})


class TestAnswerParsing:
    @pytest.mark.parametrize(
        "content",
        [
            _SCORES,
            f"  {_SCORES}\n",
            f"```\n{_SCORES}\n```\n",
            f"<|begin_of_box|>{_SCORES}<|end_of_box|>",
            f"Frames [0, 16) are sharp. {_SCORES}",
            f"Seconds [0.5, 2] and frames [16, 32) are sharp.\n\n{_SCORES}\n",
            f"Is it sharp? Yes! {_SCORES}",
            f'The sign reads "Slow."\n{_SCORES}',
            f"The sign reads “Slow.”\n{_SCORES}",
            f"Frames [0, 16) are sharp. Verdict:\n```json\n{_SCORES}\n```",
            f"Frames [0, 16) are sharp. Verdict: <|begin_of_box|>{_SCORES}<|end_of_box|>",
            '{"detail": {"hands": [2, 3]}, "note": "a } and a \\" in a string", "adherence": 9, "motion": 4}',
        ],
    )
    def test_the_object_that_ends_the_answer_is_the_verdict(self, judge_factory, content):
        verdict = _score(_client(judge_factory(_Reply(content=content)).port))
        assert verdict.scores == {"adherence": 9.0, "motion": 4.0}
