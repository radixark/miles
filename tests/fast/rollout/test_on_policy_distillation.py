import math
import socket
from argparse import Namespace

import pytest
from tests.ci.ci_register import register_cpu_ci

import miles.rollout.on_policy_distillation as on_policy_distillation
from miles.rollout.on_policy_distillation import (
    _compute_topk_reverse_kl,
    _per_position_ids,
    _score_payload,
    _teacher_url_for_sample,
    parse_teacher_urls,
    reward_func,
)
from miles.utils.types import Sample

register_cpu_ci(est_time=10, suite="stage-b-cpu", labels=["rollout"])


def _entry(prob: float, token_id: int):
    return [math.log(prob), token_id]


def _args(strategy: str, weight_mode: str = "student_p"):
    return Namespace(
        opd_top_k_strategy=strategy,
        opd_reward_weight_mode=weight_mode,
    )


def _sample():
    return Sample(
        tokens=[10, 11, 12],
        response_length=2,
        metadata={
            "opd_student_top_logprobs": [
                [_entry(0.6, 1), _entry(0.4, 2)],
                [_entry(0.7, 4), _entry(0.3, 5)],
            ]
        },
    )


def _teacher_payload():
    return {
        "teacher": {
            "meta_info": {
                "input_top_logprobs": [
                    None,
                    [_entry(0.5, 2), _entry(0.5, 3)],
                    [_entry(0.8, 4), _entry(0.2, 6)],
                ],
                "input_token_ids_logprobs": [
                    None,
                    [_entry(0.3, 1), _entry(0.7, 2)],
                    [_entry(0.4, 4), _entry(0.6, 5)],
                ],
            }
        },
        "student_on_teacher": {
            "meta_info": {
                "input_token_ids_logprobs": [
                    None,
                    [_entry(0.4, 2), _entry(0.2, 3)],
                    [_entry(0.7, 4), _entry(0.1, 6)],
                ]
            }
        },
    }


def test_topk_only_student_uses_student_probability_weights():
    reverse_kl = _compute_topk_reverse_kl(_args("only-student"), _sample(), _teacher_payload())

    expected_0 = 0.6 * math.log(0.6 / 0.3) + 0.4 * math.log(0.4 / 0.7)
    expected_1 = 0.7 * math.log(0.7 / 0.4) + 0.3 * math.log(0.3 / 0.6)

    assert reverse_kl.tolist() == pytest.approx([expected_0, expected_1])


def test_topk_intersection_uses_overlap_only():
    reverse_kl = _compute_topk_reverse_kl(_args("intersection", "none"), _sample(), _teacher_payload())

    assert reverse_kl.tolist() == pytest.approx(
        [
            math.log(0.4 / 0.5),
            math.log(0.7 / 0.8),
        ]
    )


def test_topk_only_teacher_does_not_need_student_top_logprobs():
    sample = Sample(tokens=[10, 11, 12], response_length=2)

    reverse_kl = _compute_topk_reverse_kl(_args("only-teacher"), sample, _teacher_payload())

    expected_0 = (2 / 3) * math.log(0.4 / 0.5) + (1 / 3) * math.log(0.2 / 0.5)
    expected_1 = (7 / 8) * math.log(0.7 / 0.8) + (1 / 8) * math.log(0.1 / 0.2)

    assert reverse_kl.tolist() == pytest.approx([expected_0, expected_1])


def test_topk_xor_uses_symmetric_difference_without_normalization():
    reverse_kl = _compute_topk_reverse_kl(_args("xor", "none"), _sample(), _teacher_payload())

    expected_0 = math.log(0.6 / 0.3) + math.log(0.2 / 0.5)
    expected_1 = math.log(0.3 / 0.6) + math.log(0.1 / 0.2)

    assert reverse_kl.tolist() == pytest.approx([expected_0, expected_1])


def test_per_position_ids_pads_prompt_and_keeps_response_order():
    # Two response positions, each with two top-k entries [logprob, token_id].
    student_top = [[_entry(0.6, 5), _entry(0.4, 7)], [_entry(0.7, 9), _entry(0.3, 11)]]
    per_pos = _per_position_ids(student_top, prompt_len=3)
    # 3 empty prompt slots, then response positions with their own token ids.
    assert per_pos == [[], [], [], [5, 7], [9, 11]]
    # Aligns with the existing _trim_input_field extraction values[1:][-R:]: for a
    # length-5 response, indices 3,4 are the response positions.
    values = list(range(5))
    assert values[1:][-2:] == [3, 4]
    assert per_pos[3] == [5, 7] and per_pos[4] == [9, 11]


def test_score_payload_routes_per_position_vs_flat():
    flat = _score_payload([1, 2, 3], token_ids=[5, 7])
    assert flat["token_ids_logprob"] == [5, 7]
    assert "token_ids_logprob_positions" not in flat

    per_pos = _score_payload([1, 2, 3], token_ids_positions=[[], [5, 7], [9, 11]])
    assert per_pos["token_ids_logprob_positions"] == [[], [5, 7], [9, 11]]
    assert "token_ids_logprob" not in per_pos


class TestScorePayloadExtraKey:
    def test_no_extra_key_leaves_the_payload_without_one(self):
        """Without an extra key the scoring payload has no extra_key field at all."""
        assert "extra_key" not in _score_payload([1, 2, 3])

    def test_an_extra_key_reaches_the_payload_verbatim(self):
        """The extra key is forwarded unchanged to the scoring request."""
        assert _score_payload([1, 2, 3], extra_key="train:-:7")["extra_key"] == "train:-:7"


class TestScorePayloadPriority:
    def test_no_priority_leaves_the_payload_without_one(self):
        assert "priority" not in _score_payload([1, 2, 3])

    @pytest.mark.parametrize("priority", [0, 5])
    def test_priority_reaches_the_payload_verbatim(self, priority: int):
        assert _score_payload([1, 2, 3], priority=priority)["priority"] == priority


class TestRewardFuncExtraKey:
    TEACHER_URL = "http://teacher/generate"
    STUDENT_URL = "http://student:30000/generate"

    def _args(self) -> Namespace:
        return Namespace(
            opd_log_prob_top_k=2,
            opd_top_k_strategy="only-teacher",
            opd_teacher_urls=None,
            opd_teacher_key="opd_teacher",
            rm_url=self.TEACHER_URL,
            sglang_router_ip="student",
            sglang_router_port=30000,
            sglang_router_request_timeout_secs=14400,
            opd_reward_weight_mode="student_p",
            opd_topk_per_position=False,
        )

    @staticmethod
    def _capture_posts(monkeypatch) -> list[tuple[str, dict]]:
        posted: list[tuple[str, dict]] = []

        async def fake_post_json(url, payload, timeout_secs=None):
            posted.append((url, payload))
            return {"meta_info": {"input_top_logprobs": [None, [_entry(0.5, 2)], [_entry(0.8, 4)]]}}

        monkeypatch.setattr(on_policy_distillation, "_post_json", fake_post_json)
        return posted

    @pytest.mark.parametrize(argnames="opd_topk_per_position", argvalues=[True, False])
    async def test_only_the_student_score_request_carries_the_sample_key(
        self, monkeypatch: pytest.MonkeyPatch, opd_topk_per_position: bool
    ) -> None:
        """The live student reads the sample's own radix namespace; the frozen teacher needs no partition."""
        posted = self._capture_posts(monkeypatch)
        sample = _sample()
        sample.kv_cache_namespace = "train:-:7"
        args = self._args()
        args.opd_topk_per_position = opd_topk_per_position

        await reward_func(args=args, sample=sample)

        assert [url for url, _ in posted] == [self.TEACHER_URL, self.STUDENT_URL]
        assert "extra_key" not in posted[0][1]
        assert posted[1][1]["extra_key"] == "train:-:7"

    async def test_an_unstarted_sample_scores_the_student_without_a_key(self, monkeypatch):
        """A sample that never entered generate has no namespace to score under."""
        posted = self._capture_posts(monkeypatch)

        await reward_func(self._args(), _sample())

        assert "extra_key" not in posted[1][1]

    @pytest.mark.parametrize(argnames="opd_topk_per_position", argvalues=[True, False])
    @pytest.mark.parametrize(argnames="priority", argvalues=[0, 5])
    async def test_only_the_student_score_request_carries_request_priority(
        self, monkeypatch: pytest.MonkeyPatch, opd_topk_per_position: bool, priority: int
    ) -> None:
        posted = self._capture_posts(monkeypatch)
        sample = _sample()
        sample.request_priority = priority
        args = self._args()
        args.opd_topk_per_position = opd_topk_per_position

        await reward_func(args=args, sample=sample)

        assert [url for url, _ in posted] == [self.TEACHER_URL, self.STUDENT_URL]
        assert "priority" not in posted[0][1]
        assert posted[1][1]["priority"] == priority

    async def test_unset_request_priority_omits_priority_on_student_score(self, monkeypatch):
        posted = self._capture_posts(monkeypatch)

        await reward_func(self._args(), _sample())

        assert "priority" not in posted[0][1]
        assert "priority" not in posted[1][1]


# ---------------------------------------------------------------------------
# Multi-teacher routing (--opd-teacher-urls)
# ---------------------------------------------------------------------------


def _routing_args(urls=None, key="opd_teacher", rm_url="http://single-teacher/generate"):
    return Namespace(opd_teacher_urls=urls, opd_teacher_key=key, rm_url=rm_url)


def _tagged_sample(metadata=None):
    return Sample(tokens=[1, 2, 3], response_length=2, metadata=metadata or {})


def test_parse_teacher_urls_parses_names_and_keeps_equals_in_url():
    url_map = parse_teacher_urls(["math=http://h1:30001/generate", "code=http://h2:30002/generate?tag=a=b"])
    assert url_map == {
        "math": "http://h1:30001/generate",
        "code": "http://h2:30002/generate?tag=a=b",
    }


def test_parse_teacher_urls_empty_or_none_gives_empty_map():
    assert parse_teacher_urls(None) == {}
    assert parse_teacher_urls([]) == {}


@pytest.mark.parametrize("bad", ["math", "=http://h1/generate", "math=", "  =  "])
def test_parse_teacher_urls_rejects_malformed_entries(bad):
    with pytest.raises(ValueError, match="expected NAME=URL"):
        parse_teacher_urls([bad])


def test_parse_teacher_urls_rejects_duplicate_names():
    with pytest.raises(ValueError, match="Duplicate teacher name"):
        parse_teacher_urls(["math=http://h1/generate", "math=http://h2/generate"])


def test_routing_unset_map_falls_back_to_rm_url():
    args = _routing_args(urls=None)
    sample = _tagged_sample({"opd_teacher": "math"})
    assert _teacher_url_for_sample(args, sample) == "http://single-teacher/generate"


def test_routing_by_metadata_name():
    args = _routing_args(urls=["math=http://h1/generate", "code=http://h2/generate"])
    assert _teacher_url_for_sample(args, _tagged_sample({"opd_teacher": "math"})) == "http://h1/generate"
    assert _teacher_url_for_sample(args, _tagged_sample({"opd_teacher": "code"})) == "http://h2/generate"


def test_routing_respects_custom_metadata_key():
    args = _routing_args(urls=["math=http://h1/generate"], key="task")
    assert _teacher_url_for_sample(args, _tagged_sample({"task": "math"})) == "http://h1/generate"


def test_routing_missing_name_uses_default_entry():
    args = _routing_args(urls=["math=http://h1/generate", "default=http://h3/generate"])
    assert _teacher_url_for_sample(args, _tagged_sample({})) == "http://h3/generate"


def test_routing_unknown_name_uses_default_entry():
    args = _routing_args(urls=["math=http://h1/generate", "default=http://h3/generate"])
    assert _teacher_url_for_sample(args, _tagged_sample({"opd_teacher": "physics"})) == "http://h3/generate"


def test_routing_unknown_name_without_default_raises():
    args = _routing_args(urls=["math=http://h1/generate"])
    with pytest.raises(ValueError, match="matches no --opd-teacher-urls name"):
        _teacher_url_for_sample(args, _tagged_sample({"opd_teacher": "physics"}))


def test_routing_missing_name_without_default_raises():
    args = _routing_args(urls=["math=http://h1/generate"])
    with pytest.raises(ValueError, match="missing teacher key"):
        _teacher_url_for_sample(args, _tagged_sample({}))


class _RefusedThenServingSession:
    """aiohttp.ClientSession stand-in whose server refuses `refusals` connections, then answers."""

    attempts = 0

    def __init__(self, refusals: int, **_kwargs):
        self._refusals = refusals

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        return False

    def post(self, url, json):
        type(self).attempts += 1
        if type(self).attempts <= self._refusals:
            key = Namespace(host="localhost", port=30010, ssl=False)
            raise on_policy_distillation.aiohttp.ClientConnectorError(key, ConnectionRefusedError(111, "refused"))
        return _JsonResponse({"ok": True})


class _JsonResponse:
    def __init__(self, body):
        self._body = body

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        return False

    def raise_for_status(self):
        pass

    async def json(self):
        return self._body


async def test_a_teacher_not_listening_yet_is_retried_until_it_answers(monkeypatch: pytest.MonkeyPatch) -> None:
    _RefusedThenServingSession.attempts = 0
    monkeypatch.setattr(
        on_policy_distillation.aiohttp, "ClientSession", lambda **kw: _RefusedThenServingSession(refusals=2, **kw)
    )
    monkeypatch.setattr(on_policy_distillation, "_TEACHER_CONNECT_RETRY_SECS", 0)
    monkeypatch.setattr(on_policy_distillation, "_answered_urls", set())

    assert await on_policy_distillation._post_json("http://localhost:30010/generate", {}) == {"ok": True}
    assert _RefusedThenServingSession.attempts == 3
    assert "http://localhost:30010/generate" in on_policy_distillation._answered_urls


async def test_a_teacher_that_never_listens_fails_after_the_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    _RefusedThenServingSession.attempts = 0
    monkeypatch.setattr(
        on_policy_distillation.aiohttp, "ClientSession", lambda **kw: _RefusedThenServingSession(refusals=10**9, **kw)
    )
    monkeypatch.setattr(on_policy_distillation, "_TEACHER_CONNECT_RETRY_SECS", 0)
    monkeypatch.setattr(on_policy_distillation, "_answered_urls", set())
    monkeypatch.setattr(on_policy_distillation, "_TEACHER_CONNECT_DEADLINE_SECS", -1)

    with pytest.raises(on_policy_distillation.aiohttp.ClientConnectorError):
        await on_policy_distillation._post_json("http://localhost:30010/generate", {})
    assert _RefusedThenServingSession.attempts == 1


class _UnresolvableHostSession(_RefusedThenServingSession):
    def post(self, url, json):
        type(self).attempts += 1
        key = Namespace(host="no-such-teacher", port=30010, ssl=False)
        raise on_policy_distillation.aiohttp.ClientConnectorError(
            key, socket.gaierror(-2, "Name or service not known")
        )


async def test_a_teacher_host_that_does_not_resolve_fails_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    _UnresolvableHostSession.attempts = 0
    monkeypatch.setattr(
        on_policy_distillation.aiohttp, "ClientSession", lambda **kw: _UnresolvableHostSession(0, **kw)
    )
    monkeypatch.setattr(on_policy_distillation, "_TEACHER_CONNECT_RETRY_SECS", 0)
    monkeypatch.setattr(on_policy_distillation, "_answered_urls", set())

    with pytest.raises(on_policy_distillation.aiohttp.ClientConnectorError):
        await on_policy_distillation._post_json("http://no-such-teacher:30010/generate", {})
    assert _UnresolvableHostSession.attempts == 1


async def test_a_teacher_that_answered_once_and_then_refuses_fails_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    _RefusedThenServingSession.attempts = 0
    monkeypatch.setattr(
        on_policy_distillation.aiohttp, "ClientSession", lambda **kw: _RefusedThenServingSession(refusals=10**9, **kw)
    )
    monkeypatch.setattr(on_policy_distillation, "_TEACHER_CONNECT_RETRY_SECS", 0)
    monkeypatch.setattr(on_policy_distillation, "_answered_urls", {"http://localhost:30010/generate"})

    with pytest.raises(on_policy_distillation.aiohttp.ClientConnectorError):
        await on_policy_distillation._post_json("http://localhost:30010/generate", {})
    assert _RefusedThenServingSession.attempts == 1
