import math
from argparse import Namespace

import pytest
from tests.ci.ci_register import register_cpu_ci

import miles.rollout.on_policy_distillation as on_policy_distillation
from miles.rollout.on_policy_distillation import (
    _compute_topk_reverse_kl,
    _per_position_ids,
    _score_payload,
    _teacher_target_for_sample,
    parse_teacher_adapters,
    parse_teacher_urls,
    reward_func,
)
from miles.utils.args.runtime import RolloutConfig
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
            opd_teacher_adapters=None,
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
# Multi-teacher routing (--opd-teacher-urls / --opd-teacher-adapters)
# ---------------------------------------------------------------------------


def _routing_args(urls=None, adapters=None, key="opd_teacher", rm_url="http://single-teacher/generate"):
    return Namespace(
        opd_teacher_urls=urls,
        opd_teacher_adapters=adapters,
        opd_teacher_key=key,
        rm_url=rm_url,
    )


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


def test_parse_teacher_adapters_parses_names():
    assert parse_teacher_adapters(["math=math_lora", "code=code_lora"]) == {
        "math": "math_lora",
        "code": "code_lora",
    }
    assert parse_teacher_adapters(None) == {}


@pytest.mark.parametrize("bad", ["math", "=math_lora", "math=", "  =  "])
def test_parse_teacher_adapters_rejects_malformed_entries(bad):
    with pytest.raises(ValueError, match="expected NAME=ADAPTER"):
        parse_teacher_adapters([bad])


def test_routing_unset_maps_fall_back_to_rm_url_on_base_weights():
    args = _routing_args()
    sample = _tagged_sample({"opd_teacher": "math"})
    assert _teacher_target_for_sample(args, sample) == ("http://single-teacher/generate", None)


def test_routing_by_url_only_selects_endpoint_without_adapter():
    args = _routing_args(urls=["math=http://h1/generate", "code=http://h2/generate"])
    assert _teacher_target_for_sample(args, _tagged_sample({"opd_teacher": "math"})) == ("http://h1/generate", None)
    assert _teacher_target_for_sample(args, _tagged_sample({"opd_teacher": "code"})) == ("http://h2/generate", None)


def test_routing_by_adapter_only_shares_one_endpoint():
    """The multi-LoRA topology: one server, one frozen base, one adapter per teacher."""
    args = _routing_args(adapters=["math=math_lora", "code=code_lora"])
    assert _teacher_target_for_sample(args, _tagged_sample({"opd_teacher": "math"})) == (
        "http://single-teacher/generate",
        "math_lora",
    )
    assert _teacher_target_for_sample(args, _tagged_sample({"opd_teacher": "code"})) == (
        "http://single-teacher/generate",
        "code_lora",
    )


def test_routing_combines_url_and_adapter_maps():
    """A dedicated server and a shared-base adapter can coexist as sibling teachers."""
    args = _routing_args(urls=["math=http://h1/generate"], adapters=["code=code_lora"])
    assert _teacher_target_for_sample(args, _tagged_sample({"opd_teacher": "math"})) == ("http://h1/generate", None)
    assert _teacher_target_for_sample(args, _tagged_sample({"opd_teacher": "code"})) == (
        "http://single-teacher/generate",
        "code_lora",
    )


def test_routing_applies_adapter_to_its_own_endpoint():
    args = _routing_args(urls=["math=http://h1/generate"], adapters=["math=math_lora"])
    assert _teacher_target_for_sample(args, _tagged_sample({"opd_teacher": "math"})) == (
        "http://h1/generate",
        "math_lora",
    )


def test_routing_respects_custom_metadata_key():
    args = _routing_args(urls=["math=http://h1/generate"], key="task")
    assert _teacher_target_for_sample(args, _tagged_sample({"task": "math"})) == ("http://h1/generate", None)


def test_routing_missing_name_uses_default_entry():
    args = _routing_args(urls=["math=http://h1/generate", "default=http://h3/generate"])
    assert _teacher_target_for_sample(args, _tagged_sample({})) == ("http://h3/generate", None)


def test_routing_unknown_name_uses_default_entry():
    args = _routing_args(urls=["math=http://h1/generate", "default=http://h3/generate"])
    assert _teacher_target_for_sample(args, _tagged_sample({"opd_teacher": "physics"})) == ("http://h3/generate", None)


def test_routing_default_may_come_from_the_adapter_map_alone():
    args = _routing_args(adapters=["math=math_lora", "default=math_lora"])
    assert _teacher_target_for_sample(args, _tagged_sample({"opd_teacher": "physics"})) == (
        "http://single-teacher/generate",
        "math_lora",
    )


def test_routing_unknown_name_without_default_raises():
    args = _routing_args(adapters=["math=math_lora"])
    with pytest.raises(ValueError, match="matches no teacher name configured"):
        _teacher_target_for_sample(args, _tagged_sample({"opd_teacher": "physics"}))


def test_routing_missing_name_without_default_raises():
    args = _routing_args(urls=["math=http://h1/generate"])
    with pytest.raises(ValueError, match="missing teacher key"):
        _teacher_target_for_sample(args, _tagged_sample({}))


def test_score_payload_carries_lora_path_only_when_routed_to_an_adapter():
    assert "lora_path" not in _score_payload([1, 2, 3])
    assert _score_payload([1, 2, 3], lora_path="math_lora")["lora_path"] == "math_lora"


async def test_only_the_teacher_request_carries_the_adapter(monkeypatch):
    """The student is scored on its own weights, so handing it the teacher's adapter
    would distil the student against the teacher and report nothing."""
    posted: list[tuple[str, dict]] = []

    async def fake_post(url, payload, timeout_secs=None):
        posted.append((url, payload))
        return {"meta_info": {"input_top_logprobs": [[_entry(1.0, 9)], [_entry(0.9, 5)], [_entry(0.8, 7)]]}}

    monkeypatch.setattr(on_policy_distillation, "_post_json", fake_post)
    args = Namespace(
        opd_log_prob_top_k=2,
        opd_top_k_strategy="only-teacher",
        opd_reward_weight_mode="student_p",
        opd_topk_per_position=False,
        opd_teacher_urls=None,
        opd_teacher_adapters=["math=math_lora"],
        opd_teacher_key="opd_teacher",
        rm_url="http://teacher/generate",
        sglang_router_ip="10.0.0.1",
        sglang_router_port=8000,
        sglang_router_request_timeout_secs=None,
    )
    await on_policy_distillation.reward_func(args, _tagged_sample({"opd_teacher": "math"}))

    (teacher_url, teacher_payload), (student_url, student_payload) = posted
    assert teacher_url == "http://teacher/generate"
    assert teacher_payload["lora_path"] == "math_lora"
    assert student_url == "http://10.0.0.1:8000/generate"
    assert "lora_path" not in student_payload


class _HealthSession:
    """aiohttp.ClientSession stand-in: each URL fails `failures[url]` health probes, then answers 200."""

    def __init__(self, failures: dict[str, int]):
        self.failures = dict(failures)
        self.probes: list[str] = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        return False

    def get(self, url):
        self.probes.append(url)
        if self.failures.get(url, 0) > 0:
            self.failures[url] -= 1
            key = Namespace(host="localhost", port=30010, ssl=False)
            raise on_policy_distillation.aiohttp.ClientConnectorError(key, ConnectionRefusedError(111, "refused"))
        return _StatusResponse(200)


class _StatusResponse:
    def __init__(self, status: int):
        self.status = status

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        return False


def _install_health_session(monkeypatch: pytest.MonkeyPatch, failures: dict[str, int]) -> _HealthSession:
    session = _HealthSession(failures)
    monkeypatch.setattr(on_policy_distillation.aiohttp, "ClientSession", lambda **_kw: session)
    monkeypatch.setattr(on_policy_distillation, "_TEACHER_READY_POLL_SECS", 0)
    return session


async def test_wait_teachers_ready_polls_each_teacher_health_until_it_answers(monkeypatch: pytest.MonkeyPatch) -> None:
    session = _install_health_session(monkeypatch, {"http://h1:30001/health": 2})
    args = _routing_args(urls=["math=http://h1:30001/generate", "code=http://h2:30002/generate"])

    await on_policy_distillation.wait_teachers_ready(args)

    assert session.probes == ["http://h1:30001/health"] * 3 + ["http://h2:30002/health"]


async def test_wait_teachers_ready_uses_rm_url_without_teacher_urls(monkeypatch: pytest.MonkeyPatch) -> None:
    session = _install_health_session(monkeypatch, {})
    args = Namespace(opd_teacher_urls=None, rm_url="http://localhost:30010/generate")

    await on_policy_distillation.wait_teachers_ready(args)

    assert session.probes == ["http://localhost:30010/health"]


async def test_wait_teachers_ready_has_nothing_to_wait_for_without_teacher_urls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _install_health_session(monkeypatch, {})

    await on_policy_distillation.wait_teachers_ready(Namespace(opd_teacher_urls=None, rm_url=None))
    await on_policy_distillation.wait_teachers_ready(Namespace(opd_teacher_urls=None, rm_url=""))

    assert session.probes == []


async def test_wait_teachers_ready_fails_after_the_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_health_session(monkeypatch, {"http://localhost:30010/health": 10**9})
    monkeypatch.setattr(on_policy_distillation, "_TEACHER_READY_TIMEOUT_SECS", -1)
    args = Namespace(opd_teacher_urls=None, rm_url="http://localhost:30010/generate")

    with pytest.raises(RuntimeError, match="not healthy"):
        await on_policy_distillation.wait_teachers_ready(args)


@pytest.mark.parametrize(
    ("url", "health_url"),
    [
        ("http://localhost:30010/generate", "http://localhost:30010/health"),
        ("http://gw/teacher/generate?token=x", "http://gw/teacher/health?token=x"),
        ("http://localhost:30010", "http://localhost:30010/health"),
        ("http://localhost:30010/generate/", "http://localhost:30010/health"),
    ],
)
def test_health_url_keeps_the_path_prefix_and_query(url: str, health_url: str) -> None:
    assert on_policy_distillation._health_url(url) == health_url


def test_the_rollout_config_holds_every_field_the_teacher_wait_reads() -> None:
    assert {
        "use_opd",
        "opd_type",
        "opd_teacher_urls",
        "rm_url",
        "debug_train_only",
    } <= RolloutConfig.model_fields.keys()


class _StatusSequenceSession(_HealthSession):
    """Answers each probe with the next status in `statuses`."""

    def __init__(self, statuses: list[int]):
        super().__init__({})
        self.statuses = list(statuses)

    def get(self, url):
        self.probes.append(url)
        return _StatusResponse(self.statuses.pop(0))


async def test_wait_teachers_ready_takes_any_answer_below_500_as_up(monkeypatch: pytest.MonkeyPatch) -> None:
    """A loading server answers 503; a custom reward server without a /health route answers 404 once it is up."""
    session = _StatusSequenceSession([503, 404])
    monkeypatch.setattr(on_policy_distillation.aiohttp, "ClientSession", lambda **_kw: session)
    monkeypatch.setattr(on_policy_distillation, "_TEACHER_READY_POLL_SECS", 0)

    await on_policy_distillation.wait_teachers_ready(
        Namespace(opd_teacher_urls=None, rm_url="http://rm-host:8000/reward")
    )

    assert session.probes == ["http://rm-host:8000/health"] * 2
