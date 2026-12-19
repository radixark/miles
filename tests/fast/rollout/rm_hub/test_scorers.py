"""Worker scorers and VLM judges behind one `Scorer.score`, with one failure rule; the judge's own failure cases are in
test_vlm_judge.py."""

from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace

import pytest
from tests.fast.fixtures.capability_fixtures import FakeBackendCapability
from tests.fast.rollout.rm_hub.test_vlm_judge import _FakeJudge, _Reply

from miles.ray.rollout.reward_pool import RewardPoolClient
from miles.rollout.rm_hub.scorers import ClipMedia, ImageMedia, Scorer, build_scorers
from miles.rollout.rm_hub.vlm_judge import JudgeRubric, ScoreField
from miles.utils.args.configs.reward_pool import RewardPoolConfig
from miles.utils.args.configs.scorer import RewardScorerConfig
from miles.utils.retry_utils import NonRetryableError

_IMAGE_RUBRIC = JudgeRubric(instructions="Rate the image.", fields={"adherence": ScoreField(1, 10, weight=0.1)})
_CLIP_RUBRIC = JudgeRubric(instructions="Rate the clip.", fields={"adherence": ScoreField(1, 10, weight=0.01)})
_IMAGES = [ImageMedia(data=b"png-1"), ImageMedia(data=b"png-22")]
_TEXTS = ["a cat", "a dog"]


async def _by_length(images, prompts):
    return [float(len(image)) for image in images]


class _Worker:
    """One reward pool worker and the worker manager around it; each batch gets the next scripted reply."""

    def __init__(self, *replies) -> None:
        self.replies = list(replies) or [_by_length]
        self.batches: list[tuple[list, list]] = []

    def get_worker_infos(self, *, cell_ids):
        return [[f"{cell_id}-00000"] for cell_id in cell_ids]

    def get_handles_of_worker_infos(self, infos):
        return {name: self for name in infos}

    async def wait_ready(self, *, timeout):
        pass

    async def score_batch(self, outputs, prompts):
        reply = self.replies[min(len(self.batches), len(self.replies) - 1)]
        self.batches.append((list(outputs), list(prompts)))
        return await reply(outputs, prompts)


def _pool(worker: _Worker) -> RewardPoolClient:
    config = RewardPoolConfig(
        name="hpsv3", scorer_path="unused.Scorer", num_workers=1, uses_gpu=True, batch_size=8, num_gpus_per_node=8
    )
    return RewardPoolClient(config=config, capability=FakeBackendCapability(static_provider=worker))


def _scorers(*, pools=None, judge_port: int = 1, **settings) -> dict[str, Scorer]:
    settings = dict(zero_on_failure=False, timeout_secs=5.0, max_retries=2, retry_initial_delay_secs=0.01) | settings
    scorers = [
        RewardScorerConfig(name="hpsv3", backend="worker", target="hpsv3", **settings),
        RewardScorerConfig(
            name="judge",
            backend="sglang",
            target="judge",
            image_rubric_path=f"{__name__}._IMAGE_RUBRIC",
            clip_rubric_path=f"{__name__}._CLIP_RUBRIC",
            **settings,
        ),
        RewardScorerConfig(
            name="clip_judge",
            backend="sglang",
            target="judge",
            clip_rubric_path=f"{__name__}._CLIP_RUBRIC",
            **settings,
        ),
    ]
    args = SimpleNamespace(scorers=scorers, sglang_model_routers={"judge": ("127.0.0.1", judge_port)})
    return build_scorers(args, pools=pools or {"hpsv3": _pool(_Worker())})


@pytest.fixture
def judge():
    judge = _FakeJudge([_Reply(content='{"adherence": 7}')])
    yield judge
    judge.close()


class TestScoring:
    async def test_a_pool_gets_each_image_s_bytes_and_text_in_one_batch(self):
        worker = _Worker()
        assert await _scorers(pools={"hpsv3": _pool(worker)})["hpsv3"].score(_IMAGES, _TEXTS) == [5.0, 6.0]
        assert worker.batches == [([b"png-1", b"png-22"], _TEXTS)]

    async def test_a_judge_scores_an_image_and_a_clip_each_with_its_medium_s_rubric(self, judge):
        media = [ImageMedia(data=b"\x89PNG\r\n\x1a\n"), ClipMedia(path="/shared/a.mp4")]
        rewards = await _scorers(judge_port=judge.port)["judge"].score(media, _TEXTS)
        assert rewards == pytest.approx([0.7, 0.07])
        image_request, clip_request = sorted(judge.requests, key=lambda r: r["messages"][1]["content"][0]["type"])
        assert image_request["messages"][0]["content"] == "Rate the image."
        assert image_request["messages"][1]["content"][0]["image_url"]["url"].startswith("data:image/png;base64,")
        assert clip_request["messages"][0]["content"] == "Rate the clip."
        assert clip_request["messages"][1]["content"][0]["video_url"]["url"] == "file:///shared/a.mp4"

    async def test_a_subclass_of_a_medium_gets_that_medium_s_rubric(self, judge):
        class LabeledClip(ClipMedia):
            pass

        rewards = await _scorers(judge_port=judge.port)["clip_judge"].score([LabeledClip(path="/shared/a.mp4")], ["t"])
        assert rewards == [pytest.approx(0.07)]

    async def test_an_item_the_judge_refuses_fails_alone(self):
        judge = _FakeJudge(
            [_Reply(status=400, body=b"the clip exceeds the context"), _Reply(content='{"adherence": 7}')]
        )
        try:
            media = [ClipMedia(path="/shared/a.mp4"), ClipMedia(path="/shared/b.mp4")]
            rewards = await _scorers(judge_port=judge.port)["clip_judge"].score(media, _TEXTS)
        finally:
            judge.close()
        assert sorted(rewards, key=lambda reward: reward is None) == [pytest.approx(0.07), None]
        assert len(judge.requests) == 2

    async def test_nothing_to_score_makes_no_call(self):
        worker = _Worker()
        assert await _scorers(pools={"hpsv3": _pool(worker)})["hpsv3"].score([], []) == []
        assert worker.batches == []


async def _wrong_length(images, prompts):
    return [1.0]


async def _nan(images, prompts):
    return [float("nan")] * len(images)


async def _boom(images, prompts):
    raise RuntimeError("the scorer broke")


async def _a_string(images, prompts):
    return "12"


async def _a_dict(images, prompts):
    return {"1": "not a score", "2": "not a score"}


async def _a_bool_and_text(images, prompts):
    return [True, "2.5"]


async def _slow(images, prompts):
    await asyncio.sleep(5)
    return await _by_length(images, prompts)


@pytest.mark.parametrize("zero_on_failure", [False, True])
class TestPoolFailures:
    @pytest.mark.parametrize(
        ("reply", "timeout_secs", "error"),
        [
            pytest.param(_wrong_length, 5.0, "returned 1 scores for 2 outputs", id="wrong-length"),
            pytest.param(_nan, 5.0, "malformed result", id="nan"),
            pytest.param(_a_string, 5.0, "returned a str, not a list of scores", id="a-string"),
            pytest.param(_a_dict, 5.0, "returned a dict, not a list of scores", id="a-dict"),
            pytest.param(_a_bool_and_text, 5.0, "aren't numbers or None: [True, '2.5']", id="a-bool-and-text"),
            pytest.param(_boom, 5.0, "the scorer broke", id="server-error"),
            pytest.param(_slow, 0.05, "no answer within 0.05s", id="timeout"),
        ],
    )
    async def test_a_failed_attempt_gets_what_the_setting_says_without_a_retry(
        self, caplog, zero_on_failure, reply, timeout_secs, error
    ):
        """The pool restarts a dead worker itself, and a batch that timed out keeps running, so a retry only adds load."""
        worker = _Worker(reply, _by_length)
        scorers = _scorers(pools={"hpsv3": _pool(worker)}, zero_on_failure=zero_on_failure, timeout_secs=timeout_secs)
        with caplog.at_level(logging.WARNING, logger="miles.rollout.rm_hub.scorers"):
            rewards = await asyncio.wait_for(scorers["hpsv3"].score(_IMAGES, _TEXTS), 3)
        assert rewards == [0.0 if zero_on_failure else None] * 2
        assert error in caplog.text and "1 attempt failed" in caplog.text
        assert len(worker.batches) == 1

    async def test_an_image_the_scorer_cannot_score_is_not_retried(self, zero_on_failure):
        async def second_unscorable(images, prompts):
            return [1.0, None]

        worker = _Worker(second_unscorable)
        scorers = _scorers(pools={"hpsv3": _pool(worker)}, zero_on_failure=zero_on_failure)
        assert await scorers["hpsv3"].score(_IMAGES, _TEXTS) == [1.0, 0.0 if zero_on_failure else None]
        assert len(worker.batches) == 1


class TestRefusals:
    async def test_a_clip_to_a_pool_is_refused_before_any_call(self):
        worker = _Worker()
        with pytest.raises(NonRetryableError, match=r"'hpsv3' takes \['ImageMedia'\], not \['ClipMedia'\]"):
            await _scorers(pools={"hpsv3": _pool(worker)})["hpsv3"].score([ClipMedia(path="/a.mp4")], ["t"])
        assert worker.batches == []

    async def test_an_image_to_a_judge_with_only_a_clip_rubric_is_refused_before_any_call(self, judge):
        with pytest.raises(NonRetryableError, match=r"'clip_judge' takes \['ClipMedia'\], not \['ImageMedia'\]"):
            await _scorers(judge_port=judge.port)["clip_judge"].score(_IMAGES[:1], ["t"])
        assert judge.requests == []

    async def test_more_media_than_texts_is_refused_before_any_call(self):
        worker = _Worker()
        with pytest.raises(NonRetryableError, match="2 media for 1 texts"):
            await _scorers(pools={"hpsv3": _pool(worker)})["hpsv3"].score(_IMAGES, _TEXTS[:1])
        assert worker.batches == []

    @pytest.mark.parametrize(
        ("name", "media", "texts", "error"),
        [
            pytest.param("judge", [ClipMedia(path="/a.mp4")], [None], "text 0 .* is a NoneType", id="judge-null-text"),
            pytest.param("hpsv3", _IMAGES, ["t", 3], "text 1 .* is a int", id="pool-int-text"),
            pytest.param("judge", [ClipMedia(path="clips/a.mp4")], ["t"], "not an absolute path", id="relative-clip"),
            pytest.param("judge", [ClipMedia(path=None)], ["t"], "not an absolute path", id="no-clip-path"),
            pytest.param("hpsv3", [ImageMedia(data=b"")], ["t"], "not encoded bytes", id="empty-image"),
            pytest.param("judge", [ImageMedia(data="png")], ["t"], "not encoded bytes", id="image-as-text"),
            pytest.param("judge", None, ["t"], "media is a NoneType", id="no-media"),
            pytest.param("hpsv3", _IMAGES, None, "texts is a NoneType", id="no-texts"),
            pytest.param("hpsv3", _IMAGES, {"a": "x", "b": "y"}, "texts is a dict", id="texts-as-mapping"),
            pytest.param(
                "judge", (m for m in [ClipMedia(path="/a.mp4")]), ["t"], "media is a generator", id="media-gen"
            ),
        ],
    )
    async def test_an_input_outside_the_contract_stops_the_rollout_before_any_call(
        self, judge, name, media, texts, error
    ):
        worker = _Worker()
        scorers = _scorers(pools={"hpsv3": _pool(worker)}, judge_port=judge.port)
        with pytest.raises(NonRetryableError, match=error):
            await scorers[name].score(media, texts)
        assert judge.requests == [] and worker.batches == []
