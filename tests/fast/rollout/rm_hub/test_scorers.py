"""Worker scorers behind `Scorer.score`, with its failure rule."""

from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace

import pytest
from tests.fast.fixtures.capability_fixtures import FakeBackendCapability

from miles.ray.rollout.reward_pool import RewardPoolClient
from miles.rollout.rm_hub.scorers import ImageMedia, Scorer, build_scorers
from miles.utils.args.configs.reward_pool import RewardPoolConfig
from miles.utils.args.configs.scorer import RewardScorerConfig
from miles.utils.retry_utils import NonRetryableError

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


def _scorers(*, pools=None, **settings) -> dict[str, Scorer]:
    settings = dict(zero_on_failure=False, timeout_secs=5.0) | settings
    scorers = [RewardScorerConfig(name="hpsv3", backend="worker", target="hpsv3", **settings)]
    return build_scorers(SimpleNamespace(scorers=scorers), pools=pools or {"hpsv3": _pool(_Worker())})


class TestScoring:
    async def test_a_pool_gets_each_image_s_bytes_and_text_in_one_batch(self):
        worker = _Worker()
        assert await _scorers(pools={"hpsv3": _pool(worker)})["hpsv3"].score(_IMAGES, _TEXTS) == [5.0, 6.0]
        assert worker.batches == [([b"png-1", b"png-22"], _TEXTS)]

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
    async def test_more_media_than_texts_is_refused_before_any_call(self):
        worker = _Worker()
        with pytest.raises(NonRetryableError, match="2 media for 1 texts"):
            await _scorers(pools={"hpsv3": _pool(worker)})["hpsv3"].score(_IMAGES, _TEXTS[:1])
        assert worker.batches == []

    @pytest.mark.parametrize(
        ("media", "texts", "error"),
        [
            pytest.param(_IMAGES, ["t", 3], "text 1 .* is a int", id="int-text"),
            pytest.param([ImageMedia(data=b"")], ["t"], "not encoded bytes", id="empty-image"),
            pytest.param([ImageMedia(data="png")], ["t"], "not encoded bytes", id="image-as-text"),
            pytest.param(None, ["t"], "media is a NoneType", id="no-media"),
            pytest.param(_IMAGES, None, "texts is a NoneType", id="no-texts"),
            pytest.param(_IMAGES, {"a": "x", "b": "y"}, "texts is a dict", id="texts-as-mapping"),
            pytest.param((m for m in _IMAGES), _TEXTS, "media is a generator", id="media-gen"),
            pytest.param(["png"], ["t"], r"takes \['ImageMedia'\], not \['str'\]", id="not-a-medium"),
        ],
    )
    async def test_an_input_outside_the_contract_stops_the_rollout_before_any_call(self, media, texts, error):
        worker = _Worker()
        with pytest.raises(NonRetryableError, match=error):
            await _scorers(pools={"hpsv3": _pool(worker)})["hpsv3"].score(media, texts)
        assert worker.batches == []
