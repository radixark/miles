"""`prompt_enhancer_rm` against a fake diffusion engine reached through its router entry and --sglang-config entry, and a
worker scorer on a fake pool."""

import asyncio
import json
import time
from types import SimpleNamespace

import pytest
from examples.experimental.prompt_enhancer import reward
from examples.experimental.prompt_enhancer.reward import (
    ASSISTANT_PREFIX,
    ORI_PROMPT_KEY,
    REWARD_KEY,
    format_reward,
    length_reward,
    log_rollout_data,
    prompt_enhancer_rm,
    rollout_time_split,
    t2i_prompt,
)

from miles.backends.sglang_utils.sglang_config import ModelConfig
from miles.rollout.rm_hub.scorers import WorkerScorer
from miles.utils.args.configs.scorer import RewardScorerConfig
from miles.utils.retry_utils import NonRetryableError
from miles.utils.types import Sample

from .conftest import png

_ANSWER_20 = " ".join(["word"] * 20)
_GOOD = f" plan </think>\n<answer>{_ANSWER_20}</answer>"


@pytest.fixture(autouse=True)
def _fast_retries(monkeypatch):
    monkeypatch.setattr(reward, "_RETRY_DELAY_SECS", 0.01)


class _Pool:
    """A reward pool's client: every image gets `score`, or the call raises `error`."""

    def __init__(self, score: float | None = 0.8, error: Exception | None = None) -> None:
        self.calls: list[tuple[list[bytes], list[str]]] = []
        self._score = score
        self._error = error

    async def score(self, images, prompts):
        self.calls.append((images, prompts))
        if self._error is not None:
            raise self._error
        return [self._score] * len(images)


@pytest.fixture
def scorer():
    return _Pool()


def _image_score(pool: _Pool) -> WorkerScorer:
    config = RewardScorerConfig(
        name="image_score", backend="worker", target="imagereward", zero_on_failure=False, timeout_secs=5.0
    )
    return WorkerScorer(config, pool=pool)


@pytest.mark.parametrize(
    "response, expected",
    [
        (_GOOD, 1.0),
        (_GOOD + "\n", 1.0),
        # RePrompt's pattern has no DOTALL, so reasoning that spans lines fails the format.
        (f" plan\nmore </think>\n<answer>{_ANSWER_20}</answer>", -1.0),
        (f" plan </think><answer>{_ANSWER_20}</answer>", -1.0),
        (f"{_GOOD} trailing", -1.0),
    ],
)
def test_format_needs_one_line_of_reasoning_then_the_answer(response, expected):
    assert format_reward(ASSISTANT_PREFIX + response) == expected


@pytest.mark.parametrize("words, expected", [(15, -1.0), (16, 1.0), (76, 1.0), (77, -1.0)])
def test_length_rewards_answers_of_16_to_76_words(words, expected):
    assert length_reward(f"<think> x </think>\n<answer>{' '.join(['w'] * words)}</answer>") == expected


def test_no_answer_scores_zero_length_and_renders_a_photo():
    completion = ASSISTANT_PREFIX + " still thinking"
    assert length_reward(completion) == 0.0
    assert t2i_prompt(completion) == "a photo"
    assert t2i_prompt("<answer>first</answer><answer>second</answer>") == "first"


_DEFAULTS = {"width": 512, "height": 256, "num_inference_steps": 9, "guidance_scale": 0.0}


def _generator(request_defaults: dict) -> ModelConfig:
    return ModelConfig(
        name="generator", model_path="/m", server_groups=[], update_weights=False, request_defaults=request_defaults
    )


def _args(engine, *, request_defaults: dict = _DEFAULTS, **overrides) -> SimpleNamespace:
    values = dict(
        rollout_skip_special_tokens=True,
        sglang_model_routers={"policy": ("127.0.0.1", 1), "generator": (engine.host, engine.port)},
        sglang=SimpleNamespace(models=[_generator(request_defaults)]),
        pe_generator_model="generator",
        pe_seed_per_sample=False,
        pe_scorer="image_score",
        pe_image_weight=0.25,
    )
    return SimpleNamespace(**(values | overrides))


def _sample(response: str = _GOOD, *, index: int = 0, group_index: int = 0, prompt: str = "a cat") -> Sample:
    return Sample(
        prompt="p", response=response, index=index, group_index=group_index, metadata={ORI_PROMPT_KEY: prompt}
    )


def _rewards(args, samples: list[Sample], pool: _Pool | None = None) -> list[float | None]:
    async def run():
        image_score = _image_score(pool or _Pool())
        return await asyncio.gather(*(prompt_enhancer_rm(args, s, image_score=image_score) for s in samples))

    return asyncio.run(run())


def test_the_rewrite_is_rendered_and_the_image_is_scored_against_the_original_prompt(engine, scorer):
    sample = _sample()

    (value,) = _rewards(_args(engine), [sample], scorer)

    (request,) = engine.requests
    assert request["prompt"] == _ANSWER_20
    assert (request["width"], request["height"], request["num_inference_steps"]) == (512, 256, 9)
    assert request["guidance_scale"] == 0.0
    assert scorer.calls == [([png(512, 256)], ["a cat"])]
    assert value == pytest.approx(0.5 * 0.8 / 2.0 + 1.0 + 1.0)
    parts = sample.metadata[REWARD_KEY]
    assert (parts["image_score"], parts["format"], parts["length"]) == (0.8, 1.0, 1.0)
    assert parts["t2i_prompt"] == _ANSWER_20 and parts["seed"] == request["seed"]


def test_unset_sampling_fields_are_left_to_the_model(engine):
    _rewards(_args(engine, request_defaults={"width": 512, "height": 256}), [_sample()])

    (request,) = engine.requests
    assert "num_inference_steps" not in request and "guidance_scale" not in request


def test_a_group_shares_one_seed_that_changes_with_the_draw(engine):
    group = [_sample(index=i, group_index=5) for i in range(4)]
    redraw = _sample(index=4, group_index=6)
    other_prompt = _sample(index=5, group_index=5, prompt="a dog")

    args = _args(engine)
    # One at a time: concurrent requests reach the fake engine in no fixed order.
    for sample in [*group, redraw, other_prompt]:
        _rewards(args, [sample])

    seeds = [r["seed"] for r in engine.requests]
    assert len(set(seeds[:4])) == 1
    assert len(set(seeds[3:])) == 3
    assert all(0 <= s < 2**31 for s in seeds)


def test_the_parity_flag_draws_one_seed_per_sample(engine):
    group = [_sample(index=i, group_index=5) for i in range(4)]

    _rewards(_args(engine, pe_seed_per_sample=True), group)

    assert len({r["seed"] for r in engine.requests}) == 4


def test_the_same_draw_gets_the_same_seed_in_another_process(engine):
    _rewards(_args(engine), [_sample(group_index=7)])

    # blake2b over the draw and the prompt, so the seed does not depend on PYTHONHASHSEED.
    assert engine.requests[0]["seed"] == reward.image_seed("a cat", 7)
    assert reward.image_seed("a cat", 7) == 846558865


def test_a_generator_that_keeps_failing_drops_the_sample(engine, scorer):
    engine.status = 503

    assert _rewards(_args(engine), [_sample()], scorer) == [None]
    assert len(engine.requests) == 4  # the first attempt and three retries
    assert scorer.calls == []


def test_a_request_the_generator_refuses_stops_the_run(engine):
    engine.status = 400

    with pytest.raises(NonRetryableError, match="refused the request with 400"):
        _rewards(_args(engine), [_sample()])


def test_a_scorer_that_fails_drops_the_sample(engine):
    pool = _Pool(error=RuntimeError("the worker died twice"))

    assert _rewards(_args(engine), [_sample()], pool) == [None]
    assert len(pool.calls) == 1


def test_an_unknown_generator_model_stops_the_run(engine):
    with pytest.raises(NonRetryableError, match="no router for model 'painter'"):
        _rewards(_args(engine, pe_generator_model="painter"), [_sample()])


def test_the_stop_token_must_be_stripped(engine):
    with pytest.raises(NonRetryableError, match="rollout-skip-special-tokens"):
        _rewards(_args(engine, rollout_skip_special_tokens=False), [_sample()])


def test_the_log_hook_logs_the_terms_and_writes_each_scored_sample(monkeypatch, tmp_path, engine, scorer):
    logged = []
    monkeypatch.setattr(reward.tracking, "log", lambda args, metrics, step_key: logged.append(metrics))
    sample = _sample(group_index=3)
    (sample.reward,) = _rewards(_args(engine), [sample], scorer)
    unscored = _sample(index=1, group_index=3)
    log_args = _log_args(pe_sample_log=str(tmp_path))

    assert log_rollout_data(7, log_args, [sample, unscored], {}, 60.0) is False

    (metrics,) = logged
    assert metrics["rollout/step"] == 7 and metrics["rollout/pe/image_score"] == 0.8
    assert metrics["rollout/pe/reward"] == pytest.approx(2.2)
    assert metrics["rollout/pe/unscored"] == 1.0 and metrics["rollout/pe/render_secs_p95"] >= 0.0
    assert metrics["rollout/pe/render_secs_max"] == sample.metadata[REWARD_KEY]["render_secs"]
    assert 0.0 < metrics["rollout/pe/policy_secs"] < 60.0 and metrics["rollout/pe/images_per_sec"] > 0.0
    (row,) = [json.loads(line) for line in (tmp_path / "rollout_00007.jsonl").read_text().splitlines()]
    assert row["prompt"] == "a cat" and row["group"] == 3
    assert row["completion"].startswith(ASSISTANT_PREFIX) and row["format"] == 1.0


def test_the_named_scorer_scores_the_png_against_the_original_prompt(engine):
    pool, sample = _Pool(9.5), _sample()

    (value,) = _rewards(_args(engine, pe_image_weight=0.08), [sample], pool)

    assert pool.calls == [([png(512, 256)], ["a cat"])]
    assert value == pytest.approx(0.08 * 9.5 + 1.0 + 1.0)
    assert sample.metadata[REWARD_KEY]["image_score"] == 9.5


def test_an_image_the_scorer_cannot_score_drops_the_sample(engine):
    pool = _Pool(None)

    assert _rewards(_args(engine), [_sample()], pool) == [None]


def test_a_scorer_the_run_did_not_declare_stops_the_run(engine):
    with pytest.raises(NonRetryableError, match="--pe-scorer judge names no scorer"):
        _rewards(_args(engine, pe_scorer="judge"), [_sample()])


def test_the_log_hook_reads_samples_saved_before_the_pool(monkeypatch):
    logged = []
    monkeypatch.setattr(reward.tracking, "log", lambda args, metrics, step_key: logged.append(metrics))
    sample = _sample()
    sample.metadata[REWARD_KEY] = dict(t2i=0.2, format=1.0, length=1.0, image_reward=0.8, render_secs=1, score_secs=1)
    sample.reward = 2.2

    log_rollout_data(3, _log_args(), [sample], {}, 0.0)

    assert logged[0]["rollout/pe/image_score"] == 0.8
    assert "rollout/pe/policy_secs" not in logged[0]


def test_samples_timed_in_another_rollout_log_no_split(monkeypatch, engine):
    # As --ci-inject-rollout-data-path or a fully async drain hands the hook: rendered before this rollout began.
    logged = []
    monkeypatch.setattr(reward.tracking, "log", lambda args, metrics, step_key: logged.append(metrics))
    sample = _sample()
    (sample.reward,) = _rewards(_args(engine), [sample])
    sample.metadata[REWARD_KEY]["render_start"] -= 3600.0

    log_rollout_data(3, _log_args(), [sample], {}, 60.0)

    assert "rollout/pe/policy_secs" not in logged[0] and logged[0]["rollout/pe/render_secs_max"] >= 0.0


def _log_args(**overrides) -> SimpleNamespace:
    values = dict(pe_sample_log=None, reward_key=None, wandb_always_use_train_step=False)
    return SimpleNamespace(**(values | overrides))


def _timed(render_start: float, render_secs: float, score_secs: float) -> dict:
    return dict(render_start=render_start, render_secs=render_secs, score_secs=score_secs)


def test_the_rollout_splits_into_policy_then_the_render_and_score_tails():
    parts = [_timed(110.0, 2.0, 0.5), _timed(112.0, 5.0, 1.0), _timed(111.0, 1.0, 0.2)]

    split = rollout_time_split(parts, rollout_start=100.0, rollout_time=20.0)

    assert split == {
        "rollout/pe/policy_secs": 12.0,
        "rollout/pe/render_tail_secs": 5.0,
        "rollout/pe/score_tail_secs": 1.0,
        "rollout/pe/after_score_secs": 2.0,
        "rollout/pe/render_window_secs": 7.0,
        "rollout/pe/images_per_sec": pytest.approx(3 / 7),
    }


def test_the_tails_follow_the_last_image_and_score_not_the_last_completion():
    # The last completion renders fast; an earlier one's image and score finish last.
    parts = [_timed(101.0, 9.0, 3.0), _timed(105.0, 1.0, 0.5)]

    split = rollout_time_split(parts, rollout_start=100.0, rollout_time=13.0)

    assert split["rollout/pe/policy_secs"] == 5.0
    assert split["rollout/pe/render_tail_secs"] == 5.0
    assert split["rollout/pe/score_tail_secs"] == 3.0


def test_one_sample_rendered_before_the_rollout_began_drops_the_split():
    parts = [_timed(110.0, 2.0, 0.5), _timed(99.0, 1.0, 0.2)]

    assert rollout_time_split(parts, rollout_start=100.0, rollout_time=20.0) == {}


def test_the_reward_stamps_when_each_render_started(engine):
    sample = _sample()
    before = time.time()

    _rewards(_args(engine), [sample])

    assert before <= sample.metadata[REWARD_KEY]["render_start"] <= time.time()
