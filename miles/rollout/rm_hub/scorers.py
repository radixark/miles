"""A run's reward scorers, named in ``--scorer-config``: small models such as HPSv3 on scorer workers (reward
pools), and frozen VLM judges this run serves through SGLang. A reward function gets each scorer as the keyword argument
its config names, and calls ``await scorer.score(media, texts)``.

Every scorer has the same failure rule for an item: one every attempt failed on, or one the scorer cannot score (an
image HPSv3 cannot decode, media a judge refuses), gets 0.0 or None as the scorer's ``zero_on_failure`` says. None
drops the sample's group. A judge's attempt that times out, gets a server error or a malformed answer is retried; a
worker scorer makes one attempt, since its pool already restarts a dead worker and a batch that timed out keeps running.
"""

import asyncio
import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from miles.rollout.rm_hub.vlm_judge import JudgeAttemptFailed, JudgeRefused, JudgeRubric, vlm_judge_client
from miles.utils.args.configs.scorer import RewardBackend, RewardScorerConfig
from miles.utils.function_registry import load_function
from miles.utils.retry_utils import NonRetryableError, retry

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ImageMedia:
    """An encoded image, such as a PNG."""

    data: bytes


@dataclass(frozen=True)
class ClipMedia:
    """A video clip at a path every judge engine's node mounts."""

    path: str | Path


Media = ImageMedia | ClipMedia


class _AttemptFailed(Exception):
    pass


class Scorer:
    """One configured scorer. ``score`` checks the call, splits it into attempts, retries and applies the failure rule;
    a subclass makes one ``_attempt`` with the client ``_connect`` builds on first use.

    A subclass sets the ``media`` it takes, whether one attempt ``batches`` the whole list or scores one item, and
    whether a failed attempt ``retries``.
    """

    media: tuple[type, ...]
    batches: bool
    retries: bool

    def __init__(self, config: RewardScorerConfig) -> None:
        self.config = config
        self.name = config.name
        self._client = None

    async def score(self, media: Sequence[Media], texts: Sequence[str]) -> list[float | None]:
        """One reward per item, in order: 0.0 or None for an item that failed, as ``zero_on_failure`` says.

        A call the reward function got wrong raises ``NonRetryableError``, which stops the rollout: anything it passes
        is checked here, so a scorer's refusal of an item can only be about the item itself.
        """
        self._check_call(media, texts)
        groups = [list(range(len(media)))] if self.batches else [[i] for i in range(len(media))]
        results = await asyncio.gather(
            *(self._score_group([media[i] for i in g], [texts[i] for i in g]) for g in groups if g)
        )
        return [reward for group in results for reward in group]

    def _connect(self):
        """The client attempts use, built once, at the first attempt."""
        raise NotImplementedError

    async def _attempt(self, client, media: list[Media], texts: list[str]) -> list[float | None]:
        raise NotImplementedError

    def _check_call(self, media: Sequence[Media], texts: Sequence[str]) -> None:
        # Any other error only drops the group, and the same call would drop every refill.
        for argument, value in (("media", media), ("texts", texts)):
            if not isinstance(value, list | tuple):
                raise NonRetryableError(f"{argument} is a {type(value).__name__}, not a list or tuple")
        if len(media) != len(texts):
            raise NonRetryableError(f"{len(media)} media for {len(texts)} texts")
        if wrong := sorted({type(m).__name__ for m in media if not isinstance(m, self.media)}):
            taken = [kind.__name__ for kind in self.media]
            raise NonRetryableError(f"scorer {self.name!r} takes {taken}, not {wrong}")
        for index, (item, text) in enumerate(zip(media, texts, strict=True)):
            if not isinstance(text, str):
                raise NonRetryableError(f"text {index} for scorer {self.name!r} is a {type(text).__name__}, not a str")
            if isinstance(item, ImageMedia) and not (isinstance(item.data, bytes) and item.data):
                raise NonRetryableError(
                    f"image {index} for scorer {self.name!r} is not encoded bytes: {item.data!r:.100}"
                )
            if isinstance(item, ClipMedia) and not (
                isinstance(item.path, str | Path) and Path(item.path).is_absolute()
            ):
                raise NonRetryableError(
                    f"clip {index} for scorer {self.name!r} is not an absolute path: {item.path!r}"
                )

    async def _score_group(self, media: list[Media], texts: list[str]) -> list[float | None]:
        failed = 0.0 if self.config.zero_on_failure else None
        max_attempts = self.config.max_retries + 1 if self.retries else 1
        try:
            rewards = await retry(
                lambda _attempt: self._checked_attempt(media, texts),
                initial_delay=self.config.retry_initial_delay_secs,
                max_attempts=max_attempts,
            )
        except _AttemptFailed as e:
            logger.warning(f"scorer {self.name!r}: {max_attempts} attempt{'s' * (max_attempts > 1)} failed, last: {e}")
            return [failed] * len(media)
        if unscored := rewards.count(None):
            logger.warning(f"scorer {self.name!r} could not score {unscored} of {len(media)} items")
        return [failed if reward is None else reward for reward in rewards]

    async def _checked_attempt(self, media: list[Media], texts: list[str]) -> list[float | None]:
        if self._client is None:
            # The routers are known once the rollout runs, not when its functions are built.
            self._client = self._connect()
        rewards = await self._attempt(self._client, media, texts)
        if len(rewards) != len(media) or not all(
            r is None or (isinstance(r, float) and math.isfinite(r)) for r in rewards
        ):
            raise _AttemptFailed(f"malformed result for {len(media)} items: {rewards!r:.2000}")
        return rewards


class WorkerScorer(Scorer):
    """Scorer workers (a reward pool): one attempt scores the whole list in the pool's batches; it takes images, as
    bytes."""

    media = (ImageMedia,)
    batches = True
    retries = False

    def __init__(self, config: RewardScorerConfig, *, pool) -> None:
        super().__init__(config)
        self._pool = pool

    def _connect(self):
        return self._pool

    async def _attempt(self, client, media: list[ImageMedia], texts: list[str]) -> list[float | None]:
        timeout_secs = self.config.timeout_secs
        try:
            return await asyncio.wait_for(client.score([m.data for m in media], texts), timeout_secs)
        except (TimeoutError, asyncio.TimeoutError) as e:
            raise _AttemptFailed(f"no answer within {timeout_secs}s") from e
        except Exception as e:
            # A worker's error, a dead worker after the pool's own restarts, or a result of the wrong length.
            raise _AttemptFailed(repr(e)) from e


class SGLangScorer(Scorer):
    """A frozen VLM judge the run serves through SGLang: one attempt is one chat request for one item, with the rubric
    for its medium."""

    batches = False
    retries = True

    def __init__(self, config: RewardScorerConfig, *, args) -> None:
        super().__init__(config)
        kinds = {"image": ImageMedia, "clip": ClipMedia}
        self._rubrics: Mapping[type, JudgeRubric] = {
            kinds[medium]: load_function(path) for medium, path in config.rubric_paths.items()
        }
        self.media = tuple(self._rubrics)
        self._args = args

    def _connect(self):
        return vlm_judge_client(
            self._args,
            self.config.target,
            timeout_secs=self.config.timeout_secs,
            max_concurrency=self.config.max_concurrency,
        )

    async def _attempt(self, client, media: list[Media], texts: list[str]) -> list[float | None]:
        (item,), (text,) = media, texts
        model = self.config.target
        try:
            # By medium, as _check_call validates it, so a subclass of ImageMedia or ClipMedia gets its rubric.
            if isinstance(item, ImageMedia):
                rubric = self._rubrics[ImageMedia]
                verdict = await client.score_image(image=item.data, text=text, rubric=rubric)
            else:
                rubric = self._rubrics[ClipMedia]
                verdict = await client.score_clip(video_path=item.path, text=text, rubric=rubric)
        except JudgeAttemptFailed as e:
            raise _AttemptFailed(str(e)) from e
        except JudgeRefused as e:
            logger.warning(f"judge {model!r} refused an item: {e}")
            return [None]
        except NonRetryableError:
            raise
        except Exception as e:
            # The client types every failure of the judge itself, so this is bad input or a bug: a retry can't fix it.
            raise NonRetryableError(f"could not call judge {model!r}: {e!r}") from e
        return [verdict.reward]


def build_scorers(args, *, pools: Mapping[str, object]) -> dict[str, Scorer]:
    """Each scorer in ``--scorer-config``, by name, on the run's reward pools and routers."""
    return {
        config.name: (
            WorkerScorer(config, pool=pools[config.target])
            if config.backend == RewardBackend.WORKER
            else SGLangScorer(config, args=args)
        )
        for config in args.scorers
    }
