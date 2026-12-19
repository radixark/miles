"""Reward for prompt enhancement: render the policy's rewrite with the run's frozen diffusion model and score the image
against the user's original prompt, as `--custom-rm-path examples.experimental.prompt_enhancer.reward.prompt_enhancer_rm`.

The terms are RePrompt's (https://github.com/microsoft/DKI_LLM/tree/main/RePrompt, `train_reprompt.py`), on the
completion with the assistant prefix the prompt ends in put back in front of it, summed with weight 1 each:

- image: the score of the image rendered from the first single-line `<answer>...</answer>` (or "a photo" when there
  is none) against the original prompt, times `--pe-image-weight`: RePrompt's `0.5 * IR / 2.0` for ImageReward.
- format: 1 when the completion is `<think>` reasoning on one line, a newline and one `<answer>`, else -1.
- length: 1 when the answer has 16 to 76 words, -1 outside that, 0 with no answer.

The image comes from the model named by `--pe-generator-model` in `--sglang-config`, through its router, rendered with
that model entry's `request_defaults` (size, steps, CFG) and `request_timeout_secs`. The score comes from the scorer
`--pe-scorer` names in `--scorer-config`, which gets the PNG bytes: HPSv3 or ImageReward on a reward pool. The reward is
per sample, since Miles' eval rejects `--group-rm`; it is `None` (the group is dropped) when the engine fails or the
scorer fails on the image.
"""

import hashlib
import json
import logging
import os
import re
import time

import numpy as np

from miles.rollout.generate_utils.image_generation import (
    ImageGenerationClient,
    ImageGenerationUnavailable,
    ImageRequest,
)
from miles.rollout.rm_hub.scorers import ImageMedia
from miles.rollout.sglang_rollout import model_entry
from miles.utils.args.schema import A, Arg, BaseConfig
from miles.utils.metric_utils import compute_rollout_step
from miles.utils.retry_utils import NonRetryableError
from miles.utils.tracking_utils import tracking
from miles.utils.types import Sample

logger = logging.getLogger(__name__)

ASSISTANT_PREFIX = "Let me solve this step by step.\n<think>"
ORI_PROMPT_KEY = "ori_prompt"
REWARD_KEY = "prompt_enhancer_reward"
_FORMAT = re.compile(r"Let me solve this step by step.\n<think>.*?</think>\n<answer>.*?</answer>$")
_ANSWER = re.compile(r"<answer>(.*?)</answer>")
_RETRY_DELAY_SECS = 1.0


class PromptEnhancerRewardConfig(BaseConfig):
    pe_generator_model: A[
        str,
        Arg(help="The frozen diffusion model's name in --sglang-config; its request_defaults set the image's size."),
    ] = "generator"
    pe_seed_per_sample: A[
        bool, Arg(help="Draw the image seed per sample instead of one per group (RePrompt's own run, for parity).")
    ] = False
    pe_scorer: A[str, Arg(help="The scorer in --scorer-config that scores the image against the original prompt.")] = (
        "image_score"
    )
    pe_image_weight: A[
        float, Arg(help="Weight of the image score in the reward; RePrompt's 0.25 for ImageReward.")
    ] = 0.25


class PromptEnhancerLogConfig(BaseConfig):
    pe_sample_log: A[str | None, Arg(help="Directory for one JSONL of scored samples per rollout.")] = None


def format_reward(completion: str) -> float:
    return 1.0 if _FORMAT.match(completion) else -1.0


def length_reward(completion: str) -> float:
    match = _ANSWER.search(completion)
    if not match:
        return 0.0
    return 1.0 if 15 < len(match.group(1).split()) < 77 else -1.0


def t2i_prompt(completion: str) -> str:
    match = _ANSWER.search(completion)
    return match.group(1) if match else "a photo"


def image_seed(ori_prompt: str, draw: int | None) -> int:
    """A 31-bit seed fixed by the original prompt and one draw of it (a group, or a sample)."""
    digest = hashlib.blake2b(f"{draw}\x00{ori_prompt}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big") & 0x7FFFFFFF


async def prompt_enhancer_rm(args, sample: Sample, **kwargs) -> float | None:
    if (scorer := kwargs.get(args.pe_scorer)) is None:
        raise NonRetryableError(f"--pe-scorer {args.pe_scorer} names no scorer in --scorer-config")
    if not args.rollout_skip_special_tokens:
        raise NonRetryableError(
            "prompt_enhancer_rm scores the completion text: run with --rollout-skip-special-tokens"
        )
    completion = ASSISTANT_PREFIX + sample.response
    ori_prompt = sample.metadata[ORI_PROMPT_KEY]
    request = ImageRequest(
        prompt=t2i_prompt(completion),
        seed=image_seed(ori_prompt, sample.index if args.pe_seed_per_sample else sample.group_index),
    )
    client = ImageGenerationClient.for_model(
        model_entry(args, args.pe_generator_model), retry_initial_delay_secs=_RETRY_DELAY_SECS
    )
    # Wall clock, so the log hook can place each sample within the rollout.
    started = time.time()
    try:
        png = await client.generate_image(request)
    except ImageGenerationUnavailable as e:
        logger.warning(f"no image for sample {sample.index}: {e}")
        return None
    rendered = time.time()
    (image_score,) = await scorer.score([ImageMedia(data=png)], [ori_prompt])
    if image_score is None:
        return None
    parts = {
        "t2i": args.pe_image_weight * image_score,
        "format": format_reward(completion),
        "length": length_reward(completion),
        "image_score": image_score,
        "t2i_prompt": request.prompt,
        "seed": request.seed,
        "render_start": started,
        "render_secs": rendered - started,
        "score_secs": time.time() - rendered,
    }
    sample.metadata[REWARD_KEY] = parts
    return parts["t2i"] + parts["format"] + parts["length"]


prompt_enhancer_rm.config_class = PromptEnhancerRewardConfig


def log_rollout_data(rollout_id, args, samples: list[Sample], rollout_extra_metrics, rollout_time) -> bool:
    """`--custom-rollout-log-function-path`: reward terms, render and score latencies, the rollout's time split, and the
    scored samples."""
    scored = [s for s in samples if REWARD_KEY in s.metadata]
    if not scored:
        return False
    parts = [s.metadata[REWARD_KEY] for s in scored]
    metrics = {f"rollout/pe/{key}": float(np.mean([p[key] for p in parts])) for key in ("t2i", "format", "length")}
    # Samples saved before the pool, as debug rollout data, hold ImageReward's score under its old key.
    metrics["rollout/pe/image_score"] = float(np.mean([p.get("image_score", p.get("image_reward")) for p in parts]))
    metrics["rollout/pe/reward"] = float(np.mean([s.get_reward_value(args) for s in scored]))
    metrics["rollout/pe/completion_tokens"] = float(np.mean([s.response_length for s in scored]))
    for key in ("render_secs", "score_secs"):
        values = [p[key] for p in parts]
        metrics[f"rollout/pe/{key}_p50"] = float(np.percentile(values, 50))
        metrics[f"rollout/pe/{key}_p95"] = float(np.percentile(values, 95))
        metrics[f"rollout/pe/{key}_max"] = float(max(values))
    metrics |= rollout_time_split(parts, rollout_start=time.time() - rollout_time, rollout_time=rollout_time)
    metrics["rollout/pe/unscored"] = float(len(samples) - len(scored))
    metrics["rollout/step"] = compute_rollout_step(args, rollout_id)
    logger.info(f"prompt_enhancer {rollout_id}: {json.dumps(metrics)}")
    tracking.log(args, metrics, step_key="rollout/step")
    if args.pe_sample_log:
        os.makedirs(args.pe_sample_log, exist_ok=True)
        with open(os.path.join(args.pe_sample_log, f"rollout_{rollout_id:05d}.jsonl"), "w") as f:
            for s, p in zip(scored, parts, strict=True):
                row = {"prompt": s.metadata[ORI_PROMPT_KEY], "completion": ASSISTANT_PREFIX + s.response}
                f.write(json.dumps(row | {"group": s.group_index} | p) + "\n")
    return False


log_rollout_data.config_class = PromptEnhancerLogConfig


def rollout_time_split(parts: list[dict], *, rollout_start: float, rollout_time: float) -> dict[str, float]:
    """Split a rollout's wall time by what it waited on last, from each scored sample's render start and latencies.

    The reward stamps a sample's render start once it has the completion and has built its image request, so the
    latest render start stands in for the last scored completion: the policy phase runs from `rollout_start` to it;
    rendering and scoring add the tails after it, and whatever the rollout did after the last score (filtering,
    waiting for dropped groups' replacements) comes last; the four add up to `rollout_time`. Only scored samples count,
    and images per second are theirs over the window from the first render start to the last image. Empty unless
    every render start is at or after `rollout_start`, which the caller estimates as its own time minus
    `rollout_time`; that lower bound rejects samples rendered before it, such as replayed or injected ones, but not
    one rendered outside this rollout after it.
    """
    if not all(p.get("render_start", -1.0) >= rollout_start for p in parts):
        return {}
    render_starts = [p["render_start"] for p in parts]
    rendered = [start + p["render_secs"] for start, p in zip(render_starts, parts, strict=True)]
    scored = [end + p["score_secs"] for end, p in zip(rendered, parts, strict=True)]
    render_window = max(rendered) - min(render_starts)
    return {
        "rollout/pe/policy_secs": max(render_starts) - rollout_start,
        "rollout/pe/render_tail_secs": max(rendered) - max(render_starts),
        "rollout/pe/score_tail_secs": max(scored) - max(rendered),
        "rollout/pe/after_score_secs": rollout_start + rollout_time - max(scored),
        "rollout/pe/render_window_secs": render_window,
        "rollout/pe/images_per_sec": len(parts) / render_window if render_window > 0 else 0.0,
    }
