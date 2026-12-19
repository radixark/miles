---
title: Reward Scorers on Scorer Workers and VLM Judges
description: Score images and clips with scorers a reward function gets as keyword arguments, on a small model on scorer workers or on a frozen VLM judge the run serves through SGLang, with one failure rule for both.
---
A reward function can score an image or a video clip against a text, such as
the request it was generated for, with a scorer from
`--scorer-config`. A scorer's `backend` is either `worker`, a small
model such as HPSv3 on scorer workers (a
[reward pool](/advanced/reward-pools)), or `sglang`, a
frozen VLM judge served as one more model in `--sglang-config`. Both follow the
same failure rule.

## Calling it

The reward function receives each scorer as the keyword argument its `name`
gives, in training and in eval, beside any `<name>_pool` ones:

```python
from miles.rollout.rm_hub.scorers import ClipMedia, ImageMedia


async def reward(args, samples, *, hpsv3, judge, **kwargs):
    images = [ImageMedia(data=png) for png in pngs]
    image_rewards = await hpsv3.score(images, prompts)
    clip_rewards = await judge.score([ClipMedia(path=p) for p in clips], prompts)
```

`score(media, texts)` returns one `float | None` per item, in order. An
`ImageMedia` holds encoded bytes, such as a PNG. A `ClipMedia` holds a path in
a directory every judge engine's node mounts. `media` and `texts` must be lists
or tuples. A medium the scorer doesn't take, a different number of media and texts, a
text that isn't a `str`, an image that isn't non-empty `bytes`, or a clip path
that isn't absolute raises `NonRetryableError` before any call, which stops the
rollout. So a scorer's refusal of an item, below, is about the item itself.

## Config

`--scorer-config` is a YAML list of scorers:

```yaml
- name: hpsv3
  backend: worker
  target: hpsv3               # a pool of scorer workers in --reward-pool-config
  zero_on_failure: false
  timeout_secs: 120
- name: judge
  backend: sglang
  target: judge               # a text model with role: reward in --sglang-config
  image_rubric_path: my_recipe.rubrics.IMAGE_RUBRIC
  clip_rubric_path: my_recipe.rubrics.CLIP_RUBRIC
  zero_on_failure: false
  timeout_secs: 300
  max_concurrency: 32
```

- `name` is the reward function's keyword argument for the scorer. Names are
  unique across the list, and each must be a Python identifier that is not a
  keyword, `args`, `sample`, `samples`, `inplace_set_reward_field` or a pool's
  `<name>_pool`.
- `target` names what scores: a pool for `worker`, a model for `sglang`.
- A worker scorer takes images, sent as bytes to the pool's `score_batch`.
- An sglang scorer, a judge, names a later model with `update_weights: false` and
  `role: reward`. It takes the media it has a rubric for: a `JudgeRubric` at
  `image_rubric_path` or `clip_rubric_path`, which sets the instructions, the
  numbers the answer must hold and their weights. The reward is their weighted
  sum. `max_concurrency` caps the requests in flight from one rollout's scorer.
  An eval on its own engines (`--eval-num-gpus`) builds its own scorers, so an
  eval that overlaps training can add as many again.
- `zero_on_failure` and `timeout_secs` have no default. A judge's
  `max_retries` is 3 and `retry_initial_delay_secs` 1.0 unless set; a worker
  scorer sets neither, since its workers make one attempt.

Startup refuses a repeated name or one that can't be a keyword argument, an entry without a `backend` of `worker` or
`sglang` and a `target`, a pool or model the run doesn't have, a judge model that isn't a
frozen text model with `role: reward`, a missing or wrong rubric, and a run whose rollout
functions don't pass the scorers on: the v1 rollout, or plain rollout
functions.

## Failure rule

Each attempt has `timeout_secs`. A worker scorer scores the whole list in one attempt,
and a judge each item in its own. An item gets 0.0 with `zero_on_failure`,
else None, which drops the sample's group, when:

- **a judge's attempts all fail.** An attempt fails when it times out, loses
  its connection, gets a 5xx, a 408 or a 429, or gets a malformed answer (one
  the rubric rejects, or one cut off). A failed attempt is retried up to
  `max_retries` times.
- **a judge refuses the item** with any other 4xx, such as for a clip it
  can't decode or media past its context. That answer would repeat, so it
  isn't retried; the refusal is logged with the judge's answer.
- **a worker scorer's attempt fails**: it times out, its worker errors after the
  pool's own restarts, or its reply is malformed (not a list or tuple of one
  number or None per item, a bool, or a non-finite number). It isn't retried:
  the pool already restarts a dead worker, and a batch that timed out keeps
  running on its worker, so a retry would only add load. `timeout_secs`
  covers the whole call, including the wait behind other batches on the
  worker and any restart, so set it to cover those.
- **the scorer can't score the item**, such as an image HPSv3 can't decode.

Any other error calling the judge that isn't the judge's own, or a judge
answer that is neither 200 nor a 4xx or 5xx, raises `NonRetryableError` and
stops the rollout.

## Limits

- Scorer workers take images only, so there's no small video scorer yet.
- `score` returns rewards only, not a judge's per-field scores or its answer.
- A pool batch that timed out keeps running on its worker.
- A judge setting the engine refuses, such as a bad sampling value in the
  rubric, fails every item the same way as a clip it can't read: every group
  is dropped, and only the logged refusals show why.
