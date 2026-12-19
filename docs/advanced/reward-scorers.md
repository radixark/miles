---
title: Reward Scorers
description: Score images with scorers a reward function gets as keyword arguments, on a small model on scorer workers, with one failure rule.
---
A reward function can score an image against a text, such as the request it
was generated for, with a scorer from `--scorer-config`. A scorer's `backend`
is `worker`: a small model such as HPSv3 on scorer workers (a
[reward pool](/advanced/reward-pools)).

## Calling it

The reward function receives each scorer as the keyword argument its `name`
gives, in training and in eval, beside any `<name>_pool` ones:

```python
from miles.rollout.rm_hub.scorers import ImageMedia


async def reward(args, samples, *, hpsv3, **kwargs):
    image_rewards = await hpsv3.score([ImageMedia(data=png) for png in pngs], prompts)
```

`score(media, texts)` returns one `float | None` per item, in order. An
`ImageMedia` holds encoded bytes, such as a PNG. `media` and `texts` must be
lists or tuples. A medium the scorer doesn't take, a different number of media
and texts, a text that isn't a `str`, or an image that isn't non-empty `bytes`
raises `NonRetryableError` before any call, which stops the rollout. So a
scorer's failure on an item, below, is about the item itself.

## Config

`--scorer-config` is a YAML list of scorers:

```yaml
- name: hpsv3
  backend: worker
  target: hpsv3               # a pool of scorer workers in --reward-pool-config
  zero_on_failure: false
  timeout_secs: 120
```

- `name` is the reward function's keyword argument for the scorer. Names are
  unique across the list, and each must be a Python identifier that is not a
  keyword, `args`, `sample`, `samples`, `inplace_set_reward_field` or a pool's
  `<name>_pool`.
- `target` names the pool that scores; a worker scorer takes images, sent as
  bytes to the pool's `score_batch`.
- `zero_on_failure` and `timeout_secs` have no default.

Startup refuses a repeated name or one that can't be a keyword argument, an
entry without a `backend` of `worker` and a `target`, and a pool the run
doesn't have. The pool itself needs the v2 rollout and class-based rollout
functions, which pass the scorers on.

## Failure rule

A worker scorer scores the whole list in one attempt with `timeout_secs`. An
item gets 0.0 with `zero_on_failure`, else None, which drops the sample's
group, when:

- **the attempt fails**: it times out, its worker errors after the pool's own
  restarts, or its reply is malformed (not a list or tuple of one number or
  None per item, a bool, or a non-finite number). It isn't retried: the pool
  already restarts a dead worker, and a batch that timed out keeps running on
  its worker, so a retry would only add load. `timeout_secs` covers the whole
  call, including the wait behind other batches on the worker and any
  restart, so set it to cover those.
- **the scorer can't score the item**, such as an image HPSv3 can't decode.

## Limits

- Scorer workers take images only.
- A pool batch that timed out keeps running on its worker.
