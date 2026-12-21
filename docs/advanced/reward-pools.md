---
title: Reward Pools
description: Run a GPU scorer such as HPSv3 on Ray workers inside the job, which a reward function calls as a keyword argument.
---
A scorer that needs a GPU runs on a reward pool: Ray workers on GPUs of the
run's placement group, after the rollout and eval GPUs. Pools are a YAML list
in `--reward-pool-config`:

```yaml
- name: hpsv3
  scorer_path: miles.rollout.rm_hub.image.hpsv3.HPSv3Scorer
  scorer_kwargs: {checkpoint_path: /root/models/HPSv3/HPSv3.safetensors, base_model_path: /root/models/Qwen2-VL-7B-Instruct}
  num_workers: 1
  uses_gpu: true
  batch_size: 16
  max_wait_ms: 50
```

A worker builds `scorer_path` as `Scorer(device=..., **scorer_kwargs)` and calls
its `score_batch(images, prompts)`, which returns a list or tuple of one number
or `None` per image. Anything else, a `bool` included, makes `pool.score` raise
`ValueError`.
The reward function receives each pool as a `<name>_pool` keyword argument, in
training and in eval, and calls `await pool.score(images, prompts)`. The pool
sends at most `batch_size` images per call, round robin across workers, and
restarts a worker it finds dead and resends its batch. With `max_wait_ms` above
0, single-image calls arriving together share a batch, sent when full or
`max_wait_ms` after its first image.

Pools need a run in one Ray deployment with GPUs of its own (no `--colocate`)
and class-based rollout and eval functions, which pass the pools on. A
[scorer](/advanced/reward-scorers) wraps a pool with a failure rule.

## HPSv3

`miles.rollout.rm_hub.image.hpsv3.HPSv3Scorer` is HPSv3 (a Qwen2-VL-7B image
preference model). In bf16 it gives bit-identical scores to MizzenAI's
reference implementation on 32 fixed images. It scores 17.6 images per second
on one H200 one at a time, and 22.6 in batches of 4 or more.

## Known limits

- The reward-pool deployment checks live in the pool's config module rather
  than with the other argument checks in `miles/utils/arguments.py`.
