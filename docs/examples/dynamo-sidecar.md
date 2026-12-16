---
title: "Dynamo sidecar GRPO comparison"
description: "Matched Qwen3-4B runs with Dynamo and cache-aware routing."
# Generated from examples/dynamo_sidecar/README.md by scripts/tools/sync_example_docs.py. Edit that README, not this file.
---
Compare Dynamo KV routing with SGLang cache-aware routing on a matched Qwen3-4B training run.

This is a preview recipe. It needs the Miles frontend and admission lifecycle changes,
and current upstream Dynamo still needs its SGLang admission bridge. GPU training and
routing parity with the updated Miles stack have not been validated.

## Setup

Prepare Qwen3-4B HF weights, the converted `Qwen3-4B_torch_dist` checkpoint and DAPO
math data using the [Qwen3 setup guide](/models/qwen/qwen3). The launcher uses four
trainer GPUs and two TP2 rollout engines on one eight-GPU node.

`dynamo.json` records the legacy integration source revisions from
`AndyDai-nv/dynamo` and `AndyDai-nv/sglang` (`sglang-miles`). They require the native
gRPC extension and controller-managed admission; ordinary release wheels are not
a substitute. These pins describe the integration builds, not a tested combination
of current upstream mains. Miles does not verify installed binaries against the pins.

Give each run a unique manifest namespace and set reachable etcd/NATS addresses.
Mount the manifest, models, data and output paths wherever the training job runs.
Keep frontend and admission listeners on a trusted private network. An engine
`--sglang-api-key` does not authenticate those listeners.

## Run

```bash
python scripts/run_qwen3_4b_dynamo.py --hardware H200 --router dynamo --output-dir /data/comparison/dynamo
python scripts/run_qwen3_4b_dynamo.py --hardware H200 --router cache_aware --output-dir /data/comparison/cache-aware
```

Run sequentially with the same initial weights, data, seed and extra arguments.
Use a fresh run ID for each comparison; rerunning an existing ID resumes its checkpoint.
Both routes use non-thinking math grading and save rollout samples for inspection.
Compare rewards and end-to-end time, measuring startup separately.

Add `--enable-mis` to **both** commands to compare with token-level MIS and rejection
sampling. Train–rollout KL and absolute log-prob difference include all original valid
tokens, including the ones MIS rejects from training, so rejection cannot hide mismatch.
Native SGLang pause/update/resume controls in-flight execution; admission controls
whether workers appear in discovery.
