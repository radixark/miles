---
title: NVIDIA GPUs
description: Get started with Miles on NVIDIA GPUs using the installation guide.
---

See the [Installation Guide](/getting-started/installation) to get started with Miles on NVIDIA GPUs.

## Rollout all-reduce on Hopper

On SM90 GPUs SGLang turns on FlashInfer all-reduce fusion for supported models
whenever an engine spans more than one GPU, and the fused kernel bypasses
SGLang's custom all-reduce. On H200 the custom all-reduce is faster for
rollout decoding, so turn the fusion off:

```bash
SGLANG_ARGS+=(
   --sglang-enforce-disable-flashinfer-allreduce-fusion
)
```

Measured on 8x H200 with colocated Megatron training (median rollout time,
rollouts 2-8):

| Model | Engine | Fusion on | Fusion off |
|---|---|---|---|
| Qwen3.8-27B (dense) | TP4 | 66.5 s | 60.0 s |
| Qwen3.6-35B-A3B (MoE) | TP8 | 105.3 s | 95.4 s |

Blackwell has not been measured; keep the default there until it is.
