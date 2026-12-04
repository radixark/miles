---
title: Rollout Routing Replay (R3)
description: Capture expert routing during inference and replay it during training to stabilize RL.
---
Rollout Routing Replay (R3) records the expert routing decisions made during
inference and replays them during training, producing bit-identical expert
allocation between rollout and training.

## Why MoE RL is unstable without R3

For each token, an MoE router picks `top-k` experts. The choice depends on the
input through a soft router and a top-k operation. In production the router is a
learned `nn.Linear` with non-deterministic kernels and FP8 quantization, so tiny
numerical differences flip routes at the per-layer, per-token level.

An example without R3:

* Rollout selects experts `{2, 7}` for token 314.
* Training (with the same weights but slightly different precision and kernels)
  selects experts `{2, 8}` for token 314.
* The gradient is computed against the wrong expert. Multiplied by hundreds of
  layers, tens of thousands of tokens, and thousands of training steps, the
  policy diverges.

With R3, the trainer replays the rollout router's expert assignments verbatim,
so numerical noise no longer flips routes.

## How R3 wires up

**SGLang side.** Miles enables `enable_return_routed_experts` automatically when
`--use-rollout-routing-replay` is on. SGLang then includes `routed_experts`
in `meta_info` of each response: rows of shape `(seq_len - 1, num_layers, top_k)`,
`int32` by default. With `--sglang-routed-experts-encoding zstd`, the rows are
sorted within each row, in the narrowest of `uint8`, `int16` and `int32` that
holds the model's expert ids, and zstd-compressed behind a small self-describing
header, several times smaller on the wire. Miles decodes either format
(`miles/utils/routed_experts.py`, using SGLang's `routed_experts_codec`). Under
PD disaggregation, enable `zstd` only with a router that merges the payloads by
rows.

**Miles side.** Enable R3 with:

```bash
--use-rollout-routing-replay
```

Rollout sends `return_routed_experts=true` in each request and stores the
results in `sample.rollout_routed_experts` (`miles/utils/types.py`) in the
dtype SGLang sent. In multi-turn
rollouts, each turn after the first asks only for the rows the sample does not
hold yet (`routed_experts_start_len`), in every pause mode: earlier turns keep
the routes they were decoded with even when a retract re-prefills them. The
trainer pushes the arrays through `RoutingReplayManager`
(`miles/utils/replay_base.py`), and `replay_utils.py` plugs them into the
forward pass so recorded routes are used instead of recomputed ones. Each
token's recorded experts go back in descending order of the trainer's scores,
as its own top-k returns them, so the row order SGLang sends (sorted under
`zstd`) does not change the routing probabilities.

## Memory cost

`(num_tokens - 1) × num_layers × top_k × 4` bytes in rollout with the default
`int32` rows; with `zstd`, one byte per expert id up to 256 experts, two up to
32,768, four beyond. For a 32K-token sequence, 60 layers, and `top_k = 8`, that
is roughly 60 MB per sample of routing metadata, or 15 MB with `zstd`. The
trainer widens the rows to `int32` before padding them with `-1`.

## When R3 is not required

* The model is dense.
* The `--advantage-estimator` is `reinforce_plus_plus` and `--use-tis` already
  masks the off-policy term.

For MoE training with `--advantage-estimator grpo`, current recipes turn R3
on (for example `scripts/run_glm47_flash.py`).

## References

* R3 paper: [arXiv 2510.11370](https://arxiv.org/pdf/2510.11370).
* Routing replay: [arXiv 2507.18071](https://arxiv.org/abs/2507.18071).
