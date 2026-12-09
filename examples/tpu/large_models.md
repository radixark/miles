# Larger models on TPU v7x (in progress)

These runs are still going. The numbers below are a snapshot from 2026-12-09 21:35 UTC and will be replaced with final
ones when the runs finish.

Qwen3-30B-A3B (MoE, 3B active parameters) and Qwen3.8-27B (dense) are trained on the same data, evaluation and host
layout as the Qwen3-4B runs in [README.md](README.md): one 2x2x1 host, the trainer on devices 0-3, sglang-torchtpu on
devices 4-7, weights sent over ICI after every step. Both use fully async GRPO with TIS, at most 4 weight versions
behind, for one pass over dapo-math-17k (1,086 rollouts of 16 prompts x 8 samples). Responses are capped at 4,096
tokens, not the 7,168 of the Qwen3-4B runs.

| | Qwen3-30B-A3B | Qwen3.8-27B |
|---|---|---|
| launcher | `run_qwen3_30b_a3b_torchtitan.py` | `run_qwen3_5_torchtitan.py --model-name Qwen3.8-27B` |
| engine | TP 4, EP 4 | TP 4 |
| trainer | FSDP 4, EP 4, replays the engine's expert routing | FSDP 4 |
| params and grads | fp32 on the devices, AdamW on the host | fp32 on the devices, AdamW on the host |

Both were trained with:

```bash
python3 scripts/tpu/<launcher> train --recipe epoch --fully-async \
  --extra-args "--max-weight-staleness 4 --use-tis --rollout-max-response-len 4096 --eval-max-response-len 4096"
```

The Qwen3-30B-A3B run needs two changes that are not in this PR yet: the launcher's trainer EP 4 with routing replay
(`--use-rollout-routing-replay`), and sglang-torchtpu PR 2719. Without that fix the engine hangs at warmup when it
returns routed experts for the bf16 checkpoint at TP > 1.

## Results so far

![Training curves](large_models_curves.png)

| | Qwen3-30B-A3B | Qwen3.8-27B |
|---|---|---|
| rollouts done (of 1,086) | 921 | 360 |
| AIME 2024, first eval | 0.317 | 0.408 |
| AIME 2024, last eval | 0.492 | 0.733 |
| AIME 2024, best eval | 0.542 | 0.775 |
| AIME 2024, mean of last 5 evals | 0.467 | 0.717 |
| training reward, last 50 rollouts | 0.732 | 0.635 |
| mean response length (tokens) | 2,006 | 2,068 |

Both models are learning: AIME 2024 rises from 0.32 to about 0.47 for Qwen3-30B-A3B and from 0.41 to about 0.72 for
Qwen3.8-27B.

## Performance so far

![Step time](large_models_step_time.png)

Medians over every step after the first 10:

| | Qwen3-30B-A3B | Qwen3.8-27B |
|---|---|---|
| step time (s) | 62.5 | 164.3 |
| trainer waiting for rollouts (s) | 4.4 | 5.7 |
| log-probs (s) | 7.9 | 30.3 |
| actor train (s) | 49.6 | 127.5 |
| weight sync over ICI (s) | 3.70 | 5.13 |
| actor train tokens/s, 4 devices | 5,532 | 2,205 |
| actor train TFLOPS per device | 30.0 | 86.0 |
| hours so far | 18.2 | 17.5 |
| hours left at the median step time | 2.9 | 33.1 |

- **The trainer bounds both runs**, unlike Qwen3-4B: the trainer waits only 4-6 s a step for samples, and the actor
  update takes most of the step.
- **Qwen3-30B-A3B runs at 30 TFLOPS per device**: with 3B active parameters each step does little math, and the AdamW
  update on the host dominates.
