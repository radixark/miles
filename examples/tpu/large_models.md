# Larger models on TPU v7x

The Qwen3-30B-A3B run finished all 1,086 rollouts. The Qwen3.8-27B run is still going: its numbers are a snapshot from
2026-12-10 18:17 UTC at rollout 781 and will be replaced with final ones when it finishes.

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

## Results

![Training curves](large_models_curves.png)

| | Qwen3-30B-A3B | Qwen3.8-27B |
|---|---|---|
| rollouts done (of 1,086) | 1,086 | 781 |
| AIME 2024, first eval | 0.317 | 0.408 |
| AIME 2024, last eval | 0.492 | 0.742 |
| AIME 2024, best eval | 0.542 | 0.825 |
| AIME 2024, mean of last 5 evals | 0.500 | 0.742 |
| training reward, last 50 rollouts | 0.741 | 0.648 |
| mean response length (tokens) | 2,021 | 2,096 |

Both models learn: over the epoch AIME 2024 rises from 0.32 to 0.50 (mean of the last 5 evals) for Qwen3-30B-A3B, and
from 0.41 to 0.74 so far for Qwen3.8-27B.
