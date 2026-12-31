# On-policy distillation on TPU v7x

On-policy distillation (OPD) on a single TPU v7x 2x2x1 host: the student generates rollouts on
[dapo-math-17k](https://huggingface.co/datasets/zhuzilin/dapo-math-17k), a frozen teacher scores each rollout's
sampled tokens (`--opd-type sglang`), and the trainer minimizes the reverse KL (`student_logp - teacher_logp`) with
zero task reward (`--opd-kl-coef 1.0`). AIME 2024 is evaluated with rule-based math grading (`miles.rollout.rm_hub.rule_based_rm`)
so the run-wide OPD reward hook does not replace math grading during evaluation.

## Layout

One v7x 2x2x1 host has 4 chips (8 TensorCores). Under `--opd`, three jobs share the host's slice:

| Job | Devices | Role |
|---|---|---|
| `train` (`torchtitan`) | 0–1 (FSDP 2) | trains the student and syncs weights to the student engine over ICI |
| `sglang` (`sglang-torchtpu`) | 2–5 (TP 4) | generates student rollouts |
| `opd-teacher` (`sglang-torchtpu`) | 6–7 (TP 2) | prefill-only teacher scoring (`SGLANG_TPU_ENABLE_PROMPT_LOGPROB=1`); receives no weight updates |

## Run

Follow the [TPU environment setup](../../scripts/tpu/README.md#environment) and download the student, teacher
and datasets once.

```bash
python3 scripts/tpu/run_qwen3_4b_torchtitan.py prepare --opd
```

Run this in both the student engine and trainer Bash shells. Enter the same randomly generated key at each prompt.

```bash
read -rs -p "SGLang admin key: " SGLANG_ADMIN_API_KEY
printf '\n'
export SGLANG_ADMIN_API_KEY
```

Start the student engine and teacher in separate shells, then start training a minute later (`create_components` waits
for the teacher's `/health` once the trainer and engines have joined the shared slice):

```bash
# shell 1: student engine on devices 2-5
python3 scripts/tpu/run_qwen3_4b_torchtitan.py sglang --opd

# shell 2: Qwen3-8B teacher on devices 6-7
python3 scripts/tpu/run_qwen3_4b_torchtitan.py opd-teacher

# shell 3: trainer on devices 0-1
python3 scripts/tpu/run_qwen3_4b_torchtitan.py train --recipe full --opd
```

For one-step asynchronous training, append `--async-train` to the trainer command.
Before a second run, [stop the previous session](../../scripts/tpu/README.md#notes) and restart both engines.
The trainer owns the slice controller, so a healthy endpoint can still belong to the previous run.

All runs below use 100 rollouts of 16 prompts x 8 samples (global batch 128), temperature 1.0, thinking off, Adam
lr `1e-6`, `--opd-kl-coef 1.0`, and AIME 2024 evaluation with 4 samples per problem (120 samples).

## Results

### Qwen3-4B ← Qwen3-8B (sync vs one-step async)

| Metric | Sync (`train.py`) | One-step async (`--async-train`) |
|---|---|---|
| Rollouts | 100 | 100 |
| Mean step time | 74.0 s | 48.9 s (-34%) |
| Mean rollout / train time | 42.1 / 17.7 s (steps 5–15) | 43.8 / 18.8 s (100-step mean) |
| Loss (reverse KL), start → end | 0.052 → 0.030 | 0.042 → 0.034 (last step 0.029) |
| Rollout vs trainer log-prob abs diff | ~0.01 | ~0.008 |
| AIME 2024 (math rm, 30 x 4) | 0.30 → 0.21–0.28 | 0.25 (step 0) / 0.25 (50) / 0.20 (100) |

With `--async-train`, training overlaps with rollout generation and step time drops by ~34% (rollout-bound at ~42–44 s).
Because Qwen3-4B is already distilled and the teacher runs with thinking off, the 4B ← 8B run validates the recipe's
numerics and throughput rather than an AIME accuracy lift.

### Qwen3-1.7B ← Qwen3-8B (larger student–teacher gap)

The commands above select a 4B student. To repeat the smaller run, change the launcher’s `MODEL.name` to
`"Qwen3-1.7B"` and `MODEL.titan_model_flavor` to `"1.7B"` in the model definition before running `prepare`,
`sglang` and `train`. Keep the 8B teacher and append `--async-train --extra-args "--eval-max-response-len 16384"`
to the trainer command. The student server defaults to an 8,192-token context shared by the prompt and
response. To allow all 16,384 new tokens, raise the student server’s `--context-length` to cover both.

Distilling a smaller student (`Qwen3-1.7B`, torchtitan flavor `1.7B`) from `Qwen3-8B` with the same one-host layout,
`--async-train`, and a requested 16,384-token eval limit (no observed truncation) shows a ~2.5x larger KL signal and
monotonic AIME improvement over 100 rollouts:

| Metric | Qwen3-1.7B ← Qwen3-8B (`--async-train`) |
|---|---|
| Mean step / rollout / train time (steps 2–100) | 40.6 / 37.6 / 9.0 s |
| Loss (reverse KL), first 10 → last 10 steps | 0.110 → 0.092 (last step 0.076) |
| Rollout vs trainer log-prob abs diff | ~0.010 |
| AIME 2024 (math rm, 30 x 4) at step 0 / 50 / 100 | 0.117 → 0.142 → 0.158 (+0.041) |
| AIME mean response length (tokens) | 2,615 → 3,679 |

Note: 120 AIME samples carry ~0.03–0.04 standard error, so the +0.041 gain over 100 steps is directional; responses
lengthen steadily toward the teacher's style while reverse KL falls from 0.110 to 0.092 (0.076 on the last step).
