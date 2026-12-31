---
title: "Math RL on TPU v7x"
description: "Qwen3-4B math RL on one TPU v7x host — synchronous and fully async GRPO, with curves and step-time breakdowns."
# Generated from examples/tpu/README.md by scripts/tools/sync_example_docs.py. Edit that README, not this file.
---
Qwen3-4B trained on [dapo-math-17k](https://huggingface.co/datasets/zhuzilin/dapo-math-17k) for one epoch on a single
TPU v7x 2x2x1 host, evaluated on AIME 2024. Two recipes share the same model, data and hyperparameters and differ only
in how rollouts and training overlap and in the loss:

| Recipe | Rollout and training | Loss |
|---|---|---|
| GRPO, synchronous | the engine waits while the trainer trains | GRPO (PPO clip) |
| GRPO, fully async + TIS | the engine keeps generating, at most 4 weight versions behind the trainer | GRPO with truncated importance sampling (`--use-tis`) |

## Layout

One v7x 2x2x1 host has 4 chips with 2 TensorCores each, so 8 devices. The torchtitan trainer runs as 4 FSDP ranks on
devices 0-3, and sglang-torchtpu serves rollouts with TP 4 on devices 4-7. After each training step the trainer sends its
weights to the engine over ICI (`--update-weight-transfer-mode custom --custom-weight-transfer-protocol-path tpu_weight_sync.integrations.miles.ici.UpdateWeightIci`). The launcher and environment are those of
[`scripts/tpu`](https://github.com/radixark/miles/blob/main/scripts/tpu/README.md); the image is `radixark/miles:dev-tpu`.

## Run

Set up the environment as in [`scripts/tpu/README.md`](https://github.com/radixark/miles/blob/main/scripts/tpu/README.md#environment), fetch the model and
data once, and export the same admin key in both shells:

```bash
python3 scripts/tpu/run_qwen3_4b_torchtitan.py prepare
export SGLANG_ADMIN_API_KEY=<the same random string in both shells>
```

Start the engine in its own shell, then start training a minute or two later; restart the engine for every run:

```bash
python3 scripts/tpu/run_qwen3_4b_torchtitan.py sglang
```

Then one of:

```bash
# GRPO, synchronous
python3 scripts/tpu/run_qwen3_4b_torchtitan.py train --recipe epoch

# GRPO, fully async + TIS
python3 scripts/tpu/run_qwen3_4b_torchtitan.py train --recipe epoch --fully-async \
  --extra-args "--max-weight-staleness 4 --use-tis"
```

Add `--compile-cache-dir <dir>` to keep compiled programs across runs, and `--extra-args "--save <dir> --load <dir>
--save-interval 50"` to resume after an interruption.

The `epoch` recipe runs one pass over the 17,398 prompts: 1,086 rollouts of 16 prompts with 8 samples each, a global
batch of 128 samples per step, sequence length 8,192 (up to 7,168 response tokens), temperature 1 and thinking off.
Adam runs at lr 1e-6 with no KL term. Every 10 rollouts it evaluates AIME 2024 with 4 samples per problem and reports
their mean accuracy.

## Results

![Training curves](https://raw.githubusercontent.com/radixark/miles/main/examples/tpu/qwen3_4b_curves.png)

| | GRPO, synchronous | GRPO, fully async + TIS |
|---|---|---|
| rollouts | 1,086 | 1,086 |
| AIME 2024, first eval | 0.233 | 0.200 |
| AIME 2024, last eval | 0.508 | 0.483 |
| AIME 2024, best eval | 0.533 | 0.525 |
| AIME 2024, mean of last 5 evals | 0.492 | 0.480 |
| training reward, last 50 rollouts | 0.740 | 0.749 |
| mean response length (tokens) | 3,434 | 3,691 |

Synchronous and fully async GRPO reach the same accuracy: AIME 2024 roughly doubles, from 0.20-0.23 to about 0.48-0.49.

See also [large_models.md](https://github.com/radixark/miles/blob/main/examples/tpu/large_models.md) for Qwen3-30B-A3B and Qwen3.8-27B GRPO runs, and [opd.md](https://github.com/radixark/miles/blob/main/examples/tpu/opd.md) for
on-policy distillation on one TPU v7x host.
