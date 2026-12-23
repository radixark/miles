---
title: GLM-5.4
description: LoRA RL for GLM-5.4 (754 B, looped MoE) on 32 H200 GPUs — FP8 or BF16 rollout in SGLang, torchtitan or Megatron trainer, adapter-only weight sync.
---
## 1. Model Introduction

GLM-5.4 (`GlmLoopForConditionalGeneration`) is a 754 B-parameter vision-language MoE that runs part of itself twice. Its 78 physical layers become 106 execution slots: 26 prelude layers, a 28-layer core that every token passes through two times, and 24 coda layers.

- **Shared core.** Both passes read the same weights. A learned gate at the end of each pass decides, per token, how much of the change to keep.
- **DeepSeek Sparse Attention.** `index_topk` is 2048. The second pass reuses the positions its layer selected in the first pass and adds a 128-token window of its own.
- **MoE.** 256 routed experts with top-8 routing plus one shared expert; the first 3 layers are dense. A token can take different experts on its two visits.
- **Context.** 1,048,576 tokens, with a RoPE base of 8,000,000.

To serve the model, see the GLM-5.4 page of the SGLang cookbook.

## 2. What Is Supported

| | Supported | Not supported |
|---|---|---|
| Training mode | LoRA, text | Full-parameter training at this size has not been run. Vision RL has not been run on this checkpoint. |
| Trainer | torchtitan (default), Megatron with Miles' own spec | |
| Parallelism | FSDP or TP, CP, EP | Pipeline parallelism. The core exists once, so both passes stay on one stage. |
| Replay | Expert routing, separately for each pass | Indexer top-k |
| Hardware | 4 nodes x 8 H200, about 2 TB of host memory each | Other GPUs have not been run |

## 3. Launch

### 3.1 Prepare

Use the GLM-5.4 image on every node, and run the commands on this page from its `/root/miles`. The recipe is not on `main`: the image carries it with the SGLang and Megatron-LM commits it was built with, and its source is the [`jiajun/glm-5.4`](https://github.com/radixark/miles/tree/jiajun/glm-5.4) branch.

```bash
docker pull radixark/miles:glm-5.4
```

Put the FP8 checkpoint at the same path on every node, then let `prepare` fetch the training and evaluation sets. H200 needs `GLM-5.4-FP8`, which has one scale per 128 x 128 block. `zai-org/GLM-5.4` itself is MXFP8, which H200 cannot serve and which `prepare` refuses to cast.

```bash
hf download zai-org/GLM-5.4-FP8 --local-dir /scratch/GLM-5.4

python scripts/run_glm_loop_754b_lora.py prepare --model-dir /scratch --train-base fp8
```

`prepare` can also make it from the BF16 release:

```bash
hf download zai-org/GLM-5.4-BF16 --local-dir /scratch/GLM-5.4-BF16-release

python scripts/run_glm_loop_754b_lora.py prepare --model-dir /scratch --train-base fp8 \
  --bf16-source /scratch/GLM-5.4-BF16-release
```

Against the FP8 checkpoint used for the results on this page, 99.96% of the quantized values are identical and the rest are one rounding step apart.

The torchtitan trainer can keep the frozen base in FP8 (`--train-base fp8`), so it needs nothing else. The Megatron trainer loads BF16. For it, run `prepare` without `--train-base fp8` once per node: it casts the checkpoint to `/scratch/GLM-5.4-bf16`, which takes 1.5 TB and about half an hour.

Start a Ray cluster that spans the four nodes, and run the commands below on its head node:

```bash
# head node
ray start --head --node-ip-address ${MASTER_ADDR} --num-gpus 8 --disable-usage-stats
# the other three nodes
ray start --address=${MASTER_ADDR}:6379 --node-ip-address ${WORKER_IP} --num-gpus 8 --disable-usage-stats
```

### 3.2 Check the setup

Three small steps with the adapter checksum on. A healthy run finishes with exit code 0 and a `train/train_rollout_logprob_abs_diff` of 0.015–0.031.

```bash
MILES_SCRIPT_EXTERNAL_RAY=1 MASTER_ADDR=<head ip> python scripts/run_glm_loop_754b_lora.py train \
  --model-dir /scratch --object-store-host <head ip> \
  --train-base fp8 --lora-routed-experts \
  --num-rollout 3 --skip-saving
```

### 3.3 Train

This is the 50-step math recipe of [section 5](#5-results). It uses [score centering](/examples/infra-features/score-centering) with clipped importance weights and a mild length penalty on correct answers.

```bash
MILES_SCRIPT_EXTERNAL_RAY=1 MASTER_ADDR=<head ip> python scripts/run_glm_loop_754b_lora.py train \
  --model-dir /scratch --object-store-host <head ip> \
  --train-base fp8 --lora-routed-experts \
  --loss-type score_centering --length-penalty-coeff 0.1 --lr 1e-4 \
  --num-rollout 50 --rollout-batch-size 16 --n-samples-per-prompt 16 --global-batch-size 256 \
  --rollout-max-response-len 4096 --eval-interval 20 \
  --save-interval 20 --output-dir /shared/runs \
  --no-check-lora-weight-equal \
  --extra-args "--no-skip-actor-forward-only --observe-training-entropy"
```

To train the same recipe on Megatron, replace `--train-base fp8 --lora-routed-experts` with `--train-backend megatron`.

- `--eval-interval 20` runs a held-out evaluation before training and every 20 steps. Keep it on: the training reward and held-out accuracy can diverge, so pick the adapter by its evaluation, not by its step.
- `--no-check-lora-weight-equal` skips the SHA-256 of every synced tensor. With routed-expert adapters the check lengthens every sync, so leave it on for a short run and turn it off for a long one.
- `--extra-args` keeps an independent scoring pass and the entropy metric. Both are diagnostics. Drop them for a faster step.
- Adapters and optimizer state go to `{output_dir}/{run_id}/checkpoints` every `--save-interval` rollouts. Put `--output-dir` on storage that every node sees.

### 3.4 Multi-turn agents

Pass `--use-session-server --tito-model glm53`. GLM-5.4 has no family of its own: it shares GLM-5.3-Flash's tokenizer, and its chat template renders the same text. The family also selects SGLang's `glm45` reasoning and `glm47` tool-call parsers. `reasoning_effort` stays fixed within a session. [Agentic rollout](/user-guide/agentic-rollout) covers the session server.

The tokenization was checked on CPU. A multi-turn run on this checkpoint has not been done.

## 4. Recipe Configuration

| Setting | torchtitan | Megatron |
|---|---|---|
| Frozen base | FP8 with `--train-base fp8`, dequantized where it is used; otherwise the BF16 cast | BF16 cast |
| Layout | FSDP over 32 GPUs, CP 2, EP 32 | TP 2 with sequence parallelism, CP 4, EP 32 |
| LoRA | rank 16, alpha 32 on attention, dense MLPs, shared experts and routed experts | the same without routed experts |
| Adapter per sync | 1,542 tensors, 15.3 GB | 1,092 tensors, 0.2 GB |
| Placement | colocated; the trainer and the engines take turns on the GPUs | same |

The attention targets are `q_a_proj`, `q_b_proj`, `kv_a_proj_with_mqa` and `o_proj`. Both passes of a core layer share one adapter. `kv_b_proj`, the indexer, the routers and the loop gates stay frozen.

Both trainers use the same rollout engines, in FP8 or BF16:

| Rollout engine | FP8 (default) | BF16 (`--engine-base bf16`) |
|---|---|---|
| Weights | FP8 checkpoint | BF16 cast |
| Engines | two of 16 GPUs | one of 32 GPUs |
| Layout | DP-attention 16, EP 16 | DP-attention 32, EP 32 |
| KV cache | BF16 | BF16 |
| Trainer's frozen base | BF16, or FP8 on torchtitan | BF16 |

Three settings are easy to lose when adapting the recipe:

- **`--sglang-kv-cache-dtype bfloat16`.** On H200 the engine otherwise chooses an FP8 KV cache for this checkpoint. Every result on this page used BF16.
- **`--engine-base bf16`** switches the rollout to the BF16 column above. It removes most of the gap between rollout and training log-probs and makes rollouts about 30% longer; see [BF16 rollout](#bf16-rollout).
- **`NCCL_PXN_DISABLE=1`** on multi-node trainers, set by the launcher. Without it the first cross-node `all_to_all` can deadlock.

## 5. Results

Two runs, one per trainer, started from the released weights and trained for 50 steps on DAPO-Math-17k with the settings of section 3.3: 16 prompts x 16 samples per step, responses up to 4,096 tokens, FP8 rollout weights. The torchtitan run used CP 1; the launcher now defaults to CP 2. A third run repeats the Megatron one with [BF16 rollout](#bf16-rollout).

| Steps | torchtitan reward | Megatron reward | torchtitan response length | Megatron response length |
|---|---|---|---|---|
| 0–9 | 0.696 | 0.685 | 2,138 | 2,141 |
| 10–19 | 0.815 | 0.801 | 1,587 | 1,679 |
| 20–29 | 0.845 | 0.821 | 1,250 | 1,408 |
| 30–39 | 0.849 | 0.818 | 912 | 1,088 |
| 40–49 | 0.836 | 0.859 | 660 | 1,175 |

Reward is `rollout/raw_reward`, the fraction of sampled training answers that are correct, averaged over ten steps. Length is the median over ten steps of the mean response length in tokens. The length penalty pushes responses to get shorter. This page reports training reward only, not a held-out result.

### Step time and memory

| Per step, median after the first | torchtitan | Megatron |
|---|---|---|
| Step time | 465 s | 542 s |
| Rollout | 265 s | 233 s |
| Training, including the scoring pass | 110 s | 226 s |
| Peak GPU memory (of 140 GiB) | 108 GiB | 91 GiB |

The two trainers adapt different modules and store the base at different precision, so this is not a speed comparison between them.

### Rollout and training agreement

| `train_rollout_logprob_abs_diff` | torchtitan | Megatron |
|---|---|---|
| Step 0 | 0.0273 | 0.0259 |
| Median, steps 0–9 | 0.0210 | 0.0213 |
| Median, steps 40–49 | 0.0292 | 0.0339 |
| Maximum | 0.0318 | 0.0390 |

Most of this gap comes from the FP8 rollout: its kernels also quantize the activations, which the trainer computes in BF16, and the effect grows as the policy trains. Routing replay stayed exact in both runs: every replayed route came from the matching pass, and the trainer's own top-8 shared no expert with the replayed one for about 0.01% of tokens.

### BF16 rollout

To serve BF16 weights, add `--engine-base bf16` to the Megatron command of section 3.3. On torchtitan also drop `--train-base fp8`, which the launcher refuses beside it. Both trainers then need the BF16 cast of section 3.1.

The BF16 run below is on Megatron and was stopped after 26 steps. The FP8 columns are the Megatron run above over the same steps.

| Steps | Reward, FP8 | Reward, BF16 | Response length, FP8 | Response length, BF16 | Log-prob difference, FP8 | Log-prob difference, BF16 |
|---|---|---|---|---|---|---|
| 0–9 | 0.685 | 0.703 | 2,141 | 2,072 | 0.0213 | 0.0095 |
| 10–19 | 0.801 | 0.790 | 1,679 | 1,683 | 0.0216 | 0.0078 |
| 20–25 | 0.865 | 0.825 | 1,365 | 1,459 | 0.0231 | 0.0066 |

| Per step, median of steps 1–25 | FP8 | BF16 |
|---|---|---|
| Step time | 563 s | 629 s |
| Rollout | 246 s | 313 s |
| Training, including the scoring pass | 227 s | 228 s |
| Peak GPU memory over the run (of 140 GiB) | 91 GiB | 99 GiB |

With BF16 the log-prob difference was 0.013 at step 0, its maximum, and at most about half of the FP8 one at every step. Part of its fall comes from the policy growing more certain. The run ends before steps 30–49, where the FP8 difference grew most. For that range there is one step with each trainer's step-40 adapter: BF16 lowers the difference from 0.031 to 0.012 on Megatron and from 0.032 to 0.014 on torchtitan.

On torchtitan, BF16 rollout has run for three training steps, with a difference of 0.009–0.014. The BF16 base leaves less than 1 GiB free on the fullest GPU, so use Megatron for long runs with BF16 rollout.

## 6. Long Sequences

Memory at 32K tokens depends on the layer shapes and was measured separately, on torchtitan with a BF16 base. With that base on the GPUs a 32K sequence does not fit at any context-parallel degree up to 4. `--optimizer-offload` keeps the frozen base on the host during training:

| Context parallel | Peak GPU memory at 32,768 tokens | Training step, one sequence per data rank |
|---|---|---|
| 1 | 105–143 GB | 182 s |
| 2 | 87–134 GB | 108 s |
| 4 | 74–92 GB | 75 s |

The launcher trains torchtitan at CP 2; set another degree with `--extra-args "--context-parallel-size 1"`. The global batch must cover every data rank (32 / CP samples). Beyond 2,048 tokens the engine and the trainer each select their own keys, because the indexer top-k is not replayed.

## 7. Megatron Backend

`scripts/models/glm5.4-754B.py` builds the model with `--spec miles_plugins.models.glm_loop.glm_loop get_glm_loop_spec`. Megatron gets one layer per execution slot. A second-pass slot owns no parameters and reruns its first-pass layer, so the core exists once and the gradients of both passes add up on it.

| Supported | Refused at startup |
|---|---|
| TP with sequence parallelism, CP, EP | `--pipeline-model-parallel-size` above 1; CP without `--allgather-cp` |
| `--recompute-granularity full`, or no recompute | |
| BF16 compute | `--fp8-format`, FP4, `--train-base fp8` |
| LoRA on attention, dense MLPs and shared experts | LoRA on routed experts |

Checked against the Hugging Face implementation on a 15-layer cut with the same architecture, feeding both sides the same routing and indexer top-k: logits differ by 0.9%, slot outputs by at most 0.9%, slot gradients by at most 1.4% and parameter gradients by at most 3.2%.

## 8. Pairs Well With

- [LoRA](/advanced/lora) — adapter-only weight sync and the adapter checkpoint format.
- [Low Precision RL](/advanced/low-precision) — FP8 rollout beside a higher-precision trainer.
- [Score Centering](/examples/infra-features/score-centering) — the loss used in section 3.3.
