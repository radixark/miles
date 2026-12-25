---
title: Ergo
description: LoRA RL recipe for Amazon Ergo, a 1.1T hybrid-attention ReLU² MoE: BF16 Megatron trainer, colocated MXFP8 SGLang rollout, 16 GB300 GPUs.
---

## 1. Model Introduction

[Ergo](https://huggingface.co/Amazon-FMR/Ergo) is the first open-weights model from Amazon Frontier Model Research: a 1.1T-parameter mixture-of-experts model with 55B active parameters.

Miles implements it as a native Megatron model (`miles_plugins/models/ergo/`). The trainer computes in BF16 with an FP32 residual stream, and the colocated SGLang engines serve the routed experts quantized to MXFP8 online.

**Key highlights:**

- **Hybrid attention**: three of every four layers use sliding-window attention (each token sees itself and the 511 tokens before it) with interleaved RoPE; every fourth layer is global causal attention without positional encoding. 64 query heads share 8 KV heads, with per-head QK RMSNorm.
- **Sandwich norms and a learned residual blend**: each block normalizes its input and output, and mixes the branch into the residual as `σ(s)·branch + √(1−σ(s)²)·h`. The residual stream, embedding and norms stay in FP32.
- **ReLU² MoE**: layer 0 is a dense ReLU² FFN; layers 1–63 route each token to 8 of 256 non-gated ReLU² experts with sigmoid scores plus a bias. Each expert's output is RMS-normalized before its routing weight applies, and a shared expert with its own output norm is added to the routed sum.
- **MXFP8 rollout on a BF16 trainer**: the engines quantize the BF16 routed experts to MXFP8 online; everything else serves in BF16 / FP32.
- **LoRA on attention, the shared expert and every routed expert**, synced to the engines as adapters only.
- **Rollout routing replay**, on by default: the trainer uses the experts the engine selected.
- **Reasoning delimiters**: Miles reads Ergo's `<ctrl1>` / `<ctrl2>` reasoning markers, so the reward grades the final answer, not the reasoning trace.

## 2. Supported Variants

| `--model-name` | Layers | HF ID |
|---|---|---|
| `Ergo` | 64 (1 dense + 63 MoE) | [Amazon-FMR/Ergo-bf16](https://huggingface.co/Amazon-FMR/Ergo-bf16) |

This Blackwell recipe trains from the BF16 checkpoint, `Amazon-FMR/Ergo-bf16`: the trainer loads its base from it, and the rollout engine quantizes the routed experts to MXFP8 online at load and after every sync. On H200 (`--hardware H200`), `scripts/run_ergo.py` defaults to MXFP4 Marlin rollout with FA3 attention and host-side colocated handoff (`--colocate-memory-peak-device cpu`), and `ErgoBridge` also decodes MXFP4 expert slabs directly from `Amazon-FMR/Ergo` (full-parameter or attention/shared-expert LoRA; served routed-expert LoRA is unsupported on H200 MXFP4 Marlin rollout—use `--no-lora-routed-experts`, `--rollout-bf16` with a BF16 checkpoint, or Blackwell).

Architecture, from `scripts/models/ergo.py`: hidden 8192, 64 attention heads with 8 query groups, `kv_channels=128`, dense FFN 32768, 256 experts at `moe_ffn_hidden_size=4096`, shared expert 8192, vocab 262144, untied embedding and output.

## 3. Environment Setup

Use the `radixark/miles:ergo` image (amd64 and arm64). It carries the SGLang, Megatron-LM and Miles commits this page needs.

Download the BF16 checkpoint to `{model_dir}/Ergo` and the datasets (DAPO-Math-17k and, for the recipe's evaluation, AIME 2024) to `--data-dir`:

```bash
cd /root/miles
python scripts/run_ergo.py prepare-download --model-name Ergo --recipe dapo-math-lora
```

The trainer loads its frozen base straight from the HF directory through the Ergo bridge (`--ref-load` is the HF path), so the full model needs no `torch_dist` conversion. Every node needs the checkpoint at the same path.

## 4. Launch

The recipe, `--recipe dapo-math-lora`, is GRPO on DAPO-Math-17k on 4 nodes × 4 GB300: 8 prompts × 8 samples per step, 4,096-token responses at temperature 1.0, rank-32 / alpha-64 LoRA, lr 1e-5, 100 steps, AIME 2024 evaluated every 10 steps.

Join the four nodes in one Ray cluster, then run on the head:

```bash
export MILES_SCRIPT_EXTERNAL_RAY=1 MASTER_ADDR=<head ip>
python scripts/run_ergo.py train \
  --model-name Ergo --recipe dapo-math-lora --lora-routed-experts \
  --hardware GB300 --num-nodes 4 --hf-checkpoint /root/models/Ergo
```

Without `--lora-routed-experts` the adapters cover attention and the shared expert only.

## 5. Recipe Configuration

### 5.1 Parallelism

| Knob | Value |
|---|---|
| Trainer tensor / pipeline / context parallel | 8 / 1 / 1, with sequence parallel |
| Trainer expert parallel | 16 (expert TP 1) |
| Rollout engine | one engine over all 16 GPUs, TP = EP = 16 |
| `max_tokens_per_gpu` | 8192 |

Pipeline and context parallelism are available through `--pipeline-parallel-size` and `--context-parallel-size`; experts then shard over every GPU of a pipeline stage, CP ranks included. Context parallelism is all-to-all (`--cp-comm-type a2a`), the only Transformer Engine mode that handles both packed sequences and a sliding window, so TP × CP must divide the 8 KV heads: CP on the full model needs TP ≤ 4. At TP8 / PP2 / EP8 the LoRA recipe trains with the same train–rollout KL and abs_diff as at PP1.

The engine's EP must equal its TP: each expert's output norm needs the expert's whole output, so an expert cannot be split across ranks. For the same reason the trainer runs `--expert-tensor-parallel-size 1`.

### 5.2 Colocation and memory

Trainer and engines share the GPUs. The launcher sets `--offload-train`, `--colocate-memory-peak-device gpu` and `--lora-base-cpu-backup`, and the recipe shards the engine's shared expert over its TP group (`--sglang-enable-shared-experts-attn-tp`). Measured on the recipe's runs:

- GPU peak 228.0 GiB per GPU with attention + shared-expert LoRA, 228.5 GiB with routed-expert LoRA.
- Host anonymous memory at most 88 GB per node with attention + shared-expert LoRA. With routed-expert LoRA it is 147–161 GB per node in steady state and reaches 249–287 GB per node briefly while a checkpoint is saved.

### 5.3 LoRA

Rank 32 / alpha 64 in the recipe. The targets, in the engine's adapter names:

```
attention:      wqkv, wo
shared expert:  shared_up_proj, shared_down_proj
routed experts: up_proj, down_proj          (--lora-routed-experts; one A and B per expert)
```

The leading dense FFN gets no adapter. Each sync sends only the adapters: the engines keep a host copy of the frozen base (`--lora-base-cpu-backup`), so releasing their memory to the trainer never re-ships the base. `--check-lora-weight-equal`, on by default for a served adapter, checks that the engine holds the adapter the trainer sent.

### 5.4 Rollout and precision

- The engines serve the routed experts as MXFP8 (`--sglang-quantization mxfp8`, DeepGEMM MoE runner) and the LM head in FP32; the trainer computes in BF16. `--rollout-bf16` serves the experts unquantized instead.
- MoE all-to-all runs as all-reduce expert parallelism (`--sglang-moe-a2a-backend none`). Ergo would otherwise pick DeepEP when EP > 1, and SGLang's Ergo LoRA is implemented for all-reduce EP only.
- `--use-rollout-routing-replay` is on by default. Without it, near-tie routing flips between engine and trainer produce isolated tokens where the two disagree completely, and the train–rollout KL grows as the adapter trains: it rose from 0.0095 to 0.0134 (10-step averages) over 100 steps without replay. Restarting from that run's final adapter, replay cuts the KL from 0.016 to 0.003 and the log-probability gap from 0.055 to 0.024.
- The engine's weight-update endpoints need an admin key; the launcher generates one per run and passes it to both sides.

### 5.5 What a healthy run looks like

From a 100-step run of the recipe with routed-expert LoRA on 16× GB300:

- `train/train_rollout_kl` 0.0016–0.0025, flat (10-step averages 0.0019–0.0022 throughout, mean 0.0021)
- `train/train_rollout_logprob_abs_diff` 0.023–0.038 (10-step average 0.026–0.031)
- `rollout/raw_reward` 10-step average rising from 0.45 to 0.68
- `rollout/truncated_ratio` 10-step average falling from 54% to 23%
- AIME 2024 (30 problems, one sample each, 4,096-token cap) from 23.3% at step 0 to 43.3% at step 99; single evaluations move by ±3–4 problems, e.g. 20.0% at step 89
- about 6 minutes per step (median 358 s), of which about 48 s is the adapter sync

With attention and shared-expert LoRA only, the step median is 269 s and the sync about 2 s.

A train–rollout gap that grows over training means the engine is not serving what the trainer computes: check that `--check-lora-weight-equal` passes and that routing replay is on.

### 5.6 Notable quirks

- Point `TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR` and `TMPDIR` at node-local disk. With them on a shared filesystem, 16 ranks compiling the same Triton kernel at once can fail with `OSError: [Errno 116] Stale file handle`.
- The launcher sets `SGLANG_NUMA_BIND_V2=0`: SGLang's NUMA binding would pin the whole host backup to one NUMA node, which cannot hold it.
- With routed-expert LoRA, every engine rank receives the whole routed adapter on each sync and keeps only its own experts, and each SGLang scheduler holds an adapter-sized 25.8 GiB pinned host buffer from the first sync on (constant across syncs). Budget host memory for it.
- LoRA serving needs all-reduce expert parallelism (`--sglang-moe-a2a-backend none`); DeepEP is not supported with adapters. Full-parameter training of the full model and a `torch_dist` conversion of it are not provided.
- The model lives in `miles_plugins/models/ergo/`, the HF ↔ Megatron names in `miles_plugins/models/ergo/weight_mapping.py` and `miles_plugins/mbridge/ergo.py`, the tokenizer and response rendering in `miles_plugins/models/ergo/tokenizer.py` and `rollout.py`.

## 6. Pairs Well With

- [LoRA](/advanced/lora)
- [Kimi-K3](/models/kimi/kimi-k3)
- [Beam 1.0](/models/reflection/beam)
