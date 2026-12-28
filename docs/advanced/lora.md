---
title: LoRA Training and Serving
description: Train LoRA adapters with miles, synchronize them to SGLang, and run dense, MoE, quantized-rollout, multi-LoRA, and agentic recipes.
---

miles trains the adapter matrices in Megatron or torchtitan and serves the same live adapter
from SGLang. The base model stays frozen; at each configured weight-update
boundary, miles exports and synchronizes the updated LoRA weights. The default
boundary is once per rollout/train iteration. No merge-to-base or checkpoint
conversion is required inside the training-rollout loop.

## Training and rollout lifecycle

For a single adapter, miles exports the updated LoRA tensors at each configured
publish boundary. Colocated jobs load them through the local tensor/IPC path;
disaggregated Bridge jobs broadcast them to remote SGLang engines over NCCL.
Rollout requests then select the live named adapter with `lora_path`.

Multi-LoRA currently supports disaggregated rollout only and rejects
`--colocate` at launch. Each SGLang engine keeps the base checkpoint resident;
adapter weights reach the engines through explicit pushes: each push registers
an immutable version under its own engine-side name, so in-flight sampling
against an older version is never disturbed.

Model support is therefore a three-way contract rather than a hard-coded
allowlist:

1. Megatron-Bridge (or a model-specific provider) must build and wrap the
   training model.
2. miles must map and export the selected module names correctly.
3. SGLang must be able to allocate and apply the same adapter modules.

A model can support attention-only LoRA while still having caveats for expert,
linear-attention, or model-specific projections. Start from a validated recipe
instead of assuming that any checkpoint with familiar module names will work.

## LoRA training implementations

The first two implementations use `--train-backend megatron` and differ in how
LoRA is attached to the Megatron model and converted for serving; the third is
the torchtitan backend's. All are separate from SGLang's serving-side
`--sglang-lora-backend` choice.

| Implementation | How the adapter is built | Model coverage on current `main` | Status |
|---|---|---|---|
| **Megatron-Bridge PEFT** | `AutoBridge` builds the provider, applies Bridge LoRA before DDP, and exports HF-named adapter tensors. Select it with `--megatron-to-hf-mode bridge`. | Qwen2.5, Qwen3, GPT-OSS, Kimi K2.5, GLM-5/5.1/5.2/5.3, and Qwen3.5/3.6, subject to the evidence and module caveats below. | General production path, single LoRA and multi-LoRA. |
| **Native / raw-mode LoRA** | Under `--megatron-to-hf-mode raw`, miles builds the model with its own Megatron provider and the `miles.backends.megatron_utils.lora.native` plugin attaches adapter modules directly before DDP. | Architectures registered in `miles/backends/megatron_utils/lora/native/registry.py`: fused-QKV GQA (Llama, Qwen2/3, GLM-4), Qwen3.5/3.6 hybrids (GQA and GDN layers; the MoE's routed experts shared-outer), Qwen3-Next (GQA layers), MLA (DeepSeek-V3/V3.2, Kimi K2/K2.5, GLM-4.7-Flash, GLM-5.x), Inkling, and Kimi K3. | Single LoRA, and multi-LoRA on dense projections and lm_head (see [multi-LoRA supported models](/advanced/multi-lora#supported-models)). Unregistered models fail at startup. |
| **torchtitan LoRA** | Under `--train-backend torchtitan`, torchtitan's own `LoRATransform` adapts the Linear projections the HF targets name before the model is built and parallelized; the model's state-dict adapter names the adapters back as HF PEFT tensors. | Single-adapter LoRA on Linear projections of `--titan-model-name qwen3`, `muse_glimmer` and `muse_spark` (other torchtitan models are refused): dense attention and MLP, attention only on Muse Spark (its engine does not serve expert adapters yet), attention and routed experts on Qwen3 MoE. torchtitan fuses q/k/v and gate/up into one projection each, sharing one `lora_A`, so a target set takes all of a fused projection or none of it, and each HF projection exports a copy of the shared `lora_A` with its own rows of `lora_B`. Routed experts take the shared-outer layout (`--experts-shared-outer-loras`, required when a target reaches them): `w13` shares `lora_A` across the experts and `w2` shares `lora_B`; the export restacks the per-expert factor into one tensor per packed HF module (`experts.gate_up_proj.lora_B`, `[E, 2F, r]`) and ships the shared factor with an expert axis of 1, the same format the Megatron native path emits. Defaults to `--lora-type lora` (one `lora_A` per fused projection) and `--lora-A-init-method kaiming` (torchtitan's init); other values are refused. No dropout. Saves `{save}/iter_N/adapter` adapter dirs like single LoRA on Megatron and resumes only through `--lora-adapter-path`. | New; covered by the Qwen3-4B and Qwen3-30B-A3B E2Es below. |

<Note>
The planned maintenance direction is native-first: after the generalized native plugin
lands, new model enablement and ongoing LoRA maintenance will primarily target
the native path. Bridge remains the compatibility path for existing validated
recipes during the transition; this is not an immediate Bridge deprecation.
</Note>

### Native LoRA

Native LoRA attaches adapter modules directly to raw-mode Megatron models
instead of relying on Bridge PEFT conversion. An architecture spec declares, once,
which HF projections exist on which physical linear and how each is sharded; the
same declaration drives attachment, HF export/import, and SGLang serving targets.
The spec is selected from the checkpoint's `model_type`.

Adapters cover attention projections (GQA Q/K/V/O, MLA Q-A/Q-B/KV-A/KV-B/O), dense
MLPs, and shared experts. Routed experts carry shared-outer adapters on Inkling, Kimi K3,
Qwen3.5/3.6 MoE, GLM-5.3-Flash and DeepSeek-V4.1; selecting them requires `--experts-shared-outer-loras`. The output head (`lm_head`, the
`unembed` group) is adaptable on every family except Kimi K3, GLM-5.3-Flash and DeepSeek-V4.1; on a
tied-embedding model it gets its own adapter and the input embedding is unchanged, as with official
Tinker's unembed. A selected head needs `--vocab-size`, and is refused with `--enable-mtp-training` and, on a
tied-embedding model, with `--save-hf` or eval snapshots (a merged tied head would change the input embedding).
Inkling and Kimi K3 accept only their verified adapter layout (Kimi K3 may omit the routed-expert down
projection), so omit `--target-modules` for them.
Qwen3.5 / Qwen3.6 GDN layers adapt `linear_attn.out_proj` and the input projections as independent
`in_proj_q`/`in_proj_k`/`in_proj_v`/`in_proj_z`/`in_proj_b`/`in_proj_a` adapters. Official Tinker adapters
train `in_proj_q/k/v/z` (four distinct A's), which is what the `attn` group selects; `in_proj_b`/`in_proj_a`
are adapted only when targeted by name. SGLang stacks the components only as complete groups, so `in_proj_qkv` and
`in_proj_z` are selected together, and so are `in_proj_b` and `in_proj_a`.
Selecting a projection the spec does not implement
(for example routed experts or Qwen3-Next GDN projections) fails at startup; use
`--megatron-to-hf-mode bridge` for those. A partial fused selection (for example
only `q_proj`) trains only the selected projection; SGLang serves its fused-buffer
siblings as zero adapters. A shared expert's `up_proj` needs `gate_proj` selected too.

## Validated models and recipes

The table distinguishes CI-tested configurations from maintained recipes or
full-scale experiment evidence. It is not an exhaustive model whitelist.

| Implementation | Model family | Architecture exercised | Evidence | Notes |
|---|---|---|---|---|
| Bridge | Qwen2.5 0.5B / 3B | Dense | [0.5B CUDA and ROCm E2E](https://github.com/radixark/miles/blob/main/tests/e2e/lora/test_lora_qwen2.5_0.5B.py), [3B disaggregated recipe](https://github.com/radixark/miles/blob/main/examples/lora/run-qwen2.5-3B-megatron-lora-disaggregated.sh) | The simplest starting point; `all-linear` works. |
| torchtitan | Qwen3-30B-A3B | MoE (128 experts, top-8) | [TP=2/EP=2 disaggregated E2E](https://github.com/radixark/miles/blob/main/tests/e2e/torchtitan/test_qwen3_30B_A3B_lora.py) | Attention and routed-expert adapters in the shared-outer layout, served by sglang's fused-MoE LoRA path; adapters stream to two engines after every step. |
| torchtitan | Qwen3 4B | Dense | [TP=2 colocated E2E](https://github.com/radixark/miles/blob/main/tests/e2e/torchtitan/test_qwen3_4B_lora.py) | The megatron Qwen3-4B recipe's model, parallelism and adapter on torchtitan; the target translation refuses sets the converter cannot express before the model is built. |
| torchtitan | Muse Glimmer 30B | Dense, sliding-window + NoPE global layers | [TP=2 disaggregated E2E](https://github.com/radixark/miles/blob/main/tests/e2e/torchtitan/test_muse_glimmer_30B_lora.py) | The text decoder sized from the checkpoint's config; adapters on attention q/k/v/o and the MLP, exported through the model's RoPE row permute like the base weights. |
| torchtitan | Muse Spark Open (4-layer slice) | Compressed MoE, sliding-window + NoPE global layers | [TP=2/EP=2 disaggregated E2E](https://github.com/radixark/miles/blob/main/tests/e2e/torchtitan/test_muse_spark_last4_lora.py) | Attention and shared-outer routed-expert adapters, served merged into the base with `--lora-merge-for-rollout` (sglang has no LoRA for the compressed experts); the text decoder sized from the checkpoint's config, the omni checkpoint served as released. Disabled in CI until an image's sglang serves Muse Spark. |
| Bridge | Qwen3 4B | Dense | [Single-LoRA recipe](https://github.com/radixark/miles/blob/main/examples/lora/run-qwen3-4B-megatron-lora.sh), [AMD launcher](https://github.com/radixark/miles/blob/main/scripts/amd/run_qwen3_4b_lora.py) | The AMD launcher uses Triton attention and LoRA backends. |
| Bridge | Qwen3-30B-A3B | MoE | [Multi-LoRA gateway example](https://github.com/radixark/miles/tree/main/examples/multi_lora) | Disaggregated Tinker training and versioned sampling. |
| Bridge | GPT-OSS 20B | MoE | [Recipe](https://github.com/radixark/miles/blob/main/examples/lora/run-gpt-oss-20B-megatron-moe-lora.sh), [AMD launcher](https://github.com/radixark/miles/blob/main/scripts/amd/run_gpt_oss_20b_lora.py), [MoE LoRA E2E](https://github.com/radixark/miles/blob/main/tests/e2e/megatron/model_scripts/test_gpt_oss_20b_moe_lora_ci.py) | Uses the SGLang `triton` LoRA backend; the AMD launcher also uses Triton attention and MoE backends. |
| Bridge | Kimi K2.5 | Multimodal MoE + MLA | [16-node recipe](https://github.com/radixark/miles/blob/main/examples/lora/run-kimi-k25-megatron-lora.sh) | Demonstrates shared-outer expert LoRA and an INT4 rollout / fake-QAT setup. |
| Bridge | GLM-5 / 5.1 / 5.2 744B-A40B | MoE + MLA + DSA | [GLM-5.1 launcher](https://github.com/radixark/miles/blob/main/scripts/run_glm5_1_744b_a40b_lora.py), [GLM-5.2 launcher](https://github.com/radixark/miles/blob/main/scripts/run_glm5_2_744b_a40b_lora.py) | CI covers reduced 6-layer / 5-layer checkpoints; historical full-744B results are described below. The default targets leave `kv_b_proj` frozen: SGLang's DSA prefill cannot serve its adapter. |
| Bridge | Qwen3.5 / Qwen3.6 35B-A3B | Hybrid GDN + MoE | [Launcher](https://github.com/radixark/miles/blob/main/scripts/run_qwen3_5_35b_a3b_lora.py), [Qwen3.5 E2E](https://github.com/radixark/miles/blob/main/tests/e2e/megatron/test_qwen3_5_35b_a3b_lora_ci.py) | Uses explicit wildcard targets to exclude MTP and vision modules. |
| Native / raw | Inkling / Inkling-Small | Native multimodal MoE | [Launcher](https://github.com/radixark/miles/blob/main/scripts/run_inkling.py), [Inkling-Small 6-layer E2E](https://github.com/radixark/miles/blob/main/tests/e2e/megatron/model_scripts/test_inkling_small_6layer_lora_ci.py) | Larger profiles are launcher/experiment evidence rather than LoRA CI. |
| Native / raw | Qwen3 0.6B, Qwen3.5-35B-A3B | Dense GQA; gated-GQA + GDN hybrid MoE | [Launcher](https://github.com/radixark/miles/blob/main/examples/lora/run_qwen3_lora_native.py), [Qwen3 0.6B E2E](https://github.com/radixark/miles/blob/main/tests/e2e/megatron/model_scripts/test_qwen3_0_6b_lora_native_ci.py), [Qwen3.5 E2E](https://github.com/radixark/miles/blob/main/tests/e2e/megatron/model_scripts/test_qwen3_5_35b_a3b_lora_native_ci.py) | E2E targets attention, including the Qwen3.5 GDN projections (+ dense/shared MLP). The MoE's routed experts (`experts.gate_up_proj`, `experts.down_proj`) train shared-outer (`--experts-shared-outer-loras`). |
| Native / raw | GLM-4.7-Flash, GLM-5.2, Kimi K2.5 | MLA MoE | [Launcher](https://github.com/radixark/miles/blob/main/examples/lora/run_lora_native.py), [GLM-5.2 5-layer E2E](https://github.com/radixark/miles/blob/main/tests/e2e/megatron/model_scripts/test_glm5_2_5layer_lora_native_ci.py), [Kimi K2.5 2-layer E2E](https://github.com/radixark/miles/blob/main/tests/e2e/megatron/model_scripts/test_kimi_k25_2layer_lora_native_ci.py) | MLA attention adapters; routed experts require Bridge. |
| Native / raw | GLM-5.3-Flash | Hybrid KDA + DSA MoE + mHC | [Launcher](https://github.com/radixark/miles/blob/main/scripts/run_glm5_3_flash_lora.py), [model page](/models/glm/glm5-3-flash) | KDA, DSA (except `kv_b_proj`) and dense/shared MLP adapters; the routed experts train shared-outer with `--experts-shared-outer-loras`, and the launcher leaves them out by default. Serving needs SGLang LoRA on the KDA projections. |
| Native / raw | DeepSeek-V4.1-Flash | MoE + compressed sparse attention + mHC + engram | [Launcher](https://github.com/radixark/miles/blob/main/scripts/run_deepseek_v4_1.py) (`--train-mode lora`), [model page](/models/deepseek/deepseek-v4-1-flash) | Attention adapters, including the grouped `wo_a`, and the shared expert; the routed experts train shared-outer with `--experts-shared-outer-loras`, and the launcher leaves them out by default; the compressor, the indexer and engram stay frozen. Serving needs SGLang LoRA on the V4 attention. |

## Quick start

Append the following to a Megatron dense-model recipe:

```bash
LORA_ARGS=(
  --lora-rank 32
  --lora-alpha 32
  --lora-dropout 0.0
  --target-modules all-linear
  --megatron-to-hf-mode bridge
)
```

`--lora-rank 0` is the default and disables LoRA when no adapter path is
provided. For RL, dropout is normally set to zero. Alpha is recipe-dependent:
maintained recipes use both `alpha = rank` and `alpha = 2 * rank`.

<Warning>
This quick start is the Bridge path. Native LoRA uses `--megatron-to-hf-mode raw`
with a torch_dist base checkpoint and a registered architecture (see Native LoRA
above). FSDP does not currently implement LoRA training.
</Warning>

Omitting `--target-modules` or passing `all-linear` uses the model defaults from
`miles/utils/lora/hf_lora_targets.py`: attention + MLP, with model-specific exclusions
and output-head defaults. Multi-LoRA without explicit targets selects all three
training groups. Use `--target-modules attn,mlp,unembed` to select groups explicitly.
Ordinary LoRA also accepts specific HF targets mixed with group names, such as
`--target-modules attn,lm_head`; Tinker accepts only group names.

### Core arguments

| Flag | Default | Purpose |
|---|---:|---|
| `--lora-rank` | `0` | Adapter rank; a positive value enables LoRA. Supplying an adapter path also marks LoRA enabled, but still requires matching positive-rank configuration. |
| `--lora-alpha` | source's, else `16` | Adapter scaling factor. Defaults to the alpha `--lora-adapter-path` records, else 16; it may only repeat a recorded alpha, and a source that records none (torchtitan) needs it. |
| `--lora-dropout` | `0.0` | Dropout on the adapter path. |
| `--lora-type` | per backend | `lora` shares one `lora_A` across each fused projection; `canonical_lora` gives Q/K/V, gate/up and the Qwen3.5 / 3.6 GDN `in_proj` components their own. Native gives every projection its spec declares its own `lora_A`, so it defaults to and accepts only `canonical_lora`; `serve_tinker.py` defaults to `canonical_lora`; Bridge otherwise defaults to `lora`; torchtitan fuses q/k/v and gate/up, so it defaults to and accepts only `lora`. The gpt-oss MoE LoRA CI test trains both expert layouts with `canonical_lora`. |
| `--target-modules` | none | Uses HF model defaults when omitted. Accepts `all-linear`, `attn/mlp/unembed` groups, HF leaf names or scoped HF paths; Bridge also accepts Megatron selectors. |
| `--exclude-modules` | none | Comma-separated HF leaf names or scoped HF paths removed after selection; Bridge also accepts Megatron selectors. |
| `--lora-adapter-path` | none | Warm-start/resume path. Also provide the matching positive rank and target modules. Single LoRA (Bridge or native) reads an adapter dir (any parallel layout; with optimizer state unless `--no-load-optim`), an HF PEFT pair, including miles' older native `--save-hf` export (sglang expert names) (weights only, needs `--no-load-optim`), or miles' older per-rank shards (same parallel layout). Under `--megatron-to-hf-mode bridge` it also reads a Megatron-Bridge PEFT `iter_N/`; see below the table. torchtitan reads an adapter dir (its own or Megatron's), an HF PEFT pair (weights only, needs `--no-load-optim`), or a torchtitan DCP step dir (`step-N/`, any parallel layout). A full DCP resumes its moments and schedule only at a whole rollout of this run's optimizer steps (`rollout_batch_size * n_samples_per_prompt / global_batch_size`, one under `--use-dynamic-global-batch-size`); off that grid it needs `--no-load-optim` and starts the schedule fresh. A Megatron adapter dir resumes the schedule after its rollout under any steps per rollout, so it needs no `--no-load-optim`. A torchtitan adapter dir must come from a run with the same steps per rollout; from another, `--no-load-optim` loads its weights and iteration and starts the schedule fresh. torchtitan refuses a step dir under `--save` always, and a step dir under `--load` or `iter_*/adapter` under either without `--lora-adapter-path`, since its checkpointer would otherwise resume or start fresh silently. |
| `--lora-adapter-convert-save` | none | Single LoRA (Bridge, native or torchtitan) only: commit `--lora-adapter-path`, as loaded, to this path as an adapter dir. With `--num-rollout 0` it converts a source rollout-only cannot serve (older per-rank shards, official Tinker-named weights, torchtitan DCP step dirs). |
| `--lora-base-cpu-backup` | off | Colocated mode only: keep a CPU mirror of the frozen SGLang base and avoid re-sending base weights. This trades host RAM for faster and more reliable pause/resume. |
| `--lora-train-only` | off | Train the adapter while keeping ordinary rollout engines on the frozen base policy. |
| `--lora-merge-for-rollout` | off | torchtitan only: every weight sync sends the base with the adapter merged in, `W + (alpha / rank) * B @ A`, so ordinary rollout engines serve the trained policy without SGLang LoRA support (e.g. Muse Spark's routed experts). Verify the sync with `--check-weight-update-equal`. |
| `--experts-shared-outer-loras` | off | Use shared outer factors for grouped MoE experts. This layout is not checkpoint-compatible with per-expert LoRA. |
| `--check-lora-weight-equal` | off | Verify each synchronized adapter tensor with SHA-256. |
| `--update-weights-interval` | `1` | Publish new weights every N rollout/train iterations. This is not LoRA-specific, but it controls when the live adapter is synchronized. |

A Megatron-Bridge PEFT `iter_N/` (`torch_dist`, `LoRA` or `CanonicalLoRA` matching this run's rank, type and targets) loads under `--megatron-to-hf-mode bridge` only. On GPU, a TP2 EP2 save was validated loading under TP2 EP2 and TP1 EP4; PP > 1, virtual pipeline chunks, `--optimizer-cpu-offload` and the `torch_dist` base check below have not run on GPU. Other backends need it converted first with `--lora-adapter-convert-save` under Bridge. Its Adam state loads only into the DistributedOptimizer from a fully reshardable save (else `--no-load-optim`); its iteration, scheduler and RNG are not resumed.

Its base model must match `--hf-checkpoint`. A `checkpoint.pretrained_checkpoint` that is a `torch_dist` on this machine has its norm weights and the unquantized attention weights of each model chunk's first layer compared bitwise with the run's model. Otherwise the local HF files of the base its `run_config.yaml` records (`checkpoint.pretrained_checkpoint`, else the first set of `checkpoint.hf_source_path`, `model.hf_model_id`, `tokenizer.tokenizer_model`), from a local dir or the HF cache (nothing is downloaded), are compared by their norm and first-layer attention weights. Not detected: a LoRA merged only into MLP or expert weights, or only into layers past the first; a base fine-tuned in Megatron whose `torch_dist` is not on this machine; and, against an FP8 or MXFP4 base, anything but the norms, the only weights both sides hold unquantized.

### HF target source of truth

`miles/utils/lora/hf_lora_targets.py` owns **HF target groups and defaults** for all
backends. It derives attention, MLP, and output-head paths from the model config,
including nested text models, optional MLA projections, expert layouts, and
hybrid attention. Vision towers, routers, norms, and GDN convolutions are excluded.

| Model layout | Attention | MLP | Ordinary LoRA default |
|---|---|---|---|
| Llama, Qwen2/2.5, Qwen3, MiMo | Q/K/V/O | Dense gate/up/down | Attention + MLP |
| Qwen3 MoE | Q/K/V/O | Routed experts; dense layers when configured | Attention + MLP |
| Qwen3-Next | Q/K/V/O + GDN qkvz/ba/out | Routed + shared experts; configured dense layers | Attention + MLP |
| Qwen3.5/3.6, text and multimodal | Q/K/V/O + GDN qkv/z/b/a/out | Dense or packed routed + shared experts | Attention + MLP |
| GPT-OSS | Q/K/V/O | Packed gate_up/down experts | Attention + MLP |
| DeepSeek V2/V3, Kimi K2/K2.5, JoyAI-LLM-Flash | MLA | Dense + routed + shared experts as configured | Attention + MLP |
| DeepSeek V3.2, GLM-5/5.1/5.2 | MLA + DSA indexer | Dense + routed + shared experts as configured | Attention + MLP, excluding indexer |
| GLM-4 MoE | Q/K/V/O | Dense + routed + shared experts as configured | Attention + MLP |
| Inkling | Q/K/V/R/O | Dense + packed routed + shared expert projections | Attention + MLP + output head |

`--target-modules` accepts comma-separated `attn`, `mlp`, and `unembed` groups,
explicit HF targets, or a mix of both. Group names expand through the model's HF
definition, so `mlp` includes dense, shared, and routed expert projections, including
packed `gate_up_proj` weights. Only exact group names expand; full paths remain
literal target patterns. Duplicates are removed, then `--exclude-modules` applies.
Explicit module selections must not overlap exclusions; defaults and group
selections may still be narrowed with exclusions.

A matching pair of `gate_proj` and `up_proj` selectors also selects
`gate_up_proj` when the HF model has packed projections, with a warning.
Scoped pairs retain their path prefix; selecting only gate or only up does not
expand to the packed projection. Split selectors remain where the model has
split modules and are replaced where it has only packed modules.

Without explicit targets, ordinary LoRA uses its model defaults and multi-LoRA
selects all three groups. `all-linear` selects the ordinary model defaults and
must be used alone. Explicit lists replace the defaults.

Packed expert entries identify HF parameters rather than `nn.Linear` modules.
Inkling entries follow the native HF model namespace. Its native Megatron LoRA
implementation requires the complete fixed layout. SGLang discovers its adapter
modules with `all`, and online weight-sync config uses `all-linear`; adapter
checkpoints derive explicit names from exported tensors. Adapter factors, tensor
packing, and checkpoint names are unchanged. The pinned Transformers version does
not yet include native Inkling, so its HF structure is not covered by the native
meta-model tests. A layout entry is not a backend support claim.

Ordinary LoRA and Tinker share these HF target groups. HF targets retain their
meaning throughout training and serving. `miles/utils/hf_utils/weight_mapping.py`
uses Transformers conversion rules and a meta model's parameter names to relate
checkpoint keys to the current HF model namespace, without loading base weights.
This resolves renamed and packed parameter names. Custom models absent from
native Transformers keep their existing checkpoint namespace.

Argument validation checks fused selections against Bridge's mapping registry and
the HF model's modules; a model whose HF implementation lists no modules (remote
code) is checked only at model build, where Bridge resolves mappings against
parameters that actually exist across PP/EP ranks. Explicit Megatron selectors retain a
compatibility conversion at startup. Adapter factories receive only Megatron
targets; they do not overwrite the HF selection. Arbitrary layer/expert subsets
within a registry template are not implemented and are rejected.
For Bridge, standard LoRA requires all projections of a fused weight together, and argument validation
refuses a target set that splits one (for example `in_proj_qkv` without `in_proj_b` / `in_proj_a` on
Qwen3.5's fused GDN `in_proj`); under `--lora-type lora` the `attn` group takes that `in_proj` whole,
`in_proj_b` / `in_proj_a` included;
`canonical_lora` supports individual Q/K/V and dense gate/up selections, and
Qwen3.5 / 3.6 GDN input projections as `in_proj_q`/`in_proj_k`/`in_proj_v`/`in_proj_z`/`in_proj_b`/`in_proj_a`
adapters, each with its own `lora_A`, served to SGLang under those names; `in_proj_qkv` and `in_proj_z` are
selected together, and so are `in_proj_b` and `in_proj_a`.
Grouped-expert FC1 requires both gate and up; in canonical mode each gets its
own adapter. Qwen3-Next GDN input projections remain fused and require all of
their HF projections even in canonical mode.

Tinker uses `--target-modules attn,mlp,unembed` by default; for example,
`--target-modules attn,mlp` disables output-head training. Client SDK flags must
match the selected server groups. Tinker rejects explicit module names,
`all-linear`, and `--exclude-modules` because the SDK describes only whole groups.

For Bridge, SGLang receives the selected HF paths and normalizes them into buffer types
(for example, Q/K/V become `qkv_proj`); it does not own the selection policy.
Adapter checkpoints derive their concrete `target_modules` from exported tensor
keys rather than a separate Megatron-to-HF name table. Online adapter registration
uses the resolved HF selection for Bridge and native LoRA (Qwen3.5 / 3.6 GDN `in_proj` targets of native and Bridge `canonical_lora` are
registered as their exported components `in_proj_q/k/v/z/b/a`), and `all-linear` for
native Inkling, without an extra
tensor export.
This requires [SGLang's HF-path normalization support](https://github.com/sgl-project/sglang/pull/40242),
including GDN split names. FSDP LoRA injection remains
unsupported.

Native LoRA validates the resolved HF selection against the architecture spec
before injection and matches each adapter by its full HF path, so layer-scoped
selections work. Native Inkling uses a fixed adapter schema: defaults select that
complete schema, and partial/custom layouts are rejected. Native LoRA gives every projection its
spec declares its own `lora_A` (Q/K/V, gate/up; a module HF itself fuses and the spec keeps whole, such
as GLM-4's `gate_up_proj`, gets one), which is `--lora-type canonical_lora`; `--lora-type lora` is rejected.

### Rollout topology

| Topology | Adapter transport | Requirements |
|---|---|---|
| Colocated | Local tensor serialization / CUDA IPC | Add `--colocate`; large-model recipes generally also use `--lora-base-cpu-backup`. Pipeline parallel adapter shards are assembled before the load. |
| Disaggregated, including multi-node | NCCL broadcast to remote SGLang engines | Use `--update-weight-transfer-mode broadcast`. |

On SGLang attention DP (`--sglang-attn-dp-size N`), SGLang serves LoRA only from
pinned adapters and requires the attention DP size to equal the engine's TP size
(sgl-project/sglang#36389). miles pins the rollout adapter there and gives the engine
a second LoRA slot, which SGLang keeps for the base model. Multi-LoRA cannot run on
attention DP: pinned adapters are never evicted.

LoRA is not supported by the P2P/RDMA or disk-delta weight-transfer modes. A
hybrid job with both colocated and additional remote rollout engines also cannot
send LoRA weights to the remote engines today.

The legacy `--lora-sync-from-tensor` flag is still accepted by the parser but is
not consumed by the implementation. The topology selects the synchronization
path automatically; do not rely on this flag.

## MoE adapters

This section describes the Bridge path; native Inkling uses its fixed custom
expert layout. For grouped MoE experts, the training and serving layouts must
agree. A typical Bridge configuration is:

```bash
LORA_ARGS=(
  --lora-rank 32
  --lora-alpha 32
  --lora-dropout 0.0
  --target-modules "gate_up_proj,down_proj"
  --sglang-lora-backend triton
  --megatron-to-hf-mode bridge
)
```

The SGLang `triton` backend is required by the maintained MoE recipes; the
default backend can skip MoE layers. Per-expert adapters are the default.
`--experts-shared-outer-loras` selects the shared-outer layout, and miles enables
SGLang virtual-expert serving for expert adapters by default. Use
`--no-sglang-lora-use-virtual-experts` only when intentionally selecting the
alternative aligned-expert path.

## Supported features

- **Losses and algorithms.** LoRA wraps the actor model independently of the
  policy loss. The maintained RL recipes use critic-free estimators such as
  GRPO. The SFT loss path can use the same adapter hooks, although the repository
  does not yet have a dedicated LoRA-SFT E2E test. Shared actor/critic PPO with
  Bridge LoRA is untested: the critic is always built as a full model without
  adapters.
- **Checkpoints.** Single LoRA (Bridge or native) saves `{save}/iter_N/adapter`
  as an adapter dir: whole fp32 masters, Adam moments and step (resumable under
  any parallel layout; masters only with `--no-save-optim`), the iteration and scheduler state, and an HF PEFT
  `adapter_model.safetensors` plus `adapter_config.json` export. A failed PEFT
  export fails the save; the committed checkpoint is kept. `{save}/iter_N/adapter`
  is a symlink to the hidden dir `{save}/iter_N/.adapter.<commit_id>/`, so copy it
  with symlinks followed (e.g. `cp -rL`, `rsync -L`). Saving or loading one needs
  `--optimizer adam` with fp32 masters and moments, the distributed optimizer with
  Gloo process groups, and neither train fault tolerance (`--indep-dp` / in-memory
  checkpoints) nor `--stream-optimizer-state-to-disk`; other settings are refused at
  launch. `--save-hf` exports a
  merged model and an HF adapter; native LoRA merges each adapter into its host
  weights before the ordinary base-weight conversion, so the merged model uses the
  same converters as full-model exports. Both need the family's HF LoRA target
  layout in `miles/utils/lora/hf_lora_targets.py`.
- **Weight synchronization.** Colocated IPC and remote NCCL broadcast both ship
  adapter tensors at each configured update boundary without merging them into
  the base. `--check-lora-weight-equal` verifies them with SHA-256.
- **Model structures.** Dense attention/MLP, MLA, GDN, multimodal models, models
  containing DSA, and both per-expert and shared-outer MoE adapters have
  validated recipes or tests. DSA-indexer adapters themselves are not validated;
  see the model-specific caveats in the table above.
- **Agentic sessions.** Session-server requests carry the active single-LoRA
  name, so multi-turn trajectories are generated by the updated policy rather
  than the frozen base. See the experimental example below.

### Quantized rollout

Precision support is asymmetric: the validated FP8 configuration trains the
LoRA actor in BF16 while SGLang serves a separately quantized FP8 base
checkpoint. Adapter tensors remain unquantized and are synchronized at each
configured weight-update boundary. The GLM-5.2 launcher exposes this as its
`--fp8-rollout` option and writes an SGLang config with `update_weights: true`.
See [Low Precision RL](/advanced/low-precision) and
[INT4 QAT](/advanced/int4-qat) for the underlying precision features.

Historical GLM-5.2 validation measured:

| Configuration | Train/rollout abs diff | KL |
|---|---:|---:|
| 5-layer GLM-5.2, BF16 rollout | `0.0104` | `1.2e-4` |
| 5-layer GLM-5.2, FP8 rollout | `0.0347` | `9.8e-4` |
| Full GLM-5.2 744B, FP8 rollout, two 16-GPU engines | `0.0196` | `2.7e-3` |

These values are configuration-specific rather than universal FP8 thresholds.
The full-744B row is historical multi-node evidence and cannot be reproduced
directly by the current single-node `main` launcher; multi-node launcher work is
tracked in [PR #2033](https://github.com/radixark/miles/pull/2033).

The same work also produced the following curves from a different, longer
validation run. The exact configuration for these curves was not published, so
their plotted levels should not be mapped to any one of the final point
measurements in the table:

![GLM-5.2 LoRA FP8 rollout train-rollout log-prob difference](/assets/images/lora-glm5-2-fp8-logprob.png)

*Train/rollout log-prob difference in the longer FP8 rollout validation.*

![GLM-5.2 LoRA FP8 rollout reward](/assets/images/lora-glm5-2-fp8-reward.png)

*Raw reward in the longer FP8 rollout validation.*

Kimi K2.5 provides a separate model-specific INT4 example: SGLang serves the
INT4 checkpoint while the trainer uses BF16 fake-QAT and TIS correction. Do not
generalize these two recipes into blanket support for FP8, MXFP8, or INT4 LoRA
training on every model. In particular, multi-LoRA on MoE expert leaves rejects
FP8/FP4 experts.

## GLM-5.2 744B BF16 validation

Historical full-scale runs validated the GLM-5/5.1/5.2 Bridge LoRA path across
MoE and MLA on models containing DSA; the DSA indexer itself was excluded from
the adapter targets. The full GLM-5.2 744B run used 64 GPUs and completed more
than 50 rollout -> train -> save steps. The validation also compared expert
target selections, including a run that excluded `down_proj`.

Treat this as historical implementation and scale evidence. The reported
train/rollout log-prob gaps are configuration-specific and are not established
as a portable acceptance threshold, so the corresponding curves are not
reproduced here.

<Warning>
This historical validation is not a claim that the current `main` launcher
reproduces the 744B run on one node. The checked-in launcher is single-node; the
repository's copy-paste validation path uses a reduced checkpoint. Multi-node
full-744B launcher work is tracked in
[PR #2033](https://github.com/radixark/miles/pull/2033).
</Warning>

## Agentic RL with LoRA (experimental)

Agentic rollout has one extra correctness requirement: every turn sent through
the session server must select the newly synchronized adapter. The session
server therefore attaches `lora_path=miles_lora` to its requests; otherwise the
trainer could update LoRA while the agent continues collecting trajectories
from the frozen base policy. The current session integration selects the fixed
single-adapter name; it is not multi-LoRA slot routing, and it should not be
combined with `--lora-train-only`.

[Draft PR #2280](https://github.com/radixark/miles/pull/2280) adds the first
LoRA-specific agentic recipe: GLM-5.2 744B-A40B with synchronous GRPO on
Terminal-Bench-2-style tasks, a Harbor agent server, and Daytona sandboxes. Its
reference configuration uses:

- 4 nodes x 8 H200, TP8 / EP32 / PP1 / CP1;
- BF16 training with an FP8 rollout checkpoint;
- rank 16, alpha 32, attention/MLA-only targets;
- 64K sessions, TileLang DSA, full recompute, and disk actor offload; and
- two 16-GPU rollout engines with `--lora-base-cpu-backup`.

The author reports 30+ 64K-context GRPO rollouts with stable rewards and no
NaN/OOM, but the PR does not publish a reward value, solve rate, or learning
curve. It remains a draft and depends on an open memory-headroom companion
change ([PR #2199](https://github.com/radixark/miles/pull/2199)), so treat it as
stability evidence rather than a released benchmark.

## Multi-LoRA training

For what the service does, how it batches tenants, and the supported models, see the
[Multi-LoRA Training Service](/advanced/multi-lora) overview.

Multi-LoRA training is served through the Tinker protocol: `serve_tinker.py`
turns a miles deployment into a training service where each client drives its
own adapter slot with explicit forward_backward / optim_step operations (the
server owns no datasets or schedules). The gateway lives in `miles/tinker/`,
the slot mechanics in `miles/backends/megatron_utils/lora/`. The dataset-driven
multi-LoRA v1 backend (fully-async driver, adapter controller, per-adapter data
sources) has been removed.

Clients use the official `tinker` SDK with the gateway URL and a distinct API key
per tenant. The key identifies ownership of models, futures, and checkpoints.
Each adapter accumulates gradients until its client submits an optimizer step;
saving weights for sampling publishes an immutable adapter version.

`--experts-shared-outer-loras` also works with multi-LoRA on Bridge: routed experts share
the hidden-side factor within each adapter, while tenants remain independent.
The flag applies to the whole server and preserves the single-LoRA export format.
Its `save_state` / `load_state` checkpoints have not been verified on GPU yet.
SGLang currently rejects combining this layout with fused shared experts.

`save_state` saves adapter parameters and optimizer state, including FP32 masters.
It waits for preceding commands but neither steps nor saves pending gradients;
call it after `optim_step` to save the effect of the accumulated training work.
A save commits a new adapter directory and then points the name at it, so an
overwrite that fails keeps the previous checkpoint; one gateway holds a checkpoint
root at a time, through an `flock` that the root's filesystem must enforce across hosts (NFS
mounted `nolock` and Lustre with `localflock` do not). `load_state` adopts the checkpoint's alpha, and a checkpoint saved
under another adapter layout loads its weights only, where the conversion is exact
(factors become shared only when they are equal).
Sampler saves commit an immutable adapter directory on shared storage, without
contacting inference engines. Engines load the same frozen base at startup and
load adapter snapshots from disk on demand. A failed engine load fails sampling
without invalidating the saved snapshot or model training.

A model holds its adapter slot until its session finishes (`ServiceClient.close`,
Tinker SDK 0.36 or newer) or the session's lease expires.

Futures, model leases, and sequence deduplication are in memory and are lost on
gateway restart. Saved checkpoints retain their ownership and adapter metadata
and can be used to create a new training or sampling client.

See the [gateway example](/examples/multi-lora) for the launcher and smoke client.
