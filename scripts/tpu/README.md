# miles on TPU

GRPO training on one TPU v7x 2x2x1 host (4 chips, 2 TensorCores each, so 8 devices): the torchtitan trainer runs
as 4 ranks on devices 0-3 (chips 0-1), and sglang-torchtpu serves rollouts on devices 4-7 (chips 2-3) as an external
engine. The two jobs share the host's slice, so weights move from trainer to engine device to device over ICI
(`--update-weight-transfer-mode ici`).

## Environment

The engine and the trainer share one Python environment. `docker/Dockerfile.tpu` builds it on sglang-torchtpu's
release image with the torch that `docker/Dockerfile` uses (the torchtitan backend needs torch >= 2.14); CI publishes
it as `radixark/miles:dev-tpu` (see [Image](../../docs/hardware-platforms/google-tpus.md#image)). To set it up by
hand, on that image:

```bash
# the CUDA image's torch (CPU wheel; the image's torch_tpu ships glue for torch 2.11-2.15)
pip install torch==2.14.1 torchvision==0.29.1 --extra-index-url https://download.pytorch.org/whl/cpu

# torchtitan at the commit miles pins, with miles' torch_tpu patch (torch.tpu device calls)
git clone https://github.com/pytorch/torchtitan.git && cd torchtitan
git checkout $(sed -n 's/^ARG TORCHTITAN_COMMIT=//p' /path/to/miles/docker/Dockerfile)
patch --fuzz=0 -p1 < /path/to/miles/docker/tpu_patch/torchtitan_torch_tpu.patch
pip install -e . && cd ..

# miles itself (its transformers pin replaces the image's)
pip install -e /path/to/miles

# miles' router build (the sglang_router wheel of the radixark/miles-wheels release docker/Dockerfile.tpu
# names): the PyPI sglang-router drops return_routed_experts, which routing replay needs
pip install --no-deps --force-reinstall /path/to/sglang_router-*.whl
```

Weight sync over ICI needs a torch_tpu build with job-local worlds (`TORCH_TPU_JOB_DEVICE_IDS`), so each job compiles
and runs its collectives over its own devices: google-pytorch/torch_tpu#6110, which `docker/Dockerfile.tpu` installs
as the `TORCH_TPU_WHEELS_TAG` wheel. sglang-torchtpu's shared-slice receiver (sgl-project/sglang-torchtpu#1884) is in
the pinned sglang-torchtpu. The recipe was tested with libtpu 0.0.50; 0.0.49 was reported to halt the SparseCore when
two jobs share the slice.

The first step of a run compiles the trainer's programs, about 20-30 minutes. The trainer's ranks share each compiled
program, and `--compile-cache-dir <dir>` keeps them across runs, so a rerun with the same model and settings starts
its first step in seconds. An engine on the direct tracer (every launcher's but GLM's) keeps its warmup programs there
too, under `<dir>/engine` (sglang-torchtpu's lowered-graph store), so a rerun's engine skips tracing and compiling
them. Use a fresh directory for each torch_tpu build: the trainer's cache key covers the graph, shapes, compiler
options, libtpu and kernel bodies, but not torch_tpu's own lowering code. The launcher also passes
`--compile-warmup` (`--no-compile-warmup` turns it off): the trainer compiles its passes on a synthetic batch at the
end of its init, while the engine starts, so a cold run's first step no longer waits for them. Every packed microbatch
is padded to `--seq-length`, so each pass compiles one program: packed microbatches are nearly full, and smaller
shapes would save little compute for a compile each. With the launcher's settings (Qwen3-4B, sequence length 8192,
the smoke recipe) a cold run's step 0 ended 34:40 after launch instead of 40:48, and the step itself took 16 s
instead of 31 min; that warmup compiled four power-of-two lengths (1024 to 8192) in 32 min of the trainer's init.

`--max-running-requests N` caps the requests each sglang server decodes at once (and sizes its torch.compile
batch bucket), as on `run_multislice_tpu_sync.py`. Left unset, it is the samples of one rollout step (`--rollout-batch-size` x `--n-samples-per-prompt`:
128 for `bench` and `full`, 32 for `smoke` and `two_step`, after any override of either flag in `--extra-args`), so a
step's samples decode as one wave. The cap is set by the `sglang` command, which derives it from its own `--recipe`
and `--extra-args`: give the `sglang` and `train` commands the same `--recipe` and `--extra-args` (the `sglang`
command reads only the two batch flags from `--extra-args`), and pass `--max-running-requests` to the `sglang`
command. Both commands print the number they derive (`sglang: engine running-request cap ...`, `train: ... samples
per rollout step`); a cap below the train side's count splits each step into sequential waves that each wait for
their longest sample. On the multi-host Qwen3.5-35B-A3B GRPO launcher this one descends from (not in this repo; 64
v7x chips, 4 x TP16 engines, 512 requests per engine per step), raising the cap from 256 to 512 took the step from
30.8 s to 23.8 s (two seeds; GSM8K unchanged); this launcher's `bench` and `full` commands keep the 128 they had. A
larger bucket costs a one-time compile in the first steps. miles itself sends at most `--sglang-server-concurrency`
(512) requests to an engine at once, so a cap above 512 also needs that flag raised through `--extra-args`.

## Run

One launcher per model family, each with the same `prepare`, `sglang` and `train` commands. Run all
`scripts/tpu/run_*.py` launchers from the repo root with `PYTHONPATH=.` so Python resolves
`scripts.tpu` (matching `.github/tpu-ci/smoke.sh`; an editable install of `miles` only puts the
`miles` package on `sys.path`):

| Launcher | Model | Trainer |
|---|---|---|
| `run_qwen3_4b_torchtitan.py` | Qwen3-4B | Adam on the device |
| `run_qwen3_30b_a3b_torchtitan.py` | Qwen3-30B-A3B | params and grads on the device, Adam on the host (`--optimizer-cpu-offload --titan-params-on-device`), ~120 GB of host RAM per trainer process |
| `run_glm4_7_flash_4layer_torchtitan.py` | GLM-4.7-Flash cut to its first 4 layers (`tools/prune_hf_layers.py`) | Adam on the device |
| `run_qwen3_5_torchtitan.py --model-name Qwen3.5-4B` (or `Qwen3.5-2B`) | Qwen3.5-4B / Qwen3.5-2B | Adam on the device |
| `run_qwen3_5_torchtitan.py --model-name Qwen3.5-27B` or `Qwen3.8-27B` | Qwen3.5-27B / Qwen3.8-27B | params, grads and Adam on the host (`--optimizer-cpu-offload`), ~110 GB of host RAM per trainer process; Qwen3.8-27B keeps params and grads on the device (`--titan-params-on-device`, ~95 of 103 GB HBM) |
| `run_qwen3_5_torchtitan.py --model-name Qwen3.6-35B-A3B` | Qwen3.6-35B-A3B | params, grads and Adam on the host (`--optimizer-cpu-offload`); sglang serves EP 4; the trainer replays the engine's expert routing (`--use-rollout-routing-replay`) |
| `run_pruned_torchtitan.py --model-name <name>` | [Pinned text policies](pruned_checkpoints.json) | Selected decoder layers, CPU-offloaded Adam, one checkpoint for training and rollout |

The pruned launcher uses `--recipe two_step` for a PR and `--recipe smoke` for three rollouts. Pass the same
`--model-name` to `prepare`, `sglang` and `train`. The [workflow](../../.github/workflows/pr-test-tpu.yml)
lists the cases enabled for CI. Each step samples from SGLang and trains with GRPO. ICI sends the updated
weights before the next rollout. Deterministic random rewards exercise the optimizer without measuring task quality.

For an expanded fixture, place the prepared BF16 checkpoint under `--model-dir` and pass its directory name
as `--prepared-checkpoint` on all three commands. This skips downloading and converting the model. The directory
must include the tokenizer, indexed weights, and a config with zero-based `miles_source_layer_ids` and compact
layer metadata. Use identical contents on both hosts. The default CI snapshots below stay pinned.

Expanded selections include the first 6 or 8 layers for DeepSeek V4 and GLM, 4 or 8 for Qwen4, and 6 or 12 for
Gemma 4. For Kimi, choose `0,1,2,3,12` or `0,1,2,3,7,11,12,15`. Source layer 12 starts a new residual block at
compact position 4 or 6. Kimi's attention lists use one-based positions.

| Selected policy | Original decoder layers, zero-based | Coverage |
|---|---|---|
| Qwen3.5 MoE | 0, 1, 2, 3 | Gated delta and full attention |
| DeepSeek V3.1 and R1 | 0, 1, 2, 3 | Dense and routed MLPs with MLA |
| DeepSeek V4 Flash | 0, 2, 3, 4 | Window, 4× and 128× compression, both routers, four residual streams |
| GLM 5.3 Flash | 0, 3, 4 | KDA with dense and routed MLPs, indexed MLA, four residual streams |
| Kimi K3 | 0, 1, 3, 12 | KDA, MLA, dense and routed MLPs, original attention residual boundary |
| Gemma 4 31B and 26B A4B | 0, 5 | Sliding and global attention, tied embeddings, dense and MoE variants |
| Qwen4 35B A3B | 0, 1, 3 | GDN with and without PLE, indexed attention, four residual streams |

The new text policies cap each packed microbatch at 3,072 tokens. Qwen4 uses 2,048 tokens because SGLang
serves QSA densely within that budget. Its frozen n-gram table stays on the host. Each input retrieves its own
rows and trains the PLE projections and convolution. Kimi keeps the first 128 of 896 routed experts per MoE layer
and the matching gate and bias rows to fit host Adam on one v7x host. The top-16 rule, two shared experts and
per-expert widths are unchanged. This changes routing decisions. The original pinned checkpoint stays intact.
Kimi reads live KDA parameters and disables kernels that cache copies of trainable weights.

TPU MoE recipes replay SGLang’s expert IDs in TitanTrainer. This keeps rounding near the top-k cutoff
from switching experts between rollout and training. The trainer computes its own weights and gradients.
Dense policies skip expert capture. True on-policy already shares the engine’s routing decisions.
Use the [TPU image](../../docker/Dockerfile.tpu) with its
[weight update patch](../../docker/tpu_patch/sglang_live_weights.patch) for these tests.

### Inkling2 Small

The local `Inkling2-8layer-64e-bf16` checkpoint uses the same `model.llm` weights as the Megatron
text recipe. Layers 0–4 and 6–7 use sliding attention, layer 5 uses full attention and layer 6
starts the next attention residual block. All text parameters train except the selection bias.
Use the patched TPU image on both sides. This path requires BF16 experts and omits vision and MTP.

To build the slice from a local copy of the [public checkpoint](https://huggingface.co/thinkingmachines/Inkling-2-Small/tree/885d78bfca61a7e9a498e33cfa7ad35850533b8c),
run the following command once on a CPU host with room for the 37.9 GB output and working memory.
The converter decodes each selected NVFP4 expert to BF16. It keeps the selection bias and residual
queries in FP32 and copies the tokenizer files.

```bash
python -m scripts.tpu.prepare_inkling2_bf16 /root/models/Inkling-2-Small /root/models/Inkling2-8layer-64e-bf16
```

For a short model test, generate a narrow checkpoint in a fresh directory before launching
the engine. It keeps all eight layers and 64 experts. The helper downloads only the configuration and
tokenizer. Pass `--tokenizer-dir` for offline use. Random weights exercise the pipeline only.
To use the real BF16 slice, skip generation and omit `--prepared-checkpoint`.

```bash
python -m tests.manual.tpu.prepare_inkling2 /root/models/decoder-fixture
# Use the same options and SGLANG_ADMIN_API_KEY in both shells.
opts="--model-name Inkling2-8layer-64e-bf16 --prepared-checkpoint decoder-fixture --recipe two_step"
python -m scripts.tpu.run_pruned_torchtitan prepare $opts
python -m scripts.tpu.run_pruned_torchtitan sglang $opts
# In a second shell, set opts as above and start training.
python -m scripts.tpu.run_pruned_torchtitan train $opts
```

The launcher uses a 2,048-token context and deterministic synthetic rewards. The trainer
shards the expert banks with FSDP and sends each rollout rank its local interleaved gate/up
and down weights over ICI. Keep rollout routing replay enabled.

### Full text decoders in TitanTrainer

For a full checkpoint, use `train.py --train-backend torchtitan` with the model arguments below and a local
`--hf-checkpoint`. These entries read the original text decoder or use the native TorchTitan flavor.
The pruned CI launcher separately validates original layer IDs and delegates to the same implementations.

| Text decoder | `--titan-model-name` | `--titan-model-flavor` |
|---|---|---|
| Gemma 4 dense | `gemma4` | `gemma-4-31B-it` |
| Gemma 4 MoE | `gemma4` | `gemma-4-26B-A4B-it` |
| Qwen4 | `qwen4` | `Qwen4-35B-A3B` |
| DeepSeek V4 Flash | `deepseek_v4_flash` | `DeepSeek-V4-Flash` |
| GLM 5.3 Flash | `glm5_next` | `GLM-5.3-Flash` |
| Kimi K3 | `kimi_k3` | `Kimi-K3` |

Use BF16 text weights, converting quantized checkpoints before training. Gemma 4 and Qwen4 use FSDP data
parallelism only. Keep Qwen4's frozen n-gram shards and their index on every training host. The Kimi K3
entry uses the native expert count. The table describes model construction and weight mapping. Size the
training and rollout jobs separately for a full checkpoint. The smoke recipes below use reduced models.

For DeepSeek V4 Flash, set `--seq-length 4096` or less. The pinned TorchTitan flavor limits the sequence
to 4,096 tokens. Keep the combined prompt and response budget within that limit.

### Pruned policies on two hosts

Use two v7x hosts in the same 2x2x2 slice with the patched image from `docker/Dockerfile.tpu`.
Host 0 runs the trainer and its local Ray cluster with `MILES_RAY_NODE_RANK=0`. Host 1 runs the external SGLang engine.
Use the same admin key in both environments. Keep the slice ports private and reachable between hosts.
Each host uses local devices 0–7. The slice assigns ranks 0–7 to training and 8–15 to rollout.

Set `TRAINER_IP` and `ENGINE_IP` to the hosts' distinct IPv4 addresses in both shells. Put identical
prepared checkpoints on both hosts. For example, set up the same command on each host with

```bash
launcher=(python scripts/tpu/run_pruned_torchtitan.py)
flags=(--model-name DeepSeek-V4-Flash --recipe smoke --prepared-checkpoint v4-six-layer
       --trainer-host "$TRAINER_IP" --engine-host "$ENGINE_IP")
"${launcher[@]}" prepare "${flags[@]}"
```

Start `"${launcher[@]}" sglang "${flags[@]}"` on host 1 and immediately run
`"${launcher[@]}" train "${flags[@]}"` on host 0. The two jobs wait for each other at startup.
Default ports are 30100–30107 on each host, 30116 for the trainer's store and 30000 for the engine.
Omit both host flags for the single-host layout. The two-host run excludes `--opd` and `--true-on-policy`.

### Single-host example

The Qwen3 and GLM-4.7 MoE trainers use EP 1. SGLang serves them with EP 4. The Qwen3-30B-A3B and GLM-4.7-Flash launchers run the
smoke recipe end to end on one v7x 2x2x1 host (cold compile caches; steps 1-2): Qwen3-30B-A3B at 266-313 s a step (measured before `--titan-params-on-device`)
with 14 s weight syncs, GLM-4.7-Flash 4-layer at 80-82 s with 0.6-0.9 s syncs. The GLM engine traces with dynamo:
the direct tracer binds MLA's derived weights into its programs, so the engine refuses weight updates. Model and data
default to `/root/models` and `/root/datasets` (`--model-dir`, `--data-dir`); `prepare` (and `train`, which runs
it first) downloads the model, dapo-math-17k and aime-2024 there if missing, the GLM launcher's cuts the
checkpoint it serves, and the Qwen3.5 launcher's adds dapo-math's "Answer:" instruction to AIME for its eval. The steps below use Qwen3-4B.

1. Fetch the model and datasets:

   ```bash
   python3 scripts/tpu/run_qwen3_4b_torchtitan.py prepare
   ```

2. Export one admin key in both shells below; the engine refuses weight updates without it:

   ```bash
   export SGLANG_ADMIN_API_KEY=<the same random string in both shells>
   ```

3. Start sglang on devices 4-7, in its own shell. It waits for the trainer to join the slice before it
   compiles, so `/health` returns 200 only after `train` has started; start `train` a minute or two after
   sglang, without waiting for it:

   ```bash
   python3 scripts/tpu/run_qwen3_4b_torchtitan.py sglang --recipe full
   ```

   Pass it the same `--recipe` (and `--extra-args`) as `train`: the engine sizes its running-request cap from them.

4. Train on devices 0-3:

   ```bash
   python3 scripts/tpu/run_qwen3_4b_torchtitan.py train --recipe full
   ```

   `--recipe smoke` runs 3 small rollouts (32 samples each) to check the setup, `--recipe two_step` the same with 2
   rollouts, the fewest that send trained weights to the engine; `--recipe bench` runs 4 rollouts at full shapes
   without eval, for timing. `--compile-cache-dir <dir>` reuses compiled programs across runs.
   Pass extra `train.py` flags through `--extra-args`.

`--engine-tp 1` or `--engine-tp 2` (both `sglang` and `train`, same value) serves the policy as 4 TP1 or 2 TP2
servers side by side on devices 4-7 instead of one TP4 server: each gets its own devices, slice ranks and port
(`--sglang-port`, +10, ...), and the trainer drives them as that many external engines, with weights synced to each
over ICI. The first server logs to the terminal; the others log to `sglang-<port>.log` in the directory the `sglang`
command runs from, overwritten on every launch. When one server exits the command stops the others and exits with
its status. A small model's decode step is bound by its per-token latency, not by throughput, so splitting the
engine devices into independent servers raises the batch's throughput by the number of servers: on tpu7x with
Qwen3.5-0.8B at 512 samples per step, 16 TP1 servers on the same chips as 2 TP8 ones took the step from 22.1 s to
14.6 s (GSM8K unchanged). A TP4 or larger server stays right for a model whose weights or KV cache need the HBM of 4
devices, and every MoE launcher (each fixes `--ep-size 4`, the engine's 4 devices) takes `--engine-tp 4` only: the
trainer's argument check rejects a MoE engine whose size or `--sglang-ep-size` differs from the trainer's 4 ranks.
ICI weight sync (radixark/miles#5137) feeds every server in the shared slice. `--opd` serves the policy as one
server only: a second server would take `--sglang-port` + 10, the OPD teacher's default port.

wandb is on when `WANDB_API_KEY` is set. On `sglang-torchtpu` builds that include upstream SGLang's admin-endpoint
gate (`sgl-project/sglang#49896`), export a shared `SGLANG_ADMIN_API_KEY` in both the `sglang` and `train` shells so
weight-update endpoints (`/init_weights_update_group`, `/update_weights_from_distributed`) are enabled.

CI runs each launcher this way on a v7x host (`.github/workflows/pr-test-tpu.yml`, label `run-ci-tpu`;
`.github/tpu-ci/README.md` has the recipe each trigger runs).

`--extra-args "--titan-fsdp-reduce-dtype bfloat16 --no-titan-fsdp-gather-once"` reduce-scatters FSDP's
gradients in bfloat16, halving the reduce buffers and the bytes over ICI. The Qwen3-4B launcher passes
`--titan-fsdp-gather-once`, which reduces once per step and would accumulate microbatch gradients in the
reduce dtype, so the two are refused together.

## FP8 rollout and training

Every TPU launcher supports channelwise W8A8 FP8 (`float8_e4m3fn` forward GEMMs, `float8_e5m2` backward
activation gradients, BF16 parameters and FP32 Adam master states) from the same BF16 Hugging Face checkpoint:

```bash
# Mode 1: BF16 trainer + channelwise FP8 rollout
python3 scripts/tpu/run_qwen3_4b_torchtitan.py sglang --rollout-fp8
python3 scripts/tpu/run_qwen3_4b_torchtitan.py train --rollout-fp8 --recipe full

# Mode 2: Unified channelwise W8A8 FP8 across rollout and training
python3 scripts/tpu/run_qwen3_4b_torchtitan.py sglang --rollout-fp8
python3 scripts/tpu/run_qwen3_4b_torchtitan.py train --rollout-fp8 --train-fp8 --recipe full
```

- `--rollout-fp8` passes `--quantization fp8 --tpu-fp8-runtime channelwise` to `sglang-torchtpu`, which quantizes
  the BF16 checkpoint online per output channel (`amax / 448.0`) and re-quantizes each ICI weight update in place
  without reallocating `direct_compile` parameter wrappers.
- `--train-fp8` passes `--titan-fp8-recipe rowwise_with_gw_hp` (default; `--titan-fp8-recipe rowwise` is also
  available for dense models) to `train.py`. Forward projections quantize activations per token row and weights per
  output channel via `torch._scaled_mm` (dense) and `torch._scaled_grouped_mm` (MoE routed experts), the rollout
  engine's recipe (where the scales still differ: `docs/advanced/low-precision.md`). Embeddings, `lm_head`, and MoE
  `router.gate` (`HiMidLoLinear`) stay in high precision; `--titan-fp8-filter-fqns <substr> ...` excludes additional
  module FQNs.
- On one v7x 2x2x1 host (`Qwen3-4B`, `--rollout-fp8 --train-fp8`, sequence length 8192, 10 GRPO steps), `sglang`
  serves rollouts at ~5,500 decode tokens/s, steady-state actor updates run in 3.32 s/step (21,485 tok/s vs 3.60 s/step
  in BF16) with 0.163 s ICI engine weight reloads (zero `direct_compile` recompiles), and `train/train_rollout_kl`
  stays at 0.0027-0.0042 (`abs_diff` 0.025-0.036).

## Score centering

`--score-centering` on both commands trains with score centering (`examples/infra_features/score_centering`):

```bash
python3 scripts/tpu/run_qwen3_4b_torchtitan.py sglang --score-centering
python3 scripts/tpu/run_qwen3_4b_torchtitan.py train --score-centering --recipe full
```

- `sglang` enables FP32 logits with `--enable-fp32-lm-head`. If an external engine does not report
  `enable_fp32_lm_head=true` in `/server_info`, `train` logs a warning and continues. The model configuration
  can also enable FP32 logits.
- `train` passes `--loss-type score_centering --rollout-top-logprobs-num 128` and skips `--compile-warmup`, which
  refuses rollout top-k log-probs, so a cold first step compiles its passes.

## Multi-slice (`tpu-sync`)

For runs spanning independent trainer and rollout TPU slices (weights transferred over DCN via
`--update-weight-transfer-mode tpu-sync`), run `scripts/tpu/run_multislice_tpu_sync.py` with one
role command per host (`prepare`, `sglang`, `worker`, `train`):

```bash
# Shared storage once:
python3 scripts/tpu/run_multislice_tpu_sync.py prepare --model-name Qwen3.5-35B-A3B

# Each 2x2x1 rollout host (serves 8 // tp_size engines, e.g. 4x TP2/EP2 online FP8):
SGLANG_ADMIN_API_KEY=<key> python3 scripts/tpu/run_multislice_tpu_sync.py sglang --model-name Qwen3.5-35B-A3B

# Trainer worker hosts (pass the same --trainer-hosts in TORCH_TPU_SLICEBUILDER_ADDRESSES order
# so each worker derives both head_ip (index 0) and its own 1-based MILES_RAY_NODE_RANK from local IP):
SGLANG_ADMIN_API_KEY=<key> python3 scripts/tpu/run_multislice_tpu_sync.py worker \
  --trainer-hosts <t0>,<t1>,<t2>,<t3>

# Trainer head host (node_rank 0; --head-ip defaults to --trainer-hosts[0]):
SGLANG_ADMIN_API_KEY=<key> python3 scripts/tpu/run_multislice_tpu_sync.py train --model-name Qwen3.5-35B-A3B \
  --trainer-hosts <t0>,<t1>,<t2>,<t3> --rollout-hosts <r0>,<r1>,<r2>,<r3> --recipe full
```

Operational notes for multi-slice runs:

- **External Ray (`MILES_SCRIPT_EXTERNAL_RAY=1`):** `InfoActor` reads `MILES_RAY_NODE_RANK` from
  each node's raylet process environment rather than the submitted job environment — export
  `MILES_RAY_NODE_RANK=<0..num_nodes-1>` (matching `--trainer-hosts` order, head = `0`) on every
  trainer host *before* running `ray start`.
- **Shared storage on multi-node trainers (`--num-nodes > 1`):** Ray can schedule `RolloutExecutor`
  onto any trainer worker node, not only host `0`. Point `--data-dir` (and pre-staged `--model-dir`)
  to shared storage mounted on every trainer host.
- **Presets, recipes & overrides:** Supported `--model-name` presets are `Qwen3-4B`, `Qwen3.5-0.8B`,
  and `Qwen3.5-35B-A3B`; add `--fully-async` to submit `train_async.py`, `--recipe epoch` for one
  pass over `dapo-math-17k` (`--num-epoch 1`, matching the single-host Qwen3-4B ICI recipe), and
  `--max-running-requests` / `--disable-radix-cache` (`--no-disable-radix-cache`) /
  `--sglang-extra-args` to tune `sglang.launch_server`. `Qwen3.5-*` presets enable
  `--disable-radix-cache` by default so SGLang's 5x RadixCache Mamba/GDN slot reservation does not
  clamp concurrency on low `--mem-fraction-static` runs (pass `--no-disable-radix-cache` for
  multi-turn / prefix-sharing workloads). Note that
  `Qwen3.5-0.8B` uses DAPO-Math-17k with `max_resp=4096` (which truncates ~90–97% of 0.8B responses
  and yields `grad_norm=0`), so it is intended for fast connectivity / weight-sync smoke tests
  (`two_step` / `smoke`); for 0.8B convergence runs, raise `--rollout-max-response-len` via
  `--extra-args` or use an easier math dataset such as GSM8K.
- **Optimizer offload (`--optimizer-cpu-offload`):** `radixark/miles:dev-tpu` (#5332) includes the
  `torch_tpu` fix for fused AdamW on 0-element FSDP shards; `--optimizer-cpu-offload` (optionally
  with `--extra-args "--titan-params-on-device"` for `HostAdamW`) remains available when extra
  trainer HBM headroom is needed on large models or older `torch_tpu` builds.
- **`--check-weight-update-equal` on Qwen3.5:** Also pass
  `--check-weight-update-skip-list axis_map` in `--extra-args`: Qwen3.5 models keep non-persistent
  `rotary_emb.axis_map` buffers that `reset_tensors` randomizes without weight sync restoring them
  (checkpoint `visual.*` towers are synced by `TitanHfWeightIterator`).

## Notes

- **Restart sglang with every training run.** Trainer rank 0 hosts the slice's TPU controller, so when a
  run exits the engine loses it: `/health` still answers 200, but the engine's devices stay in the old
  session and the next trainer waits forever ("still in session"). Stop the run with `ray stop` (without
  `--force`; a `kill -9`'d TPU process can take the other half down with it), stop sglang, then start
  both again.
- **Do not mask chips with `TPU_VISIBLE_CHIPS`**: it hangs libtpu's session setup. Both jobs
  address the slice through `TORCH_TPU_TOPOLOGY` and the shared-slice specs; the launcher sets them.
- **Keep crash dumps off small disks** (`ulimit -c 0`): core files from crashed TPU processes
  can be tens of GB.
