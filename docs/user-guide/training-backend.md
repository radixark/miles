---
title: Training Backends
description: The contract Megatron-LM, FSDP and torchtitan all implement, which one to pick, and how to configure parallelism, GPU layout, offload, and checkpoints for each.
---
In Miles a training backend is one class: a `TrainRayActor` subclass that owns the model on
the GPU. `--train-backend` decides which one `miles/ray/train/actor_factory.py` instantiates
on every trainer rank, and there are three choices.

| Value | Class | What it is | Default |
|---|---|---|---|
| [`megatron`](#megatron-lm) | `MegatronTrainRayActor` | Megatron-LM: five parallel dimensions, `torch_dist` checkpoints | ✅ |
| [`fsdp`](#fsdp) | `FSDPTrainRayActor` | The model's own HuggingFace implementation under PyTorch FSDP2 | |
| [`torchtitan`](#torchtitan) | `TorchtitanTrainRayActor` | torchtitan's own `Trainer`, driven as a black box | |

Whichever you pick, the rest of the job talks to it through the same handful of methods, and
that short list is the whole contract between a backend and everything else in Miles:

| Method | What the backend has to do |
|---|---|
| `init` | Build the model, optimizer and parallel layout after the shared base has set up the process group and the device |
| `train` | Consume one rollout's data and take the optimizer steps for it |
| `update_weights` | Push the freshly trained weights into the SGLang engines |
| `save_model` | Write a checkpoint, in whatever format this backend uses |
| `sleep` / `wake_up` | Move the model and optimizer off the GPU and back, so a colocated SGLang engine can use the memory in between |

FSDP and torchtitan implement `train`, `update_weights` and `sleep` / `wake_up` once, in the
shared `TorchNativeTrainRayActor`; each supplies only its model, optimizer and step runner.
Megatron implements the contract on its own, because its microbatch loop belongs to the
pipeline schedule and its checkpoints to `torch_dist`.

That is also why switching backends does not touch the rest of your launch script. Rollout,
reward, eval, the RL algorithm and the SGLang engine all sit above this line, and so does
the GPU layout: **disaggregated** by default, where trainer and engines own separate GPUs,
or **colocated** with `--colocate`, where they share GPUs and `sleep` / `wake_up` hand the
memory back and forth.

What does change is everything below the line, which is what the rest of this page is about.

## Which one do you want?

**Use Megatron-LM for large models and for anything that needs real parallelism.** It is the
recommended backend, the one every recipe in [Models](/models/index) is tuned for, and the
only one that can split a model *inside* itself. If the model is a 100 B+ MoE, if the job
spans racks, or if fitting it at all depends on tensor / pipeline / expert parallelism, this
is the answer.

**Use FSDP when you want the HuggingFace implementation trained verbatim.** It loads a HF
directory as-is, with no conversion step and no architecture flags to write, which makes it
the fast path for bringing up a new architecture, for checking trainer numerics against the
HF reference, and for models that fit under data parallelism alone.

**Use torchtitan when you want its model implementations and its parallelism.** It brings
full parallelism like Megatron-LM and loads an HF directory like FSDP, but the architecture
has to be one torchtitan itself implements — that list, not a spec you write, is the limit.

The rest follows from that split:

| | Megatron-LM | FSDP | torchtitan |
|---|---|---|---|
| Model splitting | TP × PP × CP × EP × ETP, plus DP | `dp_replicate` × `dp_shard` | TP × PP × CP × EP, plus `dp_replicate` × `dp_shard` |
| Model input | `torch_dist` checkpoint (offline conversion step) | HF directory, loaded as-is | HF directory, loaded as-is |
| Architecture definition | `scripts/models/<megatron_model_type>.py` plus a Megatron spec for anything non-standard | HF `config.json`, plus an optional adaptation spec | a torchtitan model name + flavor |
| Checkpoints written | Megatron `torch_dist` | PyTorch Distributed Checkpoint | torchtitan's own DCP checkpointer |
| Activation recompute | `--recompute-granularity / method / num-layers` | `--gradient-checkpointing` | `--gradient-checkpointing` |
| Optimizer on CPU | `--optimizer-cpu-offload` | `--optimizer-cpu-offload` | `--optimizer-cpu-offload` |
| Offload beyond host RAM | `--offload-train-target disk`, `--stream-optimizer-state-to-disk` | Not supported | `--stream-optimizer-state-to-disk` (Adam moments) |
| LoRA | Supported | Not supported | Linear projections, single adapter |

---

## Megatron-LM

Configuring this backend is a handful of decisions, in this order: what the architecture is,
how to split it, where it sits relative to the rollout engines, how to fit it in memory,
where the weights come from, and what you want to hook into.

### 1. Describing the architecture

You do not re-declare Megatron's flags to Miles. Miles imports Megatron's whole argument
surface at launch:

```python
from megatron.training.arguments import parse_args
```

so every Megatron flag your checkpoint needs (`--kv-channels`, `--rotary-base`,
`--moe-grouped-gemm`, and the rest) already works. Miles then threads its own flags in
through an `extra_args_provider` (`get_miles_extra_args_provider` in
`miles/utils/arguments.py`), which is why Miles and Megatron flags share one CLI.

That import is also why you export the Megatron source before launching:

```bash
export PYTHONPATH=/root/Megatron-LM
```

In a launch script the architecture flags come from `scripts/models/<family>.py`,
selected by the `megatron_model_type` the script hands to `execute_train`. Most models need nothing beyond the stock
`--num-layers / --hidden-size / ...`. For the ones that do, see
[bringing in a new architecture](#going-deeper-bringing-in-a-new-architecture) below.

### 2. Choosing the parallelism

<a id="parallelism-compatibility" />

Megatron exposes five useful parallel dimensions, but you can't combine them in arbitrary
ways. Only a subset of TP × PP × CP × EP × ETP combinations is actually supported, and some
legal combinations are slower than the recipe baseline. **Start from the model recipe's
tested combination, then change one dimension at a time.**

| Dimension | Use it for | Compatibility notes |
|---|---|---|
| TP | Shard dense matrix multiplications inside each layer | When `--tensor-model-parallel-size` is set above 1, also pass `--sequence-parallel` unless the recipe says otherwise. |
| PP | Split layers across pipeline stages | Combines with TP and CP, but changes micro-batch scheduling and checkpoint layout. |
| CP | Split long sequences across ranks | Useful for long context; size token budgets as `CP x max_tokens_per_gpu`. |
| EP | Distribute MoE experts across ranks | MoE-only. Keep trainer EP and SGLang EP as separate choices. |
| ETP | Tensor-parallelize expert MLPs | MoE-only. Use it only when the recipe enables it or when EP alone cannot fit the experts. |

Do not assume TP, CP, EP and ETP can all be raised independently for a new model. The exact
set of supported combinations depends on the Megatron Core kernels and model spec in use.
[Argument Groups](/user-guide/argument-groups#perf-args) lists the flags that belong in
`perf_args`.

#### BSHD padding geometry

With `--qkv-format bshd`, `--bshd-padding-mode rollout` (the default) pads every
sample to the aligned maximum in its rollout partition. This preserves existing
kernel geometry. `--bshd-padding-mode per-sample` opts into each sample's own
aligned length, reducing padded token work and memory when lengths are skewed.
Both modes retain the TP, CP and compression alignment requirements and use
`max_seq_lens` as the geometry for tokens, log probabilities and replay tensors.
Per-sample mode requires one shared padded length within each microbatch; use
`--micro-batch-size 1` or bucket samples by padded length. Mixed padded lengths
are rejected before batch/replay preparation can silently misalign CP slices.
More sequence shapes can also increase kernel setup and compilation costs.

Changing padded length is not numerically neutral for every backend. A
[downstream Qwen3.5 Gated DeltaNet report](https://github.com/radixark/miles/pull/2698#issuecomment-6475101739)
found that automatic internal sequence splitting in its pinned FLA/FlashQLA
stack changed log probabilities and gradients even at Megatron CP1. Its 32k
floor was an empirical workaround, not a general safe threshold; Miles does not
apply it automatically. Keep `rollout` mode for unqualified model/kernel stacks.

Before opting in, replay fixed tokens, loss masks, model weights and optimizer
state on the exact GPU/kernel stack. Compare per-token log probabilities on loss
tokens and gradients across padding layouts, and repeat the identical baseline
to measure its own numerical variation. Include physical microbatch 1, lengths
crossing internal split boundaries and an entirely short rollout. The existing
CP-layout guards and CPU padding-policy tests do not establish GPU numerical
equivalence.

### 3. Choosing the GPU layout

Parallelism says how the trainer splits the model. This says where the trainer sits relative
to the SGLang engines, and there are two answers.

**Disaggregated is the default.** The trainer takes `--actor-num-nodes` x
`--actor-num-gpus-per-node` GPUs, the engines take `--rollout-num-gpus` more, and the two
sets do not overlap. Nobody has to move: both halves stay resident on their own GPUs for the
whole run, so `--offload-train` / `--offload-rollout` default off and no phase pays an
offload cost. It is also the layout that lets the two halves actually run at the same time,
which is what [Fully Async Rollout](/user-guide/fully-async) and `train_async.py` are for.
Under the synchronous loop in `train.py` the phases still alternate, so each set of GPUs is
idle while the other works.

```bash
# 8 GPUs training, 8 more generating
--actor-num-nodes 1 --actor-num-gpus-per-node 8 \
--rollout-num-gpus 8 --rollout-num-gpus-per-engine 2
```

**Colocated shares one set of GPUs.** `--colocate` puts the engines on the training GPUs and
the two take turns: generate, offload the engine, train, offload the trainer, repeat. It is
the right default when GPUs are the scarce resource, since the same 8 GPUs do both jobs
instead of standing idle during the other phase.

```bash
--colocate \
--actor-num-nodes 1 --actor-num-gpus-per-node 8 \
--rollout-num-gpus-per-engine 2 \
--sglang-mem-fraction-static 0.8
```

Three things follow from `--colocate` that are worth knowing before you use it:

- `--rollout-num-gpus` is ignored and reconciled to `actor_num_gpus_per_node x
  actor_num_nodes`, since the engines are on the training GPUs by definition.
- `--offload-train` and `--offload-rollout` both turn on, which is what makes the taking of
  turns possible. That is the memory story in the next section.
- The trainer reserves HBM at init before SGLang starts, so `--sglang-mem-fraction-static`
  has to come down, typically to 0.8 or lower. Miles also defaults
  `--sglang-cuda-graph-backend-prefill=disabled` here to avoid an NVLS OOM.

The layout also decides how `update_weights` gets the weights across. Colocated, the engine
is on the same device, so the actor hands over CUDA IPC handles and nothing crosses the
network. Disaggregated, the weights have to travel, and `--update-weight-transfer-mode`
picks how: `broadcast` (the default) sends each tensor over the training-to-engine process group,
`broadcast_packed` sends one packed byte buffer per bucket,
`p2p` uses [RDMA point-to-point](/advanced/p2p-weight-transfer), and
[`disk-delta`](/advanced/disaggregated-rollout) publishes only the bytes that changed since
the last sync for each engine to pull.

On a node with fewer than 8 usable GPUs, set `--num-gpus-per-node` too, otherwise the
rollout side still assumes 8. And `--fully-async` cannot be colocated: its whole point is
that rollout keeps generating while the trainer steps, which requires separate GPUs.

### 4. Fitting it in memory

Parallelism decides how the model is divided; this decides what is allowed to sit in HBM at
all. Four things compete for it: parameters, gradients, optimizer state, and activations.
On bf16 training the optimizer state is the heavy one, at 12 bytes per parameter for the
fp32 master copy plus the two Adam moments, against 2 bytes for a bf16 parameter. Data
parallelism divides that state, so a run with GPUs to spare may need none of what follows,
and a run at DP=1 may need all of it.

Two of the knobs apply to any layout, and the rest exist only because a colocated engine
wants the GPU back.

#### Either layout

**Activations** are the first thing to trade, because recompute is cheap and predictable.
Every recipe passes some form of:

```bash
--recompute-granularity full --recompute-method uniform --recompute-num-layers 1
```

**The optimizer step can run on the CPU.** `--optimizer-cpu-offload` keeps the master
weights and moments in host memory and runs Adam there, and
`--overlap-cpu-optimizer-d2h-h2d` hides the copies behind compute. Recipes that use it
usually add `--use-precision-aware-optimizer`, which lets Megatron hold narrower optimizer
state. Note the interaction with rematerialization below: precision-aware on the GPU stores
masters as int16 remainders inside TE FusedAdam, so there is nothing standalone left to
rebuild from.

#### Colocated only

Everything from here down hangs off `--offload-train`, which is on precisely because the
engine needs the same HBM during generation. It is what `sleep` / `wake_up` do, it is turned
on for you by `--colocate`, and in a disaggregated run there is nothing to make room for, so
none of it applies.

| Flag | Effect |
|---|---|
| `--offload-train` / `--offload-rollout` | Which side is offloaded during the other's phase. Both implied by `--colocate`. |
| `--offload-train-target cpu` | Default: the paused actor is backed up in pinned host memory. |
| `--offload-train-target disk` | For when host RAM cannot hold that copy either: stream it to node-local NVMe instead, through a bounded pinned buffer (`--offload-train-disk-dir`, `--offload-train-disk-chunk-mb`). Megatron backend only. |
| `--rematerialize-param-from-master-weight` | Drop the actor's parameter backup during rollout and rebuild it from the optimizer's master weights on the next step. Saves 2 bytes per parameter per rank of host memory on bf16 training. Asserts `--colocate` plus the `cpu` target. |

**If the optimizer state does not fit while the step itself runs**, offloading the actor
cannot help, because pause and resume happen at phase boundaries and everything is resident
again by the time Adam launches. That case is what streaming addresses:

```bash
--offload-train --offload-train-target disk \
--stream-optimizer-state-to-disk \
--offload-train-disk-dir /scratch/miles_offload
```

The fp32 masters and Adam moments live in per-bucket files on NVMe, and the step brings in
one bucket at a time, so peak residency is one bucket instead of the whole state. At the
default `fp32` moment dtype it matches keeping the state on the GPU up to the grad norm's
rounding and costs disk traffic every step; `--stream-optimizer-state-moment-dtype bf16` cuts
the volume by a third. It requires the `disk` target and excludes `--optimizer-cpu-offload`.

[Disk Offload](/advanced/disk-offload) has the full picture for both, including the
same-topology resume limit, what checkpointing costs, and measured sleep / wake numbers.

### 5. Getting weights in and out

Megatron trains from its own `torch_dist` format: `.distcp` files that are
parallelism-agnostic, so you can change TP / PP / EP later without re-converting. Convert
once, up front:

```bash
MODEL_ARGS_LINE="$(python3 miles/utils/external_utils/model_args_utils.py <family>)" || exit 1
read -ra MODEL_ARGS <<< "${MODEL_ARGS_LINE}"
PYTHONPATH=/root/Megatron-LM python tools/convert_hf_to_torch_dist.py \
   ${MODEL_ARGS[@]} \
   --hf-checkpoint /root/<model> \
   --save          /root/<model>_torch_dist
```

For models larger than a single node, drive the converter with
`torchrun --nnodes=<N> --nproc-per-node=8 ...`. Each recipe page lists the exact command.

What the run then writes looks like this:

```text
/ckpt/
├── latest_checkpointed_iteration.txt
├── iter_0000100/
│   ├── _0_0.distcp
│   └── ...
├── iter_0000200/
└── ...
```

Always pass the **parent** directory to `--load`, never a specific `iter_*`. The loader
reads `latest_checkpointed_iteration.txt` to pick the step.

**Saving on demand.** `--save-trigger-sentinel <path>` forces a save from outside the
process, independent of `--save-interval`:

```bash
# trigger a save and wait until the checkpoint is on disk
touch /path/to/save_now && until [ ! -e /path/to/save_now ]; do sleep 5; done
```

A request fired at any moment during an iteration is consumed at that iteration's save
point. The checkpoint is written with `force_sync=True` (so async saves finalize first), and
only then is the sentinel deleted, which is why "file gone" means "checkpoint durable on
disk". If the job crashes mid-save the sentinel survives, so the request stays pending for
the next run. Requires `--save`.

### 6. Hooking into the loop

Three extension points override Megatron behavior without forking it:

| Flag | Runs |
|---|---|
| `--custom-megatron-init-path` | After Megatron initialization |
| `--custom-megatron-before-log-prob-hook-path` | Before every log-probability computation |
| `--custom-megatron-before-train-step-hook-path` | Before every training step |

Typical uses: mixing in an auxiliary loss, instrumenting per-step metrics, clipping weights
surgically. See [Customization](/user-guide/customization#megatron-hooks). A metric of the
step itself is logged with the step's from `--custom-megatron-train-step-log-function-path`
([Logging](/user-guide/customization#logging)).

### Going deeper: bringing in a new architecture

Post-training runs on released checkpoints, so this is rarely your problem. When a model does
need a custom module, Miles embeds the model's official HuggingFace module inside Megatron's
scheduling rather than patching Megatron: a spec function under `miles_plugins/models/` is
selected with `--spec <module> <function>`, a bridge under `miles_plugins/mbridge/`
reconciles the parameter layouts, and parameters that must stay fp32 through Megatron's bf16
cast are tagged with `mark_param_dtype` from
`miles/backends/megatron_utils/fp32_param_utils.py`. The model configs in `scripts/models/`
that pass `--spec` are the worked examples.

---

## FSDP

The FSDP backend lives at `miles/backends/fsdp_utils/`. One idea explains the whole thing:
**nothing about the model is re-expressed for the trainer.** Architecture comes from the
HuggingFace `config.json`, weights load through `AutoModelForCausalLM.from_pretrained()`,
and sharding, the distributed optimizer and mixed precision all come from PyTorch FSDP2
rather than from Miles.

So there is no conversion step, no architecture flag block, and no spec to write for a model that
`transformers` already implements. The bill comes due on parallelism, which is why large
models and complex layouts belong on [Megatron-LM](#megatron-lm).

### 1. Pointing it at a model

```bash
--train-backend fsdp \
--hf-checkpoint /root/models/<model>
```

`--hf-checkpoint` is the whole model input: tokenizer, config and weights. Layer count is
read from the HF config, so Megatron's architecture flags (`--num-layers`, `--hidden-size`,
`--spec`, and the rest of `scripts/models/`) simply do not apply here.

### 2. Sharding it

This backend is pure data parallel. `miles/backends/fsdp_utils/parallel.py` builds a single
device mesh with two dimensions:

| Dimension | How you set it | What it does |
|---|---|---|
| `dp_replicate` | `--dp-replicate-size` | Replica count for FSDP2 hybrid sharding. Parameters are replicated across replicas, sharded within one. |
| `dp_shard` | derived | Whatever is left: `world_size / dp_replicate`. This is the dimension FSDP2 actually shards parameters, gradients and optimizer state over. |

The default, `dp_replicate=1`, means one flat shard group over every training rank. Tensor,
pipeline, context, expert and expert-tensor parallelism are all fixed at size 1 in the FSDP
`ParallelState`, so the model has to fit within those two dimensions.

<Note>

Context parallelism is not available here. `--context-parallel-size` above 1 is rejected in
argument validation (`miles/utils/arguments.py`); the mesh has no CP dimension to build.

</Note>

The mesh is checked before anything is built: `world_size` must divide by
`--dp-replicate-size`, otherwise the run fails in argument validation instead of deep inside
mesh construction.

Memory, once the layout is set:

| Flag | Effect |
|---|---|
| `--gradient-checkpointing` | Recompute activations. This backend's `--recompute-*`. |
| `--optimizer-cpu-offload` | Offload parameters, gradients and optimizer state to CPU. The optimizer step runs there. Megatron's name for the same switch; `--fsdp-cpu-offload` is the deprecated spelling. |
| `--fsdp-cpu-backend gloo` | CPU process-group backend used by the offload path. |

Under `--colocate` this backend also implements `sleep` / `wake_up` by moving the model and
the optimizer to host memory and back, gated on `--offload-train`. The deeper offload
targets are Megatron-only: both `--offload-train-target disk` and
`--stream-optimizer-state-to-disk` assert the Megatron backend.

### 3. Precision

- bf16 by default; `--fp16` switches the compute dtype.
- An fp32 master copy of the weights is kept by default, which is what makes the
  trainer to rollout weight sync bit-exact. `--no-keep-fp32-master` trades it for memory when
  you do not need that guarantee.
- `--attn-implementation` picks the `transformers` attention backend: `flash_attention_2` by
  default, with `flash_attention_3`, `sdpa` and `eager` passed straight through.
  `flash_attention_4` uses the FlashAttention-4 package the image installs (`flash-attn-4`), so
  it trains without a `flash-attn` build. It needs the packed-document boundaries from the
  architecture's adapter: Qwen3, Qwen3-MoE, Qwen3-VL, GLM-4.7-Flash, Qwen3.5, Qwen3.5-MoE and
  Qwen3-Next pass them; other architectures (no adapter, or remote code) do not and cannot use it
  yet.
- An architecture with fussier numerics can register its own policy, see
  [when an HF model needs help](#going-deeper-when-an-hf-model-needs-help).

### 4. Checkpoints

`--save` writes PyTorch Distributed Checkpoint directories, one each for model, optimizer
and LR scheduler, plus a `latest_checkpointed_iteration.txt` tracker. So `--load` takes the
**parent** directory exactly like the Megatron backend does. These are FSDP-backend
checkpoints, not `torch_dist` ones, and the two formats are not interchangeable.

### 5. Compute kernels

By default (`--kernel-backend native`) every fused kernel comes from the wheels baked into the
image: `flash_attn`, `causal_conv1d`, `flash-linear-attention` and the rest, built out of band and
installed by `docker/Dockerfile`.

`--kernel-backend hub` additionally resolves a few of them from
[Hugging Face Hub kernel repos](https://huggingface.co/docs/kernels/en/index) instead. A kernel
repo ships one prebuilt variant per `(torch, CUDA, C++ ABI, arch, OS)`, so the client picks a
variant at load time and imports it from the HF cache — **no compiler on the training node, and no
image rebuild to change a kernel.**

| Flag | Effect |
|---|---|
| `--kernel-backend {native,hub}` | `native` (default) never imports `kernels`. `hub` loads the mapping below. |
| `--kernel-mapping-path` | Dotted path to your own `(args) -> dict[str, HubKernelSpec]`, replacing the shipped mapping entirely. |
| `--kernel-strict` | Raise when a repo or a function will not resolve, instead of falling back to the native kernel. |

What miles ships, in `miles/backends/fsdp_utils/plugins/hf_kernels/presets.py` (the whole
feature lives in that plugin package; the main FSDP path only calls `HubKernels.prepare()` once
and `bind()` per model):

| Slot | Repo | Feeds |
|---|---|---|
| `gated_delta_rule` | `kernels-community/fla` v1 | GatedDeltaNet's linear-attention recurrence (Qwen3-Next, Qwen3.5, Qwen3.6) |
| `causal_conv1d` | `kernels-community/causal-conv1d` v1 | GatedDeltaNet's short causal convolution, same architectures |
| `flash_attn_varlen` | `kernels-community/flash-attn2` v2 | The NemotronH attention mixer's varlen path |

Slots resolve independently. Before either model is bound, all ranks agree on each slot's
availability, repository/ref, and kernel build identity. If any rank cannot load a slot or the
identities differ, every rank keeps its native implementation for that slot. `--kernel-strict`
turns that collective fallback into an initialization error on every rank.

Custom mappings may omit entire slots, but each included slot must declare all the functions
listed by `REQUIRED_SLOT_FUNCTIONS` in `presets.py`; unknown slots and incomplete declarations
are rejected before anything downloads, regardless of `--kernel-strict`. Use repositories from
trusted Hub kernel publishers. Local kernel overrides are unsupported because their Hub
provenance cannot be verified across ranks.

These are **module-level** kernels: `kernels.get_kernel()` returns a module and miles rebinds the
free functions HF modeling code already looks up per forward (for GatedDeltaNet, the kernel names in
the model's `transformers` modeling module, process-wide). Nothing rebinds an `nn.Module.forward`,
so `state_dict`, `_no_split_modules` and the DTensor gather are untouched — which is why the binding
runs before `apply_fsdp2` and the ref model takes the same call.

<Note>

This is worth turning on for the packing path specifically. Every slot feeds a kernel that
[sequence packing](#going-deeper-when-an-hf-model-needs-help) needs in order to reset state per
packed document, and each one fails differently when its wheel is missing:

- no `flash-linear-attention` — `transformers` binds `torch_chunk_gated_delta_rule`, whose signature
  ends in `**kwargs`, so the injected `cu_seqlens` is *accepted and ignored*;
- no `causal_conv1d` — `transformers` binds its torch `causal_conv1d_fn`, which takes no `seq_idx`;
- no `flash_attn` — the NemotronH attention patch returns the unpatched dense forward.

In all three the per-document reset stops happening, nothing raises, and the only symptom is a wider
train/rollout logprob gap. Successfully loading the Hub kernels restores those boundary resets without a wheel build.
Use `--kernel-strict` when those native wheels are absent: a non-strict fallback does not
make a native implementation that ignores boundaries safe for packed training.

</Note>

Hub kernels are rejected together with `--true-on-policy-mode` and `--deterministic-mode`: those
modes require the training kernel to match SGLang's build exactly, and that equivalence has not been
established per kernel yet.

This loader requires access to Hub metadata even when the kernel binaries are already cached.
It does **not** consume `kernels.lock`, and `kernels lock . && kernels download .` does not make
`--kernel-backend hub` work under `HF_HUB_OFFLINE=1`. Offline provisioning remains a follow-up
in [RFC #2207](https://github.com/radixark/miles/issues/2207).

For repeatable online runs, provide a custom mapping with `HubKernelSpec(revision="<commit SHA>",
version=None, ...)` for each selected repository, retaining the slot's required functions. Major
versions such as `version=1` follow moving `v1` branches. The collective check ensures agreement
within a run; immutable revisions also pin the source across runs. A revision pin still requires
online metadata access with this loader.

<Tip>

Attention needs none of this. `--attn-implementation` is passed straight to `from_pretrained`, and
`transformers` resolves a Hub repo ID there on its own:
`--attn-implementation kernels-community/flash-attn2@v2` works with `--kernel-backend native`.

</Tip>

### Limits

<Warning>

**No TP / PP / CP / EP.** The model must fit under `dp_replicate` × `dp_shard`.

**No LoRA.** [LoRA](/advanced/lora) needs Megatron-LM or torchtitan.

</Warning>

For large models, multi-rack jobs, or any recipe whose fit depends on tensor, pipeline or
expert parallelism, use [Megatron-LM](#megatron-lm).

### Going deeper: when an HF model needs help

Any HuggingFace causal LM loads. Some need small corrections around the edges: a weight
layout SGLang does not expect, a stateful layer that must be reset per document, a class
that needs patching before construction. Each such architecture has one `ArchAdapter` in
`miles/backends/fsdp_utils/adaptations/specs/<arch>.py` that overrides only the hooks it
needs; an architecture without one runs on the stock HF path.

| Hook | What it fixes |
|---|---|
| `resolve_precision` | Model-specific FSDP compute / autocast policy |
| `patch_classes` | Patch a `transformers` class before construction |
| `patch_model` | Patch the constructed model; runs for both the actor and the ref model |
| `packing_kwargs` | Per-document boundaries under sequence packing, taken from the micro-batch's `cu_seqlens` and passed as HF's own padding-free kwargs (`cu_seq_lens_*`, `seq_idx`) for stateful layers such as Gated-Delta-Net |
| `param_transform` | Train to rollout parameter rename / reshape at weight sync, for example unfusing batched experts into the per-expert names SGLang expects |
| `routing_replay` | Where the MoE router selects experts, for `--use-rollout-routing-replay` (R3) |

Adapters ship today for `qwen3`, `qwen3_moe`, `qwen3_vl`, `qwen3_5` (plus Qwen3.5-MoE and
Qwen3-Next), `glm4_moe_lite` (GLM-4.7-Flash) and `nemotron_h`; `_ADAPTERS` in
`adaptations/specs/__init__.py` is the source of truth for that list.

MoE is part of this backend rather than an exception to it: expert layers use the fused
Triton kernels in `miles/kernels/moe/`, the weight bridge unfuses batched experts at sync
time, and `--use-rollout-routing-replay` (R3) works through per-architecture routing
adapters.

### Try it

```bash
export WANDB_API_KEY=<key>

git clone https://github.com/radixark/miles.git && cd miles
pip install -e . --no-deps

# downloads model + datasets itself, no conversion step
python3 scripts/run_qwen3_0_6b_fsdp.py
```

Launchers with the same recipe shape: `scripts/run_qwen3_0_6b_fsdp.py`,
`scripts/run_qwen3_30b_a3b_fsdp.py`, `scripts/run_nemotron_3_nano_4b_fsdp.py`. To compare
the two backends on one model, `scripts/run_mcore_fsdp.py` takes `--train-backend` as a flag.

For profiling: `--use-pytorch-profiler` with `--profile-step-start` / `--profile-step-end`,
`--record-memory-history` with `--memory-snapshot-path`, and `--tensorboard-dir`. See
[Monitoring & Logging](/user-guide/monitoring).

---

## torchtitan

The torchtitan backend lives at `miles/backends/torchtitan_utils/`. One idea explains the
whole thing: **torchtitan's `Trainer` is the black box.** Miles does not assemble torchtitan
parts — it builds one `Trainer.Config` from your flags, hands it to torchtitan, and from then
on owns only three things: feeding it microbatches, taking the optimizer step, and streaming
the resulting weights to SGLang. Model construction, every parallelism, the pipeline
schedule, the HF checkpoint load, the optimizer and the LR schedule are all torchtitan's.

That is why the flags below are torchtitan's own field names: they are copied verbatim into
the config a torchtitan user would write by hand.

### 1. Picking a model

```bash
--train-backend torchtitan \
--titan-model-name qwen3 \
--titan-model-flavor 30B-A3B \
--hf-checkpoint /root/models/Qwen3-30B-A3B \
--seq-length 16384
```

`--titan-model-name` names a model package and `--titan-model-flavor` one of the sizes it
registers. The name is looked up first under `miles/backends/torchtitan_utils/models/`, then
under `torchtitan/models/`, so a model torchtitan does not ship can be added on the miles side
without touching torchtitan (see [below](#going-deeper-a-model-torchtitan-does-not-ship)). `--hf-checkpoint` supplies the weights and tokenizer;
torchtitan's own state-dict adapter converts them, so there is no offline conversion step.

`--seq-length` sizes the rotary tables and the buffers pipeline stages exchange, so it has
to be at least as long as the longest sequence you will train on — prompt plus response.
Miles rejects a value that leaves no room for a prompt rather than letting it fail inside a
kernel later.

### 2. Choosing the parallelism

```bash
--tensor-model-parallel-size 2 \
--pipeline-model-parallel-size 2 \
--context-parallel-size 2 \
--expert-model-parallel-size 2 \
--dp-replicate-size 1
```

These are the same flags Megatron takes, so a recipe moves between the two backends without
renaming its parallelism. The FSDP shard degree is not a flag: torchtitan infers it from what
the other degrees leave over, so these five settings plus the GPU count fully determine the
layout. All of them compose — tensor, pipeline, context, expert and FSDP have been run together
on one job. `--recompute-granularity full` and `--bf16` are accepted with Megatron's meaning as
well (`--gradient-checkpointing` stays as the FSDP-side spelling).

Two notes on how they behave here:

- **Context parallelism is internal.** The trainer shards the sequence for attention, and the
  RL loss and its metrics behave exactly as at `cp=1`. On GPU the logits are gathered back
  before the loss, so the loss costs the same memory as at `cp=1`. On TPU, policy loss and score
  centering with the padded layout score each rank’s local rows and gather only the per-row
  results. Other layouts, including the supervised fine-tuning path, still gather full logits.
- **Pipeline parallelism needs one shape for the whole run**, so every microbatch is padded
  to `--seq-length`. Weight-tied flavors (qwen3 0.6B / 1.7B / 4B) cannot be pipelined —
  torchtitan refuses, by design.

### 3. Fitting it in memory

```bash
--gradient-checkpointing \
--micro-batch-size 1
```

`--gradient-checkpointing` selects torchtitan's full activation checkpointing. Per-rank
memory is set by the shard, pipeline and tensor degrees together; MoE dispatch buffers do
*not* shrink with sharding, so adding nodes only helps if it raises the shard degree —
replication alone does not.

On TPU each transformer block is compiled with `torch.compile(fullgraph=True)`, microbatches are
padded to `--seq-length`, and `--max-tokens-per-gpu` may not exceed
`--seq-length` (`miles/backends/torchtitan_utils/arguments.py`). `scripts/tpu/README.md` runs it.

`--titan-fsdp-gather-once` sets torchtitan's `fsdp_reshard_after_forward="never"` and
`fsdp_defer_gradient_reduction`: FSDP all-gathers the parameters once per pass and
reduce-scatters the gradients once per step instead of once per microbatch, at the cost of
holding the full parameters and gradients on every rank. Pipeline parallelism refuses it.

### 4. Getting weights in and out

Nothing to configure: weights are streamed to SGLang under HF names through the model's own
state-dict adapter, over IPC when the engines are colocated and over NCCL broadcast when they
are not. `--fully-async` works, and requires the disaggregated layout, since generation
continues while training runs.

Checkpoints are torchtitan's, written under `--save`; a resumed run picks up the trainer's
own step counter. Resuming needs `--ci-disable-weight-update-checker` if `--ci-test` is on,
because that check compares the engine against the original HF checkpoint.

### Limits

<Warning>

**The architecture must be one torchtitan implements or one registered under
`miles/backends/torchtitan_utils/models/`.** There is no per-architecture spec to write; a
new model is a Python package that assembles torchtitan's own blocks.

**No Muon (`--optimizer adam` only), no on-policy distillation, and
`--ref-update-interval` is rejected** rather than silently ignored.

**Host offload is FSDP2's, validated on `glm5_next` only.** `--optimizer-cpu-offload` keeps the
weights, gradients and Adam state on the host and steps Adam on the CPU, and
`--stream-optimizer-state-to-disk` then moves the Adam moments into files; other models pass the
same policy through torchtitan's parallelize functions but have not been run that way.
`--offload-train-target=disk` (the rollout-window backup) remains Megatron-only.

**On TPU, `--titan-params-on-device` keeps the weights and gradients on the device.** With
`--optimizer-cpu-offload`, FSDP otherwise copies each layer's fp32 shard to the device on every microbatch and every
gradient back. With the flag, the fp32 weights and gradients stay in HBM, and only the AdamW update runs on the host:
one gradient copy down and one weight copy up per step. On Qwen3-30B-A3B over four v7x devices, the trainer's
training phase drops from 268 s to 140 s, and HBM peaks at ~90.5 of 103 GB. The flag needs about 8 bytes per
parameter per FSDP rank of HBM on top of activations. It excludes `--stream-optimizer-state-to-disk`,
`--offload-train` and a KL reference model (`--kl-coef`, `--use-kl-loss`), and is accepted on TPU only.

**[LoRA](/advanced/lora) covers the Linear projections of `qwen3` models only.** torchtitan's converter adapts a
projection by name in every layer at once, so MoE routed experts and per-layer target sets
are refused at launch; use `--target-modules attn` on MoE models (not yet run end to end). Expert LoRA
([pytorch/torchtitan#4877](https://github.com/pytorch/torchtitan/pull/4877)) and per-module
targeting ([pytorch/torchtitan#5095](https://github.com/pytorch/torchtitan/pull/5095)) are on
upstream torchtitan main; both need a torchtitan version bump in miles.

</Warning>

MoE works, including expert parallelism and `--use-rollout-routing-replay` (R3). R3 matters
more than it looks on MoE: without it, training and rollout routing drift apart as the policy
moves, and the disagreement compounds over rollouts rather than staying flat.

### Going deeper: a model torchtitan does not ship

torchtitan finds a model by importing `torchtitan.models.<name>` and calling its
`model_registry(flavor, attn_backend)`, which returns a `ModelSpec`: the model config, the
parallelize and pipelining functions, and the state-dict adapter that maps HF names to
torchtitan's. Miles looks in `miles/backends/torchtitan_utils/models/<name>/` first and expects
exactly the same function, so a miles-side package is a drop-in peer of a torchtitan one.

Most new architectures are a recombination of blocks torchtitan already has — MLA or GQA
attention, the sigmoid or softmax token-choice router, grouped experts, shared experts — and
then the package is a flavor table plus a `model_registry` that points at an existing
`parallelize_fn` and adapter. `models/glm4_moe_lite/` is the worked example: GLM-4.7-Flash is
DeepSeek-V3's layer with different dimensions and the same HF parameter names, so its package
builds the layer list with torchtitan's DeepSeek-V3 helpers, sets the GLM sizes, and reuses
`DeepSeekV3StateDictAdapter` unchanged.

```bash
--train-backend torchtitan \
--titan-model-name glm4_moe_lite \
--titan-model-flavor 30B-A3B \
--hf-checkpoint /root/models/GLM-4.7-Flash
```

When the architecture genuinely differs, the package grows in this order: a `model.py` with
the new block (subclassing torchtitan's `TransformerBlock` / `BaseAttention`), then a
`state_dict_adapter.py` if the HF names differ, and only then a `parallelize.py` if the
existing sharding plans do not apply. Two checks belong with every package: a fast test that pins the flavor's dimensions to the values recorded from the model's `config.json` and checks the adapter's map covers every key pattern recorded from `model.safetensors.index.json`, and an e2e case under `tests/e2e/torchtitan/` — SGLang has to implement the architecture too, since it is what consumes the streamed weights.

`models/glm5_next/` (GLM-5.3-Flash) is the package grown all the way: KDA linear attention,
kpool-indexed DSA sparse attention and mHC residual streams are new blocks in `layers.py`, the
adapter maps the `model.language_model.*` names, and the package supports **FSDP, EP, PP and
CP, but not TP yet**. Under CP, KDA runs fla's context-parallel kernels on a contiguous shard and
DSA attends each rank's queries over the gathered latent KV, so both the attention compute and
the activations split across the CP group. Like Megatron, the package sizes the model from the
`--hf-checkpoint`'s `config.json` (layer types, MoE, mHC, KDA and indexer settings), so
`--titan-model-flavor` only names the run; the four-layer slice is the validated checkpoint:

```bash
--train-backend torchtitan \
--titan-model-name glm5_next \
--titan-model-flavor 4layer \
--pipeline-model-parallel-size 2 \
--context-parallel-size 2 \
--expert-model-parallel-size 4 \
--hf-checkpoint /root/models/GLM-5.3-Flash-4layer
```

It needs an SGLang with GLM-5.3-Flash support (`docker.io/radixark/miles:glm53next`); the e2e
cases `tests/e2e/torchtitan/test_glm53_flash_4layer_*.py` carry the SGLang flags.

The full `flash` flavor (313B parameters) trains every parameter on **4 × 8 H200** with FSDP2 CPU
offload: the fp32 weight, gradient and Adam state (16 bytes per parameter, 5.0 TB) does not fit on
32 GPUs. The weight and gradient shards then fill most of a node's host RAM, so
`--stream-optimizer-state-to-disk` keeps the Adam moments in files under
`--offload-train-disk-dir` instead -- the same flags the Megatron backend uses for disk-resident
optimizer state. The files are unlinked once mapped (they show in `df`, not `du`) and each rank's
directory is cleared at startup, so a killed run leaves nothing behind:

```bash
--titan-model-flavor flash \
--optimizer-cpu-offload \
--stream-optimizer-state-to-disk \
--offload-train-disk-dir /scratch/miles_train_offload \
--expert-model-parallel-size 32 \
--gradient-checkpointing
```

### Try it

```bash
export WANDB_API_KEY=<key>

# downloads model + datasets itself, no conversion step
python3 scripts/run_qwen3_0_6b_torchtitan.py

# same recipe with tensor parallelism
python3 scripts/run_qwen3_0_6b_torchtitan.py --tp-size 2
```

That launcher mirrors `scripts/run_qwen3_0_6b_fsdp.py` flag for flag, so the two backends'
training curves can be read against each other on one model. The cases in
`tests/e2e/torchtitan/` are the other reference: one per topology, each naming the mechanism
it exercises.

---

## The other half: SGLang

SGLang is the inference engine no matter which training backend you picked. Three pieces of
configuration matter.

**HuggingFace pointer.** SGLang boots from `--hf-checkpoint`. Miles syncs the actor's
weights from the trainer before the first training step, so the checkpoint at that path does
**not** need to be current. The tokenizer and the `config.json`-derived context length are
all SGLang reads at init.

**Context length override.** SGLang takes max context from `config.json`. To serve beyond it
during training, set `--sglang-context-length`.

**Colocation memory.** Under `--colocate` the trainer reserves VRAM during init before
handing off to SGLang, so drop `--sglang-mem-fraction-static` to **0.8** or lower to let both
fit.

### Passthrough convention

Any flag `python -m sglang.launch_server` accepts, Miles accepts with a `--sglang-` prefix:

```bash
--sglang-ep-size 8
--sglang-attn-dp-size 8
--sglang-mem-fraction-static 0.7
--sglang-log-level INFO
```

Two flags are **set by Miles** rather than by you:

- `--tp-size` from `--rollout-num-gpus-per-engine`
- `--model-path` from `--hf-checkpoint`

The integration lives at
[`miles/backends/sglang_utils/arguments.py`](https://github.com/radixark/miles/blob/main/miles/backends/sglang_utils/arguments.py).

### Router

A router sits in front of the SGLang workers. Router-side flags take a `--router-` prefix:

```bash
--router-balance-abs-threshold 0   # force uniform distribution (lowers prefix-cache hit rate)
```

---

## Further reading

- [Core concepts](/user-guide/concepts): the four objects that make up any Miles job.
- [Launch script](/user-guide/launch-script): the launch script,
  argument group by argument group.
- [Fully Async RL](/user-guide/fully-async): keep generation running continuously so rollout
  never waits on a training step.
- [Configuration](/user-guide/cli-reference): the flag taxonomy and defaults.
