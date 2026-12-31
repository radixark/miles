---
title: RL with Miles and Dynamo
description: Run Qwen3-4B GRPO with NVIDIA Dynamo on dedicated or shared GPUs, or split prefill and decode across separate SGLang engines.
---

Miles trains the policy and manages the SGLang engines that generate
rollouts. NVIDIA Dynamo can route prompts with a shared prefix to an engine
that already has the prefix in its KV cache. After a weight update, Miles
returns each engine to service once it reports the new policy version.

## Requirements

The [Qwen3-4B GRPO recipe](https://github.com/radixark/miles/tree/3423bbefe448f5126a1dc28358acc8227e14b683/examples/dynamo_sidecar)
uses one node with eight H100 GPUs.

* Install [Dynamo](https://github.com/ai-dynamo/dynamo/commit/95bfd880b233c11a228df490ac2aee13b225b1b2)
  with controller-managed sidecars and the [SGLang backport for Miles](https://github.com/AndyDai-nv/sglang/commit/bda122ece59b9bb93e8b999b8a3fabbadef1a059)
  with its Rust gRPC server.
* Start etcd on port 2379 and NATS with JetStream on port 4222. The default
  configuration uses loopback addresses. For shared services, set reachable
  endpoints and a unique `namespace` per job.

## Quick start

Run from the Miles repository root. If your checkout lacks the recipe,
save the [launcher](https://raw.githubusercontent.com/radixark/miles/3423bbefe448f5126a1dc28358acc8227e14b683/scripts/run_qwen3_4b_dynamo.py)
as `scripts/run_qwen3_4b_dynamo.py` and the [configuration](https://raw.githubusercontent.com/radixark/miles/3423bbefe448f5126a1dc28358acc8227e14b683/examples/dynamo_sidecar/dynamo.json)
as `examples/dynamo_sidecar/dynamo.json`.

Prepare the DAPO Math dataset and Megatron checkpoint once, then run five
GRPO steps. Each step samples four answers per prompt for four prompts.

```bash
python scripts/run_qwen3_4b.py prepare
python scripts/run_qwen3_4b_dynamo.py --layout dedicated --num-rollout 5
```

## Training layouts

Each rollout engine uses two GPUs. Choose the layout with `--layout`.

| Layout | Training GPUs | Rollout GPUs |
| --- | --- | --- |
| `dedicated` (default) | 4 | 4 across two engines that each handle prefill and decode |
| `colocate` | 8 | All 8 shared with training, across four engines |
| `pd` | 4 | 2 for prefill and 2 for decode |

### Colocated training

Training and rollout take turns on the same GPUs. Keep
`--update-weights-interval 1` so the engines can serve the updated policy
after each handoff.

```bash
python scripts/run_qwen3_4b_dynamo.py --layout colocate --num-rollout 5 \
  --extra-args="--rollout-max-response-len 2048"
```

### Prefill and decode disaggregation

With [PD disaggregation](/advanced/pd-disaggregation), the prefill engine
transfers the prompt's KV cache to the decode engine through Mooncake.
Keep `SGLANG_RUST_SERVER=1` in `sidecar.env`.

```bash
python scripts/run_qwen3_4b_dynamo.py --layout pd --num-rollout 5 \
  --extra-args="--rollout-max-response-len 2048"
```

## Supported features

* Use one model with Miles-managed SGLang engines and the standard
  [single-turn or multi-turn generate function](/user-guide/generate-endpoint).
* Colocation and PD require synchronous training. PD requires dedicated
  rollout GPUs.
* Session servers, dedicated evaluation engines, and evaluation snapshots
  are unsupported.

To use Dynamo in another recipe, pass `--router dynamo` and
`--dynamo-config /path/to/dynamo.json` to `train.py`. Set the routing policy
in `frontend.router_mode` and remove any `--sglang-router-policy`.
