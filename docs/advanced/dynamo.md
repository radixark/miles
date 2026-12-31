---
title: RL with Miles and Dynamo
description: Run Qwen3-4B GRPO with NVIDIA Dynamo on dedicated or shared GPUs, or split prefill and decode across separate SGLang engines.
---

Use Miles and NVIDIA Dynamo to train Qwen3-4B with GRPO. Miles manages
SGLang engines, scores the generated answers, and updates the policy after
each batch. Dynamo routes rollout requests to engines that can reuse cached
prompt prefixes.

## Supported training layouts

The [Qwen3-4B recipe](https://github.com/radixark/miles/tree/3423bbefe448f5126a1dc28358acc8227e14b683/examples/dynamo_sidecar)
supports three layouts for synchronous RL on one node with eight GPUs.

| Training layout | Launcher option | GPU allocation |
| --- | --- | --- |
| Non-colocated | `--layout dedicated` (default) | 4 for training and 4 for two rollout engines |
| Colocated | `--layout colocate` | Training and four rollout engines take turns using all 8 GPUs |
| Prefill/decode disaggregation | `--layout pd` | 4 for training, 2 for prefill, and 2 for decode |

## Requirements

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

Prepare the DAPO Math dataset and Megatron checkpoint once. Then choose
one of the three layouts below to run five GRPO steps.

```bash
python scripts/run_qwen3_4b.py prepare
```

### Non-colocated training

The trainer and both rollout engines stay in GPU memory throughout the run.
Each engine handles both prefill and decode.

```bash
python scripts/run_qwen3_4b_dynamo.py --layout dedicated --num-rollout 5
```

### Colocated training

Miles offloads the rollout engines during training and restores them with
the updated policy for the next batch.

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

## Use Dynamo in your own recipe

Pass `--router dynamo` and `--dynamo-config /path/to/dynamo.json` to
`train.py`. Set `frontend.router_mode` to `kv` for KV-aware routing.

More to come.
