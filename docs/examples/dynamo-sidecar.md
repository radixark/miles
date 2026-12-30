---
title: "Qwen3-4B GRPO with Dynamo"
description: "Qwen3-4B GRPO with Dynamo on eight GPUs, with optional prefill/decode separation or colocation."
# Generated from examples/dynamo_sidecar/README.md by scripts/tools/sync_example_docs.py. Edit that README, not this file.
---
Run five GRPO batches on 8 × H100. Miles starts the Dynamo frontend and SGLang sidecars for KV-aware routing.

```bash
python scripts/run_qwen3_4b.py prepare
python scripts/run_qwen3_4b_dynamo.py --num-rollout 5
```

Run `prepare` once to download DAPO Math and convert Qwen3-4B to Megatron format. If the driver has no visible GPU, pass `--hardware H100` to `prepare` only.
Each batch samples four answers per prompt for four prompts. Add `--enable-mis` for token-level importance sampling and rejection sampling.

| Training option | GPU allocation |
| --- | --- |
| `--layout dedicated` (default) | 4 training GPUs and two TP2 rollout engines |
| `--layout pd` | 4 training, 2 prefill and 2 decode GPUs with Mooncake KV transfer |
| `--layout colocate` | Training and four TP2 engines take turns using all 8 GPUs |

The PD and colocate runs used `--extra-args="--rollout-max-response-len 2048"`.

## Runtime requirements

- [Dynamo #21131](https://github.com/ai-dynamo/dynamo/pull/21131), which includes [#20723](https://github.com/ai-dynamo/dynamo/pull/20723).
- The [tested SGLang backport](https://github.com/AndyDai-nv/sglang/tree/miles-dynamo-59119) includes [#59119](https://github.com/sgl-project/sglang/pull/59119) adapted to [sglang-miles](https://github.com/sgl-project/sglang/tree/a0f2d89236fc73f5dbc928cf22922ee5be596019).
- Local etcd on port 2379 and NATS with JetStream on port 4222. For shared services, pass `--dynamo-config /path/to/dynamo.json` with reachable endpoints and a unique namespace.

Build SGLang and its Rust gRPC server from the revision pinned in [dynamo.json](https://github.com/radixark/miles/blob/main/examples/dynamo_sidecar/dynamo.json). The backport already resolves the conflicts with `sglang-miles`.

```bash
git clone --filter=blob:none --single-branch --branch miles-dynamo-59119 https://github.com/AndyDai-nv/sglang.git
git -C sglang checkout --detach bda122ece59b9bb93e8b999b8a3fabbadef1a059
```
