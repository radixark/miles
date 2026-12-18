---
title: PD Disaggregation
description: Separate prefill and decode pools so each is sized for its workload.
---
In a typical SGLang deployment, every engine handles both **prefill** (the
one-shot forward over the prompt) and **decode** (the per-token autoregressive
loop). The two phases have different compute profiles:

This page covers separation inside the rollout deployment. To separate policy
training from rollout inference, see [Disaggregated RL Rollout](/advanced/disaggregated-rollout).

| Phase | Compute pattern | Bottleneck |
|---|---|---|
| Prefill | Long sequence × full batch | FLOPs |
| Decode | One token × batch | Memory bandwidth |

Mixing them in one engine means each engine is sized for the worse case.
PD disaggregation splits them into two pools, each sized for its own workload.

## Enable

```bash
--prefill-num-servers 2
```

`--prefill-num-servers` is a Miles-native flag added by
`add_prefill_decode_disaggregation_arguments` in `miles/utils/arguments.py`.
When set, `resolve_sglang_config` in
`miles/backends/sglang_utils/sglang_config.py` dedicates that many SGLang
servers to prefill, with the rest used for decode.

`--prefill-num-servers` is mutually exclusive with the `sglang_config`
attribute (the YAML `server_groups` config), and also cannot be combined
with external rollout engines (`--rollout-external-engine-addrs`); a PD
external fleet declares itself with `--rollout-external-router-pd` instead
(`arguments.py`).

### Heterogeneous pools via `--sglang-config`

For a TP4/EP4 prefill engine and a TP8/EP8 decode engine, allocate
`--rollout-num-gpus 12` and pass the following file via `--sglang-config`.
On eight-GPU nodes, start the rollout allocation at a node boundary and place
the eight-GPU decode engine first. It fills the first node. The four-GPU
prefill engine occupies the first half of the next node. Use separate GPUs
for training.

```yaml
sglang:
  - name: default
    server_groups:
      - worker_type: decode
        num_gpus: 8
        num_gpus_per_engine: 8
        overrides:
          ep_size: 8
          disaggregation_transfer_backend: nixl
          disaggregation_decode_enable_radix_cache: true
      - worker_type: prefill
        num_gpus: 4
        num_gpus_per_engine: 4
        overrides:
          ep_size: 4
          disaggregation_transfer_backend: nixl
```

> **Note:** When using `disaggregation_transfer_backend: nixl` with `total_kv_heads < prefill_tp < decode_tp` (for example a 2-KV-head model with TP4 prefill and TP8 decode), ensure SGLang includes the NIXL KV-group fix from `sgl-project/sglang#59196`.

## Weight Updates in PD Mode

Check the Miles revision on both the driver and trainer before using this table.
The table assumes [#5489](https://github.com/radixark/miles/pull/5489)
and its parent changes. In particular, [#5482](https://github.com/radixark/miles/pull/5482)
orders control operations for all transports and [#5486](https://github.com/radixark/miles/pull/5486)
compares FP8 scale formats across groups. Worker authentication and startup verification have
separate prerequisites below.

| Setting | Supported with PD | Conditions |
|---|---|---|
| `broadcast` or `broadcast_packed` | Yes | Use separate GPUs for packed transfers. The trainer must pack mixed-dtype buckets and every prefill and decode receiver must support unpacking them. MXFP4 routed experts on separate GPUs require `broadcast_packed`. Both modes require [fault tolerance](/advanced/fault-tolerance) to be disabled for `rollout` and `weight_update`. |
| `--update-weight-transfer-mode p2p` | Yes | Use Mooncake or NIXL on separate GPUs with rollout `pp_size: 1`. This mode excludes [LoRA](/advanced/lora). See [P2P Weight Transfer](/advanced/p2p-weight-transfer). |
| `--pause-generation-mode in_place` | Yes | Prefill pauses before decode and resumes first so decode can reconnect. The ongoing requests retain their KV cache. |
| `--sglang-api-key` | With matching builds | [Miles #5491](https://github.com/radixark/miles/pull/5491) sends the worker key during registration. [Router #38](https://github.com/radixark/sgl-router-for-miles/pull/38) and [SGLang #59196](https://github.com/sgl-project/sglang/pull/59196) are also required for authenticated forwarding and rebootstrap. Prefill must accept the key that decode sends during rebootstrap. |
| `--sglang-enable-prefill-weight-versions` | Limited | The router merges spans in top-level metadata on non-streaming responses. Chat sessions read choice-level metadata and can miss those spans. Disable HiCache and decode KV offload. When decode reuses transferred KV across updates, the recorded version may reflect the receiver's version and understate `prefill_lag`. |
| `--fully-async --colocate` with `in_place` or rollout fault tolerance | No | Colocation has additional backend and offload constraints. Choose separate GPUs for the example above. |
| `--indep-dp` (including training fault tolerance) with PD P2P | No | Independent trainers cannot coordinate prefill and decode during partial updates. |
| `disk-delta`, `http-lora`, `tpu-sync`, `ici` | No | The restrictions apply to updatable PD models. A frozen PD reward model alone does not restrict the actor's transfer mode. |
| Different FP8 MoE scale formats | No | When UE8M0 requantization applies to blockwise FP8 experts, both pools must accept the same scale format. Different backends can still select the same format. |

With [Miles #5493](https://github.com/radixark/miles/pull/5493) and
`--check-weight-update-equal`, startup compares the updated cells before
registering them with the router. If any trainer resumes a training checkpoint,
Miles disables the comparison because the initial HF weights no longer match.
The parent change
[#5492](https://github.com/radixark/miles/pull/5492) checks each engine
passed to `verify_engine_version` under `--ci-test`. Megatron LoRA skips that
version check. Matching version labels alone do not establish tensor equality.

## When PD is worth it

* Long prompts (≥ 4K). Prefill dominates total latency.
* High decode batch sizes. Decode is memory-bandwidth bound.
* MoE models. Decode benefits disproportionately from EP scaling that prefill
  does not need.

For typical post-training with 1–2K prompts, the routing and KV-transfer
overhead can outweigh the speedup. Measure first.

## How requests flow

```mermaid
flowchart LR
    P[Prompt] --> Router
    Router -->|prefill request| Prefill[Prefill pool]
    Prefill -->|KV cache + first token| Router
    Router -->|decode request + KV| Decode[Decode pool]
    Decode -->|stream tokens| Router
    Router --> Out[Response]
```

The KV cache produced by the prefill pool is migrated to the decode pool.
SGLang handles the cache transfer when the
[SGLang Model Gateway](https://docs.sglang.io/advanced_features/sgl_model_gateway.html)
fronts the engines (PD support is a feature of the SGLang router).

## Sizing the pools

A starting heuristic:

```
prefill_servers = ceil(rollout_qps × avg_prompt_tokens / single_engine_prefill_tps)
decode_servers  = N - prefill_servers
```

Without measurements, start at `prefill_num_servers = N / 4` and adjust based
on observed queueing:

| Symptom | Action |
|---|---|
| Prefill queue backing up | Increase `prefill_num_servers` |
| Decode latency creeping up | Decrease `prefill_num_servers` |
| Both queues growing | Scale up both pools, then revisit the ratio |

## Pairs with

* [DeepSeek-V3.2 recipe](/models/deepseek/deepseek-v3-2). PD is a clear win at
  671B scale.
* [Speculative decoding](/advanced/speculative-decoding). Both are SGLang-side
  features; pool sizing should account for the verify-batch size when
  speculative is on.

## When PD is not useful

* Short prompts (under ~1K tokens). Prefill is already cheap.
* Single-node setups. Pool boundaries do not help.
* Highly variable workloads. Fixed pool sizes are wasteful.
