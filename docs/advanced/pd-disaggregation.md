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

When prefill and decode need different GPU counts or parallelism layouts (for
example, 4-GPU TP4/EP4 prefill paired with 8-GPU TP8/EP8 decode), pass a YAML
`--sglang-config` with explicit `worker_type: prefill` and `worker_type: decode`
`server_groups`:

```yaml
sglang:
  - name: default
    server_groups:
      - worker_type: prefill
        num_gpus: 4
        num_gpus_per_engine: 4
        overrides:
          ep_size: 4
          disaggregation_transfer_backend: nixl
      - worker_type: decode
        num_gpus: 8
        num_gpus_per_engine: 8
        overrides:
          ep_size: 8
          disaggregation_transfer_backend: nixl
          disaggregation_decode_enable_radix_cache: true
```

> **Note:** When using `disaggregation_transfer_backend: nixl` with `total_kv_heads < prefill_tp < decode_tp` (for example a 2-KV-head model with TP4 prefill and TP8 decode), ensure SGLang includes the NIXL KV-group fix from `sgl-project/sglang#59196`.

## Weight Updates in PD Mode

Disaggregated PD supports the following weight-update configurations:

| Setting | Supported with PD | Notes |
|---|---|---|
| `--update-weight-transfer-mode broadcast` / `broadcast_packed` | Yes | Homogeneous and heterogeneous P/D layouts |
| `--update-weight-transfer-mode p2p` | Yes | Both Mooncake and NIXL transports, including heterogeneous P/D layouts (see [P2P Weight Transfer](/advanced/p2p-weight-transfer)) |
| `--pause-generation-mode in_place` | Yes | Pauses prefill engines before decode engines and resumes prefill before decode so in-flight KV transfers drain cleanly and decode rebootstrap sees live prefill servers |
| `--sglang-api-key` | Yes (with companion PRs) | Forwarded to both router worker registration and SGLang rebootstrap requests; requires `sgl-project/sglang#59196` and `radixark/sgl-router-for-miles#38` (stock images return `401` on authenticated PD rebootstrap) |
| `--sglang-enable-prefill-weight-versions` | Yes (with companion PRs) | Tracks per-token prefill weight versions across prefill, router merge, and decode RadixCache prefixes; requires `sgl-project/sglang#59196` and `radixark/sgl-router-for-miles#38` (stock images reject the flag at startup) |
| `--update-weight-transfer-mode p2p` with `--colocate` | No (fails at startup) | P2P weight transfer requires disaggregated trainer and rollout GPUs |
| `--fully-async --colocate` with `--pause-generation-mode in_place` or rollout FT | No (fails at startup) | Colocated `--fully-async` rejects `in_place` pausing and rollout FT (included in default `--use-fault-tolerance`); `broadcast` + `retract` without rollout FT is allowed |
| `--indep-dp` (including train FT) with PD + `p2p` | No (fails at startup) | Independent trainer cells lack cross-cell Prefill-before-Decode pause/resume coordination |
| `disk-delta` / `http-lora` / `tpu-sync` / `ici` | No (fails at startup) | Explicitly rejected for updatable PD models (`update_weights: true`) enabled via `--prefill-num-servers`, `--sglang-config`, or `--rollout-external-router-pd` (frozen PD models such as reward servers are unaffected) |
| Heterogeneous FP8 MoE scale formats across P and D | No (fails at startup) | On blockwise FP8 MoE runs where UE8M0 requant is active, prefill and decode groups must agree on MoE scale format |

During startup weight sync with `--check-weight-update-equal`, equality
comparison runs before prefill and decode cells register with the router. Under
`--ci-test`, `verify_engine_version` checks every updated rollout engine after
weight updates (excluding Megatron LoRA runs) rather than sampling one engine.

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
