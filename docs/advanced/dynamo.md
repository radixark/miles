---
title: RL Training with Miles and NVIDIA Dynamo
description: Train Qwen3-4B with GRPO using Miles and NVIDIA Dynamo on dedicated GPUs, colocated GPUs, or separate prefill and decode engines.
---

Miles runs the RL training loop and manages the SGLang engines that generate
samples. NVIDIA Dynamo dispatches rollout requests to those engines. In
synchronous training, Miles scores the responses, trains the policy, and
updates the engines before the next batch.

## Choose a training layout

These three synchronous GRPO runs used Qwen3-4B on one node with eight
H100 80 GB GPUs. Each step sampled four answers to each of four DAPO Math
prompts, for 16 training samples. Each SGLang engine used two GPUs (TP2).

| Layout | Training GPUs | Rollout GPUs | Steps completed | Samples |
| --- | --- | --- | ---: | ---: |
| [Non-colocated](#non-colocated-training) | 4 | 4 across two engines | 500 | 8,000 |
| [Colocated](#colocated-training) | 8 | Same 8 across four engines | 50 | 800 |
| [Prefill/decode disaggregation](#prefill-and-decode-disaggregation) | 4 | 2 for prefill and 2 for decode | 5 | 80 |

All three runs completed every request on the first attempt. The runs used
different response limits and durations to check each layout independently.

## Set up the runtime

* Use one model with Miles-managed SGLang engines and the standard
  [single-turn or multi-turn generate function](/user-guide/generate-endpoint).
  Session servers, dedicated evaluation engines, and evaluation snapshots
  are unsupported.
* Install a Dynamo build with controller-managed sidecar registration and an
  SGLang build with the Rust gRPC server and `WatchEngineState`. The example
  below uses [Dynamo](https://github.com/ai-dynamo/dynamo/commit/95bfd880b233c11a228df490ac2aee13b225b1b2)
  and the [SGLang backport for Miles](https://github.com/AndyDai-nv/sglang/commit/bda122ece59b9bb93e8b999b8a3fabbadef1a059).
  The `pins` field records the source revisions. Miles does not install them.
* For this example, start etcd on port 2379 and NATS with JetStream on port
  4222. The loopback addresses below assume the frontend, engines, and both
  services share a network namespace. Across nodes or pods, use addresses
  reachable from the frontend and every engine.

### Configure Dynamo

Save this as `dynamo.json` and give each concurrent job a unique `namespace`
so the frontend discovers only that job's engines.

```json
{
  "namespace": "grpo-run-01",
  "discovery": {
    "backend": "etcd",
    "endpoints": [{"host": "127.0.0.1", "port": 2379}]
  },
  "nats_server": "nats://127.0.0.1:4222",
  "pins": {
    "dynamo": "95bfd880b233c11a228df490ac2aee13b225b1b2",
    "sglang": "bda122ece59b9bb93e8b999b8a3fabbadef1a059",
    "sglang_branch": "sglang-miles"
  },
  "sidecar": {"env": {"SGLANG_RUST_SERVER": "1"}},
  "frontend": {"router_mode": "kv"}
}
```

## Run Qwen3-4B GRPO

The commands use the [Qwen3-4B GRPO recipe](https://github.com/radixark/miles/tree/3423bbefe448f5126a1dc28358acc8227e14b683/examples/dynamo_sidecar).
If your checkout lacks the [launcher](https://raw.githubusercontent.com/radixark/miles/3423bbefe448f5126a1dc28358acc8227e14b683/scripts/run_qwen3_4b_dynamo.py),
save it as `scripts/run_qwen3_4b_dynamo.py`. Run from the Miles repository
root on the GPU node. Prepare the dataset and Megatron checkpoint once.

```bash
python scripts/run_qwen3_4b.py prepare
```

Choose one layout below. For a short check, set `--num-rollout 5`. The
commands use the step counts, response limits, and checkpoint intervals
from the runs in the table.

### Non-colocated training

Use separate GPUs to keep the trainer and rollout engines resident in memory.
Each rollout engine handles both prefill and decode. The 500-step run used
a 4,096-token response limit. Both engines received all 500 weight updates,
and the trainer saved four checkpoints.

```bash
python scripts/run_qwen3_4b_dynamo.py --layout dedicated \
  --dynamo-config "$PWD/dynamo.json" --num-rollout 500 \
  --extra-args="--save-interval 125"
```

### Colocated training

Use the full node for each phase in turn. Miles offloads the rollout engines
for training and restores them for the next rollout. Keep
`--update-weights-interval 1` so all four engines can serve the updated policy
after each handoff. In this run all four engines returned to service after
each of the 50 updates. Colocation requires synchronous training with Dynamo.

```bash
python scripts/run_qwen3_4b_dynamo.py --layout colocate \
  --dynamo-config "$PWD/dynamo.json" --num-rollout 50 \
  --extra-args="--rollout-max-response-len 2048 --save-interval 50"
```

### Prefill and decode disaggregation

Keep four GPUs for training and split the other four between two engines.
The prefill engine processes each prompt and transfers its KV cache to the
decode engine through Mooncake. All 80 requests in this run used both engines.

```bash
python scripts/run_qwen3_4b_dynamo.py --layout pd \
  --dynamo-config "$PWD/dynamo.json" --num-rollout 5 \
  --extra-args="--rollout-max-response-len 2048"
```

Dynamo supports [PD disaggregation](/advanced/pd-disaggregation) with
synchronous training, dedicated rollout GPUs, and `SGLANG_RUST_SERVER=1`
in `sidecar.env`.

## Adapt an existing training recipe

`--layout` belongs to the example launcher. In your own recipe, pass
`--router dynamo --dynamo-config /path/to/dynamo.json` to `train.py`.
Set `frontend.router_mode` in the JSON and remove any `--sglang-router-policy`.
For the layouts above, use the following Miles arguments.

| Layout | Arguments for `train.py` |
| --- | --- |
| Non-colocated | `--actor-num-gpus-per-node 4 --rollout-num-gpus 4 --rollout-num-gpus-per-engine 2` |
| Colocated | `--colocate --actor-num-gpus-per-node 8 --rollout-num-gpus-per-engine 2 --update-weights-interval 1` |
| PD | Start with the non-colocated arguments and add `--prefill-num-servers 1 --sglang-disaggregation-transfer-backend mooncake --pause-generation-mode in_place`. |

## How a training step works

At startup Miles launches a Dynamo frontend and a sidecar for each SGLang
engine. Each synchronous training step then follows the same sequence.

1. **Generate.** Rollout workers send `/generate` requests to the frontend.
   With `router_mode` set to `kv`, Dynamo can reuse cached prompt prefixes
   across samples by choosing an engine that already holds them.
2. **Train.** Miles collects the tokens and log probabilities from the
   response stream, scores the answers, and computes GRPO advantages within
   each group of four answers. The trainer uses the resulting batch to
   update the policy.
3. **Publish weights.** Miles withdraws the engines from discovery and
   updates their weights directly. An engine can serve again once its
   sidecar reports that it is ready and its weight version matches the
   trainer's completed update.

## Check that engines are serving

The frontend can start before the first weight sync.
If the frontend is up but no requests reach an engine, set `DYN_SYSTEM_HOST`
and `DYN_SYSTEM_PORT` in your shell to the values in that engine's launch
command. Query the sidecar during rollout.

```bash
curl -sS -H 'Content-Type: application/json' -d '{}' \
  "http://${DYN_SYSTEM_HOST}:${DYN_SYSTEM_PORT}/engine/admission/status"
```

* If `engine_ready` is false, check that the SGLang Rust server started and
  the sidecar can reach its gRPC listener.
* If `engine_ready` is true but `admitted` is false, compare
  `observed.weight_version` with the trainer's last completed update.
  This state is expected before the first weight sync and during updates.
* If `admitted` and `published` are both true, check that the frontend and
  sidecar use the same namespace and discovery endpoints.
