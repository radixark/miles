---
title: Dynamo Routing
description: Route rollout requests through NVIDIA Dynamo and keep SGLang engines on the trainer's policy version during weight updates.
---

When a rollout samples several answers to the same prompt, each answer
starts with the same prefix. With KV-aware routing, NVIDIA Dynamo can
prefer an SGLang engine that has already cached that prefix, reducing
repeated prefill work.

With `--router dynamo`, Miles starts a Dynamo frontend and one sidecar per
SGLang engine. The rollout worker sends `/generate` to the frontend. The
selected sidecar calls its local SGLang engine over gRPC. Miles collects
the streamed tokens and log probabilities into the usual `Sample`.
Weight updates go directly from the trainer to the engines.

## Requirements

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

## Enable Dynamo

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

Pass both flags to `train.py`. Set the routing policy in
`frontend.router_mode` and remove any `--sglang-router-policy` from the recipe.
Miles assigns the gRPC and KV event ports.

```bash
--router dynamo --dynamo-config /path/to/dynamo.json
```

For example, the [Qwen3-4B launcher](https://github.com/radixark/miles/blob/main/scripts/run_qwen3_4b.py)
shares eight GPUs between training and rollout. Run from the repository root
with `dynamo.json` in the current directory on the GPU node.

```bash
python scripts/run_qwen3_4b.py prepare
python scripts/run_qwen3_4b.py train \
  --extra-args="--router dynamo --dynamo-config $PWD/dynamo.json --num-rollout 5"
```

## Choose the GPU layout

With `--colocate`, training and rollout take turns on the same GPUs. Use
synchronous training and keep `--update-weights-interval 1` so Miles can
return the engines to service after each offload.

For dedicated rollout GPUs, start from a recipe without `--colocate`. On an
eight-GPU node, these settings give the trainer four GPUs and run two
tensor-parallel engines on the other four.

```bash
--actor-num-nodes 1 --actor-num-gpus-per-node 4 \
--rollout-num-gpus 4 --rollout-num-gpus-per-engine 2
```

By default each engine handles both prefill and decode. To dedicate one
engine to each phase, add the following flags. Dynamo supports
[prefill/decode disaggregation](/advanced/pd-disaggregation) with synchronous
training, dedicated rollout GPUs, and `SGLANG_RUST_SERVER=1` in `sidecar.env`.

```bash
--prefill-num-servers 1 \
--sglang-disaggregation-transfer-backend mooncake \
--pause-generation-mode in_place
```

## Check that engines are serving

The frontend can start before any engine is ready. Before a weight update,
Miles withdraws each engine from discovery. SGLang pauses generation while
the trainer updates the weights. Miles admits an engine again once its
sidecar reports that the engine is ready and its weight version matches
the trainer's completed update.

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
