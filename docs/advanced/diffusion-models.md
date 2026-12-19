---
title: A Frozen Diffusion Model in the Run
description: Serve a frozen SGLang Diffusion image generator as one more model in --sglang-config, beside the text policy, for reward functions and tools to call.
---
A run can serve a frozen SGLang Diffusion model beside its text policy: one
more model in `--sglang-config`, launched, routed and stopped with the run, and
never trained. A reward function or a tool asks it for images through the
model's router.

## In `--sglang-config`

A model whose server groups set `engine_kind: diffusion` is served by
`sglang.multimodal_gen` instead of a text engine. The policy comes first, since
the first model's router is the run's default:

```yaml
sglang:
  - name: policy
    server_groups:
      - {worker_type: regular, num_gpus: 1}
  - name: generator
    model_path: /root/models/Z-Image-Turbo
    update_weights: false
    server_groups:
      - {worker_type: regular, engine_kind: diffusion, num_gpus: 5}
```

Each GPU of the group runs one engine. A group's `overrides` reach
`sglang.multimodal_gen` as its own server options (for example
`batching_max_size`); Miles sets the engine's GPU and ports itself.

Argument parsing rejects a diffusion model that breaks any of these rules:

- `update_weights: false`; weight updates skip the generator.
- It is not the first model, and not named `eval`.
- Every server group sets `engine_kind: diffusion` and `worker_type: regular`.
- One GPU per engine, and no `--colocate`.
- `--router miles`, the router with an image route.
- `overrides` do not set `num_gpus`, `master_port` or `scheduler_port`.

The engine has no pause, abort or cache-flush routes, so the rollout server
leaves a diffusion model's engines out of pause, continue, flush and abort, and
images in flight during a policy weight update finish. The policy's request cap
counts text engines only.

## Known limits

- A diffusion cell's restart under fault tolerance is untested.
- Out of scope: diffusion engines spanning nodes and training the diffusion
  model.
