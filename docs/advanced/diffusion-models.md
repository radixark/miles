---
title: A Frozen Diffusion Model in the Run
description: Serve a frozen SGLang Diffusion image generator as one more model in --sglang-config, beside the text policy, for reward functions and tools to call.
---
A run can serve a frozen SGLang Diffusion model beside its text policy: one
more model in `--sglang-config`, launched, routed and stopped with the run, and
never trained. A reward function asks it for images through the model's router.

## In `--sglang-config`

A model whose server groups set `engine_kind: diffusion` is served by
`sglang.multimodal_gen` instead of a text engine. The run's default router is
the first policy model's, and the policy is listed first here:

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

Each engine takes the group's `num_gpus_per_engine` GPUs (one by default) on
one node. A group's `overrides` reach `sglang.multimodal_gen` as its own server
options (for example `batching_max_size`, or `ulysses_degree` to split an engine
over its GPUs); Miles sets the engine's GPUs and ports itself.

Argument parsing rejects a diffusion model that breaks any of these rules:

- `update_weights: false`; weight updates skip the generator.
- It is not the first model, and not named `eval`.
- Every server group sets `engine_kind: diffusion` and `worker_type: regular`.
- An engine's GPUs fit on one node, each group's `num_gpus` is a whole number of engines, and no `--colocate`.
- `--router miles`, the router with an image route.
- `overrides` do not set `num_gpus`, `master_port` or `scheduler_port`.

The engine has no pause, abort or cache-flush routes, so the rollout server
leaves a diffusion model's engines out of pause, continue, flush and abort, and
images in flight during a policy weight update finish. A diffusion model has the
`diffusion` role, and the policy's request cap counts only engines with the
`policy` role (see `role` in `--sglang-config`).

## Engines on several GPUs

A diffusion group's `num_gpus_per_engine` may be anything up to one node's
GPUs; Miles gives the engine all of them and sets its `num_gpus`. How the
engine splits its work over them is SGLang's choice unless the group's
`overrides` set it, such as `ulysses_degree` for Ulysses sequence parallelism.

## Asking for an image

A reward function asks the generator for one PNG through the model's router:

```python
from miles.rollout.generate_utils.image_generation import ImageRequest, image_generation_client

client = image_generation_client(args, "generator", timeout_secs=600)
png = await client.generate_image(ImageRequest(prompt=rewrite, seed=seed, width=512, height=512))
```

The client posts to SGLang's `/v1/images/generations` and checks that the answer
is a PNG of the size the request sent: each of `width` and `height` the request
sets, from the call or the model's defaults, must match. A 4xx answer
(`ImageGenerationRefused`), an unknown model name or a wrong size raises
`NonRetryableError`, which stops the run. A 5xx answer, a broken connection or
a timeout is retried (`max_retries`, default 3) and then raises
`ImageGenerationUnavailable`, which a reward function turns into a `None`
reward, so the missing-reward filter drops the sample's group.
`max_concurrency` caps the client's requests in flight; unset, nothing caps
them.

`image_generation_client` also reads the model's `--sglang-config` entry:

```yaml
  - name: generator
    model_path: /root/models/Z-Image-Turbo
    update_weights: false
    request_defaults: {width: 512, height: 512, num_inference_steps: 9}
    request_timeout_secs: 600
    server_groups:
      - {worker_type: regular, engine_kind: diffusion, num_gpus: 5}
```

Its `request_defaults` fill the request fields the call leaves `None`, and its
`request_timeout_secs` is the timeout (300 s when unset); keyword arguments to
the factory win. Only a diffusion model takes these settings, and the defaults
may not set what the client sets itself (`prompt`, `seed`, `n`,
`response_format`, `output_format`). Code holding a model's entry from
`miles.rollout.sglang_rollout.model_entry` builds the same client with
`ImageGenerationClient.for_model(entry)`.

With engine batching off, the default, the same request gives the same bytes:
the seed fixes the image. Z-Image-Turbo rounds sizes to a multiple of 16, so
keep width and height multiples of 16.

## Known limits

- A diffusion cell's restart under fault tolerance is untested.
- Out of scope: diffusion engines spanning nodes and training the diffusion
  model.
- A 200 answer that breaks SGLang's format in one of two ways is not stopped as
  it should be: non-ASCII text in `b64_json` raises a bare `ValueError` (the
  group is dropped instead of the run stopping), and a 24-byte answer ending
  right after the PNG header's width and height passes the size check.
