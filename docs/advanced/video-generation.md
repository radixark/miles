---
title: Video Clips from a Frozen Diffusion Model
description: Ask a frozen SGLang Diffusion video model in the run for a clip, through the Miles router's video job routes, and get back its path in a shared directory.
---
An agent or reward function can ask a frozen video model in the run for a clip
and get back the clip's file path. The model is a diffusion model in
`--sglang-config`, declared as
[a frozen diffusion model](/advanced/diffusion-models),
and served by `sglang.multimodal_gen`. This page covers how its jobs are
routed, the client, and its limits.

## Jobs stay on the engine that took them

SGLang serves video as asynchronous jobs on `/v1/videos`: a submission answers
at once with a job id, and the job is then polled, downloaded and deleted by
that id. A job exists only in the memory of the engine that took it, so the
Miles router (`--router miles`) handles these routes itself:

- A submission goes to the engine with the fewest active requests, and an
  accepted job counts as one of them until a poll of its status shows it
  `completed` or `failed` or the engine no longer has it, or nobody has polled
  it for ten minutes. A job deleted before it ends may still be running, so it
  counts for ten minutes after its delete.
- A poll, a download (`/v1/videos/{id}/content`) or a delete goes to the engine
  that took the job. An id the router does not know answers 404 without
  reaching any engine.
- While that engine is dead or unreachable, the router answers 503. Removing an
  engine from the router forgets its jobs, which then answer 404.
- A submission whose engine refuses the connection goes to the next engine,
  since no job was made.

`GET /list_video_jobs` on the router lists, per engine, the jobs counted as its load,
the jobs it tracks by id, the deleted ones still counted, and the jobs it has
accepted since the router started.

## Engines on several GPUs

A diffusion group's `num_gpus_per_engine` may be anything up to one node's
GPUs; Miles gives the engine all of them and sets its `num_gpus`. How the
engine splits its work over them is SGLang's choice unless the group's
`overrides` set it. MiniMax-H3, for example, runs one engine on two GPUs with
Ulysses sequence parallelism:

```yaml
  - name: h3
    model_path: MiniMaxAI/MiniMax-H3
    update_weights: false
    server_groups:
      - {worker_type: regular, engine_kind: diffusion, num_gpus: 4, num_gpus_per_engine: 2,
         overrides: {model_variant: ref2va, ulysses_degree: 2}}
```

## Asking for a clip

```python
from miles.rollout.generate_utils.video_generation import VideoRequest, video_generation_client

client = video_generation_client(args, "h3", clip_dir="/shared/clips")
path = await client.generate_video(
    VideoRequest(
        prompt=prompt,
        seed=seed,
        seconds=5,
        reference_images=("/shared/refs/cat.png",),
        num_inference_steps=30,
        fields={"target": {"short_edge": 768, "aspect_ratio": "16:9", "duration_seconds": 5.0}},
    )
)
```

The client submits the job through the model's router with `output_path` set
to `clip_dir`, polls it every `poll_interval_secs`, deletes it, and returns the
clip's path in `clip_dir`. Where the engine's node mounts `clip_dir`, that is
the file the engine wrote. Otherwise, before deleting the job, the client
fetches the clip through the router's `GET /v1/videos/{id}/content` and writes
it to `clip_dir` as `<job id>.mp4`, so a diffusion node needs the shared mount
only to read reference images. Without the mount the engine still writes the
clip at the same path on its own disk, and SGLang makes that directory when it
accepts the job, so the engine must be able to create `clip_dir` locally or
every submission fails. `clip_dir` must be a directory that every other node
mounts, since only paths travel.

- **Media.** Reference images and the first and last frames go as SGLang's
  `conditions` list, the form its MiniMax-H3 pipeline reads (keyframes at
  frame 0 and -1, then references); a control video goes as SGLang's
  `video_path`. Paths must be absolute.
- **Model fields.** `fields` carries the model's own request fields for this
  call, such as H3's `target` and `reference_resize_mode`; it may not set what
  the client sets itself.
- **Run settings.** `video_generation_client` reads the model's
  `--sglang-config` entry: its `request_defaults` (here H3's `task: ref2va`)
  go into every request whose own fields leave them unset, and its
  `request_timeout_secs` is the deadline (1800 s when unset). Keyword
  arguments to the factory win over the entry, as in
  [Image and Video Generation as Tools](/advanced/diffusion-tools).
- **Seeds.** The seed must be in `[0, 2**32)`. Every retry resubmits the same
  body, seed included.
- **Errors.** A 4xx at submission raises `VideoGenerationRefused`, a
  `NonRetryableError`, and is not retried. A 5xx, a broken connection, a
  timeout, a `failed` job, a job the router no longer knows, a completed job
  whose clip is neither a file in `clip_dir` here nor fetched through
  `/content`, or more than `max_poll_failures` failed polls in a row fails the
  attempt, and the client
  deletes that attempt's job. A fetched clip that cannot be written to
  `clip_dir` raises `VideoGenerationUnavailable` at once, without resubmitting. After `max_retries` retries, or once
  `deadline_secs` has passed since the call began, the client raises
  `VideoGenerationUnavailable`, which a reward function can turn into a `None`
  reward. Retry backoff stays within the deadline; deleting the last job may
  take up to 5 s past it. An unknown model name raises `NonRetryableError`,
  never falling back to the policy's router.

## Known limits

- In SGLang builds whose delete does not cancel the job, such as `de700e69`, a
  job the client deletes before it finishes keeps running on its engine. The
  router counts it for ten minutes after the delete, which may be shorter or
  longer than it actually runs.
- A submission that times out may have made a job nobody polls; the router
  stops counting it after ten minutes.
- A clip fetched from an engine without the shared mount stays on that node's
  disk as well: SGLang's delete does not remove the file.
- The client does not map a model's own prompt conventions, such as H3's
  `<Subject k>` reference lines; the caller writes the prompt.
