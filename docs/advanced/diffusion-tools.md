---
title: Image and Video Generation as Tools
description: Give an agent's policy image and video generation as tools whose replies show the media and give its path in the shared media directory.
---
An agent function can give its policy two tools, `generate_image` and
`generate_video`, served by frozen diffusion models in the run. A reply shows
the policy the image or clip and gives its path, so a later call can use an
image as a reference. The models are declared in `--sglang-config` as
[frozen diffusion models](/advanced/diffusion-models); video jobs are routed as
[Video Clips from a Frozen Diffusion Model](/advanced/video-generation)
describes, and the tools call the same image and video clients.

The tools work in agent functions, run by
`miles.rollout.generate_hub.agentic_tool_call.generate`. `multi_turn.generate`
takes only text tool results.

## Setup

- Declare each frozen diffusion model in `--sglang-config`. Its model entry also
  holds what the run fixes for every call to it, which the tools and the image
  and video clients read:
  - `request_defaults`: request fields every call sends unless the call sets
    the field itself, such as `width`, `height`, `num_inference_steps`,
    `guidance_scale`, or a model's own fields like H3's `task`. Left out, SGLang
    Diffusion's own defaults for the model apply.
  - `request_timeout_secs`: one image request's timeout, or one clip's whole
    deadline from submission to its file (300 and 1800 seconds when left out).
  - `max_concurrent_requests`: the tools' calls in flight to the model across
    all of a rollout's agent processes on one host; no cap when left out. It
    caps only the tools: a client a reward function builds with
    `image_generation_client` or `video_generation_client` is not counted.
  A text model refuses these fields.
- Set `--shared-media-dir` to a directory every engine and every trainer rank
  mounts. Images are written there, named by content hash, and clips are
  written there too.
- An agent function gets `models`, every model of the run with a router, by
  name: its router URL and the settings above, as plain JSON. A tool is built
  from one entry, so it works in an agent function's own process, without
  `args`.

```yaml
sglang:
  - name: policy
    server_groups:
      - {worker_type: regular, num_gpus: 1}
  - name: z-image
    model_path: /root/models/Z-Image-Turbo
    update_weights: false
    request_defaults: {width: 768, height: 768}
    max_concurrent_requests: 8
    server_groups:
      - {worker_type: regular, engine_kind: diffusion, num_gpus: 2}
  - name: h3
    model_path: /root/models/MiniMax-H3-ref2va
    update_weights: false
    request_defaults: {task: ref2va, target: {short_edge: 768, aspect_ratio: "16:9"}}
    request_timeout_secs: 1800
    max_concurrent_requests: 4
    server_groups:
      - {worker_type: regular, engine_kind: diffusion, num_gpus: 4}
```

## In an agent function

```python
import functools
import secrets

from miles.rollout.agentic.diffusion_tools import ImageTool, VideoTool
from miles.utils.http_utils import post


def h3_fields(target, seconds, reference_images):
    # MiniMax-H3 reads the length only from target; the rest of target is the entry's.
    return {"target": {**target, "duration_seconds": float(seconds)}}


async def agent(base_url, prompt, request_kwargs, metadata, models, **kwargs):
    seed = secrets.randbits(32)
    h3 = models["h3"]
    image = ImageTool(models["z-image"], seed=seed)
    video = VideoTool(
        h3,
        seed=seed,
        min_seconds=4,
        max_seconds=8,
        min_references=1,
        request_fields=functools.partial(h3_fields, h3["request_defaults"]["target"]),
    )
    tools = {tool.name: tool for tool in (image, video)}
    messages = [{"role": "user", "content": prompt}]
    for _ in range(8):
        specs = [tool.spec for tool in tools.values()]
        reply = await post(f"{base_url}/v1/chat/completions", {"messages": messages, "tools": specs, **request_kwargs})
        message = reply["choices"][0]["message"]
        messages.append(message)
        if not message.get("tool_calls"):
            break
        for call in message["tool_calls"]:
            if (tool := tools.get(call["function"]["name"])) is None:
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": f"Error: the tools are {list(tools)}"})
            else:
                messages.append(await tool.call(call))
    return {"generated_media": [media.path for tool in tools.values() for media in tool.media]}
```

- **Schemas.** Each tool's `spec` is an OpenAI function:
  `generate_image(prompt, negative_prompt?)` and
  `generate_video(prompt, seconds?, reference_images?)`. `VideoTool`'s carries
  its `min_seconds`, `max_seconds`, `min_references` and `max_references`, and
  requires `reference_images` when `min_references` is at least 1. These are
  the only settings a tool takes: what the run fixes, such as the image size
  and the steps, is in the model's `--sglang-config` entry.
- **Model fields.** `request_fields(seconds, reference_images)` returns a video
  model's own request fields for each call, from the length and references
  already checked against the tool's limits; they win over the entry's
  `request_defaults`, a whole field at a time. So the H3 example copies the
  entry's `target` and sets only its `duration_seconds`, and the size and
  aspect ratio stay in the config. The H3 example above is for the `ref2va` checkpoint that
  [Video Clips from a Frozen Diffusion Model](/advanced/video-generation)
  launches: 4 to 15 seconds, taken only from `target.duration_seconds`, and at
  least one reference image, which an earlier `generate_image` reply can
  supply. Prompt-only clips (`t2va`) are served by H3's `fl2va` checkpoint, a
  model of its own. Define the function at module level, or a
  `functools.partial` of one, when the agent runs in an agent process.
- **Replies.** A successful call returns a `tool` message whose content is an
  `image_url` or `video_url` part holding the file's absolute path, then a text
  part giving that path.
- **Seeds.** The policy never picks a seed. The n-th request a tool sends,
  counting from 0, uses `(seed + n) % 2**32`, and a retry resends the same
  seed. Give each episode its own seed, as `secrets.randbits(32)` does:
  the samples of a group share a prompt, so a seed derived from it would give
  them the same media.
- **Record.** Each tool's `media` lists each file it made, with its kind,
  seed and tool call id, for the agent to hand to its reward function. Its
  `errors` lists each call answered with an error, below.

## Errors

- **The policy reads it, and the episode goes on:** an unknown tool, arguments
  that are not a JSON object, a missing, unexpected or invalid argument, a
  reference image that is not a file in the shared media directory, and a
  request the engine refuses (a 4xx). The reply is a text `tool` message
  starting with `Error:`, and the tool's `errors` gets a `ToolError` with the tool,
  the cause (`arguments`, or `refused` by the engine) and the message.
- **A refusal may be the run's, not the policy's.** The engine refuses a
  setting the run fixes, such as a `request_defaults` value or a `request_fields` value,
  the same way it refuses a bad prompt, and every call then fails. Each
  refusal is logged as a warning with the engine's answer; count the tools'
  `errors` in the agent's metadata or reward to see it in a run.
- **The episode ends:** when an engine stays unavailable through its retries or
  deadline, answers with something that is not the media asked for, or the
  media cannot be saved in the shared media directory, the call
  raises `InfraAbort` with exit status `DiffusionUnavailable`. Let it propagate:
  the generate function discards the episode's sample and the group is dropped,
  unscored by `--group-rm`. An ordinary exception an agent function raises
  still trains what it collected; any `InfraAbort` discards it.

## Limits

- `max_concurrent_requests` bounds the tools' calls in flight for each model
  across all of a rollout's agent processes on one host, holding a slot for a
  whole call, retries included.
- A turn that waits for a clip can take minutes; session and rollout timeouts
  must allow it.
