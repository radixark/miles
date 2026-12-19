"""Agent functions that use the diffusion tools, module-level so that an agent process imports them as a real agent."""

import functools
from collections.abc import Mapping
from typing import Any

import imageio_ffmpeg

from miles.rollout.agentic.diffusion_tools import ImageTool, VideoTool


def h3_fields(target: Mapping[str, Any], seconds: int, reference_images: tuple[str, ...]) -> dict:
    """MiniMax-H3's per-call field: it reads the length only from ``target``, whose rest is the model entry's."""
    return {"target": {**target, "duration_seconds": float(seconds)}}


def h3_tool(model: Mapping[str, Any], *, seed: int = 0, media_dir: str | None = None) -> VideoTool:
    return VideoTool(
        model,
        seed=seed,
        min_seconds=4,
        max_seconds=8,
        min_references=1,
        request_fields=functools.partial(h3_fields, model["request_defaults"]["target"]),
        media_dir=media_dir,
    )


async def answer_image_call(*, model: dict, seed: int, tool_call: dict, media_dir: str, **kwargs) -> dict:
    return await ImageTool(model, seed=seed, media_dir=media_dir).call(tool_call)


async def answer_and_decode_clip(*, model: dict, tool_call: dict, media_dir: str, **kwargs) -> dict:
    """Answers a ``generate_video`` call and decodes the clip its reply names, in this agent's own process."""
    reply = await h3_tool(model, media_dir=media_dir).call(tool_call)
    path = reply["content"][0]["video_url"]["url"]
    frames = imageio_ffmpeg.read_frames(path)
    meta = next(frames)
    return {"reply": reply, "size": list(meta["size"]), "frames": sum(1 for _ in frames)}


async def report_models(*, models: dict, **kwargs) -> dict:
    return {"models": models}


async def paint_and_report(*, models: dict, **kwargs) -> list[str]:
    """Asks the run's ``painter`` model for one image in the run's shared media directory and returns its path."""
    tool = ImageTool(models["painter"], seed=0)
    await tool.call({"id": "call-0", "function": {"name": "generate_image", "arguments": '{"prompt": "a red cube"}'}})
    return [media.path for media in tool.media]


async def paint_one_image(*, models: dict, **kwargs) -> None:
    """An agentic_tool_call agent that asks the run's ``painter`` model for one image."""
    tool = ImageTool(models["painter"], seed=0)
    await tool.call({"id": "call-0", "function": {"name": "generate_image", "arguments": '{"prompt": "a red cube"}'}})
