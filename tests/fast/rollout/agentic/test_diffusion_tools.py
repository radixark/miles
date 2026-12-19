import asyncio
import json
import os
import subprocess
import sys

import imageio_ffmpeg
import numpy as np
import pytest
from PIL import Image
from pydantic import TypeAdapter
from sglang.srt.entrypoints.openai.protocol import Tool
from tests.ci.ci_register import register_cpu_ci
from tests.fast.rollout.generate_utils import test_video_generation

from miles.rollout.agentic import diffusion_tools
from miles.rollout.agentic.agent_function import call_agent_function
from miles.rollout.agentic.diffusion_tools import GeneratedMedia, ImageTool, ToolError, VideoTool
from miles.rollout.agentic.errors import InfraAbort
from miles.utils.media_refs import SHARED_MEDIA_DIR_ENV_VAR, collect_media_refs
from miles.utils.test_utils import diffusion_tool_agents as agents
from miles.utils.test_utils.mock_image_engine import MockImageEngine, ScriptedReply, png_bytes
from miles.utils.test_utils.mock_video_engine import CLIP_BYTES

register_cpu_ci(est_time=70, suite="stage-b-cpu", labels=["rollout"])

# the video engines behind a real Miles router
video_env = test_video_generation.make_env

_H3_DEFAULTS = {"task": "ref2va", "target": {"short_edge": 768, "aspect_ratio": "16:9"}}


def _model(name: str, url: str, **settings) -> dict:
    """One entry of an agent function's ``models``, as ``agentic_tool_call`` hands it over."""
    defaults = {"request_defaults": {}, "request_timeout_secs": None, "max_concurrent_requests": None}
    return {"name": name, "url": url, **defaults, **settings}


def _painter(url: str, **settings) -> dict:
    return _model("painter", url, **{"request_defaults": {"width": 64, "height": 32}, **settings})


def _image(url: str, tmp_path, seed: int = 0) -> ImageTool:
    return ImageTool(_painter(url), seed=seed, media_dir=str(tmp_path))


def _video(url: str, tmp_path, seed: int = 0) -> VideoTool:
    model = _model("director", url, request_timeout_secs=30.0)
    return VideoTool(model, seed=seed, min_seconds=2, max_seconds=5, max_references=1, media_dir=str(tmp_path))


def _h3(url: str, tmp_path, seed: int = 0) -> VideoTool:
    return agents.h3_tool(_model("h3", url, request_defaults=_H3_DEFAULTS), seed=seed, media_dir=str(tmp_path))


def _call(name: str, arguments, call_id: str = "call-1") -> dict:
    arguments = arguments if isinstance(arguments, str) else json.dumps(arguments)
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


@pytest.fixture(autouse=True)
def no_retries(monkeypatch):
    monkeypatch.setattr(diffusion_tools, "_MAX_RETRIES", 0)


@pytest.fixture
def image_engine():
    engines: list[MockImageEngine] = []

    def make(*replies: ScriptedReply) -> MockImageEngine:
        engines.append(MockImageEngine(list(replies)))
        return engines[-1]

    yield make
    for engine in engines:
        engine.close()


async def test_the_specs_are_sglang_tools(tmp_path):
    image, video = _image("http://127.0.0.1:1", tmp_path), _video("http://127.0.0.1:2", tmp_path)

    specs = TypeAdapter(list[Tool]).validate_python([image.spec, video.spec])

    assert [tool.function.name for tool in specs] == [image.name, video.name] == ["generate_image", "generate_video"]
    parameters = video.spec["function"]["parameters"]
    assert (parameters["properties"]["seconds"]["minimum"], parameters["properties"]["seconds"]["maximum"]) == (2, 5)
    assert parameters["properties"]["reference_images"]["maxItems"] == 1 and parameters["required"] == ["prompt"]
    h3 = _h3("http://127.0.0.1:3", tmp_path).spec["function"]["parameters"]
    assert h3["properties"]["reference_images"]["minItems"] == 1
    assert h3["required"] == ["prompt", "reference_images"]


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"min_seconds": 6}, "min_seconds <= max_seconds"),
        ({"min_references": -1}, "min_references <= max_references"),
        ({"min_references": 2, "max_references": 1}, "min_references <= max_references"),
    ],
)
def test_a_video_tool_with_impossible_limits_is_refused(tmp_path, kwargs, error):
    with pytest.raises(ValueError, match=error):
        VideoTool(_model("director", "http://127.0.0.1:1"), seed=0, max_seconds=5, media_dir=str(tmp_path), **kwargs)


async def test_an_image_call_writes_the_png_and_replies_with_its_path(tmp_path, image_engine):
    engine = image_engine()
    tool = _image(engine.url, tmp_path, seed=5)

    reply = await tool.call(_call("generate_image", {"prompt": "a red cube"}))

    media, text = reply["content"]
    path = media["image_url"]["url"]
    assert reply["role"] == "tool" and reply["tool_call_id"] == "call-1"
    assert media == {"type": "image_url", "image_url": {"url": path}}
    assert text == {"type": "text", "text": f"image saved at {path}"}
    assert os.path.commonpath([path, str(tmp_path)]) == str(tmp_path)
    assert Image.open(path).size == (64, 32)
    (request,) = engine.requests
    assert (request["prompt"], request["seed"], request["width"], request["height"]) == ("a red cube", 5, 64, 32)
    assert tool.media == [GeneratedMedia(kind="image", path=path, seed=5, tool_call_id="call-1")]


async def test_a_video_call_replies_with_the_clip_the_engine_wrote(tmp_path, video_env):
    env = video_env()
    reference = tmp_path / "cat.png"
    reference.write_bytes(png_bytes(4, 4))
    tool = _video(env.server.url, tmp_path, seed=9)

    arguments = {"prompt": "<Picture 1> walks", "seconds": 2, "reference_images": [str(reference)]}
    reply = await tool.call(_call("generate_video", arguments))

    media, text = reply["content"]
    path = media["video_url"]["url"]
    assert media == {"type": "video_url", "video_url": {"url": path}}
    assert text == {"type": "text", "text": f"video saved at {path}"}
    assert os.path.dirname(path) == str(tmp_path)
    with open(path, "rb") as clip:
        assert clip.read() == CLIP_BYTES
    submission = env.engines[0].submissions[0]
    assert (submission["seed"], submission["seconds"], submission["output_path"]) == (9, 2, str(tmp_path))
    assert submission["conditions"] == [{"type": "image", "role": "reference", "uri": f"file://{reference}"}]


@pytest.mark.parametrize(
    ("name", "arguments", "error"),
    [
        ("generate_audio", {"prompt": "a song"}, "unknown tool 'generate_audio'"),
        ("generate_image", "{not json", "not JSON"),
        ("generate_image", "[1]", "must be a JSON object"),
        ("generate_image", {}, "missing argument(s) ['prompt']"),
        ("generate_image", {"prompt": "a cube", "width": 9}, "unexpected argument(s) ['width']"),
        ("generate_image", {"prompt": " "}, "prompt must be a non-empty string"),
        ("generate_video", {"prompt": "a walk", "seconds": 6}, "seconds must be a whole number from 2 to 5"),
        ("generate_video", {"prompt": "a walk", "seconds": 1}, "seconds must be a whole number from 2 to 5"),
        ("generate_video", {"prompt": "a walk", "seconds": True}, "seconds must be a whole number"),
        ("generate_video", {"prompt": "a walk", "reference_images": "cat.png"}, "must be a list of paths"),
        ("generate_video", {"prompt": "a walk", "reference_images": ["/etc/hosts"]}, "is not a file in"),
        ("generate_video", {"prompt": "a walk", "reference_images": ["{tmp}/gone.png"]}, "is not a file in"),
        ("generate_video", {"prompt": "a walk", "reference_images": ["{tmp}/a", "{tmp}/b"]}, "at most 1 reference"),
    ],
)
async def test_a_call_the_policy_can_fix_comes_back_as_a_tool_error(
    tmp_path, image_engine, video_env, name, arguments, error
):
    engine, env = image_engine(), video_env()
    if (
        isinstance(arguments, dict)
        and "reference_images" in arguments
        and isinstance(arguments["reference_images"], list)
    ):
        arguments = {**arguments, "reference_images": [p.format(tmp=tmp_path) for p in arguments["reference_images"]]}
    tool = _video(env.server.url, tmp_path) if name == "generate_video" else _image(engine.url, tmp_path)

    reply = await tool.call(_call(name, arguments))

    assert reply["role"] == "tool" and reply["content"].startswith("Error: ")
    assert error in reply["content"]
    assert engine.requests == [] and env.engines[0].submissions == []
    assert tool.media == []
    assert [(e.cause, e.tool_call_id) for e in tool.errors] == [("arguments", "call-1")]


async def test_a_call_of_the_other_tool_comes_back_as_a_tool_error(tmp_path, image_engine):
    engine = image_engine()
    tool = _image(engine.url, tmp_path)

    reply = await tool.call(_call("generate_video", {"prompt": "a walk"}))

    assert reply["content"] == "Error: unknown tool 'generate_video'; this tool is 'generate_image'"
    assert engine.requests == []


async def test_an_image_the_engine_refuses_comes_back_as_a_tool_error(tmp_path, image_engine, caplog):
    engine = image_engine(ScriptedReply(status=400))
    tool = _image(engine.url, tmp_path)

    reply = await tool.call(_call("generate_image", {"prompt": "x"}))

    assert reply["content"].startswith("Error: the engine refused the request") and "400" in reply["content"]
    assert tool.errors == [ToolError("generate_image", "refused", reply["content"][len("Error: ") :], "call-1")]
    assert "generate_image call call-1: the engine refused the request" in caplog.text


async def test_a_clip_the_engine_refuses_comes_back_as_a_tool_error(tmp_path, video_env, caplog):
    env = video_env(refuse_status=422)
    tool = _video(env.server.url, tmp_path)

    reply = await tool.call(_call("generate_video", {"prompt": "x"}))

    assert reply["content"].startswith("Error: the engine refused the request") and "422" in reply["content"]
    assert tool.errors == [ToolError("generate_video", "refused", reply["content"][len("Error: ") :], "call-1")]
    assert "generate_video call call-1: the engine refused the request" in caplog.text


@pytest.mark.parametrize(
    "reply",
    [ScriptedReply(status=503), ScriptedReply(body=b'{"data": []}')],
    ids=["unavailable", "not-an-image"],
)
async def test_an_image_engine_that_gives_no_image_aborts_the_episode(tmp_path, image_engine, reply):
    engine = image_engine(reply)

    with pytest.raises(InfraAbort, match="diffusion tool failed"):
        await _image(engine.url, tmp_path).call(_call("generate_image", {"prompt": "x"}))


async def test_a_video_engine_whose_jobs_fail_aborts_the_episode(tmp_path, video_env):
    env = video_env(fail_jobs=True)

    with pytest.raises(InfraAbort, match="diffusion tool failed"):
        await _video(env.server.url, tmp_path).call(_call("generate_video", {"prompt": "x"}))


async def test_an_image_that_cannot_be_saved_aborts_the_episode(tmp_path, image_engine):
    engine = image_engine(ScriptedReply())
    (tmp_path / "file").write_text("")

    with pytest.raises(InfraAbort, match="could not save the image"):
        await _image(engine.url, tmp_path / "file" / "media").call(_call("generate_image", {"prompt": "x"}))


async def test_a_fetched_clip_that_cannot_be_saved_aborts_the_episode(tmp_path, video_env):
    env = video_env(write_clips=False)
    (tmp_path / "file").write_text("")

    with pytest.raises(InfraAbort, match="could not save job"):
        await _video(env.server.url, tmp_path / "file" / "media").call(_call("generate_video", {"prompt": "x"}))

    (engine,) = env.engines
    assert len(engine.submissions) == 1 and engine.deleted_ids == engine.accepted_ids


def test_calls_are_limited_across_agent_processes(tmp_path, image_engine):
    engine = image_engine(*[ScriptedReply(delay_secs=1.0)] * 6)
    model = _painter(engine.url, max_concurrent_requests=2)

    async def six_agents() -> list[dict]:
        calls = [
            call_agent_function(
                agents.answer_image_call,
                mode="subproc",
                model=model,
                seed=seed,
                tool_call=_call("generate_image", {"prompt": f"cube {seed}"}),
                media_dir=str(tmp_path),
            )
            for seed in range(6)
        ]
        return await asyncio.gather(*calls)

    replies = asyncio.run(six_agents())

    assert all(isinstance(reply["content"], list) for reply in replies)
    assert len(engine.requests) == 6
    assert engine.max_in_flight == 2


async def test_each_tool_counts_its_own_seeds_and_the_replies_media_are_collected(tmp_path, image_engine, video_env):
    engine, env = image_engine(), video_env()
    image, video = _image(engine.url, tmp_path, seed=5), _video(env.server.url, tmp_path, seed=5)

    replies = [
        await image.call(_call("generate_image", {"prompt": "a cat"}, call_id="call-1")),
        await image.call(_call("generate_image", {"prompt": "a dog"}, call_id="call-2")),
        await video.call(_call("generate_video", {"prompt": "it walks"}, call_id="call-3")),
    ]

    assert collect_media_refs(replies, media_dir=None) == {
        "images": [media.path for media in image.media],
        "videos": [video.media[0].path],
    }
    assert [media.seed for media in image.media] == [5, 6] and [media.seed for media in video.media] == [5]


def _mp4(path, *, width: int, height: int, frames: int) -> bytes:
    writer = imageio_ffmpeg.write_frames(str(path), (width, height), fps=8, macro_block_size=1)
    writer.send(None)
    for i in range(frames):
        writer.send(np.full((height, width, 3), 30 * i, dtype=np.uint8).tobytes())
    writer.close()
    return path.read_bytes()


_H3_VALIDATOR = """
import json, sys
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3 import (
    request_validation, task_profiles,
)
for line in sys.stdin:
    try:
        canonical = request_validation.minimax_h3_validate_canonical_request(**json.loads(line))
        read = {"seconds": canonical["target"]["duration_seconds"], "task": task_profiles.partition_for_task(canonical["task"])}
    except Exception as error:
        read = {"error": f"{type(error).__name__}: {error}"}
    print(json.dumps(read), flush=True)
"""


@pytest.fixture(scope="module")
def h3_checkpoint():
    """What SGLang's MiniMax-H3 validator reads from a request: its length and task partition, or its error."""
    # A child, as an engine runs it: conftest's torchtitan shim replaces MixedPrecisionPolicy on torch < 2.15.
    child = subprocess.Popen(
        [sys.executable, "-c", _H3_VALIDATOR], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    )

    def reads(request: dict) -> dict:
        child.stdin.write(json.dumps(request) + "\n")
        child.stdin.flush()
        line = child.stdout.readline()
        assert line, f"the H3 validator exited with {child.wait()}"
        return json.loads(line)

    yield reads
    child.stdin.close()
    child.wait(timeout=30)


def _reference(tmp_path) -> str:
    reference = tmp_path / "cat.png"
    reference.write_bytes(png_bytes(4, 4))
    return str(reference)


@pytest.mark.parametrize("seconds", [4, 6])
async def test_an_h3_call_sends_a_request_the_ref2va_checkpoint_accepts(tmp_path, video_env, h3_checkpoint, seconds):
    env = video_env()
    arguments = {"prompt": "<Picture 1> walks", "seconds": seconds, "reference_images": [_reference(tmp_path)]}

    reply = await _h3(env.server.url, tmp_path, seed=3).call(_call("generate_video", arguments))

    assert reply["content"][0]["type"] == "video_url"
    (submission,) = env.engines[0].submissions
    assert h3_checkpoint(submission) == {"seconds": float(seconds), "task": "ref2va"}
    assert submission["target"] == {**_H3_DEFAULTS["target"], "duration_seconds": float(seconds)}


async def test_an_h3_call_without_a_reference_comes_back_as_a_tool_error(tmp_path, video_env):
    env = video_env()

    reply = await _h3(env.server.url, tmp_path).call(_call("generate_video", {"prompt": "a walk", "seconds": 4}))

    assert "at least 1 reference image(s), got 0" in reply["content"]
    assert env.engines[0].submissions == []


async def test_an_h3_call_shorter_than_h3_allows_comes_back_as_a_tool_error(tmp_path, video_env):
    env = video_env()

    reply = await _h3(env.server.url, tmp_path).call(
        _call("generate_video", {"prompt": "a walk", "seconds": 2, "reference_images": [_reference(tmp_path)]})
    )

    assert "seconds must be a whole number from 4 to 8" in reply["content"]
    assert env.engines[0].submissions == []


def test_an_agent_process_decodes_the_clip_its_reply_names(tmp_path, video_env, h3_checkpoint):
    env = video_env(clip_bytes=_mp4(tmp_path / "fixture.mp4", width=32, height=16, frames=6))

    result = asyncio.run(
        call_agent_function(
            agents.answer_and_decode_clip,
            mode="subproc",
            model=_model("h3", env.server.url, request_defaults=_H3_DEFAULTS),
            tool_call=_call(
                "generate_video",
                {"prompt": "<Picture 1> walks", "seconds": 4, "reference_images": [_reference(tmp_path)]},
            ),
            media_dir=str(tmp_path),
        )
    )

    assert (result["size"], result["frames"]) == ([32, 16], 6)
    assert result["reply"]["content"][0]["video_url"]["url"].startswith(str(tmp_path))
    assert h3_checkpoint(env.engines[0].submissions[0]) == {"seconds": 4.0, "task": "ref2va"}
