"""Clips through the session server with --multimodal-token-space-processing, on Qwen3.5 and Qwen3-VL.

The stub engine (test_token_space_images.py's TokenSpaceEngine) expands media with SGLang's token-space processor on
CPU, decoding real MP4s. The session server decodes no clip: a clip turn takes the prefix check, and the trainer's
rebuild, which samples every clip again under the run's caps, is what refuses an engine that expanded one otherwise.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tests.ci.ci_register import register_cpu_ci
from tests.fast.rollout.session.test_token_space_images import (
    TokenSpaceEngine,
    _chat,
    _engine_args,
    _make_core,
    _model_files,
    _samples,
    _trainer_processor,
)

from miles.backends.training_utils.data.token_space_media_process import (
    build_trainer_processor,
    compute_multimodal_train_inputs,
    resolved_mrope_position_ids,
    resolved_multimodal_train_inputs,
)
from miles.rollout.session.samples.codec import COMPUTED_FIELDS_V2, decode_samples_and_merge_input_sample
from miles.utils.chat_template_utils.tito_tokenizer import TEMPLATE_DIR, TITOTokenizerType
from miles.utils.media_refs import collect_media_refs
from miles.utils.types import Sample

register_cpu_ci(est_time=50, suite="stage-b-cpu", labels=["rollout"])

# checkpoint, --tito-model
MODELS = {"qwen3.5": ("Qwen/Qwen3.5-9B", "qwen35")}
# REEL's caps, 12 frames and 65,536 pixels a frame, with the checkpoints' own video minimum: SGLang's default for these
# models (131,072) is above the cap and would upscale a small clip past it.
CAPS = {"image": {"max_pixels": 65536}, "video": {"max_frames": 12, "min_pixels": 4096, "max_pixels": 65536}}
VIDEO_PAD, IMAGE_PAD = "<|video_pad|>", "<|image_pad|>"


def _decoder_or_skip():
    # SGLang decodes clips with torchcodec, else decord; the hosted CPU CI job installs neither.
    for name in ("torchcodec.decoders", "decord"):
        try:
            __import__(name)
            return
        except Exception:  # noqa: BLE001 - a wheel without its FFmpeg libraries fails at import
            continue
    pytest.skip("no video decoder SGLang can use (torchcodec or decord)")


@pytest.fixture(autouse=True)
def _decode_unpinned_without_cuda(monkeypatch):
    # SGLang pins decoded frames unless it runs as a CPU engine, and pinning needs a CUDA driver.
    if torch.cuda.is_available():
        return
    try:
        from sglang.srt.multimodal import qwen_vl_media_processing
        from sglang.srt.utils import video_decoder
    except ImportError:
        return
    monkeypatch.setattr(video_decoder, "_is_cpu_engine", lambda: True)
    monkeypatch.setattr(qwen_vl_media_processing, "is_cpu", lambda: True)


def _tokenizer(model_path: str, tito_model: str):
    """The tokenizer as the session server loads it: the family's fixed template, or the checkpoint's own."""
    from transformers import AutoTokenizer

    template = TITOTokenizerType.get_tokenizer_class(TITOTokenizerType(tito_model)).FIXED_TEMPLATE.template
    tok = AutoTokenizer.from_pretrained(model_path)
    if template is not None:
        tok.chat_template = (TEMPLATE_DIR / template).read_text(encoding="utf-8")
    return tok


def _with_caps(engine_args, caps: dict):
    return replace(engine_args, mm_process_config_json=json.dumps(caps, sort_keys=True))


@pytest.fixture(scope="module", params=list(MODELS))
def model(request):
    _decoder_or_skip()
    checkpoint, tito_model = MODELS[request.param]
    path = _model_files(checkpoint)
    args = _with_caps(_engine_args(path), CAPS)
    return SimpleNamespace(
        checkpoint=checkpoint,
        tito_model=tito_model,
        tokenizer=_tokenizer(path, tito_model),
        args=args,
        trainer_processor=_trainer_processor(args),
    )


def _write_clip(path, *, width: int, height: int, seconds: float, color: tuple[int, int, int], fps: int = 16) -> str:
    """An H.264 MP4 of a square sliding over a ``color`` background."""
    import imageio.v2 as imageio

    frames = []
    for index in range(int(seconds * fps)):
        frame = np.full((height, width, 3), color, dtype=np.uint8)
        left = (8 * index) % (width - 48)
        frame[16:64, left : left + 48] = 255
        frames.append(frame)
    imageio.mimwrite(str(path), frames, fps=fps, codec="libx264", macro_block_size=16)
    return str(path)


@pytest.fixture(scope="module")
def clips(tmp_path_factory):
    folder = tmp_path_factory.mktemp("clips")
    # The long clip samples 16 frames at 2 fps and is larger than the pixel cap, so both caps bind; the short one fits.
    return SimpleNamespace(
        long=_write_clip(folder / "long.mp4", width=480, height=272, seconds=8, color=(200, 10, 10)),
        short=_write_clip(folder / "short.mp4", width=320, height=192, seconds=3, color=(10, 200, 10)),
    )


@pytest.fixture(scope="module")
def image(tmp_path_factory):
    from PIL import Image

    path = tmp_path_factory.mktemp("images") / "shot.png"
    Image.new("RGB", (512, 384), (9, 40, 90)).save(path)
    return str(path)


def _clip(path: str) -> dict:
    return {"type": "video_url", "video_url": {"url": path}}


def _picture(path: str) -> dict:
    return {"type": "image_url", "image_url": {"url": path}}


def _tool_call(index: int) -> list[dict]:
    return [
        {"id": f"call-{index}", "type": "function", "function": {"name": "generate", "arguments": '{"prompt": "a"}'}}
    ]


class ToolCallingEngine(TokenSpaceEngine):
    """The token-space engine replying with a ``generate`` tool call, so the next turn can be its tool reply; a
    ``rewrite_prompt`` stands in for an engine that expands a clip differently."""

    def __init__(self, *args, rewrite_prompt=None, finish_reason: str = "stop", **kwargs):
        super().__init__(*args, **kwargs)
        self.rewrite_prompt = rewrite_prompt
        self.finish_reason = finish_reason

    async def do_proxy(self, request, path, *, body, headers):
        result = await super().do_proxy(request, path, body=body, headers=headers)
        response = json.loads(result["response_body"])
        choice = response["choices"][0]
        choice["message"]["tool_calls"] = _tool_call(len(self.bodies))
        choice["finish_reason"] = self.finish_reason
        if self.rewrite_prompt is not None and "prompt_token_ids" in choice:
            choice["prompt_token_ids"] = self.rewrite_prompt(choice["prompt_token_ids"])
        result["response_body"] = json.dumps(response)
        return result


def _core(model, engine, media_dir, *, version: str = "v2"):
    core, registry = _make_core(
        version,
        model.tokenizer,
        engine,
        media_dir,
        model=model.checkpoint,
        tito_model=model.tito_model,
    )
    return core, registry


def _rebuild(processor, sample: Sample) -> dict:
    """The sample's training inputs as the trainer builds them."""
    built = compute_multimodal_train_inputs(
        processor,
        [sample.multimodal_inputs],
        [torch.tensor(sample.tokens)],
        mm_processor_worker_num=1,
        with_sglang_placement=True,
        device=torch.device("cpu"),
    )
    (train_inputs,) = resolved_multimodal_train_inputs(built.multimodal_train_inputs)
    return train_inputs


def _episode(image: str, clips) -> list[list[dict]]:
    """Each turn's new messages: an image in the user turn, then tool replies with a clip, with a clip and the image,
    and the image alone, then a user turn with a clip."""
    tool_replies = [[_clip(clips.long)], [{"type": "text", "text": "two"}, _clip(clips.short), _picture(image)]]
    tool_replies.append([_picture(image)])
    turns = [[{"role": "user", "content": [{"type": "text", "text": "make a clip"}, _picture(image)]}]]
    for index, content in enumerate(tool_replies, start=1):
        turns.append(
            [
                {"role": "assistant", "content": "ok", "tool_calls": _tool_call(index)},
                {"role": "tool", "tool_call_id": f"call-{index}", "content": content},
            ]
        )
    turns.append(
        [
            {"role": "assistant", "content": "ok", "tool_calls": _tool_call(len(turns))},
            {"role": "tool", "tool_call_id": f"call-{len(turns)}", "content": "done"},
            {"role": "user", "content": [{"type": "text", "text": "and this one"}, _clip(clips.long)]},
        ]
    )
    return turns


def _run(core, registry, turns: list[list[dict]]) -> str:
    session_id = registry.create_session()
    messages: list[dict] = []
    for turn in turns:
        messages = messages + turn
        response = asyncio.run(_chat(core, session_id, messages))
        assert response.status_code == 200, response.body
    return session_id


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_images_and_clips_in_tool_replies_reach_the_trainer_as_the_engine_saw_them(
    version, model, clips, image, tmp_path
):
    tokenizer = model.tokenizer
    engine = ToolCallingEngine(model.trainer_processor.core, tokenizer, compute_mrope_positions=True)
    core, registry = _core(model, engine, tmp_path, version=version)
    session_id = _run(core, registry, _episode(image, clips))

    video_pad = tokenizer.convert_tokens_to_ids(VIDEO_PAD)
    for body, prompt in zip(engine.bodies[1:], engine.prompts[1:], strict=True):
        start = body["mm_token_expansion_start_len"]
        assert prompt[:start] == body["input_ids"][:start], "a later clip never changes the expanded prefix"
    (sample,) = _samples(core, session_id, version)
    refs = collect_media_refs(engine.bodies[-1]["messages"], None)
    assert sample.multimodal_inputs == refs and len(refs["videos"]) == 3 and len(refs["images"]) == 3
    assert sample.tokens == engine.prompts[-1] + engine.output_ids

    engine_output = engine.outputs[-1]
    merge = model.trainer_processor.core.strategy.mm_token_expansion_params["spatial_merge_size"]
    long_grid, short_grid, _ = engine_output["video_grid_thw"].tolist()
    # Two frames a temporal patch: the long clip is cut to 12 frames, and every frame keeps under the pixel cap.
    assert long_grid[0] == 6 and short_grid[0] == 3
    patch = model.trainer_processor.core.strategy.hf_config.vision_config.patch_size
    assert all(h * w * patch**2 <= CAPS["video"]["max_pixels"] for _, h, w in (long_grid, short_grid))
    assert sample.tokens.count(video_pad) == sum(
        t * h * w // merge**2 for t, h, w in (long_grid, short_grid, long_grid)
    )

    built = compute_multimodal_train_inputs(
        model.trainer_processor,
        [sample.multimodal_inputs],
        [torch.tensor(sample.tokens)],
        mm_processor_worker_num=1,
        with_sglang_placement=True,
        device=torch.device("cpu"),
    )
    (train_inputs,) = resolved_multimodal_train_inputs(built.multimodal_train_inputs)
    for key in ("pixel_values", "image_grid_thw", "pixel_values_videos", "video_grid_thw"):
        assert torch.equal(train_inputs[key], engine_output[key]), key
    (positions,) = resolved_mrope_position_ids(built.mrope_position_ids)
    prompt_len = len(engine.prompts[-1])
    assert torch.equal(positions[:prompt_len].T, engine_output["mrope_positions"])
    video_rows = [torch.arange(*span) for modality_spans in engine_output["mm_spans"][3:] for span in modality_spans]
    assert torch.equal(train_inputs["mm_video_positions"], torch.cat(video_rows))


@pytest.mark.parametrize(
    "engine_caps",
    [{**CAPS["video"], "max_frames": 8}, {**CAPS["video"], "max_pixels": 32768}],
    ids=["frames", "pixels"],
)
def test_an_engine_sampling_a_clip_under_other_caps_fails_the_trainers_rebuild(model, engine_caps, clips, tmp_path):
    other = build_trainer_processor(
        _with_caps(model.args, {**CAPS, "video": engine_caps}),
        mm_processor_worker_num=1,
        mm_io_worker_num=1,
        device=torch.device("cpu"),
    )
    engine = ToolCallingEngine(other.core, model.tokenizer)
    core, registry = _core(model, engine, tmp_path)
    turns = [
        [{"role": "user", "content": [{"type": "text", "text": "make a clip"}]}],
        [
            {"role": "assistant", "content": "ok", "tool_calls": _tool_call(1)},
            {"role": "tool", "tool_call_id": "call-1", "content": [_clip(clips.long)]},
        ],
    ]
    (sample,) = _samples(core, _run(core, registry, turns), "v2")
    assert sample.tokens == engine.prompts[-1] + engine.output_ids
    with pytest.raises(ValueError, match="placeholder tokens"):
        _rebuild(model.trainer_processor, sample)


def test_a_trainer_sampling_a_clip_under_other_caps_refuses_the_sample(model, clips, image, tmp_path):
    engine = ToolCallingEngine(model.trainer_processor.core, model.tokenizer)
    core, registry = _core(model, engine, tmp_path)
    (sample,) = _samples(core, _run(core, registry, _episode(image, clips)[:2]), "v2")
    other = build_trainer_processor(
        _with_caps(model.args, {**CAPS, "video": {**CAPS["video"], "max_frames": 8}}),
        mm_processor_worker_num=1,
        mm_io_worker_num=1,
        device=torch.device("cpu"),
    )
    with pytest.raises(ValueError, match="placeholder tokens"):
        _rebuild(other, sample)


def _clip_frames(prompt: list[int], tokenizer) -> list[list[tuple[int, int]]]:
    """Each clip's frames in the prompt, as (where its timestamp starts, its vision end)."""
    video_pad, vision_start, vision_end = tokenizer.convert_tokens_to_ids(
        [VIDEO_PAD, "<|vision_start|>", "<|vision_end|>"]
    )
    clips: list[list[tuple[int, int]]] = []
    for index in range(len(prompt) - 1):
        if prompt[index] != vision_start or prompt[index + 1] != video_pad:
            continue
        stamp = next(j for j in range(index - 1, -1, -1) if prompt[j] in (vision_start, vision_end)) + 1
        frame = (stamp, prompt.index(vision_end, index))
        # A clip's later frames start right after the frame before; its first, after the template's vision start.
        if clips and clips[-1][-1][1] == stamp - 1:
            clips[-1].append(frame)
        else:
            clips.append([frame])
    return clips


def _unexpanded(tokenizer):
    def rewrite(prompt):
        frames = _clip_frames(prompt, tokenizer)[-1]
        return prompt[: frames[0][0]] + [tokenizer.convert_tokens_to_ids(VIDEO_PAD)] + prompt[frames[-1][1] + 1 :]

    return rewrite


def _frame_dropped(tokenizer):
    def rewrite(prompt):
        last = _clip_frames(prompt, tokenizer)[-1][-1]
        return prompt[: last[0]] + prompt[last[1] + 1 :]

    return rewrite


def _one_token_short(tokenizer):
    video_pad = tokenizer.convert_tokens_to_ids(VIDEO_PAD)

    def rewrite(prompt):
        last_pad = len(prompt) - 1 - prompt[::-1].index(video_pad)
        return prompt[:last_pad] + prompt[last_pad + 1 :]

    return rewrite


def _other_timestamp(tokenizer):
    def rewrite(prompt):
        second = _clip_frames(prompt, tokenizer)[-1][1]
        frame_start = prompt.index(tokenizer.convert_tokens_to_ids("<|vision_start|>"), second[0])
        return prompt[: second[0]] + tokenizer.encode("<0.0 seconds>", add_special_tokens=False) + prompt[frame_start:]

    return rewrite


@pytest.mark.parametrize(
    ("make_rewrite", "caught"),
    [(_unexpanded, True), (_frame_dropped, True), (_one_token_short, True), (_other_timestamp, False)],
    ids=["unexpanded", "frame-dropped", "token-short", "timestamp"],
)
def test_the_trainers_rebuild_refuses_a_clip_expanded_out_of_shape(make_rewrite, caught, model, clips, tmp_path):
    """It compares placeholder counts, so a frame with the right count but another timestamp passes."""
    engine = ToolCallingEngine(
        model.trainer_processor.core, model.tokenizer, rewrite_prompt=make_rewrite(model.tokenizer)
    )
    core, registry = _core(model, engine, tmp_path)
    turn = [{"role": "user", "content": [{"type": "text", "text": "look"}, _clip(clips.short)]}]
    (sample,) = _samples(core, _run(core, registry, [turn]), "v2")
    if caught:
        with pytest.raises(ValueError, match="placeholder tokens"):
            _rebuild(model.trainer_processor, sample)
    else:
        _rebuild(model.trainer_processor, sample)


@pytest.mark.parametrize("cut", ["reply", "turn"])
def test_a_turn_cut_by_the_length_limit_right_after_a_clip_keeps_every_clip_whole(model, clips, image, cut, tmp_path):
    """The limit cuts the reply that follows a clip, or the whole turn the clip arrives in; the sample keeps exactly the
    clips whose tokens it holds, each whole, and the trainer rebuilds it."""
    engine = ToolCallingEngine(model.trainer_processor.core, model.tokenizer)
    core, registry = _core(model, engine, tmp_path)
    session_id = _run(core, registry, _episode(image, clips)[:3])
    full = engine.prompts[-1] + engine.output_ids
    max_seq_len = len(full) - 1 if cut == "reply" else len(engine.prompts[-1]) - 1
    reply = asyncio.run(core.collect_samples(session_id, max_seq_len=max_seq_len))
    assert reply.status_code == 200, reply.body
    (sample,) = _samples_from(reply)
    assert sample.status == Sample.Status.TRUNCATED
    kept = engine.bodies[-1] if cut == "reply" else engine.bodies[-2]
    assert sample.multimodal_inputs == collect_media_refs(kept["messages"], None)
    train_inputs = _rebuild(model.trainer_processor, sample)
    assert train_inputs["video_grid_thw"].shape[0] == len(sample.multimodal_inputs["videos"])


def _samples_from(reply) -> list[Sample]:
    return decode_samples_and_merge_input_sample(reply.body, Sample(), fields=COMPUTED_FIELDS_V2).samples


def test_a_reply_the_engine_cut_at_its_token_limit_after_a_clip_keeps_the_clip_whole(model, clips, tmp_path):
    engine = ToolCallingEngine(model.trainer_processor.core, model.tokenizer, finish_reason="length")
    core, registry = _core(model, engine, tmp_path)
    turn = [{"role": "user", "content": [{"type": "text", "text": "look"}, _clip(clips.long)]}]
    session_id = _run(core, registry, [turn])
    (sample,) = _samples(core, session_id, "v2")
    assert sample.tokens == engine.prompts[-1] + engine.output_ids
    built = compute_multimodal_train_inputs(
        model.trainer_processor,
        [sample.multimodal_inputs],
        [torch.tensor(sample.tokens)],
        mm_processor_worker_num=1,
        with_sglang_placement=False,
        device=torch.device("cpu"),
    )
    (train_inputs,) = resolved_multimodal_train_inputs(built.multimodal_train_inputs)
    assert torch.equal(train_inputs["pixel_values_videos"], engine.outputs[-1]["pixel_values_videos"])
