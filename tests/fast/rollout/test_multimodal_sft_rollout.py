"""SFT on an episode the session server recorded: its messages, rendered by MultimodalSftRollout, are the session's sample.

The session runs as in test_token_space_videos.py: the stub engine expands images and real MP4 clips with SGLang's
token-space processor on CPU under REEL's caps, and the SFT rollout expands them with the same processor. The engine
answers every turn as the template writes the reply, as a policy writing in its template's form does. The cases on
images and text need no video decoder, so they also run where none is installed.
"""

from __future__ import annotations

import asyncio
import json
from argparse import Namespace
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from tests.ci.ci_register import register_cpu_ci
from tests.fast.fixtures.sglang_config_fixtures import with_parser_defaults_and_sglang_config
from tests.fast.rollout.session.test_token_space_images import MODEL as QWEN38
from tests.fast.rollout.session.test_token_space_images import (
    _chat,
    _data_url,
    _engine_args,
    _make_core,
    _model_files,
    _samples,
    _trainer_processor,
)
from tests.fast.rollout.session.test_token_space_videos import (
    CAPS,
    MODELS,
    ToolCallingEngine,
    _clip,
    _core,
    _decode_unpinned_without_cuda,
    _picture,
    _tokenizer,
    _tool_call,
    _with_caps,
    clips,
    image,
    model,
)
from tests.fast.utils.chat_template_utils.test_deepseek_v4 import _TITO_CLASSES as DEEPSEEK_TITO_CLASSES
from tests.fast.utils.chat_template_utils.test_deepseek_v4 import _tokenizer as deepseek_tokenizer

from miles.backends.training_utils.data.token_space_media_process import RolloutEngineProcessorArgs
from miles.rollout import multimodal_sft_rollout
from miles.rollout.base_types import RolloutFnConstructorInput, RolloutFnEvalInput, RolloutFnTrainInput
from miles.rollout.data_source import RolloutDataSource
from miles.rollout.inference_rollout.compatibility import load_rollout_function
from miles.rollout.multimodal_sft_rollout import (
    COMPLETION_TOKEN_IDS,
    MediaExpander,
    _cut_to_length,
    _expand_media,
    render_episode,
    sft_row_from_session,
)
from miles.rollout.session.samples.codec import COMPUTED_FIELDS_V2, decode_samples_and_merge_input_sample
from miles.utils.async_utils import maybe_await
from miles.utils.chat_template_utils import apply_chat_template, get_tito_tokenizer, resolve_fixed_chat_template
from miles.utils.chat_template_utils.message_matcher_hub import resolve_session_message_matcher
from miles.utils.data import Dataset
from miles.utils.processing_utils import load_tokenizer
from miles.utils.test_utils.mock_trajectories import SingleToolTrajectory
from miles.utils.types import Sample

register_cpu_ci(est_time=80, suite="stage-b-cpu", labels=["rollout"])

__all__ = ["_decode_unpinned_without_cuda", "clips", "image", "model"]

ROLLOUT = "miles.rollout.multimodal_sft_rollout.MultimodalSftRollout"
END = "<|im_end|>"
# qwen38small's template controls differ from Qwen3.5's, and must stay the same across a session's turns.
IMAGE_MODELS = {**MODELS, "qwen3.8": (QWEN38, "qwen38small")}
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "generate",
            "description": "Generate a clip.",
            "parameters": {"type": "object", "properties": {"prompt": {"type": "string"}}, "required": ["prompt"]},
        },
    }
]


def _as_sglang_renders(messages: list[dict]) -> list[dict]:
    """SGLang's chat route renders each ``video_url`` part as ``{"type": "video"}``."""
    return [
        (
            {**message, "content": [_video_part(part) for part in message["content"]]}
            if isinstance(message.get("content"), list)
            else message
        )
        for message in messages
    ]


def _video_part(part):
    return {"type": "video"} if isinstance(part, dict) and part.get("type") == "video_url" else part


class CanonicalEngine(ToolCallingEngine):
    """Replies with a thought and a ``generate`` call, emitting the reply's tokens as the template writes them."""

    def __init__(self, core, tokenizer, **kwargs):
        super().__init__(core, tokenizer, **kwargs)
        self.tokenizer = tokenizer

    async def do_proxy(self, request, path, *, body, headers):
        payload = json.loads(body)
        turn = len(self.bodies) + 1
        kwargs = payload.get("chat_template_kwargs") or {}
        reply = {"role": "assistant", "content": "ok", "tool_calls": _tool_call(turn)}
        if kwargs.get("enable_thinking") is not False:
            reply["reasoning_content"] = f"Step {turn}."
        render = dict(tokenizer=self.tokenizer, tools=payload.get("tools"), **kwargs)
        messages = _as_sglang_renders(payload["messages"])
        prompt = apply_chat_template(messages, add_generation_prompt=True, **render)
        full = apply_chat_template([*messages, reply], add_generation_prompt=False, **render)
        assert full.startswith(prompt), "the template renders the reply under another prompt than it generates"
        text = full[len(prompt) :]
        self.output_ids = self.tokenizer.encode(text[: text.rindex(END) + len(END)], add_special_tokens=False)
        result = await super().do_proxy(request, path, body=body, headers=headers)
        response = json.loads(result["response_body"])
        response["choices"][0]["message"] = reply
        meta = response["choices"][0]["meta_info"]
        # As SGLang returns them: (logprob, token id, token text).
        meta["output_token_logprobs"] = [
            [logprob, token_id, None] for logprob, token_id, *_ in meta["output_token_logprobs"]
        ]
        result["response_body"] = json.dumps(response)
        return result


def _reply(response) -> dict:
    assert response.status_code == 200, response.body
    return json.loads(response.body)["choices"][0]["message"]


async def _chat_with_tools(core, session_id: str, messages: list[dict], **extra):
    body = json.dumps({"model": "default", "messages": messages, "tools": TOOLS, "max_tokens": 8, **extra}).encode()
    return await core.chat_completions(session_id, method="POST", query="", headers={}, body=body)


def _play(core, registry, image: str, clips) -> str:
    """An agent loop with a tool: an image in the user turn, tool replies with a clip, with a clip and the image, and
    the image alone, then a user turn with a clip; each reply is the engine's own message, sent back as it came."""
    session_id = registry.create_session()
    messages = [{"role": "user", "content": [{"type": "text", "text": "make a clip"}, _picture(image)]}]
    tool_replies = [[_clip(clips.long)], [{"type": "text", "text": "two"}, _clip(clips.short), _picture(image)]]
    for content in [*tool_replies, [_picture(image)], "done"]:
        reply = _reply(asyncio.run(_chat_with_tools(core, session_id, messages)))
        messages += [reply, {"role": "tool", "tool_call_id": reply["tool_calls"][0]["id"], "content": content}]
    messages.append({"role": "user", "content": [{"type": "text", "text": "and this one"}, _clip(clips.long)]})
    _reply(asyncio.run(_chat_with_tools(core, session_id, messages)))
    return session_id


def _recorded_row(core, session_id: str) -> dict:
    return sft_row_from_session(json.loads(asyncio.run(core.get_session(session_id)).body)["records"])


def _without_recorded_tokens(row: dict) -> dict:
    return {**row, "messages": [{k: v for k, v in m.items() if k != COMPLETION_TOKEN_IDS} for m in row["messages"]]}


def _launch_args(
    model, prompt_data: str, *, token_space: bool = True, template_kwargs: dict | None = None
) -> Namespace:
    """A train-only SFT launch on ``prompt_data``, with the engines' processor settings and caps of the session's run."""
    template, kwargs = resolve_fixed_chat_template(model.tito_model)
    kwargs = {**kwargs, **(template_kwargs or {})}
    values = with_parser_defaults_and_sglang_config(
        {
            "hf_checkpoint": model.args.model_path,
            "tito_model": model.tito_model,
            "chat_template_path": template,
            "apply_chat_template_kwargs": kwargs,
            "multimodal_token_space_processing": token_space,
            "sglang_enable_token_space_processor": token_space,
            "sglang_image_processor_backend": model.args.image_processor_backend,
            "sglang_mm_process_config": CAPS,
            "starts_inference_engines": False,
            "prompt_data": prompt_data,
            "input_key": "messages",
            "tool_key": "tools",
            "rollout_batch_size": 1,
            "n_samples_per_prompt": 1,
            "rollout_shuffle": False,
        }
    )
    return Namespace(**values)


def _sft_samples(args: Namespace, rows: list[dict], tmp_path, *, rollout_id: int = 0, parquet: bool = False):
    if parquet:
        path = tmp_path / "episodes.parquet"
        pq.write_table(pa.Table.from_pylist([_with_part_contents(row) for row in rows]), path)
    else:
        path = tmp_path / "episodes.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    args.prompt_data, args.rollout_batch_size = str(path), len(rows)
    rollout = load_rollout_function(RolloutFnConstructorInput(args=args, data_source=RolloutDataSource(args)), ROLLOUT)
    output = asyncio.run(maybe_await(rollout(RolloutFnTrainInput(rollout_id=rollout_id))))
    return [sample for group in output.samples for sample in group]


def _with_part_contents(row: dict) -> dict:
    """``row`` with each text content as one text part, as a Parquet column holds a single content type."""
    as_parts = lambda content: [{"type": "text", "text": content}] if isinstance(content, str) else content
    return {**row, "messages": [{**m, "content": as_parts(m.get("content"))} for m in row["messages"]]}


def _full_mask(sample) -> list[int]:
    return [0] * (len(sample.tokens) - sample.response_length) + list(sample.loss_mask)


def _turn_spans(mask: list[int]) -> list[tuple[int, int]]:
    spans, start = [], None
    for i, trained in enumerate([*mask, 0]):
        if trained and start is None:
            start = i
        elif not trained and start is not None:
            spans.append((start, i))
            start = None
    return spans


@pytest.fixture(scope="module", params=list(IMAGE_MODELS))
def image_model(request):
    """``model`` for episodes without clips, which need no video decoder."""
    checkpoint, tito_model = IMAGE_MODELS[request.param]
    path = _model_files(checkpoint)
    args = _with_caps(_engine_args(path), CAPS)
    return SimpleNamespace(
        checkpoint=checkpoint,
        tito_model=tito_model,
        tokenizer=_tokenizer(path, tito_model),
        args=args,
        trainer_processor=_trainer_processor(args),
    )


@pytest.fixture
def recorded(model, clips, image, tmp_path):
    engine = CanonicalEngine(model.trainer_processor.core, model.tokenizer)
    core, registry = _core(model, engine, tmp_path / "media", version="v2")
    session_id = _play(core, registry, image, clips)
    (served,) = _samples(core, session_id, "v2")
    return _recorded_row(core, session_id), served


def test_the_launch_reads_the_session_runs_processor_settings(image_model, tmp_path):
    args = _launch_args(image_model, str(tmp_path / "unused.jsonl"))

    assert (
        RolloutEngineProcessorArgs.from_sglang_config(args.sglang, hf_checkpoint=args.hf_checkpoint)
        == image_model.args
    )


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_a_recorded_episode_with_images_and_clips_trains_on_the_sessions_own_sample(
    version, model, clips, image, tmp_path
):
    engine = CanonicalEngine(model.trainer_processor.core, model.tokenizer)
    core, registry = _core(model, engine, tmp_path / "media", version=version)
    session_id = _play(core, registry, image, clips)
    (served,) = _samples(core, session_id, version)

    row = _recorded_row(core, session_id)
    # Without the recorded tokens each reply is rendered by the template, which here is what the policy wrote.
    recorded, rendered = _sft_samples(_launch_args(model, ""), [row, _without_recorded_tokens(row)], tmp_path)

    for sample in (recorded, rendered):
        assert sample.tokens == served.tokens
        assert sample.loss_mask == served.loss_mask and sample.response_length == served.response_length
        assert sample.multimodal_inputs == served.multimodal_inputs
    assert len(served.multimodal_inputs["videos"]) == 3 and len(served.multimodal_inputs["images"]) == 3
    spans = _turn_spans(_full_mask(recorded))
    trained = [model.tokenizer.decode(recorded.tokens[start:end]) for start, end in spans]
    assert len(trained) == 5 and all("generate" in text and text.endswith(END) for text in trained)
    # Qwen3-VL's template writes no reasoning.
    assert all((f"Step {n}." in text) == (model.tito_model == "qwen35") for n, text in enumerate(trained, 1))


class OffTemplateEngine(CanonicalEngine):
    """Writes its second reply with a newline before the end token, which the template's render of it drops."""

    async def do_proxy(self, request, path, *, body, headers):
        result = await super().do_proxy(request, path, body=body, headers=headers)
        if len(self.bodies) == 2:
            self.output_ids = (
                self.output_ids[:-1] + self.tokenizer.encode("\n", add_special_tokens=False) + self.output_ids[-1:]
            )
            response = json.loads(result["response_body"])
            response["choices"][0]["meta_info"]["output_token_logprobs"] = [[-0.1, t, None] for t in self.output_ids]
            response["choices"][0]["meta_info"]["completion_tokens"] = len(self.output_ids)
            result["response_body"] = json.dumps(response)
        return result


def test_a_reply_written_off_the_template_trains_on_the_tokens_the_policy_sampled(model, clips, image, tmp_path):
    engine = OffTemplateEngine(model.trainer_processor.core, model.tokenizer)
    core, registry = _core(model, engine, tmp_path / "media", version="v2")
    session_id = _play(core, registry, image, clips)
    (served,) = _samples(core, session_id, "v2")
    row = _recorded_row(core, session_id)

    recorded, rendered = _sft_samples(_launch_args(model, ""), [row, _without_recorded_tokens(row)], tmp_path)

    assert recorded.tokens == served.tokens and recorded.loss_mask == served.loss_mask
    assert len(rendered.tokens) == len(served.tokens) - 1


def _without_reasoning(message: dict) -> dict:
    return {key: value for key, value in message.items() if key != "reasoning_content"}


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_the_row_keeps_the_sessions_own_copy_of_every_message(version, image_model, image, tmp_path):
    engine = CanonicalEngine(image_model.trainer_processor.core, image_model.tokenizer)
    core, registry = _core(image_model, engine, tmp_path / "media", version=version)
    # The client replays every assistant message without its reasoning, which main's matchers take as the same
    # only when comparing role and content.
    registry.message_matcher = resolve_session_message_matcher("role_content_only")
    session_id = registry.create_session()
    written = {"role": "assistant", "content": "Of what?", "reasoning_content": "They did not say."}
    messages = [
        {"role": "user", "content": "make a clip"},
        written,
        {"role": "user", "content": [{"type": "text", "text": "this"}, _picture(image)]},
    ]
    for content in [[_picture(image)], "done"]:
        reply = _reply(asyncio.run(_chat_with_tools(core, session_id, messages)))
        messages = [_without_reasoning(message) for message in messages]
        messages += [
            _without_reasoning(reply),
            {"role": "tool", "tool_call_id": reply["tool_calls"][0]["id"], "content": content},
        ]
    _reply(asyncio.run(_chat_with_tools(core, session_id, messages)))
    (served,) = _samples(core, session_id, version)
    row = _recorded_row(core, session_id)

    recorded, rendered = _sft_samples(_launch_args(image_model, ""), [row, _without_recorded_tokens(row)], tmp_path)

    assert row["messages"][1] == {**written, "step_loss_mask": 0}
    for sample in (recorded, rendered):
        assert sample.tokens == served.tokens and _full_mask(sample) == _full_mask(served)


# Qwen3.5 can switch thinking off on any turn; the others take theirs on the first turn for the whole session.
TEMPLATE_CHANGES = {
    "qwen35": (1, {"enable_thinking": False}),
    "qwen38small": (0, {"reasoning_effort": "low"}),
    "qwen3_vl": (0, {"add_vision_id": True}),
}


@pytest.mark.parametrize("parquet", [False, True], ids=["jsonl", "parquet"])
@pytest.mark.parametrize("version", ["v1", "v2"])
def test_each_turn_renders_with_the_template_arguments_its_request_resolved(
    version, parquet, image_model, image, tmp_path
):
    engine = CanonicalEngine(image_model.trainer_processor.core, image_model.tokenizer)
    core, registry = _core(image_model, engine, tmp_path / "media", version=version)
    session_id = registry.create_session()
    changed_turn, kwargs = TEMPLATE_CHANGES[image_model.tito_model]
    messages = [{"role": "user", "content": [{"type": "text", "text": "make a clip"}, _picture(image)]}]
    for turn, content in enumerate([[_picture(image)], "done", None]):
        extra = {"chat_template_kwargs": kwargs} if turn == changed_turn else {}
        reply = _reply(asyncio.run(_chat_with_tools(core, session_id, messages, **extra)))
        if content is not None:
            messages += [reply, {"role": "tool", "tool_call_id": reply["tool_calls"][0]["id"], "content": content}]
    (served,) = _samples(core, session_id, version)
    row = _recorded_row(core, session_id)

    recorded, rendered = _sft_samples(
        _launch_args(image_model, ""), [row, _without_recorded_tokens(row)], tmp_path, parquet=parquet
    )

    replies = [message for message in row["messages"] if message["role"] == "assistant"]
    assert [kwargs.items() <= reply["template_args"].items() for reply in replies] == [
        turn >= changed_turn for turn in range(3)
    ]
    for sample in (recorded, rendered):
        assert sample.tokens == served.tokens and _full_mask(sample) == _full_mask(served)


def test_a_parquet_file_of_sessions_with_different_template_arguments_trains_each_as_recorded(
    image_model, image, tmp_path
):
    engine = CanonicalEngine(image_model.trainer_processor.core, image_model.tokenizer)
    core, registry = _core(image_model, engine, tmp_path / "media", version="v2")
    _, kwargs = TEMPLATE_CHANGES[image_model.tito_model]
    rows, served = [], []
    for extra in ({}, {"chat_template_kwargs": kwargs}):
        session_id = registry.create_session()
        messages = [{"role": "user", "content": [{"type": "text", "text": "make a clip"}, _picture(image)]}]
        reply = _reply(asyncio.run(_chat_with_tools(core, session_id, messages, **extra)))
        tool_reply = {"role": "tool", "tool_call_id": reply["tool_calls"][0]["id"], "content": [_picture(image)]}
        _reply(asyncio.run(_chat_with_tools(core, session_id, [*messages, reply, tool_reply], **extra)))
        served += _samples(core, session_id, "v2")
        rows.append(_recorded_row(core, session_id))

    samples = _sft_samples(
        _launch_args(image_model, ""), [*rows, *map(_without_recorded_tokens, rows)], tmp_path, parquet=True
    )

    for sample, expected in zip(samples, served * 2, strict=True):
        assert sample.tokens == expected.tokens and _full_mask(sample) == _full_mask(expected)


@pytest.mark.parametrize("off", [0, 2], ids=["first", "middle"])
def test_a_turn_switched_off_is_the_only_one_left_untrained(off, recorded, model, tmp_path):
    row, served = recorded
    assistant_turns = [i for i, message in enumerate(row["messages"]) if message["role"] == "assistant"]
    row["messages"][assistant_turns[off]]["step_loss_mask"] = 0

    (sample,) = _sft_samples(_launch_args(model, ""), [row], tmp_path)

    expected = _full_mask(served)
    start, end = _turn_spans(expected)[off]
    expected[start:end] = [0] * (end - start)
    assert sample.tokens == served.tokens and _full_mask(sample) == expected


def test_messages_after_the_last_reply_are_left_out_with_their_media(recorded, model, image, tmp_path):
    row, served = recorded
    row["messages"].append({"role": "tool", "tool_call_id": "call-5", "content": [_picture(image)]})

    (sample,) = _sft_samples(_launch_args(model, ""), [row], tmp_path)

    assert sample.tokens == served.tokens and sample.multimodal_inputs == served.multimodal_inputs


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_a_turns_recorded_template_arguments_win_over_the_launchs_even_when_empty(
    version, image_model, image, tmp_path
):
    engine = CanonicalEngine(image_model.trainer_processor.core, image_model.tokenizer)
    core, registry = _core(image_model, engine, tmp_path / "media", version=version)
    session_id = registry.create_session()
    messages = [{"role": "user", "content": [{"type": "text", "text": "make a clip"}, _picture(image)]}]
    reply = _reply(asyncio.run(_chat(core, session_id, messages)))
    messages += [reply, {"role": "user", "content": [{"type": "text", "text": "and"}, _picture(image)]}]
    _reply(asyncio.run(_chat(core, session_id, messages)))
    (served,) = _samples(core, session_id, version)
    row = _recorded_row(core, session_id)

    launch = _launch_args(image_model, "", template_kwargs={"add_vision_id": True})
    (sample,) = _sft_samples(launch, [row], tmp_path)

    # Qwen3-VL pins no template argument, so a turn without tools records an empty map.
    if image_model.tito_model == "qwen3_vl":
        assert [m["template_args"] for m in row["messages"] if m["role"] == "assistant"] == [{}, {}]
    assert sample.tokens == served.tokens and _full_mask(sample) == _full_mask(served)


def _play_images(core, registry, image: str) -> str:
    session_id = registry.create_session()
    messages = [{"role": "user", "content": [{"type": "text", "text": "make a clip"}, _picture(image)]}]
    reply = _reply(asyncio.run(_chat_with_tools(core, session_id, messages)))
    messages += [reply, {"role": "tool", "tool_call_id": reply["tool_calls"][0]["id"], "content": [_picture(image)]}]
    _reply(asyncio.run(_chat_with_tools(core, session_id, messages)))
    return session_id


def test_an_episode_recorded_with_inline_media_trains_on_the_sessions_own_sample(image_model, tmp_path):
    engine = CanonicalEngine(image_model.trainer_processor.core, image_model.tokenizer)
    inline = {"shared_media_dir": None, "inline_media": True}
    model = {"model": image_model.checkpoint, "tito_model": image_model.tito_model}
    core, registry = _make_core("v2", image_model.tokenizer, engine, None, **model, **inline)
    session_id = _play_images(core, registry, _data_url(64, 64, (200, 10, 10)))
    (served,) = _samples(core, session_id, "v2")
    args = _launch_args(image_model, "")
    vars(args).update(inline)

    (sample,) = _sft_samples(args, [_recorded_row(core, session_id)], tmp_path)

    assert sample.multimodal_inputs == served.multimodal_inputs
    assert all(url.startswith("data:image/png;base64,") for url in served.multimodal_inputs["images"])
    assert sample.tokens == served.tokens and _full_mask(sample) == _full_mask(served)


def _served_within(core, session_id: str, max_seq_len: int) -> list[Sample]:
    reply = asyncio.run(core.collect_samples(session_id, max_seq_len=max_seq_len))
    assert reply.status_code == 200, reply.body
    return decode_samples_and_merge_input_sample(reply.body, Sample(), fields=COMPUTED_FIELDS_V2).samples


@pytest.mark.parametrize("cut", ["in-the-last-reply", "in-the-last-prompts-image", "at-the-last-prompts-end"])
def test_an_episode_past_the_length_limit_is_cut_as_rl_cuts_it(cut, image_model, image, tmp_path):
    engine = CanonicalEngine(image_model.trainer_processor.core, image_model.tokenizer)
    core, registry = _core(image_model, engine, tmp_path / "media", version="v2")
    session_id = _play_images(core, registry, image)
    (whole,) = _samples(core, session_id, "v2")
    (first, last) = _turn_spans(_full_mask(whole))
    image_id = image_model.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    in_last_image = max(i for i in range(first[1], last[0]) if whole.tokens[i] == image_id)
    max_seq_len = {
        "in-the-last-reply": last[1] - 2,
        "in-the-last-prompts-image": in_last_image,
        "at-the-last-prompts-end": last[0],
    }[cut]
    (served,) = _served_within(core, session_id, max_seq_len)
    args = _launch_args(image_model, "")
    args.max_seq_len = max_seq_len

    (sample,) = _sft_samples(args, [_recorded_row(core, session_id)], tmp_path)

    assert len(served.tokens) == (max_seq_len if cut == "in-the-last-reply" else first[1])
    assert sample.tokens == served.tokens and _full_mask(sample) == _full_mask(served)
    assert sample.multimodal_inputs == served.multimodal_inputs
    assert len(sample.multimodal_inputs["images"]) == (2 if cut == "in-the-last-reply" else 1)


def test_an_episode_whose_first_reply_starts_past_the_length_limit_is_refused(image_model, image, tmp_path):
    engine = CanonicalEngine(image_model.trainer_processor.core, image_model.tokenizer)
    core, registry = _core(image_model, engine, tmp_path / "media", version="v2")
    session_id = _play_images(core, registry, image)
    (whole,) = _samples(core, session_id, "v2")
    args = _launch_args(image_model, "")
    args.max_seq_len = _turn_spans(_full_mask(whole))[0][0]

    with pytest.raises(ValueError, match="first trained reply starts past --max-seq-len"):
        _sft_samples(args, [_recorded_row(core, session_id)], tmp_path)


class _CountingExpander:
    """Expands an image to 3 tokens and a clip to 5, so cuts land at known places without a video decoder."""

    image_token_id, video_token_id = 7, 8

    def known_token_id(self, modality):
        return {"image": 7, "video": 8}[modality]

    async def expand_images(self, paths):
        return [[70] * 3 for _ in paths]

    async def expand_videos(self, paths):
        return [[80] * 5 for _ in paths]


@pytest.mark.parametrize(
    ("max_seq_len", "end", "kept"),
    [
        (23, 23, {"images": ["/i1", "/i2"], "videos": ["/v1", "/v2"]}),
        (22, 22, {"images": ["/i1", "/i2"], "videos": ["/v1", "/v2"]}),
        (16, 12, {"images": ["/i1"], "videos": ["/v1"]}),
        (20, 12, {"images": ["/i1"], "videos": ["/v1"]}),
        (11, 11, {"images": ["/i1"], "videos": ["/v1"]}),
        (10, 10, {"images": ["/i1"], "videos": ["/v1"]}),
    ],
    ids=["fits", "in-the-last-reply", "in-the-later-clip", "in-the-later-image", "in-the-first-reply", "first-token"],
)
def test_a_cut_keeps_the_images_and_clips_before_it(max_seq_len, end, kept):
    # A user turn with an image and a clip, a reply, then a tool turn with a clip and an image, and a reply.
    tokens = [1, 7, 8, 2, 2, 2, 3, 8, 7, 4, 4]
    mask = [0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1]
    media = {"images": ["/i1", "/i2"], "videos": ["/v1", "/v2"]}
    expanded, expanded_mask, ends = asyncio.run(_expand_media(_CountingExpander(), tokens, mask, media))
    assert len(expanded) == 23 and ends == {"images": [4, 21], "videos": [9, 18]}

    cut_tokens, cut_mask, cut_media = _cut_to_length(expanded, expanded_mask, media, ends, max_seq_len)

    assert cut_tokens == expanded[:end] and cut_mask == expanded_mask[:end] and cut_media == kept


def test_a_placeholder_of_a_modality_the_episode_carries_no_media_of_is_refused():
    with pytest.raises(ValueError, match=r"1 placeholder token\(s\) 8 but 0 media"):
        asyncio.run(_expand_media(_CountingExpander(), [1, 7, 8, 2], [0, 0, 0, 1], {"images": ["/i1"]}))


@pytest.mark.parametrize("max_seq_len", [0, -1, 7])
def test_a_limit_before_the_first_reply_is_refused(max_seq_len):
    with pytest.raises(ValueError, match="must be positive|first trained reply starts past"):
        _cut_to_length([1, 2, 3, 4, 4, 4, 4, 9, 9], [0, 0, 0, 0, 0, 0, 0, 1, 1], None, {}, max_seq_len)


class _Rows:
    """The rows as samples: off token space the dataset loader's processor path cannot read an ``image_url`` part."""

    def __init__(self, rows: list[dict]):
        self.rows = rows

    def get_samples(self, n: int) -> list[list[Sample]]:
        return [[Sample(prompt=row["messages"], metadata={"tools": row.get("tools")})] for row in self.rows[:n]]


def test_an_episode_with_media_needs_token_space_processing(image_model, image, tmp_path):
    engine = CanonicalEngine(image_model.trainer_processor.core, image_model.tokenizer)
    core, registry = _core(image_model, engine, tmp_path / "media", version="v2")
    row = _recorded_row(core, _play_images(core, registry, image))
    args = _launch_args(image_model, "", token_space=False)
    rollout = load_rollout_function(RolloutFnConstructorInput(args=args, data_source=_Rows([row])), ROLLOUT)

    with pytest.raises(ValueError, match="--multimodal-token-space-processing"):
        asyncio.run(maybe_await(rollout(RolloutFnTrainInput(rollout_id=0))))


def test_an_assistant_message_with_media_is_refused(image_model, image, tmp_path):
    engine = CanonicalEngine(image_model.trainer_processor.core, image_model.tokenizer)
    core, registry = _core(image_model, engine, tmp_path / "media", version="v2")
    row = _recorded_row(core, _play_images(core, registry, image))
    row["messages"][-1]["content"] = [{"type": "text", "text": "here"}, _picture(image)]

    with pytest.raises(ValueError, match="assistant message carries media"):
        _sft_samples(_launch_args(image_model, ""), [row], tmp_path)


def _play_text(core, registry) -> str:
    session_id = registry.create_session()
    messages = [{"role": "user", "content": "make a clip"}]
    for content in ["one", "two"]:
        reply = _reply(asyncio.run(_chat(core, session_id, messages)))
        messages += [reply, {"role": "tool", "tool_call_id": reply["tool_calls"][0]["id"], "content": content}]
    _reply(asyncio.run(_chat(core, session_id, messages)))
    return session_id


def test_a_text_episode_trains_without_token_space(image_model, tmp_path):
    engine = CanonicalEngine(image_model.trainer_processor.core, image_model.tokenizer)
    core, registry = _core(image_model, engine, tmp_path / "media", version="v2")
    session_id = _play_text(core, registry)
    (served,) = _samples(core, session_id, "v2")
    row = _recorded_row(core, session_id)
    # Untrained and with no tokens recorded, a last assistant message is prompt, and so left out.
    row["messages"].append({"role": "assistant", "content": "x", "step_loss_mask": 0, COMPLETION_TOKEN_IDS: None})

    (sample,) = _sft_samples(_launch_args(image_model, "", token_space=False), [row], tmp_path)

    assert sample.tokens == served.tokens and sample.loss_mask == served.loss_mask
    assert sample.multimodal_inputs is None


def test_a_parquet_episode_trains_the_replies_whose_mask_it_left_null(image_model, tmp_path):
    engine = CanonicalEngine(image_model.trainer_processor.core, image_model.tokenizer)
    core, registry = _core(image_model, engine, tmp_path / "media", version="v2")
    session_id = _play_text(core, registry)
    (served,) = _samples(core, session_id, "v2")
    row = _recorded_row(core, session_id)
    row["messages"][0]["step_loss_mask"] = 0

    launch = _launch_args(image_model, "", token_space=False)
    recorded, rendered = _sft_samples(launch, [row, _without_recorded_tokens(row)], tmp_path, parquet=True)

    for sample in (recorded, rendered):
        assert sample.tokens == served.tokens and sample.loss_mask == served.loss_mask


# As GLM-5.3's SGLang strategy, which takes images only.
_IMAGES_ONLY = SimpleNamespace(
    core=SimpleNamespace(strategy=SimpleNamespace(mm_token_expansion_params={"image_token_id": 7}))
)


def test_a_token_space_run_on_a_model_without_clips_trains_text_and_refuses_a_clip(image_model, tmp_path, monkeypatch):
    monkeypatch.setattr(multimodal_sft_rollout, "_build_cpu_processor", lambda processor_args: _IMAGES_ONLY)
    engine = CanonicalEngine(image_model.trainer_processor.core, image_model.tokenizer)
    core, registry = _core(image_model, engine, tmp_path / "media", version="v2")
    session_id = _play_text(core, registry)
    (served,) = _samples(core, session_id, "v2")

    (sample,) = _sft_samples(_launch_args(image_model, ""), [_recorded_row(core, session_id)], tmp_path)

    assert sample.tokens == served.tokens and sample.loss_mask == served.loss_mask
    with pytest.raises(ValueError, match="takes no video media"):
        asyncio.run(_expand_media(MediaExpander(None), [1, 8, 2], [0, 0, 1], {"videos": ["/v1"]}))


@pytest.mark.parametrize(("cut", "refused"), [(2, False), (1, True)], ids=["last-turn", "continued"])
def test_only_a_turn_the_length_limit_cut_and_a_later_turn_continued_makes_no_row(cut, refused, image_model, tmp_path):
    engine = CanonicalEngine(image_model.trainer_processor.core, image_model.tokenizer)
    core, registry = _core(image_model, engine, tmp_path / "media", version="v2")
    session_id = _play_text(core, registry)
    (served,) = _samples(core, session_id, "v2")
    records = json.loads(asyncio.run(core.get_session(session_id)).body)["records"]
    records[cut]["response"]["choices"][0]["finish_reason"] = "length"

    if refused:
        with pytest.raises(ValueError, match="turn 1 was cut by the length limit and continued"):
            sft_row_from_session(records)
    else:
        (sample,) = _sft_samples(_launch_args(image_model, ""), [sft_row_from_session(records)], tmp_path)
        assert sample.tokens == served.tokens and sample.loss_mask == served.loss_mask


def test_a_zero_length_limit_is_refused(image_model, tmp_path):
    engine = CanonicalEngine(image_model.trainer_processor.core, image_model.tokenizer)
    core, registry = _core(image_model, engine, tmp_path / "media", version="v2")
    args = _launch_args(image_model, "", token_space=False)
    args.max_seq_len = 0

    with pytest.raises(ValueError, match="--max-seq-len must be positive, got 0"):
        _sft_samples(args, [_recorded_row(core, _play_text(core, registry))], tmp_path)


def test_an_sft_rollout_has_no_evaluation(image_model, tmp_path):
    engine = CanonicalEngine(image_model.trainer_processor.core, image_model.tokenizer)
    core, registry = _core(image_model, engine, tmp_path / "media", version="v2")
    path = tmp_path / "episodes.jsonl"
    path.write_text(json.dumps(_recorded_row(core, _play_text(core, registry))) + "\n")
    args = _launch_args(image_model, str(path))
    rollout = load_rollout_function(RolloutFnConstructorInput(args=args, data_source=RolloutDataSource(args)), ROLLOUT)

    with pytest.raises(AssertionError, match="no evaluation"):
        asyncio.run(maybe_await(rollout(RolloutFnEvalInput(rollout_id=0))))


@pytest.mark.parametrize("model_id,tito_type", [("zai-org/GLM-4.7-Flash", "glm47"), ("zai-org/GLM-5.3", "glm53")])
def test_a_glm_stop_token_the_next_user_message_replaces_is_left_untrained(model_id, tito_type):
    tokenizer = load_tokenizer(
        model_id, chat_template_path=resolve_fixed_chat_template(tito_type)[0], trust_remote_code=True
    )
    tito = get_tito_tokenizer(tokenizer, tokenizer_type=tito_type)
    args = tito.default_template_args(SingleToolTrajectory.TOOLS)
    observation, user = tokenizer.convert_tokens_to_ids(["<|observation|>", "<|user|>"])
    call_ids = tokenizer.encode("Calling the tool.", add_special_tokens=False)
    answer_ids = tokenizer.encode("Sunny.", add_special_tokens=False) + [user]
    # The tool call went unanswered, so a user message follows the sampled <|observation|> stop.
    plain = [*SingleToolTrajectory.MESSAGES[:3], {"role": "user", "content": "Please answer directly."}]
    messages = [
        *plain[:2],
        {**plain[2], COMPLETION_TOKEN_IDS: call_ids + [observation]},
        plain[3],
        {"role": "assistant", "content": "Sunny.", COMPLETION_TOKEN_IDS: answer_ids},
    ]

    tokens, mask = render_episode(tito, messages, template_args=args)

    first = tito.apply_chat_template(plain[:2], add_generation_prompt=True, tokenize=True, template_args=args)
    second = tito.merge_tokens(plain[:3], plain, first + call_ids + [observation], template_args=args)
    assert second[len(first) + len(call_ids)] != observation
    assert tokens == second + answer_ids
    user_turn = [0] * (len(second) - len(first) - len(call_ids))
    assert mask == [0] * len(first) + [1] * len(call_ids) + user_turn + [1] * len(answer_ids)


@pytest.mark.parametrize("spec", ["dsv4", "dsv41"])
def test_a_special_token_spelling_in_a_deepseek_answer_is_trained_as_text(spec):
    tokenizer = deepseek_tokenizer(spec)
    tito = DEEPSEEK_TITO_CLASSES[spec](tokenizer, chat_template_kwargs={"thinking": False})
    args = tito.default_template_args()
    messages = [
        {"role": "user", "content": "Which marker opens a user turn?"},
        {"role": "assistant", "content": "It is <｜User｜>."},
    ]

    tokens, mask = render_episode(tito, messages, template_args=args)

    prompt = tito.apply_chat_template(messages[:1], add_generation_prompt=True, tokenize=True, template_args=args)
    turn = tito.apply_chat_template(messages, add_generation_prompt=False, tokenize=True, template_args=args)
    assert tokens == turn[: len(tokens)]
    assert tokens.count(tokenizer.convert_tokens_to_ids("<｜User｜>")) == 1
    assert mask == [0] * len(prompt) + [1] * (len(tokens) - len(prompt))


@pytest.mark.parametrize("answer", [{}, {"reasoning_content": ""}], ids=["no_reasoning", "empty_reasoning"])
def test_a_qwen35_answer_without_reasoning_trains_under_thinking(answer):
    model_id, tito_type = MODELS["qwen3.5"]
    template, kwargs = resolve_fixed_chat_template(tito_type)
    tokenizer = load_tokenizer(model_id, chat_template_path=template, trust_remote_code=True)
    tito = get_tito_tokenizer(tokenizer, tokenizer_type=tito_type, chat_template_kwargs=kwargs)
    args = {**tito.default_template_args(), "enable_thinking": True}
    messages = [{"role": "user", "content": "Say hello."}, {"role": "assistant", "content": "Hello.", **answer}]

    tokens, mask = render_episode(tito, messages, template_args=args)

    prompt_text = tito.apply_chat_template(messages[:1], add_generation_prompt=True, template_args=args)
    turn_text = tito.apply_chat_template(messages, add_generation_prompt=False, template_args=args)
    prompt = tito.apply_chat_template(messages[:1], add_generation_prompt=True, tokenize=True, template_args=args)
    completion = tokenizer.encode(turn_text[len(prompt_text) :], add_special_tokens=False)
    while completion[-1] in tito.trailing_token_ids:
        completion.pop()
    assert tokens == prompt + completion
    assert mask == [0] * len(prompt) + [1] * (len(tokens) - len(prompt))


def test_a_kimi_client_answer_without_reasoning_renders_from_parquet_as_from_json(tmp_path):
    tokenizer = load_tokenizer(
        "moonshotai/Kimi-K2.5", chat_template_path=resolve_fixed_chat_template("kimi25")[0], trust_remote_code=True
    )
    tito = get_tito_tokenizer(tokenizer, tokenizer_type="kimi25")
    args = tito.default_template_args()
    messages = [
        {"role": "user", "content": "Hi."},
        {"role": "assistant", "content": "Hello.", "step_loss_mask": 0},
        {"role": "user", "content": "Count to two."},
        {"role": "assistant", "content": "One, two.", "reasoning_content": "Easy."},
    ]
    path = tmp_path / "episodes.parquet"
    pq.write_table(pa.Table.from_pylist([{"messages": messages}]), path)
    (sample,) = Dataset(str(path), tokenizer=None, processor=None, max_length=None, prompt_key="messages").samples

    assert render_episode(tito, sample.prompt, template_args=args) == render_episode(tito, messages, template_args=args)


_NULLABLE_DEFAULT = {
    "type": "function",
    "function": {
        "name": "search",
        "parameters": {
            "type": "object",
            "properties": {"limit": {"type": ["integer", "null"], "default": None}},
        },
    },
}


@pytest.mark.parametrize(
    "model_id,tito_type,template_args",
    [
        ("Qwen/Qwen3.5-9B", "qwen35", {"tools": [_NULLABLE_DEFAULT]}),
        (QWEN38, "qwen38small", {"enable_thinking": None}),
    ],
    ids=["tool_default", "enable_thinking"],
)
def test_a_json_rows_null_template_argument_renders_as_the_template_reads_it(model_id, tito_type, template_args):
    template, kwargs = resolve_fixed_chat_template(tito_type)
    tokenizer = load_tokenizer(model_id, chat_template_path=template, trust_remote_code=True)
    tito = get_tito_tokenizer(tokenizer, tokenizer_type=tito_type, chat_template_kwargs=kwargs)
    args = {**tito.default_template_args(), **template_args}
    messages = [{"role": "user", "content": "Hi."}, {"role": "assistant", "content": "Hello.", "template_args": args}]

    tokens, _ = render_episode(tito, messages, template_args=tito.default_template_args())

    prompt = tito.apply_chat_template(messages[:1], add_generation_prompt=True, tokenize=True, template_args=args)
    assert tokens[: len(prompt)] == prompt
