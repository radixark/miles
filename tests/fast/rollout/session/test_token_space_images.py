"""Images through the session server with --multimodal-token-space-processing.

The stub engine expands media with SGLang's own token-space processor (the Qwen VL strategy, on CPU),
as a server with --enable-token-space-processor does. The tests check what each turn sends, what the
session stores, and that the trainer rebuilds the engine's pixel values from the collected sample.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import threading
import uuid
from dataclasses import replace

import numpy as np
import pytest
import torch
from tests.fast.fixtures.session_fixtures import make_session_server_config

from miles.rollout.session.core import SessionCore
from miles.rollout.session.errors import MessageValidationError, UpstreamResponseError
from miles.rollout.session.image_expansion import build_image_token_counter
from miles.rollout.session.linear_trajectory import SessionRegistry
from miles.rollout.session.samples.codec import (
    COMPUTED_FIELDS,
    COMPUTED_FIELDS_V2,
    decode_samples_and_merge_input_sample,
)
from miles.rollout.session.token_space import rebuild_placeholder_token_ids
from miles.rollout.session.types import SessionRecord
from miles.rollout.session.v2.core import SessionCoreV2
from miles.rollout.session.v2.session_state import SessionRegistryV2
from miles.utils.chat_template_utils import get_tito_tokenizer
from miles.utils.types import Sample

MODEL = "Qwen/Qwen3.8-27B"
IMAGE_PAD = "<|image_pad|>"


def _model_files(model: str) -> str:
    """The model's tokenizer, chat template and processor configs: the token-space processor needs no weights."""
    from huggingface_hub import snapshot_download

    try:
        return snapshot_download(model, allow_patterns=["*.json", "*.jinja", "*.txt", "*.model"])
    except Exception as e:  # noqa: BLE001 - no network and no cache
        pytest.skip(f"cannot fetch {model}'s tokenizer and processor files: {e}")


def _engine_args(model_path: str):
    """The rollout engines' processor settings, as the training actor reads them from the server args."""
    pytest.importorskip("sglang.srt.multimodal.token_space_mm_process.processor")
    from miles.backends.training_utils.data.token_space_media_process import RolloutEngineProcessorArgs

    return RolloutEngineProcessorArgs(
        model_path=model_path,
        tokenizer_path=model_path,
        tokenizer_mode="auto",
        tokenizer_backend="huggingface",
        revision=None,
        model_config_parser="auto",
        model_override_args_json="{}",
        image_processor_backend="pil",
        mm_process_config_json="{}",
        token_space_preprocess_cache_dir=None,
    )


@pytest.fixture(scope="module")
def model_path():
    return _model_files(MODEL)


@pytest.fixture(scope="module")
def tokenizer(model_path):
    """The Qwen3.8 tokenizer with the qwen38small fixed template, as ``--chat-template-path`` installs it."""
    from transformers import AutoTokenizer

    from miles.utils.chat_template_utils.tito_tokenizer import TEMPLATE_DIR, Qwen38SmallTITOTokenizer

    tok = AutoTokenizer.from_pretrained(model_path)
    tok.chat_template = (TEMPLATE_DIR / Qwen38SmallTITOTokenizer.FIXED_TEMPLATE.template).read_text(encoding="utf-8")
    return tok


@pytest.fixture(scope="module")
def engine_args(model_path):
    return _engine_args(model_path)


@pytest.fixture(scope="module")
def trainer_processor(engine_args):
    """The trainer's copy of the engines' token-space processor, built the way the training actor builds it."""
    from miles.backends.training_utils.data.token_space_media_process import build_trainer_processor

    return build_trainer_processor(
        engine_args, mm_processor_worker_num=1, mm_io_worker_num=1, device=torch.device("cpu")
    )


@pytest.fixture(scope="module")
def processor_core(trainer_processor):
    """SGLang's token-space processor for the model."""
    return trainer_processor.core


def _data_url(width: int, height: int, color: tuple[int, int, int]) -> str:
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def _image_urls(messages: list[dict]) -> list[str]:
    return [
        part["image_url"]["url"]
        for message in messages
        if isinstance(message.get("content"), list)
        for part in message["content"]
        if part.get("type") == "image_url"
    ]


def _user(text: str, url: str | None = None) -> dict:
    content = [{"type": "text", "text": text}]
    if url is not None:
        content.append({"type": "image_url", "image_url": {"url": url}})
    return {"role": "user", "content": content}


class TokenSpaceEngine:
    """A chat backend that expands media like SGLang with --enable-token-space-processor: the message
    media and the request's ``input_ids`` go through the token-space processor, from
    ``mm_token_expansion_start_len`` on, and the expanded prompt is returned when asked for."""

    def __init__(
        self, core, tokenizer, *, reply: str = "ok", return_prompt: bool = True, end_token: str = "<|im_end|>"
    ):
        self.core = core
        self.reply = reply
        self.output_ids = tokenizer.encode(reply, add_special_tokens=False) + [
            tokenizer.convert_tokens_to_ids(end_token)
        ]
        self.return_prompt = return_prompt
        self.bodies: list[dict] = []
        self.outputs: list[dict] = []  # the processor's output per request with media: pixels, grids, ...
        self.prompts: list[list[int]] = []  # the prompt each request ran

    async def do_proxy(self, request, path, *, body, headers):
        payload = json.loads(body)
        self.bodies.append(payload)
        prompt_ids = payload["input_ids"]
        paths = _image_urls(payload["messages"])
        if paths:
            output = await self.core.process(
                image_data=paths,
                input_ids=prompt_ids,
                mm_token_expansion_start_len=payload.get("mm_token_expansion_start_len", 0),
            )
            prompt_ids = output["input_ids"][0].tolist()
            self.outputs.append(output)
        self.prompts.append(prompt_ids)
        choice = {
            "index": 0,
            "message": {"role": "assistant", "content": self.reply},
            "finish_reason": "stop",
            "meta_info": {
                "prompt_tokens": len(prompt_ids),
                "completion_tokens": len(self.output_ids),
                "output_token_logprobs": [[-0.1, token_id] for token_id in self.output_ids],
            },
        }
        if payload.get("return_prompt_token_ids") and self.return_prompt:
            choice["prompt_token_ids"] = prompt_ids
        response = {
            "id": f"stub-{len(self.bodies)}",
            "object": "chat.completion",
            "choices": [choice],
            "usage": {"prompt_tokens": len(prompt_ids), "completion_tokens": len(self.output_ids)},
        }
        return {
            "status_code": 200,
            "response_body": json.dumps(response),
            "headers": {"content-type": "application/json"},
        }


def _make_core(
    version: str,
    tokenizer,
    engine,
    media_dir,
    *,
    token_space: bool = True,
    addition_r3: bool = False,
    model: str = MODEL,
    tito_model: str = "qwen38small",
    **overrides,
):
    tito = get_tito_tokenizer(tokenizer, tokenizer_type=tito_model)
    config = make_session_server_config(
        **{
            "use_session_server": version,
            "hf_checkpoint": model,
            "tito_model": tito_model,
            "instance_id": uuid.uuid4().hex,
            "session_sample_picker_path": "miles.rollout.session.v2.picker_hub.drop_rolled_back_leaves",
            "session_sample_postprocessor_path": "miles.rollout.session.v2.postprocessor_hub.default_postprocess",
            "multimodal_token_space_processing": token_space,
            "shared_media_dir": str(media_dir),
            **overrides,
        }
    )
    if version == "v2":
        registry = SessionRegistryV2(tokenizer, tito_tokenizer=tito)
        return SessionCoreV2(engine, registry, config, config.instance_id, use_addition_r3=addition_r3), registry
    registry = SessionRegistry(tokenizer, tito_tokenizer=tito)
    return SessionCore(engine, registry, config, config.instance_id, use_addition_r3=addition_r3), registry


async def _chat(core, session_id: str, messages: list[dict]):
    body = json.dumps({"model": "default", "messages": messages, "max_tokens": 8}).encode()
    return await core.chat_completions(session_id, method="POST", query="", headers={}, body=body)


def _samples(core, session_id: str, version: str) -> list[Sample]:
    reply = asyncio.run(core.collect_samples(session_id, max_seq_len=None))
    assert reply.status_code == 200, reply.body
    fields = COMPUTED_FIELDS_V2 if version == "v2" else COMPUTED_FIELDS
    return decode_samples_and_merge_input_sample(reply.body, Sample(), fields=fields).samples


@pytest.mark.parametrize("inline", [False, True], ids=["shared", "inline"])
@pytest.mark.parametrize("version", ["v1", "v2"])
def test_images_flow_through_the_session_server_in_token_space(
    version, inline, tokenizer, processor_core, trainer_processor, tmp_path
):
    from miles.backends.training_utils.data.token_space_media_process import (
        compute_multimodal_train_inputs,
        resolved_multimodal_train_inputs,
    )

    pad_id = tokenizer.convert_tokens_to_ids(IMAGE_PAD)
    engine = TokenSpaceEngine(processor_core, tokenizer)
    media = {"shared_media_dir": None, "inline_media": True} if inline else {}
    core, registry = _make_core(version, tokenizer, engine, tmp_path, **media)
    session_id = registry.create_session()
    first, second = _data_url(64, 64, (200, 10, 10)), _data_url(96, 64, (5, 5, 5))

    turn1 = [_user("look", first)]
    response = asyncio.run(_chat(core, session_id, turn1))
    assert response.status_code == 200, response.body
    choice = json.loads(response.body)["choices"][0]
    assert "prompt_token_ids" not in choice, "the client did not ask for the prompt"
    turn2 = turn1 + [choice["message"], _user("next", second)]
    assert asyncio.run(_chat(core, session_id, turn2)).status_code == 200

    # Turn 1 is rendered with one placeholder and expanded from the start.
    body1, body2 = engine.bodies
    assert body1["mm_token_expansion_start_len"] == 0 and body1["return_prompt_token_ids"] is True
    assert body1["input_ids"].count(pad_id) == 1
    # Turn 2 sends turn 1's expanded prompt and completion, then the new turn with one placeholder.
    start = body2["mm_token_expansion_start_len"]
    assert body2["input_ids"][:start] == engine.prompts[0] + engine.output_ids
    assert body2["input_ids"][start:].count(pad_id) == 1
    # Both images reach the engine as shared paths, under the media dir, named by content, or inline as sent.
    paths = _image_urls(body2["messages"])
    if inline:
        assert paths == [first, second] and not any(tmp_path.iterdir())
    else:
        assert len(paths) == 2 and all(path.startswith(str(tmp_path.resolve())) for path in paths)
    assert _image_urls(body1["messages"]) == paths[:1]

    samples = _samples(core, session_id, version)
    (sample,) = samples
    assert sample.multimodal_inputs == {"images": paths}
    reply_len = len(engine.output_ids)
    assert sample.loss_mask.count(1) == 2 * reply_len, "only the two sampled replies are trained"
    # The sample is turn 2's expanded prompt plus its reply.
    assert sample.tokens == engine.prompts[1] + engine.output_ids

    # The trainer rebuilds from the references and the expanded tokens what the engine computed.
    built = compute_multimodal_train_inputs(
        trainer_processor,
        [sample.multimodal_inputs],
        [torch.tensor(sample.tokens)],
        mm_processor_worker_num=1,
        with_sglang_placement=False,
        device=torch.device("cpu"),
    )
    (train_inputs,) = resolved_multimodal_train_inputs(built.multimodal_train_inputs)
    assert torch.equal(train_inputs["pixel_values"], engine.outputs[-1]["pixel_values"])
    assert train_inputs["image_grid_thw"].shape[0] == 2


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_a_retry_resends_the_checkpoint_it_continues(version, tokenizer, processor_core, tmp_path):
    """The agent retries turn 2 with another screenshot: v1 rolls back to turn 1, v2 branches under it.
    Both send turn 1's expanded checkpoint again and expand only the new image."""
    engine = TokenSpaceEngine(processor_core, tokenizer)
    core, registry = _make_core(version, tokenizer, engine, tmp_path)
    session_id = registry.create_session()
    first, second, retry = (_data_url(64, 64, c) for c in ((200, 10, 10), (5, 5, 5), (9, 90, 9)))

    turn1 = [_user("look", first)]
    assistant = json.loads(asyncio.run(_chat(core, session_id, turn1)).body)["choices"][0]["message"]
    for url in (second, retry):
        assert asyncio.run(_chat(core, session_id, turn1 + [assistant, _user("next", url)])).status_code == 200

    _, body2, body3 = engine.bodies
    start = body2["mm_token_expansion_start_len"]
    assert body3["mm_token_expansion_start_len"] == start
    assert body3["input_ids"][:start] == body2["input_ids"][:start] == engine.prompts[0] + engine.output_ids
    # Same text, other screenshot: the same placeholder form, but another image path.
    assert body3["input_ids"] == body2["input_ids"]
    assert _image_urls(body3["messages"])[1] != _image_urls(body2["messages"])[1]

    samples = _samples(core, session_id, version)
    retried = [s for s in samples if s.multimodal_inputs["images"][1] == _image_urls(body3["messages"])[1]]
    assert len(retried) == 1 and retried[0].tokens == engine.prompts[2] + engine.output_ids


class CutFirstTurnEngine(TokenSpaceEngine):
    async def do_proxy(self, request, path, *, body, headers):
        result = await super().do_proxy(request, path, body=body, headers=headers)
        if len(self.bodies) == 1:
            response = json.loads(result["response_body"])
            choice = response["choices"][0]
            choice["finish_reason"] = "length"
            choice["meta_info"]["output_token_logprobs"].pop()
            choice["meta_info"]["completion_tokens"] -= 1
            response["usage"]["completion_tokens"] -= 1
            result["response_body"] = json.dumps(response)
        return result


def _non_assistant_mismatches(core, session_id: str) -> list[dict]:
    """The stub's replies differ from the template, so only mismatches outside assistant text count."""
    metadata = json.loads(asyncio.run(core.get_session(session_id)).body)["metadata"]
    assert "tito_session_mismatch" in metadata, "the mismatch was computed"
    return [m for m in metadata["tito_session_mismatch"] if m["type"] != "assistant_text"]


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_a_turn_with_an_image_cut_by_length_can_be_continued(version, tokenizer, processor_core, tmp_path):
    pad_id = tokenizer.convert_tokens_to_ids(IMAGE_PAD)
    engine = CutFirstTurnEngine(processor_core, tokenizer, reply="<think>\nlet me look")
    core, registry = _make_core(version, tokenizer, engine, tmp_path, allow_truncated_continuation=True)
    session_id = registry.create_session()
    messages = [_user("look", _data_url(640, 480, (200, 10, 10)))]
    for text in ("next", "and then"):
        response = asyncio.run(_chat(core, session_id, messages))
        assert response.status_code == 200, response.body
        assert _non_assistant_mismatches(core, session_id) == []
        messages = messages + [json.loads(response.body)["choices"][0]["message"], _user(text)]
    assert asyncio.run(_chat(core, session_id, messages)).status_code == 200

    truncated = engine.prompts[0] + engine.output_ids[:-1]
    assert engine.prompts[0].count(pad_id) - 1 > len(engine.output_ids), "the expansion outgrows the completion"
    body2 = engine.bodies[1]
    assert body2["mm_token_expansion_start_len"] == len(truncated)
    assert body2["input_ids"][: len(truncated)] == truncated
    (sample,) = _samples(core, session_id, version)
    assert sample.tokens == engine.prompts[2] + engine.output_ids
    assert _non_assistant_mismatches(core, session_id) == []


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_the_tito_mismatch_compares_the_render_with_one_placeholder_per_image(
    version, tokenizer, processor_core, tmp_path
):
    pad_id = tokenizer.convert_tokens_to_ids(IMAGE_PAD)
    engine = CutFirstTurnEngine(processor_core, tokenizer)
    core, registry = _make_core(version, tokenizer, engine, tmp_path, allow_truncated_continuation=True)
    session_id = registry.create_session()
    messages = [_user("look", _data_url(64, 64, (200, 10, 10)))]
    for message in (_user("text only"), _user("next", _data_url(96, 64, (5, 5, 5)))):
        response = asyncio.run(_chat(core, session_id, messages))
        assert response.status_code == 200, response.body
        messages = messages + [json.loads(response.body)["choices"][0]["message"], message]
    assert asyncio.run(_chat(core, session_id, messages)).status_code == 200
    messages[-1] = _user("next", _data_url(96, 64, (9, 90, 9)))
    assert asyncio.run(_chat(core, session_id, messages)).status_code == 200

    samples = _samples(core, session_id, version)
    assert samples and all(sample.tokens.count(pad_id) > 2 for sample in samples), "the samples are expanded"
    assert _non_assistant_mismatches(core, session_id) == []


def _record(input_ids, output_ids, *, start_len=None, suffix=None) -> SessionRecord:
    request = {"input_ids": input_ids}
    if start_len is not None:
        request.update(mm_token_expansion_start_len=start_len, mm_placeholder_suffix=suffix)
    output = [[-0.1, token_id] for token_id in output_ids]
    response = {"choices": [{"meta_info": {"output_token_logprobs": output}}]}
    return SessionRecord(
        timestamp=0.0, method="POST", path="/v1/chat/completions", request=request, response=response, status_code=200
    )


class TestRebuildPlaceholderTokenIds:
    # 9 is a placeholder that the engine expands to three 9s.
    def test_a_chain_without_media_is_returned_as_stored(self):
        assert rebuild_placeholder_token_ids([1, 2, 3], [_record([1, 2], [3])]) == [1, 2, 3]

    def test_each_turn_replaces_its_expanded_part_with_the_placeholders_it_sent(self):
        first = _record([1, 9, 9, 9, 2], [5, 6], start_len=0, suffix=[1, 9, 2])
        second = _record([1, 9, 9, 9, 2, 5, 6, 7, 9, 9, 9], [8], start_len=7, suffix=[7, 9])
        stored = [1, 9, 9, 9, 2, 5, 6, 7, 9, 9, 9, 8]
        assert rebuild_placeholder_token_ids(stored, [first, second]) == [1, 9, 2, 5, 6, 7, 9, 8]

    def test_a_re_rendered_trailing_token_is_dropped_before_the_suffix(self):
        # GLM re-renders the sampled stop token 6 as 4 when it merges the next turn.
        first = _record([1, 9, 9, 9, 2], [5, 6], start_len=0, suffix=[1, 9, 2])
        second = _record([1, 9, 9, 9, 2, 5, 4, 9, 9, 9], [8], start_len=6, suffix=[4, 9])
        assert rebuild_placeholder_token_ids([1, 9, 9, 9, 2, 5, 4, 9, 9, 9, 8], [first, second]) == [
            1,
            9,
            2,
            5,
            4,
            9,
            8,
        ]

    def test_text_turns_before_the_first_image_are_kept_as_sent(self):
        first = _record([1, 2], [5])
        second = _record([1, 2, 5, 7, 9, 9, 9], [8], start_len=3, suffix=[7, 9])
        assert rebuild_placeholder_token_ids([1, 2, 5, 7, 9, 9, 9, 8], [first, second]) == [1, 2, 5, 7, 9, 8]


def test_text_requests_are_unchanged_with_the_flag_on(tokenizer, processor_core, tmp_path):
    engine = TokenSpaceEngine(processor_core, tokenizer)
    core, registry = _make_core("v2", tokenizer, engine, tmp_path)
    session_id = registry.create_session()
    assert asyncio.run(_chat(core, session_id, [_user("hi")])).status_code == 200
    (body,) = engine.bodies
    assert "mm_token_expansion_start_len" not in body and "return_prompt_token_ids" not in body
    (sample,) = _samples(core, session_id, "v2")
    assert sample.multimodal_inputs is None and sample.tokens == body["input_ids"] + engine.output_ids


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_without_the_flag_media_are_refused(version, tokenizer, processor_core, tmp_path):
    engine = TokenSpaceEngine(processor_core, tokenizer)
    core, registry = _make_core(version, tokenizer, engine, tmp_path, token_space=False)
    session_id = registry.create_session()
    with pytest.raises(MessageValidationError, match="--multimodal-token-space-processing"):
        asyncio.run(_chat(core, session_id, [_user("look", _data_url(64, 64, (1, 2, 3)))]))
    assert engine.bodies == [], "nothing reached the engine"


def test_an_engine_without_token_space_processing_is_refused(tokenizer, processor_core, tmp_path):
    engine = TokenSpaceEngine(processor_core, tokenizer, return_prompt=False)
    core, registry = _make_core("v2", tokenizer, engine, tmp_path)
    session_id = registry.create_session()
    with pytest.raises(UpstreamResponseError, match="did not return the expanded prompt"):
        asyncio.run(_chat(core, session_id, [_user("look", _data_url(64, 64, (1, 2, 3)))]))
    assert registry.get_session(session_id).tree.nodes == [], "nothing was committed"


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_a_reply_without_the_expanded_prompt_is_a_failed_last_call(version, tokenizer, processor_core, tmp_path):
    engine = TokenSpaceEngine(processor_core, tokenizer)
    core, registry = _make_core(version, tokenizer, engine, tmp_path)
    session_id = registry.create_session()
    turn1 = [_user("look", _data_url(64, 64, (1, 2, 3)))]
    assistant = json.loads(asyncio.run(_chat(core, session_id, turn1)).body)["choices"][0]["message"]

    engine.return_prompt = False
    with pytest.raises(UpstreamResponseError, match="did not return the expanded prompt") as refused:
        asyncio.run(_chat(core, session_id, turn1 + [assistant, _user("next", _data_url(64, 64, (4, 5, 6)))]))

    reply = asyncio.run(core.collect_samples(session_id, max_seq_len=None))
    fields = COMPUTED_FIELDS_V2 if version == "v2" else COMPUTED_FIELDS
    collected = decode_samples_and_merge_input_sample(reply.body, Sample(), fields=fields)
    assert refused.value.status_code == 502
    assert len(collected.samples) == 1, "the turn before it is still recorded"
    assert collected.session_metadata["last_model_call_failed"] is True


@pytest.mark.parametrize("field, value", [("mm_token_expansion_start_len", 3), ("mm_placeholder_suffix", [1, 2])])
def test_a_client_cannot_set_the_expansion_fields(field, value, tokenizer, processor_core, tmp_path):
    engine = TokenSpaceEngine(processor_core, tokenizer)
    core, registry = _make_core("v2", tokenizer, engine, tmp_path)
    session_id = registry.create_session()
    body = json.dumps({"messages": [_user("hi")], field: value}).encode()
    with pytest.raises(MessageValidationError, match=field):
        asyncio.run(core.chat_completions(session_id, method="POST", query="", headers={}, body=body))
    assert engine.bodies == [], "nothing reached the engine"


@pytest.mark.parametrize("version", ["v1", "v2"])
@pytest.mark.parametrize("nested", [False, True], ids=["on-the-part", "in-the-source"])
def test_per_part_media_options_are_refused_with_the_turn(version, nested, tokenizer, processor_core, tmp_path):
    """A part option such as max_pixels is refused on the turn that carries it (400), not at the samples op
    after every turn ran: a media reference carries only its source, so the option would be dropped."""
    engine = TokenSpaceEngine(processor_core, tokenizer)
    core, registry = _make_core(version, tokenizer, engine, tmp_path)
    session_id = registry.create_session()
    message = _user("look", _data_url(64, 64, (1, 2, 3)))
    part = message["content"][1]
    (part["image_url"] if nested else part)["max_pixels"] = 1024
    with pytest.raises(MessageValidationError, match="max_pixels"):
        asyncio.run(_chat(core, session_id, [message]))
    assert engine.bodies == [], "nothing reached the engine"


@pytest.mark.parametrize("version", ["v1", "v2"])
@pytest.mark.parametrize(
    "url",
    ["data:image/png;base64", "data:image/png;base64,", "data:image/png;base64,!!!!", "data:image/png,raw"],
    ids=["no-payload", "empty", "invalid-base64", "not-base64"],
)
def test_an_unreadable_data_url_is_refused_before_the_session_changes(
    version, url, tokenizer, processor_core, tmp_path
):
    """Sent as a retry, so v1 shows its history is kept."""
    engine = TokenSpaceEngine(processor_core, tokenizer)
    core, registry = _make_core(version, tokenizer, engine, tmp_path)
    session_id = registry.create_session()
    assert asyncio.run(_chat(core, session_id, [_user("hi")])).status_code == 200
    before = json.loads(asyncio.run(core.get_session(session_id)).body)["records"]

    with pytest.raises(MessageValidationError, match="data URL|empty"):
        asyncio.run(_chat(core, session_id, [_user("look", url)]))
    assert len(engine.bodies) == 1, "nothing more reached the engine"
    assert json.loads(asyncio.run(core.get_session(session_id)).body)["records"] == before


def _video_part(url: str, **options) -> dict:
    """A Qwen video part: the template needs ``video``, the engine reads ``video_url``."""
    return {"type": "video_url", "video": url, "video_url": {"url": url, **options}}


@pytest.mark.parametrize("version", ["v1", "v2"])
@pytest.mark.parametrize("option", ["max_frames", "max_tokens_per_frame", "max_image_tokens", "max_dynamic_patch"])
def test_options_in_any_source_field_are_refused(version, option, tokenizer, processor_core, tmp_path):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"mp4")
    engine = TokenSpaceEngine(processor_core, tokenizer)
    core, registry = _make_core(version, tokenizer, engine, tmp_path)
    session_id = registry.create_session()
    part = _video_part(str(video), **{option: 2})
    message = {"role": "user", "content": [{"type": "text", "text": "watch"}, part]}
    with pytest.raises(MessageValidationError, match=option):
        asyncio.run(_chat(core, session_id, [message]))
    assert engine.bodies == [], "nothing reached the engine"


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a file whatever its mode")
@pytest.mark.parametrize("version", ["v1", "v2"])
def test_a_file_the_server_cannot_read_is_refused_before_the_session_changes(
    version, tokenizer, processor_core, tmp_path
):
    image = tmp_path / "locked.png"
    image.write_bytes(b"png")
    image.chmod(0)
    engine = TokenSpaceEngine(processor_core, tokenizer)
    core, registry = _make_core(version, tokenizer, engine, tmp_path)
    session_id = registry.create_session()
    assert asyncio.run(_chat(core, session_id, [_user("hi")])).status_code == 200
    before = json.loads(asyncio.run(core.get_session(session_id)).body)["records"]

    with pytest.raises(MessageValidationError, match="Permission denied"):
        asyncio.run(_chat(core, session_id, [_user("look", str(image))]))
    assert len(engine.bodies) == 1, "nothing more reached the engine"
    assert json.loads(asyncio.run(core.get_session(session_id)).body)["records"] == before


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_a_part_naming_two_different_media_is_refused(version, tokenizer, processor_core, tmp_path):
    engine = TokenSpaceEngine(processor_core, tokenizer)
    core, registry = _make_core(version, tokenizer, engine, tmp_path)
    session_id = registry.create_session()
    part = {
        "type": "image",
        "image": _data_url(64, 64, (1, 2, 3)),
        "image_url": {"url": _data_url(64, 64, (9, 9, 9))},
    }
    with pytest.raises(MessageValidationError, match="different media"):
        asyncio.run(_chat(core, session_id, [{"role": "user", "content": [part]}]))
    assert engine.bodies == [], "nothing reached the engine"


def test_a_client_that_asks_for_the_prompt_gets_the_expanded_one(tokenizer, processor_core, tmp_path):
    engine = TokenSpaceEngine(processor_core, tokenizer)
    core, registry = _make_core("v2", tokenizer, engine, tmp_path)
    session_id = registry.create_session()
    messages = [_user("look", _data_url(64, 64, (1, 2, 3)))]
    body = json.dumps({"messages": messages, "return_prompt_token_ids": True}).encode()
    response = asyncio.run(core.chat_completions(session_id, method="POST", query="", headers={}, body=body))
    assert json.loads(response.body)["choices"][0]["prompt_token_ids"] == engine.prompts[0]


async def test_the_samples_worker_builds_from_its_snapshot(tokenizer, processor_core, tmp_path, monkeypatch):
    """The samples op snapshots the session under its lock and builds in a worker thread. A chat with a
    new image that lands during the build must not reach it: the build returns what a build with no
    chat in between returns. The media are immutable files named by content, so the snapshot's records
    are all the build reads."""
    engine = TokenSpaceEngine(processor_core, tokenizer)
    core, registry = _make_core("v2", tokenizer, engine, tmp_path)
    session_id = registry.create_session()
    turn1 = [_user("look", _data_url(64, 64, (200, 10, 10)))]
    first = await _chat(core, session_id, turn1)
    assert first.status_code == 200, first.body
    expected = await core.collect_samples(session_id, max_seq_len=None)
    assert expected.status_code == 200, expected.body

    started, release = asyncio.Event(), threading.Event()
    loop = asyncio.get_running_loop()
    collect = core._collect_samples

    def blocked(sid, snapshot, **kwargs):
        loop.call_soon_threadsafe(started.set)
        assert release.wait(timeout=5)
        return collect(sid, snapshot, **kwargs)

    monkeypatch.setattr(core, "_collect_samples", blocked)
    task = asyncio.create_task(core.collect_samples(session_id, max_seq_len=None))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        assistant = json.loads(first.body)["choices"][0]["message"]
        turn2 = turn1 + [assistant, _user("next", _data_url(96, 64, (5, 5, 5)))]
        assert (await _chat(core, session_id, turn2)).status_code == 200
    finally:
        release.set()
        response = await task
    await core.close()

    assert response.status_code == 200, response.body
    assert response.body == expected.body
    (sample,) = decode_samples_and_merge_input_sample(response.body, Sample(), fields=COMPUTED_FIELDS_V2).samples
    assert len(sample.multimodal_inputs["images"]) == 1


class RoutedExpertsEngine(TokenSpaceEngine):
    """The token-space engine with routed-experts capture: a request with ``return_routed_experts`` gets
    rows [routed_experts_start_len, seqlen - 1) counted on the expanded prompt it ran, each row holding
    its absolute position, so a sample's rows can be checked against its tokens."""

    LAYERS, TOPK = 2, 2

    async def do_proxy(self, request, path, *, body, headers):
        result = await super().do_proxy(request, path, body=body, headers=headers)
        payload = self.bodies[-1]
        if not payload.get("return_routed_experts"):
            return result
        response = json.loads(result["response_body"])
        seqlen = len(self.prompts[-1]) + len(self.output_ids)
        rows = np.arange(payload.get("routed_experts_start_len", 0), seqlen - 1, dtype=np.int32)
        patch = np.repeat(rows[:, None, None], self.LAYERS * self.TOPK, axis=1).reshape(-1, self.LAYERS, self.TOPK)
        meta = response["choices"][0]["meta_info"]
        meta["routed_experts"] = base64.b64encode(np.ascontiguousarray(patch).tobytes()).decode("ascii")
        result["response_body"] = json.dumps(response)
        return result


def _r3_core(version, tokenizer, engine, media_dir, *, replay: bool = True, picker: str | None = None):
    overrides = {"session_sample_picker_path": picker} if picker else {}
    return _make_core(
        version,
        tokenizer,
        engine,
        media_dir,
        addition_r3=True,
        use_rollout_routing_replay=replay,
        pause_generation_mode="in_place",
        num_layers=RoutedExpertsEngine.LAYERS,
        moe_router_topk=RoutedExpertsEngine.TOPK,
        **overrides,
    )


def test_addition_r3_rows_follow_the_expanded_media_across_turns_and_branches(tokenizer, processor_core, tmp_path):
    """Every turn asks for the rows after the checkpoint's expanded length; a branch off an earlier node
    (a fold rewrites the second user turn) starts at that node's expanded length; each leaf's sample
    reassembles exactly len(tokens) - 1 rows whose positions match its tokens."""
    engine = RoutedExpertsEngine(processor_core, tokenizer)
    # The fold picker keeps both leaves: a sibling with another prompt is a branch, not a retry.
    picker = "miles.rollout.session.v2.picker_hub.drop_same_prompt_retries"
    core, registry = _r3_core("v2", tokenizer, engine, tmp_path, picker=picker)
    session_id = registry.create_session()
    turn1 = [_user("look", _data_url(64, 64, (200, 10, 10)))]
    response = asyncio.run(_chat(core, session_id, turn1))
    assert response.status_code == 200, response.body
    assistant = json.loads(response.body)["choices"][0]["message"]
    for text, color in (("next", (5, 5, 5)), ("after the fold", (9, 9, 9))):
        message = _user(text, _data_url(96, 64, color))
        assert asyncio.run(_chat(core, session_id, turn1 + [assistant, message])).status_code == 200

    checkpoint1 = engine.prompts[0] + engine.output_ids
    assert engine.bodies[0]["routed_experts_start_len"] == 0
    assert [body["routed_experts_start_len"] for body in engine.bodies[1:]] == [len(checkpoint1) - 1] * 2

    samples = _samples(core, session_id, "v2")
    assert len(samples) == 2, "one sample per leaf"
    # Turn 1's reply is the first response tokens of both leaves; it trains in the earlier leaf only. The
    # spans that place it count expanded tokens, like the tokens, so turn 1's image does not shift them.
    first, second = sorted(samples, key=lambda sample: sample.metadata["leaf"]["node_id"])
    shared = len(engine.output_ids)
    assert first.loss_mask[:shared] == [1] * shared
    assert second.loss_mask[:shared] == [0] * shared, "the shared reply is masked in the later leaf"
    pad_id = tokenizer.convert_tokens_to_ids(IMAGE_PAD)
    for sample in samples:
        rows = sample.rollout_routed_experts
        assert rows.shape == (len(sample.tokens) - 1, RoutedExpertsEngine.LAYERS, RoutedExpertsEngine.TOPK)
        # Rows carry their absolute position: a correct assembly is 0, 1, 2, ...
        assert rows[:, 0, 0].tolist() == list(range(len(sample.tokens) - 1))
        assert sample.tokens.count(pad_id) > 2, "both images are expanded"
        sample.validate()


def test_addition_r3_rows_after_a_v1_rollback_follow_the_kept_checkpoint(tokenizer, processor_core, tmp_path):
    engine = RoutedExpertsEngine(processor_core, tokenizer)
    core, registry = _r3_core("v1", tokenizer, engine, tmp_path)
    session_id = registry.create_session()
    turn1 = [_user("look", _data_url(64, 64, (200, 10, 10)))]
    assistant = json.loads(asyncio.run(_chat(core, session_id, turn1)).body)["choices"][0]["message"]
    for color in ((5, 5, 5), (9, 9, 9)):
        message = _user("next", _data_url(96, 64, color))
        assert asyncio.run(_chat(core, session_id, turn1 + [assistant, message])).status_code == 200

    checkpoint1 = engine.prompts[0] + engine.output_ids
    assert [body["routed_experts_start_len"] for body in engine.bodies] == [0] + [len(checkpoint1) - 1] * 2
    (sample,) = _samples(core, session_id, "v1")
    assert sample.rollout_routed_experts[:, 0, 0].tolist() == list(range(len(sample.tokens) - 1))
    assert sample.tokens == engine.prompts[2] + engine.output_ids


def test_with_replay_off_no_offset_is_sent_with_media(tokenizer, processor_core, tmp_path):
    """Without --use-rollout-routing-replay the request carries return_routed_experts=False, so no
    offset is computed or sent, media or not."""
    engine = RoutedExpertsEngine(processor_core, tokenizer)
    core, registry = _r3_core("v2", tokenizer, engine, tmp_path, replay=False)
    session_id = registry.create_session()
    assert asyncio.run(_chat(core, session_id, [_user("look", _data_url(64, 64, (1, 2, 3)))])).status_code == 200
    (body,) = engine.bodies
    assert body["return_routed_experts"] is False and "routed_experts_start_len" not in body


@pytest.fixture(
    scope="module",
    params=[{"max_pixels": 401408}, {"size": {"shortest_edge": 65536, "longest_edge": 401408}}],
    ids=["max_pixels", "size"],
)
def small_images(request, engine_args):
    from miles.backends.training_utils.data.token_space_media_process import build_trainer_processor

    core = build_trainer_processor(
        replace(engine_args, mm_process_config_json=json.dumps({"image": request.param})),
        mm_processor_worker_num=1,
        mm_io_worker_num=1,
        device=torch.device("cpu"),
    ).core
    return request.param, core


def test_the_image_count_follows_the_engines_image_settings(tokenizer, small_images, tmp_path):
    image, processor_core = small_images
    engine = TokenSpaceEngine(processor_core, tokenizer)
    core, registry = _make_core("v2", tokenizer, engine, tmp_path, image_process_config=image)
    counter = build_image_token_counter(core.config, tokenizer)
    core.image_token_counter = counter
    session_id = registry.create_session()
    response = asyncio.run(_chat(core, session_id, [_user("look", _data_url(1920, 1080, (9, 40, 90)))]))
    assert response.status_code == 200, response.body

    pad_id = tokenizer.convert_tokens_to_ids(IMAGE_PAD)
    (path,) = _image_urls(engine.bodies[0]["messages"])
    assert engine.prompts[0].count(pad_id) == counter.count(path)
    assert (
        counter.count(path)
        < counter.processor._get_num_multimodal_tokens(image_sizes=[(1080, 1920)]).num_image_tokens[0]
    )


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_the_session_servers_image_count_matches_the_engines_expansion(version, tokenizer, processor_core, tmp_path):
    engine = TokenSpaceEngine(processor_core, tokenizer)
    core, registry = _make_core(version, tokenizer, engine, tmp_path)
    counter = build_image_token_counter(core.config, tokenizer)
    core.image_token_counter = counter
    session_id = registry.create_session()
    messages = []
    for size in ((1280, 720), (1920, 1080), (333, 517)):
        messages.append(_user("look", _data_url(*size, (size[0] % 256, 40, 90))))
        response = asyncio.run(_chat(core, session_id, messages))
        assert response.status_code == 200, response.body
        messages.append(json.loads(response.body)["choices"][0]["message"])

    pad_id = tokenizer.convert_tokens_to_ids(IMAGE_PAD)
    paths = _image_urls(engine.bodies[-1]["messages"])
    assert [prompt.count(pad_id) for prompt in engine.prompts] == [
        sum(counter.count(path) for path in paths[: turn + 1]) for turn in range(3)
    ]
