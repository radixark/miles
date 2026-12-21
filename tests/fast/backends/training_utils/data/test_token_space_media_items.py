"""Trie packing's media items, from the trainer's token-space processor (``_sample_media_items``): each item's
rows of the sample's merged inputs, which SGLang returns (``return_item_rows``).

On SGLang's Qwen token-space strategy with an offline Qwen3-VL processor (a word-level tokenizer over its special
tokens, no downloads), for three images: 56x56, 112x112, then the first again.
"""

import asyncio

import pytest
import torch
from PIL import Image
from sglang.srt.multimodal.token_space_mm_process.models.qwen_vl import QwenTokenSpaceProcessStrategy
from sglang.srt.multimodal.token_space_mm_process.processor import TokenSpaceProcessor
from tokenizers import Tokenizer, models
from transformers import (
    PreTrainedTokenizerFast,
    Qwen2VLImageProcessor,
    Qwen3VLConfig,
    Qwen3VLProcessor,
    Qwen3VLVideoProcessor,
)

from miles.backends.training_utils.data import token_space_media_process
from miles.backends.training_utils.data.token_space_media_process import TrainerProcessor

_IMAGE_PAD, _VIDEO_PAD, _VISION_START, _VISION_END = 2, 3, 4, 5
_MERGE_SIZE = 2


def _hf_processor() -> Qwen3VLProcessor:
    tokens = ["[UNK]", "[PAD]", "<|image_pad|>", "<|video_pad|>", "<|vision_start|>", "<|vision_end|>"]
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(
            models.WordLevel({token: index for index, token in enumerate(tokens)}, unk_token="[UNK]")
        ),
        unk_token="[UNK]",
        pad_token="[PAD]",
        additional_special_tokens=tokens[2:],
    )
    size = {"shortest_edge": 56**2, "longest_edge": 112**2}
    return Qwen3VLProcessor(
        tokenizer=tokenizer,
        image_processor=Qwen2VLImageProcessor(size=size, merge_size=_MERGE_SIZE),
        video_processor=Qwen3VLVideoProcessor(patch_size=14, size=size),
    )


def _trainer_processor(hf_processor) -> TrainerProcessor:
    config = Qwen3VLConfig(
        image_token_id=_IMAGE_PAD,
        video_token_id=_VIDEO_PAD,
        vision_start_token_id=_VISION_START,
        vision_end_token_id=_VISION_END,
    )
    core = TokenSpaceProcessor.for_strategy(QwenTokenSpaceProcessStrategy)(config, hf_processor)
    return TrainerProcessor(core=core, image_device="cpu")


@pytest.fixture
def images(tmp_path):
    """The three images, and their files, as the rollout ships them under --shared-media-dir."""
    pictures = [Image.new("RGB", (56, 56), (17, 39, 81)), Image.new("RGB", (112, 112), (200, 10, 90))]
    pictures.append(pictures[0])
    paths = []
    for index, picture in enumerate(pictures):
        paths.append(str(tmp_path / f"image_{index}.png"))
        picture.save(paths[-1])
    return pictures, paths


def _rebuild(trainer_processor, paths):
    """The sample's tokens as SGLang expanded them, then the trainer's rebuild of its inputs and items."""
    unexpanded = [_VISION_START, _IMAGE_PAD, _VISION_END] * len(paths)
    expanded = asyncio.run(trainer_processor.core.process(image_data=paths, input_ids=unexpanded, image_device="cpu"))[
        "input_ids"
    ][0]
    train_inputs, _, items = token_space_media_process._sample_train_inputs(
        trainer_processor,
        {"images": paths},
        expanded,
        with_sglang_placement=False,
        with_media_items=True,
        device=torch.device("cpu"),
    )
    return expanded, train_inputs, items


def test_each_item_holds_its_media_alone_at_its_placeholders(images):
    pictures, paths = images
    hf_processor = _hf_processor()
    trainer_processor = _trainer_processor(hf_processor)
    try:
        tokens, train_inputs, items = _rebuild(trainer_processor, paths)
    finally:
        trainer_processor.core.shutdown()

    placeholders = (tokens == _IMAGE_PAD).nonzero().squeeze(1)
    start = 0
    for item, picture in zip(items, pictures, strict=True):
        expected = hf_processor.image_processor(picture, return_tensors="pt")
        item_inputs = item.inputs(train_inputs)
        assert item.placeholder_token_id == _IMAGE_PAD
        assert set(item_inputs) == set(expected)
        for name in expected:
            assert torch.equal(item_inputs[name], expected[name]), name
        count = int(item_inputs["image_grid_thw"].prod()) // _MERGE_SIZE**2
        item_placeholders = torch.cat([torch.arange(first, end) for first, end in item.placeholder_spans])
        assert torch.equal(item_placeholders, placeholders[start : start + count])
        start += count
    assert start == placeholders.numel()
    # the items' rows tile the sample's merged inputs, one media after another
    for name in items[0].rows:
        assert torch.equal(torch.cat([item.inputs(train_inputs)[name] for item in items]), train_inputs[name]), name
    # the first image again has its content id, the other image another
    assert items[2].content_id == items[0].content_id != items[1].content_id
