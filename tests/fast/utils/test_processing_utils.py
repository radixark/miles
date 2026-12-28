import json
import sys
from types import SimpleNamespace

import pytest
from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="stage-a-cpu", labels=[])

from miles.utils.chat_template_utils import inkling
from miles.utils.processing_utils import extract_multimodal_train_inputs, process_vision_info


def test_extract_multimodal_train_inputs_drops_qwen3_vl_token_metadata():
    pixel_values = object()
    image_grid_thw = object()
    processor_output = {
        "input_ids": [[1, 2, 3]],
        "attention_mask": [[1, 1, 1]],
        "mm_token_type_ids": [[0, 1, 0]],
        "pixel_values": pixel_values,
        "image_grid_thw": image_grid_thw,
    }

    assert extract_multimodal_train_inputs(processor_output) == {
        "pixel_values": pixel_values,
        "image_grid_thw": image_grid_thw,
    }
    assert (
        extract_multimodal_train_inputs(
            {
                "input_ids": [[1, 2, 3]],
                "attention_mask": [[1, 1, 1]],
                "mm_token_type_ids": [[0, 1, 0]],
            }
        )
        is None
    )


_TEXT_PROMPTS = [
    [{"role": "user", "content": "Hello"}],
    [{"role": "system", "content": "Be brief."}, {"role": "user", "content": [{"type": "text", "text": "Hi"}]}],
    [[{"role": "user", "content": [{"type": "text", "text": "Batched"}]}]],
]


@pytest.mark.parametrize("prompt", _TEXT_PROMPTS)
def test_text_only_prompts_need_no_vision_dependencies(monkeypatch, prompt):
    """A text-only checkpoint can still ship a processor; its prompts must not import qwen_vl_utils
    or read an image processor it does not have."""
    monkeypatch.setitem(sys.modules, "qwen_vl_utils", None)  # makes the import raise ImportError
    assert process_vision_info(prompt, SimpleNamespace()) == {"images": None, "videos": None}


@pytest.mark.parametrize(
    "item",
    [
        {"type": "image", "image": "a.png"},
        {"type": "image_url", "image_url": {"url": "a.png"}},
        {"image": "a.png"},
        {"type": "video", "video": "a.mp4"},
    ],
)
def test_vision_prompts_still_go_through_qwen_vl_utils(monkeypatch, item):
    calls = []

    def fake_process_vision_info(prompt, image_patch_size):
        calls.append((prompt, image_patch_size))
        return ["image"], None

    monkeypatch.setitem(sys.modules, "qwen_vl_utils", SimpleNamespace(process_vision_info=fake_process_vision_info))
    prompt = [{"role": "user", "content": [item, {"type": "text", "text": "What is this?"}]}]
    processor = SimpleNamespace(image_processor=SimpleNamespace(patch_size=16))
    assert process_vision_info(prompt, processor) == {"images": ["image"], "videos": None}
    assert calls == [(prompt, 16)]


def test_vision_prompts_without_qwen_vl_utils_fail_loudly(monkeypatch):
    """Images must not be dropped silently when the dependency is missing."""
    monkeypatch.setitem(sys.modules, "qwen_vl_utils", None)
    prompt = [{"role": "user", "content": [{"type": "image", "image": "a.png"}]}]
    with pytest.raises(ImportError):
        process_vision_info(prompt, SimpleNamespace(image_processor=SimpleNamespace()))


@pytest.mark.parametrize(
    ("model_type", "text", "uses_small_processor"),
    [
        ("inkling2_mm_model", {}, True),
        ("inkling2", {"model_type": "inkling2_text"}, True),
        ("inkling2", {"loop_config": {"num_passes": 3}}, False),
        ("inkling2_loop", {"loop_config": {"num_passes": 3}}, False),
    ],
)
def test_only_inkling2_small_selects_the_multimodal_renderer(tmp_path, model_type, text, uses_small_processor):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": model_type, "text_config": text}))
    tokenizer = SimpleNamespace(name_or_path=str(tmp_path))
    assert inkling.is_inkling2(tokenizer) is uses_small_processor
    assert inkling.is_inkling2_checkpoint(str(tmp_path)) is uses_small_processor


@pytest.mark.parametrize(
    "vision, expected", [({}, True), ({"vision_config": None}, False), ({"vision_config": {}}, True)]
)
def test_inkling2_only_drops_processor_for_explicit_text_slice(tmp_path, monkeypatch, vision, expected):
    from miles.utils.processing_utils import load_processor

    (tmp_path / "config.json").write_text(json.dumps({"model_type": "inkling2", **vision}))
    stub = SimpleNamespace(Inkling2TrainProcessor=lambda path: path)
    monkeypatch.setitem(sys.modules, "miles_plugins.models.inkling2.mm_processor", stub)
    assert load_processor(str(tmp_path)) == (str(tmp_path) if expected else None)
