"""CPU-only image replay contracts; no model download or inference engine."""

import base64
import io
import json
from types import SimpleNamespace

import numpy as np
import pytest
import safetensors.numpy
import torch
from PIL import Image

from miles.rollout.session.errors import MessageValidationError, TokenizationError, UpstreamResponseError
from miles.rollout.session.image_replay import attach_image_tensors, create_image_adapter, validate_image_response
from miles.rollout.session.samples.codec import COMPUTED_FIELDS, decode_samples_and_merge_input_sample, encode_samples
from miles.utils.types import Sample
from miles_plugins.session.qwen_images import QwenImageAdapter, decode_image, image_urls


def picture(color="red"):
    stream = io.BytesIO()
    Image.new("RGB", (4, 2), color).save(stream, format="PNG")
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode()


def messages(*urls):
    return [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": u}} for u in urls]}]


class ImageProcessor:
    merge_size = 2

    def __call__(self, *, images, return_tensors):
        assert return_tensors == "pt"
        # Eight patches merge into two visual rows. Color makes image ordering observable.
        red = images[0].getpixel((0, 0))[0]
        return {
            "pixel_values": torch.full((8, 3), float(red)),
            "image_grid_thw": torch.tensor([[1, 2, 4]]),
        }


@pytest.fixture
def adapter():
    processor = SimpleNamespace(image_token="<image>", image_processor=ImageProcessor())
    tokenizer = SimpleNamespace(convert_tokens_to_ids=lambda token: 99)
    return QwenImageAdapter(processor, tokenizer, lambda image: image.convert("RGB"))


def test_expansion_keeps_surrounding_text_and_image_order(adapter):
    history = messages(picture("red"), picture("black"))
    assert adapter.expand_images("before<image>middle<image>after", history) == (
        "before<image><image>middle<image><image>after"
    )
    result = adapter.train_inputs(history, [10, 99, 99, 20, 99, 99, 30])
    assert result["pixel_values"].shape == (16, 3)
    assert torch.all(result["pixel_values"][:8] == 255)
    assert torch.all(result["pixel_values"][8:] == 0)
    assert result["image_grid_thw"].tolist() == [[1, 2, 4], [1, 2, 4]]


def test_training_transform_cannot_poison_cached_image(adapter):
    history = messages(picture())
    first = adapter.train_inputs(history, [99, 99])
    first["pixel_values"].zero_()
    first["image_grid_thw"].zero_()
    second = adapter.train_inputs(history, [99, 99])
    assert torch.all(second["pixel_values"] == 255)
    assert second["image_grid_thw"].tolist() == [[1, 2, 4]]


@pytest.mark.parametrize("ids", [[99], [99, 99, 99], [1, 2]])
def test_wrong_image_token_count_is_refused(adapter, ids):
    with pytest.raises(ValueError, match="token count"):
        adapter.train_inputs(messages(picture()), ids)


def test_placeholder_count_must_match_images(adapter):
    with pytest.raises(MessageValidationError, match="placeholders"):
        adapter.expand_images("no placeholder", messages(picture()))


@pytest.mark.parametrize(
    "url", ["https://example.com/image.png", "file:///tmp/x", "data:image/png;base64,", "data:image/png;base64,!!!"]
)
def test_unreplayable_image_sources_are_rejected(url):
    with pytest.raises(MessageValidationError):
        decode_image(url)


@pytest.mark.parametrize("kind", ["image", "video_url", "input_audio"])
def test_unsupported_media_is_rejected(kind):
    with pytest.raises(MessageValidationError, match="image_url"):
        image_urls([{"role": "user", "content": [{"type": kind}]}])


def test_processor_options_are_not_silently_dropped():
    history = messages(picture())
    history[0]["content"][0]["image_url"]["max_pixels"] = 100
    with pytest.raises(MessageValidationError, match="options"):
        image_urls(history)


def test_missing_image_url_is_a_request_error():
    with pytest.raises(MessageValidationError, match="contain a url"):
        image_urls([{"role": "user", "content": [{"type": "image_url", "image_url": {}}]}])


def test_invalid_image_is_rejected_before_assembly(adapter):
    url = "data:image/png;base64," + base64.b64encode(b"not a png").decode()
    with pytest.raises(MessageValidationError, match="decoded"):
        adapter.expand_images("<image>", messages(url))


def test_backend_must_confirm_the_exact_prompt(adapter):
    history = messages(picture())
    validate_image_response(
        adapter, messages=history, tokens=[99, 99, 7], response={"sglext": {"input_ids": [99, 99, 7]}}
    )
    for response in [{}, {"sglext": {"input_ids": [99, 7]}}, {"sglext": {"input_ids": [99, 99, 8]}}]:
        with pytest.raises(UpstreamResponseError, match="expansion"):
            validate_image_response(adapter, messages=history, tokens=[99, 99, 7], response=response)


def test_text_only_path_needs_no_image_inputs(adapter):
    history = [{"role": "user", "content": "hello"}]
    assert adapter.expand_images("hello", history) == "hello"
    assert adapter.train_inputs(history, [1]) is None
    assert adapter.backend_request_args(history) == {}
    validate_image_response(adapter, messages=history, tokens=[1], response={})
    assert create_image_adapter(None, hf_checkpoint="unused", tokenizer=None, version="v1") is None


def test_v1_is_rejected_before_loading_adapter():
    with pytest.raises(ValueError, match="v2"):
        create_image_adapter("not.imported", hf_checkpoint="unused", tokenizer=None, version="v1")


def test_truncated_branch_does_not_attach_later_images(adapter):
    first = SimpleNamespace(request={"input_ids": [1, 99, 99], "messages": messages(picture("red"))})
    discarded = SimpleNamespace(
        request={"input_ids": [1, 99, 99, 10, 99, 99], "messages": messages(picture("red"), picture("black"))}
    )
    sample = Sample(tokens=[1, 99, 99, 10])
    attach_image_tensors(sample, [first, discarded], adapter)
    assert sample.multimodal_train_inputs["pixel_values"].shape == (8, 3)
    assert torch.all(sample.multimodal_train_inputs["pixel_values"] == 255)


def test_unrelated_branch_is_not_used(adapter):
    record = SimpleNamespace(request={"input_ids": [5, 99, 99], "messages": messages(picture())})
    with pytest.raises(TokenizationError, match="retained"):
        attach_image_tensors(Sample(tokens=[1, 99, 99]), [record], adapter)


def test_samples_wire_roundtrips_mixed_text_and_images_exactly(adapter):
    image = Sample(tokens=[1, 99, 99, 10], response_length=1, loss_mask=[1], rollout_log_probs=[-0.123456789123])
    image.multimodal_train_inputs = adapter.train_inputs(messages(picture()), image.tokens)
    image.multimodal_train_inputs["pixel_values"] = image.multimodal_train_inputs["pixel_values"].T
    text = Sample(tokens=[1, 2], response_length=1, loss_mask=[1])
    payload = encode_samples([image, text], {})
    decoded = decode_samples_and_merge_input_sample(payload, Sample()).samples
    assert decoded[0].tokens == image.tokens
    assert decoded[0].rollout_log_probs == image.rollout_log_probs
    assert decoded[0].loss_mask == [1]
    for key, tensor in image.multimodal_train_inputs.items():
        assert torch.equal(decoded[0].multimodal_train_inputs[key], tensor)
    assert decoded[1].multimodal_train_inputs is None


def test_text_wire_is_byte_identical_to_previous_allowlist():
    sample = Sample(tokens=[1, 2])
    old_fields = tuple(f for f in COMPUTED_FIELDS if f != "multimodal_train_inputs")
    assert encode_samples([sample], {}) == encode_samples([sample], {}, fields=old_fields)


def test_text_reply_clears_stale_input_image_tensors():
    source = Sample(multimodal_train_inputs={"pixel_values": torch.ones(1)})
    decoded = decode_samples_and_merge_input_sample(encode_samples([Sample()], {}), source)
    assert decoded.samples[0].multimodal_train_inputs is None


@pytest.mark.parametrize("tensor", [torch.ones(1, dtype=torch.float64), torch.ones(1, dtype=torch.int32)])
def test_unsupported_wire_dtype_is_rejected(tensor):
    with pytest.raises(ValueError, match="dtype"):
        encode_samples([Sample(multimodal_train_inputs={"pixel_values": tensor})], {})


def test_duplicate_wire_tensor_keys_are_rejected():
    sample = Sample(multimodal_train_inputs={"pixel_values": torch.ones(1)})
    tensors = safetensors.numpy.load(encode_samples([sample], {}))
    meta = json.loads(tensors["_samples_meta"].tobytes())
    meta["samples"][0]["multimodal_train_inputs"] = ["pixel_values", "pixel_values"]
    tensors["_samples_meta"] = np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8)
    with pytest.raises(ValueError, match="Duplicate"):
        decode_samples_and_merge_input_sample(safetensors.numpy.save(tensors), Sample())
