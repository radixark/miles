"""Replay self-contained Qwen images as CPU tensors without retokenizing generated text.

Requires a backend that preserves pretokenized text while processing the attached
images and returns the expanded prompt IDs in ``sglext.input_ids``. The session
checks that contract on every image turn before committing it.
"""

import base64
import binascii
import io
from functools import lru_cache

import torch
from PIL import Image

from miles.rollout.session.errors import MessageValidationError

MAX_IMAGE_BYTES = 32 * 1024 * 1024
MAX_IMAGE_PIXELS = 16 * 1024 * 1024


def image_urls(messages: list[dict]) -> list[str]:
    urls = []
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if block.get("type") == "image_url":
                image = block["image_url"]
                if isinstance(image, dict) and set(image) - {"url", "detail"}:
                    raise MessageValidationError("Per-image processing options are not supported by native replay")
                if isinstance(image, dict) and "url" not in image:
                    raise MessageValidationError("image_url parts must contain a url")
                if set(block) - {"type", "image_url"}:
                    raise MessageValidationError("Unexpected image content fields")
                urls.append(image["url"] if isinstance(image, dict) else image)
            elif block.get("type") in ("image", "input_image", "audio", "input_audio", "video", "video_url"):
                raise MessageValidationError("Native Qwen session replay accepts image_url parts only")
    return urls


def decode_image(url: str) -> bytes:
    if not isinstance(url, str) or not url.startswith("data:image/") or ";base64," not in url:
        raise MessageValidationError("Image replay requires self-contained base64 image data URLs")
    encoded = url.split(";base64,", 1)[1]
    if not encoded or len(encoded) > 4 * ((MAX_IMAGE_BYTES + 2) // 3):
        raise MessageValidationError("Empty image or image exceeds the native replay byte limit")
    try:
        decoded = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise MessageValidationError("Invalid base64 image data") from exc
    if not decoded or len(decoded) > MAX_IMAGE_BYTES:
        raise MessageValidationError("Empty image or image exceeds the native replay byte limit")
    return decoded


class QwenImageAdapter:
    def __init__(self, processor, tokenizer, normalize_image):
        self.processor = processor
        self.image_token = processor.image_token
        self.image_id = tokenizer.convert_tokens_to_ids(self.image_token)
        self.merge_size = processor.image_processor.merge_size
        self._normalize_image = normalize_image
        # The session process owns this bounded cache; tensors returned to trainers are copies.
        self._process_image = lru_cache(maxsize=8)(self._process_image)

    def _process_image(self, url):
        payload = decode_image(url)
        try:
            with Image.open(io.BytesIO(payload)) as image:
                if image.width * image.height > MAX_IMAGE_PIXELS:
                    raise MessageValidationError("Image exceeds the native replay pixel limit")
                image.load()
                result = self.processor.image_processor(images=[self._normalize_image(image)], return_tensors="pt")
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            raise MessageValidationError("Image could not be decoded by the native processor") from exc
        pixels = result["pixel_values"].detach().cpu().float()
        grid = result["image_grid_thw"].detach().cpu().long()
        counts = grid.prod(dim=-1)
        if torch.any(counts <= 0) or torch.any(counts % self.merge_size**2 != 0):
            raise ValueError("Native image grid does not match the processor's merge size")
        return pixels, grid, int((counts // self.merge_size**2).sum())

    def expand_images(self, text, messages):
        urls = image_urls(messages)
        if not urls:
            return text
        pieces = text.split(self.image_token)
        if len(pieces) != len(urls) + 1:
            raise MessageValidationError("Rendered image placeholders differ from the attached images")
        expanded = [pieces[0]]
        for url, suffix in zip(urls, pieces[1:], strict=True):
            _, _, count = self._process_image(url)
            expanded.extend([self.image_token * count, suffix])
        return "".join(expanded)

    def backend_request_args(self, messages):
        return {"return_input_ids_in_sglext": True} if image_urls(messages) else {}

    def validate_backend_tokens(self, messages, expected_ids, response):
        if image_urls(messages) and (response.get("sglext") or {}).get("input_ids") != expected_ids:
            raise ValueError("Backend image expansion differs from the session's replay token sequence")

    def train_inputs(self, messages, tokens):
        urls = image_urls(messages)
        if not urls:
            return None
        processed = [self._process_image(url) for url in urls]
        expected = sum(item[2] for item in processed)
        if tokens.count(self.image_id) != expected:
            raise ValueError("Image replay token count differs from the native processor's grid")
        return {
            "pixel_values": torch.cat([item[0] for item in processed], dim=0),
            "image_grid_thw": torch.cat([item[1] for item in processed], dim=0),
        }


def create_adapter(hf_checkpoint, tokenizer):
    # The processor and serving normalizer are optional image-path dependencies.
    from sglang.srt.utils.common import smart_to_rgb
    from transformers import AutoConfig, AutoProcessor

    config = AutoConfig.from_pretrained(hf_checkpoint, trust_remote_code=True)
    if config.model_type != "qwen3_5":
        raise ValueError("This native image adapter is qualified for Qwen3.5-style checkpoints only")
    processor = AutoProcessor.from_pretrained(hf_checkpoint, trust_remote_code=True)
    return QwenImageAdapter(processor, tokenizer, smart_to_rgb)
