import base64
import io
from collections.abc import Sequence
from typing import Any

from PIL import Image

from miles.rollout.session.config import SessionServerConfig
from miles.rollout.session.errors import UpstreamResponseError
from miles.rollout.session.token_space import MM_PLACEHOLDER_SUFFIX, MM_TOKEN_EXPANSION_START_LEN
from miles.utils.chat_template_utils.tito_tokenizer import TITOTokenizerType
from miles.utils.media_refs import stored_media_refs
from miles.utils.processing_utils import load_processor

COUNTED_TITO_MODELS = frozenset({TITOTokenizerType.QWEN3_VL.value, TITOTokenizerType.QWEN38_SMALL.value})
COUNTED_IMAGE_SETTINGS = frozenset({"min_pixels", "max_pixels", "size"})


def count_kwargs(image_kwargs: dict[str, Any]) -> dict[str, Any]:
    size = image_kwargs.get("size")
    rest = {key: value for key, value in image_kwargs.items() if key != "size"}
    if not isinstance(size, dict):
        return rest
    return {"min_pixels": size["shortest_edge"], "max_pixels": size["longest_edge"], **rest}


class ImageTokenCounter:
    def __init__(self, processor: Any, placeholder_id: int, image_kwargs: dict[str, Any]) -> None:
        self.processor = processor
        self.placeholder_id = placeholder_id
        self.image_kwargs = count_kwargs(image_kwargs)
        self._counts: dict[str, int] = {}

    def count(self, ref: str) -> int:
        cached = self._counts.get(ref)
        if cached is not None:
            return cached
        inline = ref.startswith("data:")
        # an --inline-media ref is the image itself: decoded each time, never kept as a cache key
        source = io.BytesIO(base64.b64decode(ref.partition(",")[2])) if inline else ref
        with Image.open(source) as handle:
            size = (handle.height, handle.width)
        count = int(
            self.processor._get_num_multimodal_tokens(image_sizes=[size], **self.image_kwargs).num_image_tokens[0]
        )
        if count <= 0:
            name = "an inline image" if inline else ref
            raise ValueError(f"{name} ({size[1]}x{size[0]}) expands into {count} tokens")
        if not inline:
            self._counts[ref] = count
        return count


def build_image_token_counter(config: SessionServerConfig, tokenizer: Any) -> ImageTokenCounter | None:
    if not config.multimodal_token_space_processing or config.tito_model not in COUNTED_TITO_MODELS:
        return None
    if not set(config.image_process_config) <= COUNTED_IMAGE_SETTINGS:
        return None
    processor = load_processor(config.hf_checkpoint, trust_remote_code=True)
    if processor is None:
        raise ValueError(
            f"--tito-model {config.tito_model} needs an image processor, but {config.hf_checkpoint!r} has none"
        )
    placeholder_id = tokenizer.convert_tokens_to_ids(processor.image_token)
    if placeholder_id is None or placeholder_id == tokenizer.unk_token_id:
        raise ValueError(f"tokenizer does not know the image placeholder {processor.image_token!r}")
    return ImageTokenCounter(processor, int(placeholder_id), config.image_process_config)


def expand_input_ids(ids: Sequence[int], counts: Sequence[int], placeholder_id: int) -> list[int]:
    found = sum(1 for token_id in ids if token_id == placeholder_id)
    if found != len(counts):
        raise ValueError(f"prompt has {found} image placeholder token(s) but {len(counts)} image(s) were provided")
    expanded: list[int] = []
    next_image = 0
    for token_id in ids:
        if token_id == placeholder_id:
            expanded.extend([placeholder_id] * counts[next_image])
            next_image += 1
        else:
            expanded.append(token_id)
    return expanded


def carries_only_images(request_body: dict[str, Any]) -> bool:
    return set(stored_media_refs(request_body.get("messages") or []) or {}) <= {"images"}


def expected_expansion(request_body: dict[str, Any], counter: ImageTokenCounter) -> list[int]:
    """The placeholder suffix that was sent, with each new image expanded into its counted tokens."""
    suffix = request_body[MM_PLACEHOLDER_SUFFIX]
    new_placeholders = suffix.count(counter.placeholder_id)
    images = (stored_media_refs(request_body["messages"]) or {}).get("images", [])
    if new_placeholders > len(images):
        raise UpstreamResponseError(
            f"the request expands {new_placeholders} image placeholder(s) but its messages carry {len(images)} image(s)"
        )
    counts = [counter.count(ref) for ref in images[len(images) - new_placeholders :]]
    return expand_input_ids(suffix, counts, counter.placeholder_id)


def assert_engine_expansion_matches(request_body: dict[str, Any], counter: ImageTokenCounter) -> None:
    """Compare the engine's expansion after ``adopt_token_space_prompt``, which checked the prefix it kept."""
    # Video and audio placeholders are not counted, so their turns keep the prefix check alone.
    if MM_PLACEHOLDER_SUFFIX not in request_body or not carries_only_images(request_body):
        return
    start = request_body[MM_TOKEN_EXPANSION_START_LEN]
    effective = request_body["input_ids"][start:]
    expected = expected_expansion(request_body, counter)
    if effective == expected:
        return
    first_diff = next(
        (i for i, (a, b) in enumerate(zip(effective, expected, strict=False)) if a != b),
        min(len(effective), len(expected)),
    )
    raise UpstreamResponseError(
        f"the engine's expanded prompt differs from the session server's: engine has {start + len(effective)} "
        f"tokens, expected {start + len(expected)} (first difference at index {start + first_diff}); the engine's "
        "image processor disagrees with --hf-checkpoint's, or the images were dropped on the way"
    )
