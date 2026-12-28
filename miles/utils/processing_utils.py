import base64
import inspect
import io
import json
import logging
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer as RawTokenizer
from transformers import AutoProcessor, AutoTokenizer, PreTrainedTokenizerBase, ProcessorMixin

from miles.utils.hf_utils.config import register_hf_config_aliases

logger = logging.getLogger(__name__)


def _fix_v5_tokenizer_components(tokenizer: PreTrainedTokenizerBase, model_name_or_path: str) -> None:
    # transformers v5's LlamaTokenizerFast rebuilds pre_tokenizer/decoder in
    # __init__, discarding the originals from tokenizer.json.  DeepSeek-V3.2
    # declares LlamaTokenizerFast but actually uses ByteLevel, so without this
    # fix the loaded tokenizer decodes Metaspace ▁ instead of ByteLevel Ġ/Ċ
    # and diverges from the sglang-served tokenizer.  Mirrors sglang's
    # _fix_v5_tokenizer_components (hf_transformers_utils.py).
    backend = getattr(
        tokenizer, "_tokenizer", None
    )  # config-access-exempt: processor capabilities vary across tokenizer and modality implementations
    if backend is None:
        return

    try:
        local_path = Path(model_name_or_path) / "tokenizer.json"
        if local_path.is_file():
            tok_file = str(local_path)
        else:
            tok_file = hf_hub_download(model_name_or_path, "tokenizer.json", local_files_only=True)
        raw = RawTokenizer.from_file(tok_file)
    except Exception as e:
        logger.warning("Could not load tokenizer.json for %s: %s", model_name_or_path, e)
        return

    raw_pre = type(raw.pre_tokenizer).__name__ if raw.pre_tokenizer else None
    loaded_pre = type(backend.pre_tokenizer).__name__ if backend.pre_tokenizer else None

    if raw_pre and loaded_pre and raw_pre != loaded_pre:
        logger.info(
            "Fixing v5 tokenizer component mismatch for %s: pre_tokenizer %s -> %s, decoder %s -> %s",
            model_name_or_path,
            loaded_pre,
            raw_pre,
            type(backend.decoder).__name__ if backend.decoder else None,
            type(raw.decoder).__name__ if raw.decoder else None,
        )
        backend.pre_tokenizer = raw.pre_tokenizer
        backend.decoder = raw.decoder


# Default image patch size for vision-language models
# Note: Qwen3-VL uses 16, Qwen2.5-VL uses 14
# Reference: https://github.com/QwenLM/Qwen3-VL/blob/main/qwen-vl-utils/README.md
DEFAULT_PATCH_SIZE = 14


_TOKENIZER_CACHE: dict[tuple, PreTrainedTokenizerBase] = {}


def _make_cache_key(name_or_path: str, chat_template_path: str | None, kwargs: dict) -> tuple | None:
    try:
        kwargs_items = tuple(sorted(kwargs.items()))
        hash(kwargs_items)
    except TypeError:
        return None
    return (name_or_path, chat_template_path, kwargs_items)


def load_tokenizer(name_or_path: str, chat_template_path: str | None = None, **kwargs) -> PreTrainedTokenizerBase:
    # Cache keyed by (name, chat_template_path, kwargs) — the fast suite creates
    # hundreds of SessionServer / MockSGLangServer fixtures and each previously
    # triggered a fresh AutoTokenizer.from_pretrained, tripping HF Hub rate limits.
    cache_key = _make_cache_key(name_or_path, chat_template_path, kwargs)
    if cache_key is not None and cache_key in _TOKENIZER_CACHE:
        return _TOKENIZER_CACHE[cache_key]

    register_hf_config_aliases()
    if _declares_ergo_tokenizer(name_or_path):
        from miles_plugins.models.ergo.tokenizer import ErgoTrainTokenizer

        assert chat_template_path is None, "Ergo's chat framing is token-level; it takes no chat template file"
        return ErgoTrainTokenizer.from_pretrained(name_or_path)
    tokenizer = AutoTokenizer.from_pretrained(name_or_path, **kwargs)
    _fix_v5_tokenizer_components(tokenizer, name_or_path)
    if chat_template_path:
        assert os.path.isfile(chat_template_path), (
            f"chat_template_path not found: {chat_template_path}. "
            f"Ensure the path is accessible on this node (e.g. inside the miles repo or on a shared filesystem)."
        )
        with open(chat_template_path) as f:
            tokenizer.chat_template = f.read()
        logger.info("Loaded custom chat template from %s", chat_template_path)

    if cache_key is not None:
        _TOKENIZER_CACHE[cache_key] = tokenizer
    return tokenizer


def _declares_ergo_tokenizer(name_or_path: str) -> bool:
    """Ergo ships a SentencePiece model whose CONTROL pieces no transformers tokenizer class keeps apart."""
    config_path = Path(name_or_path) / "tokenizer_config.json"
    return config_path.is_file() and json.loads(config_path.read_text()).get("tokenizer_class") == "ErgoTokenizer"


def build_processor_kwargs(multimodal_inputs: dict | None = None) -> dict:

    modality_forced = {"return_tensors": "pt"}

    result = dict(multimodal_inputs) if multimodal_inputs else {}

    # return_tensors=None for text (input_ids), "pt" for modality-specific outputs.
    # Use per-modality dicts to avoid transformers >=5.0 duplicate kwarg error.
    result["text_kwargs"] = {**result.get("text_kwargs", {}), "return_tensors": None}
    for key in ("audio_kwargs", "images_kwargs", "videos_kwargs"):
        if key in result:
            result[key] = {**result[key], **modality_forced}
        else:
            result[key] = modality_forced.copy()

    return result


def processor_requires_medias(processor) -> bool:
    try:
        params = inspect.signature(processor).parameters
        return "medias" in params and "text" in params
    except (TypeError, ValueError):
        return hasattr(
            processor, "media_processor"
        )  # config-access-exempt: processor capabilities vary across tokenizer and modality implementations


def call_processor(processor, text, multimodal_inputs: dict | None = None):
    multimodal_inputs = multimodal_inputs or {}

    # for kimi-vl & kimi-2.5
    if processor_requires_medias(processor):
        medias = []
        if images := multimodal_inputs.get("images"):
            medias.extend({"type": "image", "image": image} for image in images)
        if videos := multimodal_inputs.get("videos"):
            medias.extend({"type": "video", "video": video} for video in videos)
        return processor(text=text, medias=medias)

    kwargs = build_processor_kwargs(multimodal_inputs)
    return processor(text=text, **kwargs)


def extract_multimodal_train_inputs(processor_output: Mapping[str, Any]) -> dict[str, Any] | None:
    excluded_keys = {"input_ids", "attention_mask", "mm_token_type_ids"}
    return {key: value for key, value in processor_output.items() if key not in excluded_keys} or None


def _checkpoint_model_type(name_or_path: str) -> str | None:
    config_path = Path(name_or_path) / "config.json"
    if not config_path.is_file():
        return None
    return json.loads(config_path.read_text(encoding="utf-8")).get("model_type")


def load_processor(name_or_path: str, **kwargs):
    from miles.utils.chat_template_utils.inkling import is_inkling2_checkpoint, is_inkling_checkpoint

    if is_inkling_checkpoint(name_or_path):
        from miles_plugins.models.inkling.mm_processor import InklingTrainProcessor

        return InklingTrainProcessor(name_or_path)
    if is_inkling2_checkpoint(name_or_path):
        from miles_plugins.models.inkling2.mm_processor import Inkling2TrainProcessor

        return Inkling2TrainProcessor(name_or_path)
    if _declares_ergo_tokenizer(name_or_path):
        return None

    if _checkpoint_model_type(name_or_path) == "step5_vl":
        from miles_plugins.models.step5.processor import Step5TrainProcessor

        return Step5TrainProcessor(load_tokenizer(name_or_path, trust_remote_code=True))

    try:
        proc = AutoProcessor.from_pretrained(name_or_path, **kwargs)
    except (OSError, ValueError) as e:
        logger.warning(f"Failed to load processor from {name_or_path}: {e}")
        proc = None

    # If HF returned a tokenizer, discard it.
    if isinstance(proc, PreTrainedTokenizerBase) or not isinstance(proc, ProcessorMixin):
        proc = None

    return proc


_VISION_CONTENT_TYPES = ("image", "image_url", "video")


def _has_vision_content(prompt) -> bool:
    """Whether chat messages carry an image or video item, as qwen_vl_utils detects them."""
    conversations = [prompt] if prompt and isinstance(prompt[0], dict) else prompt
    return any(
        isinstance(item, dict)
        and (any(key in item for key in _VISION_CONTENT_TYPES) or item.get("type") in _VISION_CONTENT_TYPES)
        for conversation in conversations
        for message in conversation
        if isinstance(message.get("content"), list)
        for item in message["content"]
    )


def process_vision_info(prompt, processor):
    if hasattr(
        processor, "extract_media"
    ):  # config-access-exempt: processor capabilities vary across tokenizer and modality implementations
        return processor.extract_media(prompt)

    # AutoProcessor returns a processor for any checkpoint with a preprocessor config, so text-only
    # prompts reach here too; they need neither qwen_vl_utils nor an image processor.
    if not _has_vision_content(prompt):
        return {"images": None, "videos": None}

    # TODO: temporary solution, will write image utils for miles later
    from qwen_vl_utils import process_vision_info as qwen_process_vision_info

    if hasattr(
        processor.image_processor, "patch_size"
    ):  # config-access-exempt: processor capabilities vary across tokenizer and modality implementations
        image_patch_size = processor.image_processor.patch_size
    else:
        logger.info(f"Using default patch size: {DEFAULT_PATCH_SIZE}")
        image_patch_size = DEFAULT_PATCH_SIZE
    images, videos = qwen_process_vision_info(prompt, image_patch_size=image_patch_size)
    multimodal_inputs = {"images": images, "videos": videos}
    return multimodal_inputs


def encode_image_for_rollout_engine(image) -> str:
    """Load an image from path, ensure RGB, encode as PNG base64 string."""
    buffer = io.BytesIO()
    if image.mode != "RGB":
        image = image.convert("RGB")
    image.save(buffer, format="PNG")
    image_base64 = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{image_base64}"
