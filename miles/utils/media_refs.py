"""Media references shared between Miles and the rollout engine.

A media reference is an absolute path on a filesystem that Miles and every SGLang
engine mount. In token space ``Sample.multimodal_inputs`` holds one ordered list of
references per modality for the whole conversation, requests carry these paths instead
of the media bytes, and the trainer rebuilds the processor tensors from the same files.
The Miles-side processor path keeps its own media handling and never sees a reference.

Sources that are not already shared paths (data URLs, raw bytes, PIL images) are
written once under ``media_dir``, named by content hash.
"""

import base64
import binascii
import hashlib
import io
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from PIL import Image

from miles.utils.file_utils import atomic_write_bytes

# Content part type -> (multimodal_inputs key, part fields that may hold the source).
_IMAGE_PART = ("images", ("image", "image_url"))
_AUDIO_PART = ("audios", ("audio", "audio_url", "input_audio"))
_VIDEO_PART = ("videos", ("video", "video_url"))
_PART_TYPES = {
    "image": _IMAGE_PART,
    "image_url": _IMAGE_PART,
    "input_image": _IMAGE_PART,
    "audio": _AUDIO_PART,
    "audio_url": _AUDIO_PART,
    "input_audio": _AUDIO_PART,
    "video": _VIDEO_PART,
    "video_url": _VIDEO_PART,
}
# multimodal_inputs key -> the SGLang GenerateReqInput field that carries those references.
_TO_SGLANG_MEDIA_FIELDS = {"images": "image_data", "audios": "audio_data", "videos": "video_data"}
# A reference carries only the source, so any other field of a part or a source object, such as a processing
# option the engine would apply (max_pixels, video_url.max_frames), is refused rather than dropped.
_SOURCE_OBJECT_FIELDS = frozenset({"url", "detail", "bytes", "path"})  # SGLang stores image detail and never reads it


def has_media(multimodal_inputs: dict[str, list[str]] | None) -> bool:
    return bool(multimodal_inputs) and any(multimodal_inputs.values())


def _media_sources(part: Any) -> tuple[str, dict[str, Any]] | None:
    """A media part's modality and every source field it holds; None for any other part.

    Raises:
        ValueError: The part, or one of its source objects, holds a field other than its source.
    """
    part_type = part.get("type") if isinstance(part, dict) else None
    if part_type not in _PART_TYPES:
        return None
    key, fields = _PART_TYPES[part_type]
    sources = {field: part[field] for field in fields if part.get(field) is not None}
    extra = set(part) - {"type", *fields}
    for field, source in sources.items():
        if isinstance(source, dict):
            extra |= {f"{field}.{name}" for name in set(source) - _SOURCE_OBJECT_FIELDS}
    if extra:
        raise ValueError(
            f"Media part fields {sorted(extra)} are not supported: a media reference carries only its source, so "
            "set processing options for every media in the processor configuration (--sglang-mm-process-config)."
        )
    return key, sources


def _part_refs(sources: dict[str, Any], media_dir: str | None) -> dict[str, str]:
    """Each source field's reference; all must name one media, since the template and the engine may read
    different fields of the same part (Qwen's template needs ``video`` beside ``video_url``)."""
    if not sources:
        raise ValueError("A media part has no source")
    refs = {
        field: materialize_media_ref(
            source["url"] if isinstance(source, dict) and "url" in source else source, media_dir
        )
        for field, source in sources.items()
    }
    if len(set(refs.values())) > 1:
        raise ValueError(f"A media part names different media in {sorted(refs)}; give it one source")
    return refs


def collect_media_refs(messages: Iterable[dict[str, Any]], media_dir: str | None) -> dict[str, list[str]] | None:
    """Collect every media part of ``messages`` as a shared-path reference, in conversation order.

    Args:
        messages: Chat messages whose list contents may hold image, audio or video parts.
        media_dir: Shared directory for sources that are not shared paths yet, or None.

    Returns:
        The references per modality in conversation order, or None for text-only messages.
    """
    multimodal_inputs: dict[str, list[str]] = {}
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if (media := _media_sources(part)) is None:
                continue
            key, sources = media
            ref = next(iter(_part_refs(sources, media_dir).values()))
            multimodal_inputs.setdefault(key, []).append(ref)
    return multimodal_inputs or None


def has_message_media(messages: Iterable[dict[str, Any]]) -> bool:
    """Whether any message holds an image, audio or video part."""
    return any(
        isinstance(part, dict) and part.get("type") in _PART_TYPES
        for message in messages
        if isinstance(message.get("content"), list)
        for part in message["content"]
    )


def materialize_message_media(messages: list[dict[str, Any]], media_dir: str | None) -> list[dict[str, Any]]:
    """``messages`` with every media source replaced by its shared-path reference.

    The same content always gets the same path, so a conversation that resends its media on every
    turn resends the same references. Messages without media are returned as they are; the input
    is not modified.
    """
    out = []
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list) or not has_message_media([message]):
            out.append(message)
            continue
        parts = []
        for part in content:
            if (media := _media_sources(part)) is None:
                parts.append(part)
                continue
            _, sources = media
            part = dict(part)
            for field, ref in _part_refs(sources, media_dir).items():
                source = sources[field]
                part[field] = {**source, "url": ref} if isinstance(source, dict) and "url" in source else ref
            parts.append(part)
        out.append({**message, "content": parts})
    return out


def materialize_media_ref(source: Any, media_dir: str | None) -> str:
    """Materialize one media source as an absolute shared path; one not yet a file is written under ``media_dir``.

    Args:
        source: A path or file:// URL, a data URL, raw bytes, a PIL image, or an HF {"bytes", "path"} feature.
        media_dir: Shared directory where non-path sources are written, or None to reject them.

    Returns:
        The absolute path of the media on the shared filesystem.
    """
    if isinstance(source, dict):
        # A parquet HF Image/Audio feature arrives as {"bytes", "path"}; the bytes are authoritative.
        source = source.get("bytes") or source.get("path")
    if isinstance(source, Image.Image):
        buffer = io.BytesIO()
        source.save(buffer, format="PNG")
        return _dump_media_by_hash(buffer.getvalue(), media_dir)
    if isinstance(source, (bytes, bytearray)):
        return _dump_media_by_hash(bytes(source), media_dir)
    if not isinstance(source, str):
        raise TypeError(f"Unsupported media source type: {type(source).__name__}")
    if source.startswith("data:"):
        return _dump_media_by_hash(_data_url_bytes(source), media_dir)
    if source.startswith(("http://", "https://")):
        raise ValueError(
            f"Remote media URLs are not supported: {source}; download the media to a filesystem shared with every "
            "SGLang engine and reference its path."
        )
    # Not resolve(): engines and trainer ranks mount the path as written, not the target of a symlink on this node.
    path = Path(os.path.abspath(source.removeprefix("file://")))
    if not path.is_file():
        raise FileNotFoundError(f"Media file not found: {source}")
    with open(path, "rb") as f:  # an OSError here (permission, I/O) is an unreadable source too
        if not f.read(1):
            raise ValueError(f"Media file is empty: {source}")
    return str(path)


def _data_url_bytes(url: str) -> bytes:
    """The payload of a base64 data URL; SGLang decodes the media itself."""
    header, comma, payload = url.partition(",")
    if not comma or not header.endswith(";base64"):
        raise ValueError(f"Unsupported data URL, expected data:<type>;base64,<payload>: {url[:64]}")
    try:
        return base64.b64decode(payload, validate=True)
    except binascii.Error as e:
        raise ValueError(f"Invalid base64 in data URL: {e}") from e


def rollout_media_payload(multimodal_inputs: dict[str, list[str]] | None) -> dict[str, list[str]]:
    """Request fields carrying every media reference of the conversation, in order."""
    return {_TO_SGLANG_MEDIA_FIELDS[key]: refs for key, refs in (multimodal_inputs or {}).items() if refs}


def _dump_media_by_hash(data: bytes, media_dir: str | None) -> str:
    """Dump media bytes under ``media_dir``, named by their sha256 and written once, and return the path."""
    if not data:
        raise ValueError("A media source is empty")
    if media_dir is None:
        raise ValueError(
            "This media source is not a shared file path; set --shared-media-dir to a directory "
            "shared with every SGLang engine so Miles can write it there."
        )
    digest = hashlib.sha256(data).hexdigest()
    path = Path(os.path.abspath(media_dir)) / digest[:2] / digest
    if not path.is_file():
        os.makedirs(path.parent, exist_ok=True)
        atomic_write_bytes(path, data)
    return str(path)
