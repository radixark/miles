"""Media references shared between Miles and the rollout engine.

A media reference is, by default, an absolute path on a filesystem that Miles and every SGLang
engine mount. In token space ``Sample.multimodal_inputs`` holds one ordered list of
references per modality for the whole conversation, requests carry these references instead
of the media bytes, and the trainer rebuilds the processor tensors from the same media.
The Miles-side processor path keeps its own media handling and never sees a reference.

Sources that are not already shared paths (data URLs, raw bytes, PIL images) are
written once under ``media_dir``, named by content hash. With ``inline`` (``--inline-media``)
every reference is instead a ``data:<type>;base64,<payload>`` URL carrying the bytes, so
nothing needs a shared filesystem.
"""

import base64
import binascii
import hashlib
import io
import mimetypes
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
# Any other field, such as a processing option (max_pixels), would be dropped from the reference, so it is refused.
_SOURCE_OBJECT_FIELDS = frozenset({"url", "detail", "bytes", "path"})  # SGLang stores image detail and never reads it
# The rollout executor sets it for the agent processes it starts: the run's --shared-media-dir, when it has one.
SHARED_MEDIA_DIR_ENV_VAR = "MILES_SHARED_MEDIA_DIR"


def export_shared_media_dir(args) -> None:
    """Put the run's media directory in this process's environment, which the agent processes it starts inherit."""
    if args.shared_media_dir is None:
        os.environ.pop(SHARED_MEDIA_DIR_ENV_VAR, None)
    else:
        os.environ[SHARED_MEDIA_DIR_ENV_VAR] = args.shared_media_dir


def agent_shared_media_dir() -> str | None:
    """The run's media directory for an agent function, which has no ``args``; None when the run has none."""
    return os.environ.get(SHARED_MEDIA_DIR_ENV_VAR)


def has_media(multimodal_inputs: dict[str, list[str]] | None) -> bool:
    return bool(multimodal_inputs) and any(multimodal_inputs.values())


def _media_sources(part: Any) -> tuple[str, dict[str, Any]] | None:
    """A media part's modality and every source field it holds; None for any other part."""
    part_type = part.get("type") if isinstance(part, dict) else None
    if part_type not in _PART_TYPES:
        return None
    key, fields = _PART_TYPES[part_type]
    sources = {field: part[field] for field in fields if part.get(field) is not None}
    # A null key is absent: Arrow gives every part of a parquet content column every struct field.
    extra = {name for name, value in part.items() if value is not None} - {"type", "detail", *fields}
    for field, source in sources.items():
        if isinstance(source, dict):
            names = {name for name, value in source.items() if value is not None}
            extra |= {f"{field}.{name}" for name in names - _SOURCE_OBJECT_FIELDS}
    if extra:
        raise ValueError(
            f"Media part fields {sorted(extra)} are not supported: a media reference carries only its source, so "
            "set processing options for every media in the processor configuration (--sglang-mm-process-config)."
        )
    return key, sources


def _part_refs(sources: dict[str, Any], media_dir: str | None, *, inline: bool) -> dict[str, str]:
    """Each source field's reference; the template and the engine may read different fields, so all must match."""
    if not sources:
        raise ValueError("A media part has no source")
    refs = {
        field: materialize_media_ref(
            source["url"] if isinstance(source, dict) and "url" in source else source, media_dir, inline=inline
        )
        for field, source in sources.items()
    }
    # Inline sources keep their own data URLs on the wire, so equal bytes under two headers are one media.
    identities = {_data_url_bytes(ref) for ref in refs.values()} if inline else set(refs.values())
    if len(identities) > 1:
        raise ValueError(f"A media part names different media in {sorted(refs)}; give it one source")
    return refs


def _media_parts(messages: Iterable[dict[str, Any]]) -> Iterable[tuple[str, dict[str, Any]]]:
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if (media := _media_sources(part)) is not None:
                yield media


def collect_media_refs(
    messages: Iterable[dict[str, Any]], media_dir: str | None, *, inline: bool = False
) -> dict[str, list[str]] | None:
    """Collect every media part of ``messages`` as a reference, in conversation order.

    Args:
        messages: Chat messages whose list contents may hold image, audio or video parts.
        media_dir: Shared directory for sources that are not shared paths yet, or None.
        inline: Make every reference a base64 data URL instead (``--inline-media``).

    Returns:
        The references per modality in conversation order, or None for text-only messages.
    """
    multimodal_inputs: dict[str, list[str]] = {}
    for key, sources in _media_parts(messages):
        ref = next(iter(_part_refs(sources, media_dir, inline=inline).values()))
        multimodal_inputs.setdefault(key, []).append(ref)
    return multimodal_inputs or None


def stored_media_refs(messages: Iterable[dict[str, Any]]) -> dict[str, list[str]] | None:
    """The references of messages ``materialize_message_media`` already rewrote.

    A shared path is checked again, so a file gone since the request fails here, before the trainer reads it;
    a data URL carries its bytes and was checked when stored.
    """
    multimodal_inputs: dict[str, list[str]] = {}
    for key, sources in _media_parts(messages):
        source = next(iter(sources.values()))
        ref = source["url"] if isinstance(source, dict) else source
        multimodal_inputs.setdefault(key, []).append(
            ref if ref.startswith("data:") else materialize_media_ref(ref, media_dir=None)
        )
    return multimodal_inputs or None


def has_message_media(messages: Iterable[dict[str, Any]]) -> bool:
    """Whether any message holds an image, audio or video part."""
    return any(
        isinstance(part, dict) and part.get("type") in _PART_TYPES
        for message in messages
        if isinstance(message.get("content"), list)
        for part in message["content"]
    )


def materialize_message_media(
    messages: list[dict[str, Any]], media_dir: str | None, *, inline: bool = False
) -> list[dict[str, Any]]:
    """``messages`` with every media source replaced by its reference.

    The same content always gets the same path, and a data URL stays as sent but unwrapped, so a conversation that
    resends its media on every turn resends the same references. Messages without media are returned
    as they are; the input is not modified.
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
            for field, ref in _part_refs(sources, media_dir, inline=inline).items():
                source = sources[field]
                part[field] = {**source, "url": ref} if isinstance(source, dict) and "url" in source else ref
            parts.append(part)
        out.append({**message, "content": parts})
    return out


def materialize_media_ref(source: Any, media_dir: str | None, *, inline: bool = False) -> str:
    """Materialize one media source as a reference the engines and the trainer can read.

    Args:
        source: A path or file:// URL, a data URL, raw bytes, a PIL image, or an HF {"bytes", "path"} feature.
        media_dir: Shared directory where non-path sources are written, or None to reject them.
        inline: Return a base64 data URL instead, for every source; a data URL passes through, unwrapped.

    Returns:
        The absolute path of the media on the shared filesystem, or with ``inline`` its data URL.
    """
    if isinstance(source, dict):
        # A parquet HF Image/Audio feature arrives as {"bytes", "path"}; the bytes are authoritative.
        source = source.get("bytes") or source.get("path")
    if isinstance(source, Image.Image):
        buffer = io.BytesIO()
        source.save(buffer, format="PNG")
        return _store_media_bytes(buffer.getvalue(), "image/png", media_dir, inline=inline)
    if isinstance(source, (bytes, bytearray)):
        return _store_media_bytes(bytes(source), "application/octet-stream", media_dir, inline=inline)
    if not isinstance(source, str):
        raise TypeError(f"Unsupported media source type: {type(source).__name__}")
    if source.startswith("data:"):
        data = _data_url_bytes(source)
        if not inline:
            return _dump_media_by_hash(data, media_dir)
        header, _, payload = source.partition(",")
        return f"{header},{''.join(payload.split())}"  # SGLang refuses the line breaks MIME encoders add
    if source.startswith(("http://", "https://")):
        raise ValueError(
            f"Remote media URLs are not supported: {source}; download the media to a filesystem shared with every "
            "SGLang engine and reference its path, or send it as a data URL."
        )
    # Not resolve(): engines and trainer ranks mount the path as written, not the target of a symlink on this node.
    path = Path(os.path.abspath(source.removeprefix("file://")))
    if not path.is_file():
        raise FileNotFoundError(f"Media file not found: {source}")
    if inline:
        mime_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        return _store_media_bytes(path.read_bytes(), mime_type, None, inline=True)
    with open(path, "rb") as f:
        if not f.read(1):
            raise ValueError(f"Media file is empty: {source}")
    return str(path)


def _data_url_bytes(url: str) -> bytes:
    header, comma, payload = url.partition(",")
    if not comma or not header.endswith(";base64"):
        raise ValueError(f"Unsupported data URL, expected data:<type>;base64,<payload>: {url[:64]}")
    try:
        data = base64.b64decode("".join(payload.split()), validate=True)  # MIME encoders wrap lines
    except binascii.Error as e:
        raise ValueError(f"Invalid base64 in data URL: {e}") from e
    if not data:
        raise ValueError("A media source is empty")
    return data


def rollout_media_payload(multimodal_inputs: dict[str, list[str]] | None) -> dict[str, list[str]]:
    """Request fields carrying every media reference of the conversation, in order."""
    return {_TO_SGLANG_MEDIA_FIELDS[key]: refs for key, refs in (multimodal_inputs or {}).items() if refs}


def _store_media_bytes(data: bytes, mime_type: str, media_dir: str | None, *, inline: bool) -> str:
    if not inline:
        return _dump_media_by_hash(data, media_dir)
    if not data:
        raise ValueError("A media source is empty")
    return f"data:{mime_type};base64,{base64.b64encode(data).decode('ascii')}"


def _dump_media_by_hash(data: bytes, media_dir: str | None) -> str:
    """Dump media bytes under ``media_dir``, named by their sha256 and written once, and return the path."""
    if not data:
        raise ValueError("A media source is empty")
    if media_dir is None:
        raise ValueError(
            "This media source is not a shared file path; set --shared-media-dir to a directory "
            "shared with every SGLang engine so Miles can write it there, or --inline-media to send it inline."
        )
    digest = hashlib.sha256(data).hexdigest()
    path = Path(os.path.abspath(media_dir)) / digest[:2] / digest
    if not path.is_file():
        os.makedirs(path.parent, exist_ok=True)
        atomic_write_bytes(path, data)
    return str(path)
