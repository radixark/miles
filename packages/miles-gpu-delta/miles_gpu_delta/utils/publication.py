"""Immutable, independently framed canonical publications for direct GPU apply.

All mutable tensors carry XOR masks. Matrix masks use GPU Snappy/LZ4/Bitcomp/gap
frames with optional GPU Zstd wrapping; scalar and vector masks are uncompressed.
These publications are not checkpoint patches for the disk-delta loader.
"""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import json
import math
import os
import re
import struct
import sys
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from types import MappingProxyType

import numpy as np
import orjson
from miles_gpu_delta.utils.checkpoint_digest import checkpoint_content_digest
from safetensors.numpy import load as load_columns

_SYNC_FILE_RANGE_WRITE = 2


@cache
def _sync_file_range_fn():
    """Bind Linux ``sync_file_range`` for non-blocking async writeback hints on streaming chunks."""
    if sys.platform != "linux":
        return None
    try:
        fn = ctypes.CDLL(None, use_errno=True).sync_file_range
    except (OSError, AttributeError):
        return None
    fn.argtypes = [ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_uint]
    fn.restype = ctypes.c_int
    return fn


def _initiate_async_writeback(fd: int, offset: int, nbytes: int) -> None:
    """Best-effort non-blocking hint to start background storage writeback for ``[offset, offset + nbytes)``."""
    fn = _sync_file_range_fn()
    if fn is not None and nbytes > 0:
        with contextlib.suppress(OSError, AttributeError):
            fn(fd, offset, nbytes, _SYNC_FILE_RANGE_WRITE)


FRAME_BYTES = 1 << 20
MAX_FRAME_BYTES = 4 << 20
CODECS = {
    "snappy-zstd": ("snappy", "zstd"),
    "lz4-zstd": ("lz4", "zstd"),
    "lz4": ("lz4", None),
    "bitcomp": ("bitcomp", None),
    "bitcomp-zstd": ("bitcomp", "zstd"),
    "gap": ("gap", None),
    "gap-zstd": ("gap", "zstd"),
}
DTYPE_BYTES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "F8_E4M3FNUZ": 1,
    "F8_E5M2FNUZ": 1,
    "U16": 2,
    "I16": 2,
    "BF16": 2,
    "F16": 2,
    "U32": 4,
    "I32": 4,
    "F32": 4,
    "U64": 8,
    "I64": 8,
    "F64": 8,
}
# The safetensors format's own header limit; a corrupt length must not allocate unbounded memory.
_MAX_HEADER_BYTES = 100_000_000
# SGLang load formats that read the local safetensors checkpoint as-is; launch and receiver admission share them.
ADMITTED_LOAD_FORMATS = frozenset({"auto", "safetensors", "fastsafetensors"})

_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")
_BLOCK_FP8_PROJ_RE = re.compile(r"\.(?:experts\.\d+|shared_experts)\.(?:gate|up|down)_proj\.weight$")
# Format tags of DeepSeek-V4.1's block-32 UE8M0 release encoding, by the stored weight dtype.
BLOCK32_FORMATS = MappingProxyType({"F8_E4M3": "fp8-block32-ue8m0", "I8": "mxfp4"})
_ZERO_PAD = tuple(bytes(i) for i in range(16))


def read_safetensors_headers(files):
    """Locate every tensor from safetensors headers alone; names must be unique across files.

    Returns ``{name: (path, offset, nbytes, dtype, shape)}`` without reading tensor data.
    """
    locations = {}
    for path in files:
        with open(path, "rb") as source:
            header_bytes = struct.unpack("<Q", source.read(8))[0]
            if header_bytes > _MAX_HEADER_BYTES:
                raise ValueError(f"Invalid safetensors header length in {path}")
            header = orjson.loads(source.read(header_bytes))
        base = 8 + header_bytes
        # Name order within a file matches safetensors' safe_open keys.
        for name, metadata in sorted(header.items()):
            if name == "__metadata__":
                continue
            if name in locations:
                raise ValueError(f"Ambiguous canonical checkpoint tensor: {name}")
            start, end = metadata["data_offsets"]
            locations[name] = (path, base + start, end - start, metadata["dtype"], metadata["shape"])
    return locations


def _checkpoint_files(checkpoint):
    """The indexed checkpoint shards, or every shard without an index."""
    checkpoint = Path(checkpoint)
    index = checkpoint / "model.safetensors.index.json"
    return (
        [checkpoint / name for name in sorted(set(orjson.loads(index.read_bytes())["weight_map"].values()))]
        if index.exists()
        else sorted(checkpoint.glob("*.safetensors"))
    )


class _CheckpointReader:
    """Bounded-FD reader over immutable checkpoint shards."""

    def __init__(self, locations, max_open=8):
        self._locations = locations
        self._max_open = max_open
        self._handles: OrderedDict[object, object] = OrderedDict()

    def _file(self, path):
        handle = self._handles.get(path)
        if handle is not None:
            self._handles.move_to_end(path)
            return handle
        if len(self._handles) >= self._max_open:
            _, evicted = self._handles.popitem(last=False)
            evicted.close()
        handle = open(path, "rb")
        self._handles[path] = handle
        return handle

    def __call__(self, name, expected_dtype, expected_shape):
        path, offset, size, dtype, shape = self._locations[name]
        if dtype != expected_dtype or shape != expected_shape:
            raise ValueError(f"Checkpoint tensor metadata changed: {name}")
        source = self._file(path)
        source.seek(offset)
        return np.frombuffer(source.read(size), dtype=np.uint8)

    def close(self):
        while self._handles:
            _, handle = self._handles.popitem(last=False)
            handle.close()

    def __del__(self):
        self.close()


def make_checkpoint_reader(checkpoint, locations=None):
    """Read bytes from the same indexed prior used by the canonical contract."""
    if locations is None:
        locations = read_safetensors_headers(_checkpoint_files(checkpoint))
    return _CheckpointReader(locations)


STATIC_DRAFT = "static bundled draft"
COMPUTED_ROTARY = "loader ignores computed rotary frequencies"
FROZEN_MODULE = "frozen module the trainer never exports"


@dataclass(frozen=True)
class StaticPolicy:
    """Which canonical tensors of one checkpoint never carry a trainer update.

    ``static_policy`` builds it from the checkpoint's own config.json; the sender plan and every
    receiver layout read it through ``static_tensor_reason``.
    """

    # Decoder depth; bundled draft layers numbered from it are static.
    num_hidden_layers: int
    # Bundled draft namespace outside the numbered decoder.
    draft: re.Pattern | None = None
    # Modules the trainer never exports; the receiver keeps serving their checkpoint bytes.
    frozen: re.Pattern | None = None


_MTP_DRAFT = re.compile(r"^mtp\.")
# Vision tower and multimodal projector.
_KIMI_K3_FROZEN = re.compile(r"^(?:vision_tower|mm_projector)\.")
# Vision tower, aligner, image tokens, vision routing bias and Engram hash tables.
_DEEPSEEK_V41_FROZEN = re.compile(
    r"^(?:vision|aligner)\.|^image_(?:start|end|newline)$|\.ffn\.gate\.bias_vl$|\.engram\.embed\."
)


def _deepseek_v2_family_policy(config):
    # Checkpoints SGLang serves on its DeepSeek-V2 implementation number their bundled drafts from the decoder depth.
    return StaticPolicy(num_hidden_layers=config["num_hidden_layers"])


def _kimi_k3_policy(config):
    return StaticPolicy(num_hidden_layers=config["text_config"]["num_hidden_layers"], frozen=_KIMI_K3_FROZEN)


def _deepseek_v41_policy(config):
    # the release nests the decoder under text_config; text-only slices keep it at the top
    return StaticPolicy(
        num_hidden_layers=config.get("text_config", config)["num_hidden_layers"],
        draft=_MTP_DRAFT,
        frozen=_DEEPSEEK_V41_FROZEN,
    )


# The only list of admitted checkpoint architectures: each exact config.json ``architectures[0]``
# and the builder of its static-tensor policy.
_STATIC_POLICIES = MappingProxyType(
    {
        "DeepseekV2ForCausalLM": _deepseek_v2_family_policy,
        "DeepseekV3ForCausalLM": _deepseek_v2_family_policy,
        "DeepseekV32ForCausalLM": _deepseek_v2_family_policy,
        "GlmMoeDsaForCausalLM": _deepseek_v2_family_policy,
        "KimiK3ForConditionalGeneration": _kimi_k3_policy,
        "KimiK31ForConditionalGeneration": _kimi_k3_policy,
        "DeepseekV41ForCausalLM": _deepseek_v41_policy,
    }
)


def static_policy(config):
    """The static-tensor policy of a checkpoint, from its own config.json.

    Rows of ``_STATIC_POLICIES`` are keyed by the checkpoint's exact ``architectures[0]``, never by
    the name SGLang serves (it serves DeepseekV41ForCausalLM as DeepseekV4ForCausalLM); receiver
    model mappings stay keyed by the served name. An unlisted architecture is rejected.
    """
    if not config.get("architectures"):
        raise ValueError("GPU-delta checkpoint config.json declares no architectures")
    architecture = config["architectures"][0]
    if architecture == "DeepseekV4ForCausalLM":
        raise ValueError(
            f"GPU delta does not admit DeepSeek-V4 checkpoints (model_type {config.get('model_type')!r}); "
            "DeepSeek-V4.1 checkpoints declare DeepseekV41ForCausalLM"
        )
    elif architecture in _STATIC_POLICIES:
        return _STATIC_POLICIES[architecture](config)
    else:
        raise ValueError(
            f"GPU delta has no static-tensor policy for checkpoint architecture {architecture!r}; "
            f"admitted checkpoint architectures: {sorted(_STATIC_POLICIES)}"
        )


def static_tensor_reason(name, policy):
    """Why a canonical tensor never carries a trainer update under ``policy``, or None.

    The sender plan and every receiver layout share this rule: bundled draft layers (numbered from
    the decoder depth or under the draft namespace), rotary frequencies the loader recomputes, and
    modules the trainer never exports.
    """
    if policy.draft is not None and policy.draft.search(name):
        return STATIC_DRAFT
    layer = _LAYER_RE.search(name)
    if layer and int(layer[1]) >= policy.num_hidden_layers:
        return STATIC_DRAFT
    if name.endswith("rotary_emb.inv_freq"):
        return COMPUTED_ROTARY
    if policy.frozen is not None and policy.frozen.search(name):
        return FROZEN_MODULE
    return None


def canonical_encoding(shape):
    """The wire encoding of a canonical tensor from its checkpoint shape alone.

    Scalars and vectors travel as uncompressed raw masks. The plan's block128 branch normalizes
    block-FP8 expert scales separately.
    """
    if len(shape) <= 1:
        return "xor_raw_bytes"
    return "xor_bytes"


def read_checkpoint_plan(checkpoint):
    """Canonical bytes agreed by the immutable HF checkpoint, not a receiver.

    Static drafts, frozen modules, computed rotary buffers (``static_policy``) and
    static activation calibration are not trainer updates. Rank slicing and backend
    layouts are receiver-local and never appear in this contract.
    """
    checkpoint = Path(checkpoint)
    config = orjson.loads((checkpoint / "config.json").read_bytes())
    policy = static_policy(config)
    quantization = config.get("quantization_config") or {}
    block_fp8 = quantization.get("quant_method") == "fp8" and quantization.get("weight_block_size") == [128, 128]
    block32_ue8m0 = is_block32_ue8m0(config)
    locations = read_safetensors_headers(_checkpoint_files(checkpoint))
    plan = []
    for name, (_, _, _, dtype, shape) in sorted(locations.items()):
        # Activation calibration is static too; receivers classify input scales by expert layout, not by name.
        if static_tensor_reason(name, policy) is not None or name.endswith(".input_scale"):
            continue
        spec = dict(name=name, dtype=dtype, shape=list(shape), encoding=canonical_encoding(shape))
        if block_fp8:
            weight_name = name.removesuffix("_scale_inv")
            if _BLOCK_FP8_PROJ_RE.search(weight_name) and locations[weight_name][3] == "F8_E4M3":
                spec["format"] = "fp8-block128-ue8m0"
                if name.endswith(".weight_scale_inv"):
                    if dtype == "F32":
                        spec["checkpoint_dtype"] = dtype
                    elif dtype != "U8":
                        raise ValueError(f"Block128 scales require exact UE8M0 storage: {name}")
                    spec.update(dtype="U8", encoding="xor_raw_bytes")
                elif not name.endswith(".weight") or dtype != "F8_E4M3":
                    raise ValueError(f"Unsupported block128 canonical tensor: {name}")
        elif block32_ue8m0:
            relabel_block32_ue8m0(spec, name, dtype, locations)
        plan.append(spec)
    if not plan:
        raise ValueError("GPU-delta checkpoint has no canonical tensors")
    return plan


def is_block32_ue8m0(config):
    quantization = config.get("quantization_config") or {}
    return (
        quantization.get("quant_method") == "fp8"
        and quantization.get("weight_block_size") == [32, 32]
        and quantization.get("scale_fmt") == "ue8m0"
    )


def relabel_block32_ue8m0(spec, name, dtype, locations):
    """DeepSeek-V4.1's release encoding: block-32 FP8 dense and MXFP4 experts, UE8M0 scales named ``.scale``.

    Scales and packed FP4 bytes travel as U8, byte-identical to the checkpoint; dense scales are raw masks
    because SGLang serves them as their exact FP32 values.
    """
    if dtype == "F8_E8M0":
        weight = locations.get(name.removesuffix(".scale") + ".weight")
        if not name.endswith(".scale") or weight is None:
            raise ValueError(f"Unsupported block32 UE8M0 scale: {name}")
        _, _, _, weight_dtype, _ = weight
        spec.update(checkpoint_dtype=dtype, dtype="U8", format=BLOCK32_FORMATS[weight_dtype])
        if weight_dtype == "F8_E4M3":
            spec["encoding"] = "xor_raw_bytes"
    elif dtype == "I8":
        spec.update(checkpoint_dtype=dtype, dtype="U8", format=BLOCK32_FORMATS[dtype])
    elif dtype == "F8_E4M3":
        spec["format"] = BLOCK32_FORMATS[dtype]


def checkpoint_plan_digest(checkpoint, plan):
    return plan_digest(plan, checkpoint_content_digest(checkpoint, _checkpoint_files(checkpoint)))


def plan_digest(plan, base_digest):
    payload = [base_digest, sorted(plan, key=lambda spec: spec["name"])]
    encoded = orjson.dumps(payload, option=orjson.OPT_SORT_KEYS)
    # Match canonical_json's ASCII escaping if any non-ASCII tensor name appears.
    if not encoded.isascii():
        encoded = canonical_json(payload)
    return sha256(encoded)


def read_canonical_tensor(reader, name, spec):
    """Read exact checkpoint bytes, with explicit lossless UE8M0 normalization."""
    dtype = spec.get("checkpoint_dtype", spec["dtype"])
    relabeled = spec["dtype"] == "U8" and dtype in ("F8_E8M0", "I8") and spec.get("format") in BLOCK32_FORMATS.values()
    if (
        dtype != spec["dtype"]
        and not relabeled
        and not (spec.get("format") == "fp8-block128-ue8m0" and dtype == "F32" and spec["dtype"] == "U8")
    ):
        raise ValueError(f"Unsupported GPU-delta checkpoint representation for {name!r}")
    raw = reader(name, expected_dtype=dtype, expected_shape=list(spec["shape"]))
    if relabeled:
        if dtype == "F8_E8M0" and raw.max(initial=0) == 255:
            raise ValueError(f"Checkpoint scale {name!r} contains UE8M0 NaN")
        return raw
    if dtype == spec["dtype"]:
        if (
            spec.get("format") in ("fp8-block128-ue8m0", "fp8-block32-ue8m0")
            and dtype == "U8"
            and raw.max(initial=0) == 255
        ):
            raise ValueError(f"Checkpoint scale {name!r} contains UE8M0 NaN")
        return raw
    bits = np.frombuffer(raw, dtype="<u4")
    exponent = (bits >> 23) & 255
    normal = ((bits & 0x807FFFFF) == 0) & (exponent > 0) & (exponent < 255)
    # UE8M0 exponent zero is 2**-127, an exactly representable FP32 subnormal.
    smallest = bits == 0x00400000
    if not np.all(normal | smallest):
        raise ValueError(f"Checkpoint scale {name!r} is not exact positive finite UE8M0")
    return exponent.astype(np.uint8)


def canonical_json(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def sha256(data) -> str:
    return hashlib.sha256(data).hexdigest()


def configured_codec(initial_sync: bool = False) -> str:
    """Learned updates and HF-relative publications both default to gap-zstd."""
    variable = "GPU_DELTA_INITIAL_SYNC_CODEC" if initial_sync else "GPU_DELTA_CODEC"
    codec = os.environ.get(variable, "gap-zstd")
    if codec not in CODECS:
        raise ValueError(f"Expected {variable} to be one of {tuple(CODECS)}")
    return codec


def configured_frame_bytes() -> int:
    """Configured inner frame size for trainer encoders, defaulting to 1 MiB."""
    raw = os.environ.get("GPU_DELTA_FRAME_BYTES")
    if raw is None:
        return FRAME_BYTES
    try:
        frame_bytes = int(raw)
    except ValueError as error:
        raise ValueError("GPU_DELTA_FRAME_BYTES must be a positive integer at most 4 MiB") from error
    validate_frame_bytes(frame_bytes)
    return frame_bytes


def configured_skip_payload_hash() -> bool:
    value = os.environ.get("GPU_DELTA_SKIP_PAYLOAD_HASH", "0")
    if value == "0":
        return False
    elif value == "1":
        return True
    else:
        raise ValueError("GPU_DELTA_SKIP_PAYLOAD_HASH must be 0 or 1")


def configured_keep_hf_base() -> bool | None:
    """Configured HF-base retention policy: ``True`` (``1``), ``False`` (``0``), or ``None`` (``auto``, default)."""
    value = os.environ.get("GPU_DELTA_KEEP_HF_BASE", "auto")
    if value == "0":
        return False
    elif value == "1":
        return True
    elif value == "auto":
        return None
    else:
        raise ValueError("GPU_DELTA_KEEP_HF_BASE must be 0, 1, or auto")


def configured_inplace_snapshot() -> bool:
    value = os.environ.get("GPU_DELTA_INPLACE_SNAPSHOT", "0")
    if value == "0":
        return False
    elif value == "1":
        return True
    else:
        raise ValueError("GPU_DELTA_INPLACE_SNAPSHOT must be 0 or 1")


def validate_frame_bytes(frame_bytes) -> None:
    if type(frame_bytes) is not int or not 0 < frame_bytes <= MAX_FRAME_BYTES:
        raise ValueError("GPU-delta frame_bytes must be a positive integer at most 4 MiB")


def tensor_metadata(name, dtype, shape, encoding="xor_bytes", format=None, checkpoint_dtype=None):
    """Describe canonical bytes without any receiver topology or layout."""
    metadata = {
        "name": name,
        "dtype": dtype,
        "shape": list(shape),
        "nbytes": math.prod(shape) * DTYPE_BYTES[dtype],
        "byte_order": "little",
        "encoding": encoding,
        "frames": [],
    }
    if format is not None:
        metadata["format"] = format
    if checkpoint_dtype is not None:
        metadata["checkpoint_dtype"] = checkpoint_dtype
    return metadata


def _write_exclusive(path: Path, content: bytes) -> None:
    with path.open("xb") as output:
        output.write(content)
        output.flush()
        os.fsync(output.fileno())


class FrameTable(Sequence):
    """Columnar ``<i8`` frame-span table exposing the ``list[dict]`` sequence contract lazily."""

    __slots__ = ("encoded_offset", "encoded_bytes", "decoded_offset", "decoded_bytes")

    def __init__(
        self,
        encoded_offset: np.ndarray,
        encoded_bytes: np.ndarray,
        decoded_offset: np.ndarray,
        decoded_bytes: np.ndarray,
    ):
        self.encoded_offset = encoded_offset
        self.encoded_bytes = encoded_bytes
        self.decoded_offset = decoded_offset
        self.decoded_bytes = decoded_bytes

    def __len__(self) -> int:
        return int(len(self.encoded_bytes))

    def __bool__(self) -> bool:
        return bool(len(self.encoded_bytes))

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        length = len(self)
        if index < 0:
            index += length
        if not 0 <= index < length:
            raise IndexError(index)
        return {
            "encoded_offset": int(self.encoded_offset[index]),
            "encoded_bytes": int(self.encoded_bytes[index]),
            "decoded_offset": int(self.decoded_offset[index]),
            "decoded_bytes": int(self.decoded_bytes[index]),
        }

    def __eq__(self, other):
        if isinstance(other, FrameTable):
            return (
                np.array_equal(self.encoded_offset, other.encoded_offset)
                and np.array_equal(self.encoded_bytes, other.encoded_bytes)
                and np.array_equal(self.decoded_offset, other.decoded_offset)
                and np.array_equal(self.decoded_bytes, other.decoded_bytes)
            )
        if isinstance(other, list):
            return len(self) == len(other) and all(a == b for a, b in zip(self, other, strict=True))
        return NotImplemented


def _spec_metadata(name, spec, encoding):
    optional = {key: spec[key] for key in ("format", "checkpoint_dtype") if key in spec}
    return tensor_metadata(name, spec["dtype"], spec["shape"], encoding=encoding, **optional)


def write_encoded_batch(writer, items, slab, sync: bool = True):
    """Publish finalized (name, encoder result, spec) rows, including unchanged tensors."""
    if slab is None:
        for name, result, spec in items:
            writer.add_encoded_tensor(name, *result[:4], spec)
    else:
        payload, offsets = slab
        writer.add_encoded_slab(
            (
                (name, frames, offset, outer, changed, spec)
                for (name, (frames, _, outer, changed, _), spec), offset in zip(items, offsets, strict=True)
            ),
            payload,
            sync=sync,
        )


class PublicationWriter:
    """One owner's append-only payload; manifest is sealed after all owners finish.

    A CPU worker writes scalar/vector XOR masks while matrix compression runs
    on the GPU. The lock serializes final byte appends and optional CPU hashes.
    Partial files are preserved on failure and never overwritten by a retry.
    Tensor specs are canonical plan entries; only their dtype, shape, format and
    checkpoint_dtype are read.
    """

    def __init__(
        self,
        directory,
        stream_id: str,
        base_version: int,
        target_version: int,
        plan_digest: str,
        codec: str,
        owner: int = 0,
        publication_id: str | None = None,
        frame_bytes: int = FRAME_BYTES,
        base_stream_id: str | None = None,
    ):
        if (
            base_version < 0
            or target_version <= base_version
            or not stream_id
            or (base_version == 0 and base_stream_id is not None)
        ):
            raise ValueError("Invalid GPU-delta publication endpoints")
        validate_frame_bytes(frame_bytes)
        if codec not in CODECS:
            raise ValueError(f"GPU-delta codec must be one of {tuple(CODECS)}")
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.payload_metrics = dict(matrix_hash_write_s=0.0, matrix_inner_arena_bytes=0, matrix_payload_bytes=0)
        self._hash = None if configured_skip_payload_hash() else hashlib.sha256()
        self.metadata = {
            "codec": codec,
            "frame_bytes": frame_bytes,
            "stream_id": stream_id,
            "publication_id": publication_id or uuid.uuid4().hex,
            "base_stream_id": (base_stream_id or stream_id) if base_version else None,
            "base_version": base_version,
            "target_version": target_version,
            "plan_digest": plan_digest,
            "payload_checksum_format": "none" if self._hash is None else "sha256",
        }
        self._filename = f"owner-{owner:05d}.bin"
        self._file = (self.directory / self._filename).open("xb")
        self._offset = 0
        self._synced_offset = -1
        self._lock = threading.Lock()
        self._entries: dict[str, dict] = {}
        self._hash_pool: ThreadPoolExecutor | None = None

    def add_raw_xor_tensor(self, name, mask, spec):
        """Write an uncompressed scalar/vector XOR mask, omitting all-zero masks."""
        entry = _spec_metadata(name, spec, "xor_raw_bytes")
        mask = np.frombuffer(mask, dtype=np.uint8)
        if mask.size != entry["nbytes"]:
            raise ValueError(f"Canonical tensor byte count differs for {name}")
        entry["changed_bytes"] = int(np.count_nonzero(mask))
        with self._lock:
            if entry["changed_bytes"]:
                entry["raw"] = dict(file=self._filename, encoded_offset=self._append(mask), encoded_bytes=mask.size)
            self._entries[name] = entry
        return entry

    def add_encoded_tensor(self, name, frames, payload, outer, changed_bytes, spec):
        """Publish finalized matrix bytes; optional CPU hashing covers only final wire bytes."""
        entry = _spec_metadata(name, spec, "xor_bytes")
        entry["changed_bytes"] = changed_bytes
        # The encoder owns frame construction and checks native sizes/statuses.
        entry["frames"] = frames
        with self._lock:
            if outer is not None:
                started = time.monotonic()
                entry["outer"] = dict(outer, file=self._filename, encoded_offset=self._append(payload))
                self.payload_metrics["matrix_hash_write_s"] += time.monotonic() - started
                self.payload_metrics["matrix_inner_arena_bytes"] += outer["decoded_bytes"]
                self.payload_metrics["matrix_payload_bytes"] += len(payload)
            self._entries[name] = entry
        return entry

    def add_encoded_slab(self, items, slab, sync: bool = True, device_index: int | None = None):
        """Write one pre-aligned owner matrix slab in a single write/hash call.

        ``items`` yields ``(name, frames, slab_offset, outer, changed_bytes, spec)`` where
        every nonempty tensor already sits at a 16-byte-aligned ``slab_offset`` inside ``slab``
        with zero inter-tensor padding, matching consecutive ``add_encoded_tensor`` calls bit-for-bit.
        Pass ``sync=False`` for intermediate streaming chunks so non-blocking async storage writeback
        overlaps subsequent encoding without intermediate ``fsync`` barriers; ``finish_shard()``
        always performs the final ``fsync``.
        """
        with self._lock:
            base_offset = 0
            if len(slab):
                started = time.monotonic()
                base_offset = self._append(slab, sync=sync, device_index=device_index)
                self.payload_metrics["matrix_hash_write_s"] += time.monotonic() - started
            inner_bytes = 0
            payload_bytes = 0
            filename = self._filename
            entries = self._entries
            for name, frames, slab_offset, outer, changed_bytes, spec in items:
                entry = _spec_metadata(name, spec, "xor_bytes")
                entry["changed_bytes"] = changed_bytes
                entry["frames"] = frames
                if outer is not None:
                    entry["outer"] = dict(outer, file=filename, encoded_offset=base_offset + slab_offset)
                    inner_bytes += outer["decoded_bytes"]
                    payload_bytes += outer["encoded_bytes"]
                entries[name] = entry
            self.payload_metrics["matrix_inner_arena_bytes"] += inner_bytes
            self.payload_metrics["matrix_payload_bytes"] += payload_bytes

    def _append(self, payload, sync: bool = False, device_index: int | None = None):
        """Write 16-byte alignment padding and ``payload`` under the lock; return the payload offset."""
        pad = (-self._offset) & 15
        if pad:
            padding = _ZERO_PAD[pad]
            self._file.write(padding)
            if self._hash is not None:
                self._hash.update(padding)
            self._offset += pad
        offset = self._offset
        nbytes = len(payload)
        end_offset = offset + nbytes
        if self._hash is not None and nbytes >= (4 << 20):
            if self._hash_pool is None:
                if device_index is not None:
                    from miles_gpu_delta.utils.transfer import bind_thread_to_device_numa

                    self._hash_pool = ThreadPoolExecutor(
                        max_workers=1,
                        thread_name_prefix="gpu-delta-sha256",
                        initializer=bind_thread_to_device_numa,
                        initargs=(device_index,),
                    )
                else:
                    self._hash_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gpu-delta-sha256")
            hash_future = self._hash_pool.submit(self._hash.update, payload)
            try:
                self._file.write(payload)
                if sync:
                    # Overlap storage flush+fsync with single-threaded SHA-256 over the slab.
                    self._file.flush()
                    os.fsync(self._file.fileno())
                    self._synced_offset = end_offset
                else:
                    self._file.flush()
                    _initiate_async_writeback(self._file.fileno(), offset, nbytes)
            finally:
                hash_future.result()
        else:
            self._file.write(payload)
            if not sync and nbytes >= (4 << 20):
                self._file.flush()
                _initiate_async_writeback(self._file.fileno(), offset, nbytes)
            if self._hash is not None:
                self._hash.update(payload)
        self._offset = end_offset
        return offset

    def finish_shard(self, *, include_tensors: bool = True) -> dict:
        with self._lock:
            if self._synced_offset != self._offset:
                self._file.flush()
                os.fsync(self._file.fileno())
                self._synced_offset = self._offset
            size = self._offset
            self._file.close()
            if self._hash_pool is not None:
                self._hash_pool.shutdown(wait=True)
                self._hash_pool = None
            entries = sorted(self._entries.values(), key=lambda entry: entry["name"])
            self._entries.clear()
            shard = {
                "metadata": self.metadata,
                "files": [
                    {
                        "name": self._filename,
                        "nbytes": size,
                        "sha256": self._hash.hexdigest() if self._hash is not None else None,
                    }
                ],
                "columns": _owner_columns(entries, self._filename),
            }
            if include_tensors:
                shard["tensors"] = [catalog_entry(entry) for entry in entries]
            return shard

    def finish(self) -> dict:
        return seal_publication(self.directory, [self.finish_shard()])

    def close(self) -> None:
        with self._lock:
            self._file.close()
            if self._hash_pool is not None:
                self._hash_pool.shutdown(wait=True)
                self._hash_pool = None


def _compute_owner_runs(
    shard_counts: tuple[int, ...], order: np.ndarray
) -> tuple[tuple[int, int, int, int], ...] | None:
    """Decompose ``order`` into owner-local contiguous slice runs when runs are much sparser than rows."""
    n = len(order)
    if not n:
        return ()
    breaks = np.flatnonzero(np.diff(order) != 1) + 1
    if (len(breaks) + len(shard_counts)) * 8 >= n:
        return None
    row_ends = np.cumsum(np.asarray(shard_counts, dtype=np.intp))
    row_starts = row_ends - np.asarray(shard_counts, dtype=np.intp)
    dst_starts = np.empty(len(breaks) + 1, dtype=np.intp)
    dst_starts[0] = 0
    dst_starts[1:] = breaks
    dst_ends = np.empty_like(dst_starts)
    dst_ends[:-1] = breaks
    dst_ends[-1] = n
    runs: list[tuple[int, int, int, int]] = []
    for d0, d1 in zip(dst_starts.tolist(), dst_ends.tolist(), strict=True):
        s0 = int(order[d0])
        rem = d1 - d0
        pos = d0
        while rem > 0:
            owner_idx = int(np.searchsorted(row_ends, s0, side="right"))
            owner_end = int(row_ends[owner_idx])
            take = min(rem, owner_end - s0)
            runs.append((owner_idx, s0 - int(row_starts[owner_idx]), pos, take))
            s0 += take
            pos += take
            rem -= take
    return tuple(runs)


@dataclass(frozen=True)
class CachedCatalog:
    """Reusable static catalog serialization and merge order for fixed owner inventories."""

    plan_digest: str
    shard_counts: tuple[int, ...]
    order: np.ndarray | None
    catalog_bytes: bytes
    catalog_sha256: str
    owner_runs: tuple[tuple[int, int, int, int], ...] | None = None


def build_cached_catalog(plan_digest: str, shards: Iterable[Mapping]) -> CachedCatalog:
    """Precompute the sorted catalog JSON and global merge index once per stable inventory."""
    shards = list(shards)
    shard_counts = tuple(len(shard["tensors"]) for shard in shards)
    tensors = [t for shard in shards for t in shard["tensors"]]
    names = tuple(tensor["name"] for tensor in tensors)
    if len(set(names)) != len(names):
        raise ValueError("Duplicate canonical tensor ownership")
    if len(shards) == 1:
        order = None
        owner_runs = None
    else:
        order_list = sorted(range(len(names)), key=names.__getitem__)
        tensors = [tensors[index] for index in order_list]
        order = np.asarray(order_list, dtype=np.intp)
        owner_runs = _compute_owner_runs(shard_counts, order)
    catalog_bytes = orjson.dumps({"plan_digest": plan_digest, "tensors": tensors}, option=orjson.OPT_SORT_KEYS)
    return CachedCatalog(plan_digest, shard_counts, order, catalog_bytes, sha256(catalog_bytes), owner_runs)


def seal_publication(directory, shards: Iterable[Mapping], *, cached_catalog: CachedCatalog | None = None) -> dict:
    """Publish manifest last; reject conflicting owner metadata or duplicate names."""
    shards = list(shards)
    if not shards:
        raise ValueError("A publication requires at least one owner shard")
    metadata = dict(shards[0]["metadata"])
    if any(s["metadata"] != metadata for s in shards):
        raise ValueError("Owner publication identities differ")
    if cached_catalog is None:
        cached_catalog = build_cached_catalog(metadata["plan_digest"], shards)
    elif cached_catalog.plan_digest != metadata["plan_digest"]:
        raise ValueError("Cached catalog plan_digest differs from shard metadata")
    shard_counts = tuple(len(shard["columns"]["tensors.changed_bytes"]) for shard in shards)
    if shard_counts != cached_catalog.shard_counts:
        raise ValueError(
            f"Cached catalog shard row counts {cached_catalog.shard_counts} differ from merged shards {shard_counts}"
        )
    files = [f for shard in shards for f in shard["files"]]
    if len({f["name"] for f in files}) != len(files):
        raise ValueError("Duplicate owner payload path")
    files.sort(key=lambda entry: entry["name"])
    file_ids = {entry["name"]: index for index, entry in enumerate(files)}
    if len(shards) > 1:
        if cached_catalog.order is None:
            raise ValueError("Missing cached catalog merge order for multiple shards")
        if sum(shard_counts) != len(cached_catalog.order):
            raise ValueError(
                f"Merged shard row count {sum(shard_counts)} differs from merge order length {len(cached_catalog.order)}"
            )
    target_dir = Path(directory)
    # All validation passed: overlap catalog.json write+fsync with column merge and metadata.safetensors emit.
    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="gpu-delta-seal") as pool:
        catalog_future = pool.submit(_write_exclusive, target_dir / "catalog.json", cached_catalog.catalog_bytes)
        try:
            if len(shards) == 1:
                columns = shards[0]["columns"]
            else:
                columns = _merge_columns(shards, file_ids, cached_catalog.order, owner_runs=cached_catalog.owner_runs)
            metadata_record = _write_metadata_safetensors(target_dir / "metadata.safetensors", columns, pool)
        finally:
            catalog_future.result()
    records = {
        "catalog": {
            "file": "catalog.json",
            "nbytes": len(cached_catalog.catalog_bytes),
            "sha256": cached_catalog.catalog_sha256,
        },
        "metadata": metadata_record,
    }
    content = orjson.dumps(metadata | {"files": files, **records}, option=orjson.OPT_SORT_KEYS)
    temporary = target_dir / "manifest.json.pending"
    _write_exclusive(temporary, content)
    os.link(temporary, target_dir / "manifest.json")
    temporary.unlink()
    return metadata | {
        "manifest_path": str((target_dir / "manifest.json").resolve()),
        "manifest_sha256": sha256(content),
    }


_CATALOG_FIELDS = ("name", "dtype", "shape", "nbytes", "encoding", "byte_order", "format", "checkpoint_dtype")
_FRAME_FIELDS = ("encoded_offset", "encoded_bytes", "decoded_offset", "decoded_bytes")


def is_raw_encoding(encoding):
    if encoding == "xor_raw_bytes":
        return True
    elif encoding == "xor_bytes":
        return False
    else:
        raise ValueError(f"unsupported GPU-delta tensor encoding: {encoding}")


def catalog_entry(metadata):
    """The static catalog fields of one tensor's metadata, as the writer seals them and receivers compare them."""
    return {key: metadata[key] for key in _CATALOG_FIELDS if key in metadata}


def _concat_i8_chunks(chunks: list[np.ndarray], scalars: list[int]) -> np.ndarray:
    if scalars:
        chunks.append(np.asarray(scalars, dtype="<i8"))
        scalars.clear()
    if not chunks:
        return np.empty(0, dtype="<i8")
    if len(chunks) == 1:
        arr = chunks[0]
        return (
            arr
            if (arr.dtype == np.dtype("<i8") and arr.flags.c_contiguous)
            else np.ascontiguousarray(arr, dtype="<i8")
        )
    return np.concatenate(chunks).astype("<i8", copy=False)


def _append_frame_records(records, chunks, scalars) -> int:
    """Append either a columnar ``FrameTable`` or a sequence of frame dicts into chunk/scalar accumulators."""
    enc_off_c, enc_len_c, dec_off_c, dec_len_c = chunks
    enc_off_s, enc_len_s, dec_off_s, dec_len_s = scalars
    if isinstance(records, FrameTable):
        if enc_off_s:
            enc_off_c.append(np.asarray(enc_off_s, dtype="<i8"))
            enc_len_c.append(np.asarray(enc_len_s, dtype="<i8"))
            dec_off_c.append(np.asarray(dec_off_s, dtype="<i8"))
            dec_len_c.append(np.asarray(dec_len_s, dtype="<i8"))
            enc_off_s.clear()
            enc_len_s.clear()
            dec_off_s.clear()
            dec_len_s.clear()
        enc_off_c.append(records.encoded_offset)
        enc_len_c.append(records.encoded_bytes)
        dec_off_c.append(records.decoded_offset)
        dec_len_c.append(records.decoded_bytes)
        return len(records)
    for frame in records:
        enc_off_s.append(frame["encoded_offset"])
        enc_len_s.append(frame["encoded_bytes"])
        dec_off_s.append(frame["decoded_offset"])
        dec_len_s.append(frame["decoded_bytes"])
    return len(records)


def _owner_columns(entries, filename):
    """Build the numeric columns in catalog order while the owner's frame records are local."""
    t_changed = []
    t_file = []
    t_offset = []
    t_nbytes = []
    t_inner = []
    t_frame_end = []
    t_outer_end = []
    t_gap_end = []
    f_chunks = ([], [], [], [])
    f_scalars = ([], [], [], [])
    o_chunks = ([], [], [], [])
    o_scalars = ([], [], [], [])
    g_off = []
    g_len = []
    f_total = 0
    o_total = 0
    for entry in entries:
        raw = is_raw_encoding(entry["encoding"])
        payload = entry.get("raw" if raw else "outer")
        t_changed.append(entry["changed_bytes"])
        if payload:
            if payload["file"] != filename:
                raise KeyError(payload["file"])
            t_file.append(0)
            t_offset.append(payload["encoded_offset"])
            t_nbytes.append(payload["encoded_bytes"])
            t_inner.append(0 if raw else payload["decoded_bytes"])
        else:
            t_file.append(-1)
            t_offset.append(0)
            t_nbytes.append(0)
            t_inner.append(0)
        frames = entry["frames"]
        if frames:
            f_total += _append_frame_records(frames, f_chunks, f_scalars)
        if payload and not raw:
            outer_frames = payload.get("frames")
            if outer_frames:
                o_total += _append_frame_records(outer_frames, o_chunks, o_scalars)
        t_frame_end.append(f_total)
        t_outer_end.append(o_total)
        if not raw:
            nbytes = entry["nbytes"]
            if isinstance(frames, FrameTable):
                k = len(frames)
                if k == 0:
                    if nbytes > 0:
                        g_off.append(0)
                        g_len.append(nbytes)
                elif k == 1:
                    d0 = int(frames.decoded_offset[0])
                    dl = int(frames.decoded_bytes[0])
                    if d0 > 0:
                        g_off.append(0)
                        g_len.append(d0)
                    if d0 + dl < nbytes:
                        g_off.append(d0 + dl)
                        g_len.append(nbytes - d0 - dl)
                else:
                    dec_len = frames.decoded_bytes
                    # Non-overlapping sorted frames in [0, nbytes] have zero gaps iff their lengths sum to nbytes.
                    if int(dec_len.sum()) < nbytes:
                        dec_off = frames.decoded_offset
                        first_off = int(dec_off[0])
                        if first_off > 0:
                            g_off.append(0)
                            g_len.append(first_off)
                        ends = dec_off + dec_len
                        gap_idx = np.flatnonzero(ends[:-1] < dec_off[1:])
                        if gap_idx.size:
                            for gi in gap_idx.tolist():
                                s = int(ends[gi])
                                g_off.append(s)
                                g_len.append(int(dec_off[gi + 1]) - s)
                        last_end = int(ends[-1])
                        if last_end < nbytes:
                            g_off.append(last_end)
                            g_len.append(nbytes - last_end)
            else:
                cursor = 0
                for frame in frames:
                    dec_off = frame["decoded_offset"]
                    if cursor < dec_off:
                        g_off.append(cursor)
                        g_len.append(dec_off - cursor)
                    cursor = dec_off + frame["decoded_bytes"]
                if cursor < nbytes:
                    g_off.append(cursor)
                    g_len.append(nbytes - cursor)
        t_gap_end.append(len(g_off))
    return {
        "tensors.changed_bytes": np.asarray(t_changed, dtype="<i8"),
        "tensors.payload_file": np.asarray(t_file, dtype="<i8"),
        "tensors.payload_offset": np.asarray(t_offset, dtype="<i8"),
        "tensors.payload_nbytes": np.asarray(t_nbytes, dtype="<i8"),
        "tensors.inner_nbytes": np.asarray(t_inner, dtype="<i8"),
        "tensors.frame_end": np.asarray(t_frame_end, dtype="<i8"),
        "tensors.outer_end": np.asarray(t_outer_end, dtype="<i8"),
        "tensors.gap_end": np.asarray(t_gap_end, dtype="<i8"),
        "frames.encoded_offset": _concat_i8_chunks(f_chunks[0], f_scalars[0]),
        "frames.encoded_bytes": _concat_i8_chunks(f_chunks[1], f_scalars[1]),
        "frames.decoded_offset": _concat_i8_chunks(f_chunks[2], f_scalars[2]),
        "frames.decoded_bytes": _concat_i8_chunks(f_chunks[3], f_scalars[3]),
        "outer_frames.encoded_offset": _concat_i8_chunks(o_chunks[0], o_scalars[0]),
        "outer_frames.encoded_bytes": _concat_i8_chunks(o_chunks[1], o_scalars[1]),
        "outer_frames.decoded_offset": _concat_i8_chunks(o_chunks[2], o_scalars[2]),
        "outer_frames.decoded_bytes": _concat_i8_chunks(o_chunks[3], o_scalars[3]),
        "gaps.offset": np.asarray(g_off, dtype="<i8"),
        "gaps.nbytes": np.asarray(g_len, dtype="<i8"),
    }


_UNSET_OWNER_RUNS = object()


def _merge_columns(shards, file_ids, order, owner_runs=_UNSET_OWNER_RUNS):
    """Interleave owner rows in global name order and keep each tensor's variable-length runs together."""
    owners = [shard["columns"] for shard in shards]
    shard_counts = tuple(len(owner["tensors.changed_bytes"]) for owner in owners)
    total_rows = sum(shard_counts)
    if total_rows != len(order):
        raise ValueError(f"Merged shard row count {total_rows} differs from merge order length {len(order)}")
    if owner_runs is _UNSET_OWNER_RUNS:
        owner_runs = _compute_owner_runs(shard_counts, order) if total_rows else ()
    owner_fids = [file_ids[shard["files"][0]["name"]] for shard in shards]
    merged = {}
    if owner_runs is not None:
        for key in ("changed_bytes", "payload_offset", "payload_nbytes", "inner_nbytes"):
            column = "tensors." + key
            out = np.empty(total_rows, dtype="<i8")
            for o_idx, ls0, d0, rl in owner_runs:
                out[d0 : d0 + rl] = owners[o_idx][column][ls0 : ls0 + rl]
            merged[column] = out
        pfile = np.empty(total_rows, dtype="<i8")
        for o_idx, ls0, d0, rl in owner_runs:
            src = owners[o_idx]["tensors.payload_file"][ls0 : ls0 + rl]
            pfile[d0 : d0 + rl] = np.where(src >= 0, owner_fids[o_idx], -1)
        merged["tensors.payload_file"] = pfile
        for end, group, fields in (
            ("tensors.frame_end", "frames.", _FRAME_FIELDS),
            ("tensors.outer_end", "outer_frames.", _FRAME_FIELDS),
            ("tensors.gap_end", "gaps.", ("offset", "nbytes")),
        ):
            owner_ends = [owner[end] for owner in owners]
            total_items = sum(int(e[-1]) if len(e) else 0 for e in owner_ends)
            if total_items == 0:
                merged[end] = np.zeros(total_rows, dtype="<i8")
                for key in fields:
                    merged[group + key] = np.empty(0, dtype="<i8")
                continue
            owner_counts = [np.diff(e, prepend=0) for e in owner_ends]
            ordered_counts = np.empty(total_rows, dtype="<i8")
            item_runs = []
            dst_pos = 0
            for o_idx, ls0, d0, rl in owner_runs:
                ordered_counts[d0 : d0 + rl] = owner_counts[o_idx][ls0 : ls0 + rl]
                f0 = int(owner_ends[o_idx][ls0 - 1]) if ls0 > 0 else 0
                f1 = int(owner_ends[o_idx][ls0 + rl - 1])
                fl = f1 - f0
                if fl:
                    item_runs.append((o_idx, f0, dst_pos, fl))
                    dst_pos += fl
            merged[end] = np.cumsum(ordered_counts)
            for key in fields:
                column = group + key
                out = np.empty(total_items, dtype="<i8")
                for o_idx, f0, d0, fl in item_runs:
                    out[d0 : d0 + fl] = owners[o_idx][column][f0 : f0 + fl]
                merged[column] = out
        return merged

    for key in ("changed_bytes", "payload_offset", "payload_nbytes", "inner_nbytes"):
        column = "tensors." + key
        merged[column] = np.concatenate([owner[column] for owner in owners])[order]
    # An owner writes one payload file. Only occupied rows take its global index.
    merged["tensors.payload_file"] = np.concatenate(
        [
            np.where(shard["columns"]["tensors.payload_file"] >= 0, file_ids[shard["files"][0]["name"]], -1)
            for shard in shards
        ]
    )[order]
    for end, group, fields in (
        ("tensors.frame_end", "frames.", _FRAME_FIELDS),
        ("tensors.outer_end", "outer_frames.", _FRAME_FIELDS),
        ("tensors.gap_end", "gaps.", ("offset", "nbytes")),
    ):
        counts = np.concatenate([np.diff(owner[end], prepend=0) for owner in owners])
        total_items = int(counts.sum())
        if total_items == 0:
            merged[end] = np.zeros(total_rows, dtype="<i8")
            for key in fields:
                merged[group + key] = np.empty(0, dtype="<i8")
            continue
        starts = np.cumsum(counts) - counts
        counts = counts[order]
        ends = merged[end] = np.cumsum(counts)
        # Each output run is a contiguous slice from the concatenated owner rows.
        source_offsets = starts[order] - (ends - counts)
        indices = np.arange(total_items) + np.repeat(source_offsets, counts)
        for key in fields:
            column = group + key
            merged[column] = np.concatenate([owner[column] for owner in owners])[indices]
    return merged


def _write_metadata_safetensors(path: Path, columns: Mapping[str, np.ndarray], pool: ThreadPoolExecutor) -> dict:
    """Stream `<i8` safetensors directly from column arrays while computing SHA-256 in parallel."""
    keys = sorted(columns)
    arrays = [np.ascontiguousarray(columns[key], dtype="<i8") for key in keys]
    header = {}
    offset = 0
    for key, arr in zip(keys, arrays, strict=True):
        end = offset + arr.nbytes
        header[key] = {"dtype": "I64", "shape": list(arr.shape), "data_offsets": [offset, end]}
        offset = end
    header_bytes = orjson.dumps(header, option=orjson.OPT_SORT_KEYS)
    pad = (-len(header_bytes)) & 7
    if pad:
        header_bytes += b" " * pad
    prefix = struct.pack("<Q", len(header_bytes)) + header_bytes
    views = [prefix] + [memoryview(arr).cast("B") for arr in arrays if arr.nbytes]
    total_bytes = len(prefix) + offset

    def _hash_views():
        digest = hashlib.sha256()
        for view in views:
            digest.update(view)
        return digest.hexdigest()

    hash_future = pool.submit(_hash_views)
    try:
        with path.open("xb") as output:
            for view in views:
                output.write(view)
            output.flush()
            os.fsync(output.fileno())
    finally:
        meta_sha256 = hash_future.result()
    return {"file": path.name, "nbytes": total_bytes, "sha256": meta_sha256}


def read_publication_metadata(path):
    """Expand named columns for benchmark/oracle inspection, not receiver preparation."""
    path = Path(path)
    manifest = orjson.loads(path.read_bytes())
    values = {}
    for kind in ("catalog", "metadata"):
        record = manifest[kind]
        source = (path.parent / record["file"]).resolve(strict=True)
        if source.parent != path.parent.resolve() or source.stat().st_size != record["nbytes"]:
            raise ValueError("GPU-delta metadata path or size differs")
        raw = source.read_bytes()
        if sha256(raw) != record["sha256"]:
            raise ValueError("GPU-delta metadata SHA256 differs")
        values[kind] = orjson.loads(raw) if kind == "catalog" else load_columns(raw)
    columns = values["metadata"]
    entries = values["catalog"]["tensors"]
    starts = {key: np.r_[0, columns["tensors." + key][:-1]] for key in ("frame_end", "outer_end")}

    def frames(group, end, i):
        return [
            {field: int(columns[group + "." + field][j]) for field in _FRAME_FIELDS}
            for j in range(int(starts[end][i]), int(columns["tensors." + end][i]))
        ]

    for i, entry in enumerate(entries):
        entry["changed_bytes"] = int(columns["tensors.changed_bytes"][i])
        entry["frames"] = frames("frames", "frame_end", i)
        file_id = int(columns["tensors.payload_file"][i])
        if file_id >= 0:
            payload = {
                "file": manifest["files"][file_id]["name"],
                "encoded_offset": int(columns["tensors.payload_offset"][i]),
                "encoded_bytes": int(columns["tensors.payload_nbytes"][i]),
            }
            if is_raw_encoding(entry["encoding"]):
                entry["raw"] = payload
            else:
                entry["outer"] = payload | {
                    "decoded_bytes": int(columns["tensors.inner_nbytes"][i]),
                    "frames": frames("outer_frames", "outer_end", i),
                }
    return {key: value for key, value in manifest.items() if key not in {"catalog", "metadata"}} | {"tensors": entries}


def write_checkpoint_ready(directory, descriptor):
    """Publish completion after the payload and any paired checkpoint are sealed."""
    path = Path(directory) / "READY.json"
    _write_exclusive(path, canonical_json(descriptor))
