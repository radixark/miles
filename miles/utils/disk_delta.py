from __future__ import annotations

import glob
import json
import os
import struct
import zlib
from typing import NamedTuple

import numpy as np

# The delta phases (diff, zstd, checksum) are memory-bandwidth bound and release the GIL,
# so a thread pool over tensors recovers the bandwidth one thread leaves idle.
NUM_WORKERS = min(32, (os.cpu_count() or 8))

# Trainer-side (publish) helpers for disk-level delta weight sync. The receive side —
# materializing the host-local checkpoint and applying published deltas in place — lives in
# the engine behind its /pull_weights endpoint (sglang.srt.weight_sync.local_checkpoint), so it
# runs on every host of a multi-node engine while miles only talks to one endpoint.


def overwrite_encode(new: np.ndarray, changed_mask: np.ndarray) -> np.ndarray:
    """The 'overwrite' delta: changed-position count (u4), positions (u4 each), then new values.
    Idempotent to apply, unlike xor (an involution); the trainer picks the encoding per the docs."""
    pos = np.flatnonzero(changed_mask).astype("<u4")
    return np.concatenate([np.array([pos.size], "<u4").view(np.uint8), pos.view(np.uint8), new[changed_mask]])


class _Adler32:
    """adler32 behind the incremental .update / .hexdigest interface the hash objects expose."""

    def __init__(self):
        self._value = 1

    def update(self, data) -> None:
        self._value = zlib.adler32(data, self._value)

    def hexdigest(self) -> str:
        return f"{self._value:08x}"


def _new_hasher(algorithm: str):
    if algorithm == "xxh3-128":
        import xxhash

        return xxhash.xxh3_128()
    if algorithm == "blake3":
        import blake3

        return blake3.blake3()
    if algorithm == "adler32":
        return _Adler32()
    raise KeyError(f"unknown checksum algorithm {algorithm!r}")


def checksum(algorithm: str, buf) -> str:
    hasher = _new_hasher(algorithm)
    hasher.update(buf)
    return hasher.hexdigest()


class _TensorLocation(NamedTuple):
    path: str
    offset: int
    nbytes: int
    dtype: str
    shape: tuple[int, ...]


class CheckpointIndex:
    """Index of tensor byte ranges and declared layouts across a safetensors checkpoint."""

    def __init__(self, ckpt_dir: str) -> None:
        self._locations: dict[str, _TensorLocation] = {}
        for path in glob.glob(os.path.join(ckpt_dir, "*.safetensors")):
            with open(path, "rb") as f:
                (header_len,) = struct.unpack("<Q", f.read(8))
                header = json.loads(f.read(header_len))
            for name, info in header.items():
                if name == "__metadata__":
                    continue
                begin, end = info["data_offsets"]
                self._locations[name] = _TensorLocation(
                    path=path,
                    offset=8 + header_len + begin,
                    nbytes=end - begin,
                    dtype=info["dtype"],
                    shape=tuple(info["shape"]),
                )

    def __contains__(self, name: str) -> bool:
        return name in self._locations

    def validate(self, name: str, *, dtype: str, shape: tuple[int, ...], nbytes: int) -> None:
        loc = self._locations.get(name)
        if loc is None:
            raise ValueError(f"Trainer emitted {name!r}, but it is absent from the canonical checkpoint")
        if shape != loc.shape:
            raise ValueError(f"Checkpoint tensor {name!r} has shape={loc.shape}; trainer emitted shape={shape}")
        if dtype != loc.dtype:
            raise ValueError(
                f"Checkpoint tensor {name!r} has dtype={loc.dtype}; trainer emitted dtype={dtype}. "
                "Convert tensors to the checkpoint dtype in the weight iterator before disk-delta encoding."
            )
        if nbytes != loc.nbytes:
            raise ValueError(
                f"Checkpoint tensor {name!r} has {loc.nbytes} bytes; its declared layout requires {nbytes}"
            )

    def read(self, name: str) -> np.ndarray:
        loc = self._locations[name]
        with open(loc.path, "rb") as f:
            f.seek(loc.offset)
            data = f.read(loc.nbytes)
        if len(data) != loc.nbytes:
            raise ValueError(f"Checkpoint tensor {name!r} requires {loc.nbytes} bytes; read {len(data)}")
        return np.frombuffer(data, dtype=np.uint8)
