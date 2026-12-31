import functools
import glob
import json
import os
from collections.abc import Collection

import torch
from safetensors import safe_open

from miles.platforms import current_platform

_TOWERS = ("visual", "audio", "vision", "aligner")
# DeepSeek-V4.1 keeps its image span delimiters at the top level, outside any tower module.
_TOWER_TENSORS = ("image_start", "image_end", "image_newline")


def is_image_routing_bias_key(name: str) -> bool:
    """DeepSeek-V4.1's per-layer image routing bias: frozen like a tower, loaded directly by the mm provider."""
    parts = name.split(".")
    return len(parts) == 5 and parts[0] == "layers" and parts[1].isdigit() and parts[2:] == ["ffn", "gate", "bias_vl"]


def is_tower_key(name: str) -> bool:
    return (
        name in _TOWER_TENSORS
        or is_image_routing_bias_key(name)
        or any(part in _TOWERS for part in name.split(".")[:-1])
    )


def checkpoint_weight_map(hf_checkpoint: str) -> dict[str, str]:
    """Map every tensor name to its safetensors shard filename, from the index or from every shard header."""
    index_path = os.path.join(hf_checkpoint, "model.safetensors.index.json")
    if os.path.isfile(index_path):
        with open(index_path) as f:
            return dict(json.load(f)["weight_map"])
    weight_map: dict[str, str] = {}
    for path in sorted(glob.glob(os.path.join(hf_checkpoint, "*.safetensors"))):
        shard = os.path.basename(path)
        with safe_open(path, framework="pt", device="cpu") as f:
            for key in f.keys():
                if key in weight_map:
                    raise ValueError(f"Duplicate tensor {key} in {weight_map[key]} and {shard}")
                weight_map[key] = shard
    return weight_map


def checkpoint_weight_names(hf_checkpoint: str) -> list[str]:
    """Checkpoint tensor names, from the index when it exists, else from every safetensors header in the directory."""
    return list(checkpoint_weight_map(hf_checkpoint))


@functools.cache
def _tower_keys_by_shard(hf_checkpoint: str) -> tuple[tuple[str, tuple[str, ...]], ...]:
    by_shard: dict[str, list[str]] = {}
    for key, shard in checkpoint_weight_map(hf_checkpoint).items():
        if is_tower_key(key):
            by_shard.setdefault(shard, []).append(key)
    return tuple((shard, tuple(sorted(keys))) for shard, keys in sorted(by_shard.items()))


def has_checkpoint_towers(hf_checkpoint: str) -> bool:
    return bool(_tower_keys_by_shard(hf_checkpoint))


def checkpoint_tower_names(hf_checkpoint: str, *, skip: Collection[str] = ()) -> frozenset[str]:
    return frozenset(name for _, keys in _tower_keys_by_shard(hf_checkpoint) for name in keys if name not in skip)


@functools.cache
def load_checkpoint_towers(hf_checkpoint: str) -> tuple[tuple[str, torch.Tensor], ...]:
    towers = []
    for shard, keys in _tower_keys_by_shard(hf_checkpoint):
        with safe_open(os.path.join(hf_checkpoint, shard), framework="pt", device="cpu") as f:
            towers.extend((key, f.get_tensor(key)) for key in keys)
    return tuple(towers)


def iter_checkpoint_tower_units(hf_checkpoint: str, *, materialize: bool, skip: Collection[str] = ()):
    if not materialize:
        return
    for name, tensor in load_checkpoint_towers(hf_checkpoint):
        if name not in skip:
            yield [(name, tensor.to(current_platform.current_device()))]
