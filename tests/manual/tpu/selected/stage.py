"""Download a complete pinned subset before starting an offline TPU diagnostic."""

import json
import os
import sys
from pathlib import Path

from huggingface_hub import snapshot_download
from safetensors import safe_open
from scripts.tpu.pruned_checkpoints import CHECKPOINTS, checkpoint

_SELECTED = json.loads(Path(__file__).with_name("checkpoints.json").read_text())


def weight_map(path: Path) -> dict[str, str]:
    index = path / "model.safetensors.index.json"
    if index.is_file():
        return json.loads(index.read_text())["weight_map"]
    with safe_open(path / "model.safetensors", framework="pt") as tensors:
        return {key: "model.safetensors" for key in tensors.keys()}


def snapshot(name: str, *, local_files_only: bool) -> Path:
    if name in CHECKPOINTS:
        entry = CHECKPOINTS[name]
        repo, revision = checkpoint(name)
    else:
        entry = _SELECTED[name]
        repo = f"pb09204048/{name}-{len(entry['layers'])}layer-TPU"
        revision = entry["revision"]
    path = Path(
        snapshot_download(
            repo, revision=revision, cache_dir=os.getenv("TPU_MODEL_DIR"), local_files_only=local_files_only
        )
    )
    config = json.loads((path / "config.json").read_text())
    text = config.get("text_config", config)
    expected_layers = entry["layers"]
    actual_layers = config.get("miles_source_layer_ids", list(range(text["num_hidden_layers"])))
    if actual_layers != expected_layers:
        raise ValueError(f"Unexpected source decoder layers for {repo} at {revision}")
    expected_experts = entry.get("experts")
    if expected_experts is not None and text.get("num_experts", text.get("n_routed_experts")) != expected_experts:
        raise ValueError(f"Unexpected expert count for {repo} at {revision}")
    for filename in set(weight_map(path).values()):
        if not (path / filename).is_file():
            raise FileNotFoundError(path / filename)
    return path


if __name__ == "__main__":
    for model in sys.argv[1:]:
        print(snapshot(model, local_files_only=False))
