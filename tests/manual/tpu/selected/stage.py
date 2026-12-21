"""Download a complete pinned subset before starting an offline TPU diagnostic."""

import json
import os
import sys
from pathlib import Path

from huggingface_hub import snapshot_download
from scripts.tpu.pruned_checkpoints import CHECKPOINTS, checkpoint


def snapshot(name: str, *, local_files_only: bool) -> Path:
    repo, revision = checkpoint(name)
    path = Path(
        snapshot_download(
            repo, revision=revision, cache_dir=os.getenv("TPU_MODEL_DIR"), local_files_only=local_files_only
        )
    )
    config = json.loads((path / "config.json").read_text())
    text = config.get("text_config", config)
    expected_layers = CHECKPOINTS[name]["layers"]
    actual_layers = config.get("miles_source_layer_ids", list(range(text["num_hidden_layers"])))
    if actual_layers != expected_layers:
        raise ValueError(f"Unexpected source decoder layers for {repo} at {revision}")
    expected_experts = CHECKPOINTS[name].get("experts")
    if expected_experts is not None and text.get("num_experts", text.get("n_routed_experts")) != expected_experts:
        raise ValueError(f"Unexpected expert count for {repo} at {revision}")
    index = json.loads((path / "model.safetensors.index.json").read_text())
    for filename in set(index["weight_map"].values()):
        if not (path / filename).is_file():
            raise FileNotFoundError(path / filename)
    return path


if __name__ == "__main__":
    for model in sys.argv[1:]:
        print(snapshot(model, local_files_only=False))
