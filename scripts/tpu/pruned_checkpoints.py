"""Pinned Hugging Face snapshots for reduced TPU models."""

import json
from pathlib import Path

CHECKPOINTS = json.loads(Path(__file__).with_suffix(".json").read_text())


def checkpoint(name: str) -> tuple[str, str]:
    entry = CHECKPOINTS[name]
    experts_suffix = f"-{entry['experts']}experts" if "experts" in entry else ""
    dtype_suffix = "-BF16" if entry.get("bf16") else ""
    return f"pb09204048/{name}-{len(entry['layers'])}layer{experts_suffix}{dtype_suffix}-TPU", entry["revision"]
