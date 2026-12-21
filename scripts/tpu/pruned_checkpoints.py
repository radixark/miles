"""The CI launchers and single-device diagnostics share immutable Hugging Face snapshots."""

import json
from pathlib import Path

CHECKPOINTS = json.loads(Path(__file__).with_suffix(".json").read_text())


def checkpoint(name: str) -> tuple[str, str]:
    entry = CHECKPOINTS[name]
    experts_suffix = f"-{entry['experts']}experts" if "experts" in entry else ""
    return f"pb09204048/{name}-{len(entry['layers'])}layer{experts_suffix}-TPU", entry["revision"]
