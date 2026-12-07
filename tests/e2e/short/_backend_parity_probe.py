"""Records what reached a process the backend started, for `_backend_parity.py`.

A command runs this file as a script; every trainer rank loads `record_trainer` as its
`--custom-megatron-init-path`. Either way it writes one JSON record that the driver checks: the
probe variable the caller passed, the Miles tree the process imports, and the GPUs it sees. It
imports only the stdlib at module level, so loading it costs a trainer nothing.
"""

import argparse
import json
import os
from pathlib import Path

PROBE_ENV_VAR = "MILES_BACKEND_PARITY_PROBE"
RECORD_DIR_ENV_VAR = "MILES_BACKEND_PARITY_RECORD_DIR"


def record_trainer(args) -> None:
    import torch.distributed as dist

    # a KeyError here means the launcher's env never reached the trainer
    record_dir = Path(os.environ[RECORD_DIR_ENV_VAR])
    _write(record_dir / f"trainer-rank{dist.get_rank()}.json")


def _write(path: Path) -> None:
    import torch

    import miles

    record = {
        "probe": os.environ.get(PROBE_ENV_VAR),
        "miles_root": str(Path(miles.__file__).resolve().parents[1]),
        "visible_gpus": torch.cuda.device_count(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    _write(Path(parser.parse_args().out))
