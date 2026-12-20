"""Records what reached a process the backend started, for `_backend_parity.py`.

A command runs this file as a script; every trainer rank loads `record_trainer` as its
`--custom-megatron-init-path`; every SGLang engine calls `record_engine` from the `sitecustomize`
the launch puts on its import path. Each writes one JSON record that the driver checks: the probe
variable the caller passed, where it would import the import-path probe module from, and, outside
an engine, the Miles tree the process imports and the GPUs it sees. It imports only the stdlib at
module level, so loading it costs a trainer or an engine nothing.
"""

import argparse
import importlib.util
import json
import os
import socket
import sys
import urllib.request
from pathlib import Path

PROBE_ENV_VAR = "MILES_BACKEND_PARITY_PROBE"
RECORD_DIR_ENV_VAR = "MILES_BACKEND_PARITY_RECORD_DIR"
# a module only a directory the launch adds to the import path holds
IMPORT_PROBE_MODULE = "miles_backend_parity_import_probe"
# the module every engine of the launch runs as, on Ray and on Kubernetes alike
ENGINE_MODULE = "sglang.launch_server"


def record_trainer(args) -> None:
    import torch.distributed as dist

    # a KeyError here means the launcher's env never reached the trainer
    record_dir = Path(os.environ[RECORD_DIR_ENV_VAR])
    # the engine cells the run declares; each engine of this launch is one cell on one node
    cells = args.init_expected_num_cells
    record = {**_process_record(), "num_engines": sum(cells.values()) if isinstance(cells, dict) else cells}
    _write(record_dir / f"trainer-rank{dist.get_rank()}.json", record)


def record_session_servers(rollout_id, args, samples, rollout_extra_metrics, rollout_time) -> bool:
    """Query each server from the rollout executor while the deployment is still live."""
    instances = args.session_server_instances
    reported = []
    for instance in instances:
        with urllib.request.urlopen(f"{instance.url}/health", timeout=10) as response:
            reported.append(json.load(response)["session_server_instance_id"])
    _write(
        Path(os.environ[RECORD_DIR_ENV_VAR]) / "session-servers.json",
        {"expected": [instance.instance_id for instance in instances], "reported": reported},
    )
    return False  # Keep the default rollout logging.


def record_engine() -> None:
    # while site imports sitecustomize, sys.argv is ["-m", *args] and the module name precedes those args
    if sys.argv[0] != "-m" or sys.orig_argv[-len(sys.argv)] != ENGINE_MODULE:
        return
    # without the env no record is written, and the driver finds an engine missing
    if (record_dir := os.environ.get(RECORD_DIR_ENV_VAR)) is None:
        return
    host = socket.gethostname()
    record = {
        "probe": os.environ.get(PROBE_ENV_VAR),
        "import_probe": _import_probe_origin(),
        # a restarted engine keeps its port, so it counts once
        "engine": f"{host}:{sys.argv[sys.argv.index('--port') + 1]}",
    }
    _write(Path(record_dir) / f"engine-{host}-{os.getpid()}.json", record)


def _process_record() -> dict:
    import torch

    import miles

    return {
        "probe": os.environ.get(PROBE_ENV_VAR),
        "miles_root": str(Path(miles.__file__).resolve().parents[1]),
        "import_probe": _import_probe_origin(),
        "visible_gpus": torch.cuda.device_count(),
    }


def _import_probe_origin() -> str | None:
    spec = importlib.util.find_spec(IMPORT_PROBE_MODULE)
    return spec.origin if spec else None


def _write(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    _write(Path(parser.parse_args().out), _process_record())
