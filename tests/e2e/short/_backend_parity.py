"""One body for `test_backend_parity.py` (Ray) and `test_backend_parity_k8s.py` (Kubernetes).

The backend comes from the environment, as for any launcher. Each channel
`.claude/rules/cluster-backend-parity.md` allows is driven through it, and a probe the work runs
reports what arrived: the command's `command_env_vars`, the Miles tree on the import path, the GPUs
asked for, a file on the shared directories, captured output, and the multi-node placeholders. Then a real
launcher runs unchanged from its CLI, and every trainer rank and every SGLang engine reports the env
and the import path the launch passed. The rollout executor checks the identity of each session server.
"""

import json
import shlex
from pathlib import Path

from tests.e2e.short._backend_parity_probe import IMPORT_PROBE_MODULE, PROBE_ENV_VAR, RECORD_DIR_ENV_VAR

from miles.utils.external_utils import command_utils as U

_PROBE = f"{U.repo_base_dir}/tests/e2e/short/_backend_parity_probe.py"
_LAUNCHER = f"{U.repo_base_dir}/scripts/run_qwen3_4b.py"
_TRAINER_HOOK = "tests.e2e.short._backend_parity_probe.record_trainer"
_ROLLOUT_HOOK = "tests.e2e.short._backend_parity_probe.record_session_servers"
_SESSION_SERVER_COUNT = 2
_SITECUSTOMIZE = f"{U.repo_base_dir}/tests/e2e/short/_backend_parity_sitecustomize.py"


def run_ci(*, num_gpus: int, model_name: str) -> None:
    """`num_gpus` is what the calling file registers, and what each GPU call asks for."""
    config = U.default_config()
    backend = config.create_backend()
    record_dir = Path(config.output_dir) / config.run_id / "backend_parity"
    backend.exec_command_cpu(f"mkdir -p {record_dir}")

    _check_gpu_command(backend, record_dir, num_gpus=num_gpus)
    _check_captured_output(backend)
    _check_launcher(backend, record_dir, num_gpus=num_gpus, model_name=model_name)
    # a ray node exists only while a ray cluster runs, so this follows the launch that started one
    _check_multi_node_command(backend, record_dir)


def _check_gpu_command(backend, record_dir: Path, *, num_gpus: int) -> None:
    backend.exec_command_gpu(
        f"python3 {_PROBE} --out {record_dir}/gpu.json",
        num_gpus_per_node=num_gpus,
        command_env_vars={PROBE_ENV_VAR: "gpu"},
    )
    record = _read(record_dir / "gpu.json")
    assert record["probe"] == "gpu", record
    assert record["miles_root"] == str(U.repo_base_dir), record
    # ray shows the command every GPU of the node, kubernetes exactly the ones it asked for
    assert record["visible_gpus"] >= num_gpus, record


def _check_captured_output(backend) -> None:
    output = backend.exec_command_gpu(
        f"printenv {PROBE_ENV_VAR}", capture_output=True, command_env_vars={PROBE_ENV_VAR: "captured"}
    )
    assert output.strip().splitlines()[-1] == "captured", output


def _check_launcher(backend, record_dir: Path, *, num_gpus: int, model_name: str) -> None:
    env = {PROBE_ENV_VAR: "trainer", RECORD_DIR_ENV_VAR: str(record_dir)}
    # on the shared directories, so every trainer pod sees the tree at this path
    import_dir = record_dir / "import_path"
    import_probe = import_dir / f"{IMPORT_PROBE_MODULE}.py"
    # python imports a sitecustomize from its import path at startup, so every engine runs this one
    backend.exec_command_cpu(
        f"mkdir -p {import_dir} && touch {import_probe} && cp {_SITECUSTOMIZE} {import_dir}/sitecustomize.py"
    )
    extra_args = (
        f"--custom-megatron-init-path {_TRAINER_HOOK} "
        f"--use-session-server --session-server-workers {_SESSION_SERVER_COUNT} "
        f"--custom-rollout-log-function-path {_ROLLOUT_HOOK}"
    )
    backend.exec_command_cpu(
        f"python3 {_LAUNCHER} full-train "
        f"--model-name {model_name} --mode debug_one_sample "
        # a kubernetes driver has no GPU to detect the hardware from
        f"--hardware H200 --num-gpus-per-node {num_gpus} "
        f"--extra-env-vars {shlex.quote(json.dumps(env))} "
        f"--extra-python-paths {import_dir} "
        f"--extra-args {shlex.quote(extra_args)}"
    )
    servers = _read(record_dir / "session-servers.json")
    assert servers["reported"] == servers["expected"], servers
    assert len(set(servers["reported"])) == len(servers["reported"]) == _SESSION_SERVER_COUNT, servers
    print(f"Verified session server IDs via /health: {servers['reported']}")

    records = [_read(path) for path in sorted(record_dir.glob("trainer-rank*.json"))]
    assert records, f"no trainer rank wrote a record under {record_dir}"
    for record in records:
        assert record["probe"] == "trainer", record
        assert record["miles_root"] == str(U.repo_base_dir), record
        assert record["import_probe"] == str(import_probe), record

    engines = {record["engine"]: record for record in map(_read, record_dir.glob("engine-*.json"))}
    # an engine the env or the import path missed wrote no record
    assert len(engines) == records[0]["num_engines"], (sorted(engines), records[0]["num_engines"])
    for record in engines.values():
        assert record["probe"] == "trainer", record
        assert record["import_probe"] == str(import_probe), record


def _check_multi_node_command(backend, record_dir: Path) -> None:
    backend.exec_command_multi_node(
        f"{PROBE_ENV_VAR}={{{{node_rank}}}}/{{{{nnodes}}}} python3 {_PROBE} --out {record_dir}/node-{{{{node_rank}}}}.json",
        num_nodes=1,
        num_gpus_per_node=1,
    )
    record = _read(record_dir / "node-0.json")
    assert record["probe"] == "0/1", record
    assert record["miles_root"] == str(U.repo_base_dir), record


def _read(path: Path) -> dict:
    assert path.exists(), f"{path} is missing: the command did not write it where the driver reads"
    return json.loads(path.read_text())
