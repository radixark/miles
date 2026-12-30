"""
Fixtures to test rollout-function
"""

import json
from argparse import Namespace
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import pytest
import requests

from miles.rollout.data_source import DataSource
from miles.rollout.session.config import compute_session_server_config
from miles.rollout.session.server import SessionServer
from miles.rollout.session.types import SessionServerInstance
from miles.router.config import compute_miles_router_config
from miles.router.router import MilesRouter
from miles.utils.args.component_rollout import InferenceRuntimeMutState
from miles.utils.arguments import parse_args
from miles.utils.async_utils import run
from miles.utils.function_registry import load_function
from miles.utils.http_utils import close_rollout_clients, find_available_port, init_http_client
from miles.utils.misc import SingletonMeta
from miles.utils.test_utils.mock_sglang_server import MockSGLangServer, with_mock_server
from miles.utils.test_utils.uvicorn_thread_server import UvicornThreadServer


@dataclass(frozen=True)
class RolloutEnvConfig:
    extra_argv: list[str] | None = None
    data_rows: list[dict] | None = None
    latency: float = 0.0
    # name -> (rows, extra dataset fields); when set, rollout reads --rollout-data-yaml-config instead of --prompt-data
    mixed_datasets: dict[str, tuple[list[dict], dict]] | None = None


@dataclass(frozen=True)
class RolloutEnv:
    args: Namespace
    data_source: DataSource
    mock_server: MockSGLangServer


def _build_args(
    *, data_path: str, router_port: int, extra_argv: list[str] | None = None, data_argv: list[str] | None = None
) -> Namespace:
    argv = [
        "pytest",
        "--train-backend",
        "fsdp",
        "--ci-test",
        "--no-enable-sample-ownership-checker",
        "--rollout-batch-size",
        "1",
        "--n-samples-per-prompt",
        "1",
        "--num-rollout",
        "1",
        "--rollout-num-gpus",
        "1",
        "--rollout-num-gpus-per-engine",
        "1",
        "--hf-checkpoint",
        "Qwen/Qwen3-0.6B",
        *(data_argv or ["--prompt-data", data_path]),
        "--input-key",
        "input",
        "--label-key",
        "label",
        "--rm-type",
        "math",
        "--eval-prompt-data",
        "toy",
        data_path,
        "--use-miles-router",
        "--sglang-router-ip",
        "127.0.0.1",
        "--sglang-router-port",
        str(router_port),
        "--rollout-max-response-len",
        "16",
    ] + (extra_argv or [])
    with patch("sys.argv", argv):
        args = parse_args()
    args.inference_runtime_mut_state.set_(InferenceRuntimeMutState(engine_count=1, gpu_count=1))
    init_http_client(args)
    return args


@contextmanager
def _with_miles_router(args: Namespace) -> Iterator[UvicornThreadServer]:
    config = compute_miles_router_config(args, host=args.sglang_router_ip, port=args.sglang_router_port)
    router = MilesRouter(config, verbose=False)
    server = UvicornThreadServer(router.app, host=config.host, port=config.port)
    try:
        server.start()
        yield server
    finally:
        server.stop()


def _write_jsonl(path: str, rows: list[dict]) -> None:
    Path(path).write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def _write_mixed_datasets(tmp_path: Path, mixed_datasets: dict[str, tuple[list[dict], dict]]) -> list[str]:
    datasets = {}
    for name, (rows, fields) in mixed_datasets.items():
        path = str(tmp_path / f"{name}.jsonl")
        _write_jsonl(path, rows)
        datasets[name] = {"path": path, **fields}
    config_path = tmp_path / "mix.json"
    config_path.write_text(json.dumps({"datasets": datasets}))
    return ["--rollout-data-yaml-config", str(config_path)]


DEFAULT_DATA_ROWS = [{"input": "What is 1+7?", "label": "8"}]


@contextmanager
def _with_session_server(args: Namespace, backend_url: str) -> Iterator[UvicornThreadServer]:
    """Start a SessionServer for agentic variants that need TITO session tracking."""
    port = find_available_port(31000)
    config = compute_session_server_config(
        args,
        host="127.0.0.1",
        port=port,
        instance_id=None,
        backend_url=backend_url,
    )
    session_server = SessionServer(config)
    server = UvicornThreadServer(session_server.app, host="127.0.0.1", port=port)
    try:
        server.start()
        args.session_server_instances = [SessionServerInstance(addr=f"127.0.0.1:{port}")]
        yield server
    finally:
        server.stop()


def _needs_session_server(extra_argv: list[str] | None) -> bool:
    return extra_argv is not None and "--custom-agent-function-path" in extra_argv


@pytest.fixture
def rollout_env(tmp_path, request) -> RolloutEnv:
    config = request.param
    assert isinstance(config, RolloutEnvConfig)

    data_rows = config.data_rows or DEFAULT_DATA_ROWS

    data_path = str(tmp_path / "data.jsonl")
    _write_jsonl(data_path, data_rows)
    data_argv = _write_mixed_datasets(tmp_path, config.mixed_datasets) if config.mixed_datasets else None

    SingletonMeta.clear_all_instances()

    with with_mock_server(latency=config.latency) as mock_server:
        router_port = find_available_port(20000)
        args = _build_args(
            data_path=data_path, router_port=router_port, extra_argv=config.extra_argv, data_argv=data_argv
        )
        with _with_miles_router(args) as router_server:
            r = requests.post(
                f"{router_server.url}/add_worker",
                params={"url": mock_server.url},
                timeout=5.0,
            )
            r.raise_for_status()

            session = (
                _with_session_server(args, router_server.url)
                if _needs_session_server(config.extra_argv)
                else nullcontext()
            )
            with session:
                data_source = load_function(args.data_source_path)(args)
                try:
                    yield RolloutEnv(args=args, data_source=data_source, mock_server=mock_server)
                finally:
                    run(close_rollout_clients())

    SingletonMeta.clear_all_instances()
