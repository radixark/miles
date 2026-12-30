from __future__ import annotations

import argparse
import json
import os
import socket
import sys
from collections.abc import Iterator, Sequence
from contextlib import contextmanager

from miles.utils.args.schema import validate_complete_config
from miles.utils.workers.argv_utils import ORCHESTRATOR_CONFIG_FLAG, orchestrator_config_values
from miles.utils.workers.serving.worker_config import OrchestratorWorkerConfig, ServeWorkerConfig

IPV4_WILDCARD_HOST = "0.0.0.0"
IPV6_WILDCARD_HOST = "::"
# Keep server idle closure well past GeneralHttpClientProvider's default 5s keepalive_expiry.
RPC_SERVER_TIMEOUT_KEEP_ALIVE_SECONDS = 60


def create_server_socket(*, port: int) -> socket.socket:
    if socket.has_dualstack_ipv6():
        return socket.create_server(
            (IPV6_WILDCARD_HOST, port),
            family=socket.AF_INET6,
            dualstack_ipv6=True,
        )
    return socket.create_server((IPV4_WILDCARD_HOST, port), family=socket.AF_INET)


@contextmanager
def override_argv(argv: list[str]) -> Iterator[None]:
    original_argv = sys.argv
    sys.argv = [original_argv[0], *argv]
    try:
        yield
    finally:
        sys.argv = original_argv


@contextmanager
def override_env(env: dict[str, str]) -> Iterator[None]:
    original = {name: os.environ.get(name) for name in env}
    os.environ.update(env)
    try:
        yield
    finally:
        for name, value in original.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


@contextmanager
def override_sys_path(leading: Sequence[str]) -> Iterator[None]:
    original = list(sys.path)
    sys.path[:0] = leading
    try:
        yield
    finally:
        sys.path[:] = original


def split_worker_argv(argv: list[str]) -> tuple[list[str], list[str]]:
    if "--" not in argv:
        return argv, []

    separator_index = argv.index("--")
    return argv[:separator_index], argv[separator_index + 1 :]


def parse_own_args(own_argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Serve one pool of a miles run")
    parser.add_argument("--config", required=True, help="Runtime config of this pool as serialized ServeWorkerConfig")
    return parser.parse_args(own_argv)


def parse_serve_worker_config(value: str) -> ServeWorkerConfig:
    return validate_complete_config(config_class=ServeWorkerConfig, payload=json.loads(value))


def parse_orchestrator_argv(argv: list[str]) -> OrchestratorWorkerConfig:
    values = orchestrator_config_values(argv)
    assert len(values) == 1, f"{ORCHESTRATOR_CONFIG_FLAG} must be given exactly once (got {len(values)})"
    return validate_complete_config(config_class=OrchestratorWorkerConfig, payload=json.loads(values[0]))
