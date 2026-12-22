from __future__ import annotations

import logging
import os
import threading
from collections.abc import Callable
from typing import Any

import uvicorn

from miles.utils import observers
from miles.utils.misc import NodeProbeMixin
from miles.utils.test_utils.fault_injector.controller import FaultHookCommand, fault_hook_controller
from miles.utils.test_utils.fault_injector.models import FaultHookRecord
from miles.utils.workers.rpc.server.app import create_rpc_app
from miles.utils.workers.serving.utils import RPC_SERVER_TIMEOUT_KEEP_ALIVE_SECONDS, create_server_socket

logger = logging.getLogger(__name__)

_SERVER_THREAD_NAME = "miles-rpc-server"


class ServeActor(NodeProbeMixin):
    def __init__(self, *, build_worker: Callable[[], Any]) -> None:
        self._worker = build_worker()
        self._server_thread: threading.Thread | None = None

    def start_rpc_server(self, *, port: int) -> None:
        assert self._server_thread is None, "the rpc server of this actor is already running"

        app = create_rpc_app(self._worker)
        logger.info(f"ServeActor serves {type(self._worker).__name__} on port {port}")
        self._server_thread = threading.Thread(
            target=serve_until_stopped,
            kwargs=dict(app=app, port=port),
            name=_SERVER_THREAD_NAME,
            daemon=True,
        )
        self._server_thread.start()

    def control_fault_hook(self, command: FaultHookCommand) -> FaultHookRecord:
        return fault_hook_controller.apply(command)

    def report_process_end(self) -> None:
        observers.Observers().end_process()


def serve_until_stopped(*, app: Any, port: int) -> None:
    try:
        with create_server_socket(port=port) as server_socket:
            logger.info(f"The rpc server listens on {server_socket.getsockname()}")
            uvicorn.Server(uvicorn.Config(app, timeout_keep_alive=RPC_SERVER_TIMEOUT_KEEP_ALIVE_SECONDS)).run(
                sockets=[server_socket]
            )
        logger.error(f"The rpc server on port {port} stopped serving, so the process it lives in exits with it")
    except BaseException:
        logger.error(f"The rpc server on port {port} crashed, so the process it lives in exits with it", exc_info=True)

    os._exit(1)
