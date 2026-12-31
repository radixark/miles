import asyncio
from collections.abc import Callable, Coroutine
from typing import Any

import pytest


@pytest.fixture(params=["asyncio", "uvloop"])
def run(request) -> Callable[[Coroutine[Any, Any, Any]], Any]:
    """``asyncio.run`` on asyncio's loop and, where uvloop is installed, on uvloop's, which the rollout loop runs on
    under Ray and which starts subprocesses and closes transports differently."""
    loop_factory = pytest.importorskip("uvloop").new_event_loop if request.param == "uvloop" else None

    def run(coro: Coroutine[Any, Any, Any]) -> Any:
        with asyncio.Runner(loop_factory=loop_factory) as runner:
            return runner.run(coro)

    return run
