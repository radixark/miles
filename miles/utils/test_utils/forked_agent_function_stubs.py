"""Agent functions for the ``--custom-agent-function-mode forkserver`` tests.

Module-level so that the forkserver imports them the way it imports a real agent.
"""

import asyncio
import os
import sys

# the process that imported this module: a forkserver's forks inherit it from the forkserver
_IMPORTED_BY = os.getpid()


async def report_import(**kwargs) -> dict:
    return {"pid": os.getpid(), "ppid": os.getppid(), "imported_by": _IMPORTED_BY}


async def report_preloaded(*, preload: list[str], names: tuple[str, ...] = (), sleep_s: float = 0, **kwargs) -> dict:
    await asyncio.sleep(sleep_s)
    return {"ppid": os.getppid(), "loaded": {name: name in sys.modules for name in names}}


def _preload_what_the_call_names(*, preload: list[str], **kwargs) -> list[str]:
    return preload


report_preloaded.preload_modules = _preload_what_the_call_names
