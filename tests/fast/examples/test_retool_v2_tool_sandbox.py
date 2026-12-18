import asyncio
import time

import pytest

from examples.retool_v2 import tool_sandbox

_SPIN_CODE = """from datetime import datetime, timedelta
end = datetime.now() + timedelta(seconds={seconds})
while datetime.now() < end:
    pass
print({label!r})
"""


def test_execute_code_does_not_block_event_loop():
    sandbox = tool_sandbox.PythonSandbox(timeout=5)

    async def _run():
        ticks = 0
        done = asyncio.Event()

        async def _heartbeat():
            nonlocal ticks
            while not done.is_set():
                await asyncio.sleep(0.02)
                ticks += 1

        hb = asyncio.create_task(_heartbeat())
        try:
            result = await sandbox.execute_code(_SPIN_CODE.format(seconds=0.35, label="ok"))
        finally:
            done.set()
            await hb
        return result, ticks

    result, ticks = asyncio.run(_run())
    assert result == "Output:\nok"
    assert ticks >= 3, f"Event loop was blocked during subprocess execution (ticks={ticks})"


def test_execute_code_runs_concurrently():
    sandbox = tool_sandbox.PythonSandbox(timeout=5)

    async def _run():
        start = time.monotonic()
        results = await asyncio.gather(
            *(sandbox.execute_code(_SPIN_CODE.format(seconds=0.35, label=f"job-{i}")) for i in range(4))
        )
        elapsed = time.monotonic() - start
        return results, elapsed

    results, elapsed = asyncio.run(_run())
    assert results == [f"Output:\njob-{i}" for i in range(4)]
    assert elapsed < 1.1, f"Expected parallel execution (<1.1s), took {elapsed:.2f}s"


def test_execute_code_timeout_kills_and_reaps_subprocess(monkeypatch):
    spawned: list[asyncio.subprocess.Process] = []
    real_exec = asyncio.create_subprocess_exec

    async def _recording_exec(*args, **kwargs):
        proc = await real_exec(*args, **kwargs)
        spawned.append(proc)
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _recording_exec)
    sandbox = tool_sandbox.PythonSandbox(timeout=0.15)

    result = asyncio.run(sandbox.execute_code("while True:\n    pass"))
    assert result == "Error: Code execution timed out after 0.15 seconds"
    assert len(spawned) == 1
    assert spawned[0].returncode is not None


def test_execute_code_cancellation_kills_and_reaps_subprocess(monkeypatch):
    spawned: list[asyncio.subprocess.Process] = []
    started = asyncio.Event()
    real_exec = asyncio.create_subprocess_exec

    async def _recording_exec(*args, **kwargs):
        proc = await real_exec(*args, **kwargs)
        spawned.append(proc)
        started.set()
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _recording_exec)
    sandbox = tool_sandbox.PythonSandbox(timeout=10)

    async def _run():
        task = asyncio.create_task(sandbox.execute_code("while True:\n    pass"))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(_run())
    assert len(spawned) == 1
    assert spawned[0].returncode is not None


def test_execute_code_and_tool_edge_cases():
    sandbox = tool_sandbox.PythonSandbox(timeout=5)

    async def _run():
        ok = await sandbox.execute_code("import math\nprint(math.factorial(5))")
        unsafe = await sandbox.execute_code("import os\nprint(1)")
        disallowed = await sandbox.execute_code("import time\nprint(1)")
        runtime_err = await sandbox.execute_code("1 / 0")
        syntax_err = await sandbox.execute_code("def (")
        list_code = await tool_sandbox.execute_tool("code_interpreter", {"code": ["x = 6 * 7", "print(x)"]})
        empty_code = await tool_sandbox.execute_tool("code_interpreter", {"code": "   "})
        unknown_tool = await tool_sandbox.execute_tool("no_such_tool", {})
        return ok, unsafe, disallowed, runtime_err, syntax_err, list_code, empty_code, unknown_tool

    ok, unsafe, disallowed, runtime_err, syntax_err, list_code, empty_code, unknown_tool = asyncio.run(_run())
    assert ok == "Output:\n120"
    assert unsafe.startswith("Error: Code contains dangerous pattern:")
    assert disallowed == "Error: Import of 'time' is not allowed"
    assert "Error: division by zero" in runtime_err
    assert syntax_err.startswith("Error: Process exited with code")
    assert list_code == "Output:\n42"
    assert empty_code == "Error: No code provided"
    assert unknown_tool == "Error: Tool 'no_such_tool' not found"
