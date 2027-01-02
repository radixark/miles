"""Synchronous offload must drain all participating cells before releasing memory."""

from types import SimpleNamespace

import pytest

from miles.ray.rollout.inference_controller import InferenceController
from miles.ray.rollout.rollout_server import RolloutServer


class _Cell:
    def __init__(self, name, log, *, offload=True, live=True, fail=None):
        self.meta = SimpleNamespace(needs_offload=offload)
        self.is_pending_weights_or_serving = live
        self.name = name
        self.log = log
        self.fail = fail

    async def pause_generation(self, mode):
        assert mode == "abort"
        self.log.append(("pause", self.name))
        if self.fail == "pause":
            raise RuntimeError("pause")

    async def flush_cache(self):
        self.log.append(("flush", self.name))
        if self.fail == "flush":
            raise RuntimeError("flush")

    async def offload(self, tags):
        self.log.append(("release", self.name, tags))

    async def onload(self, tags):
        self.log.append(("restore", self.name, tags))

    async def continue_generation(self):
        self.log.append(("continue", self.name))


def _controller(log, fail=None):
    args = SimpleNamespace(offload_rollout_level=["kv_cache", "weight"])
    controller = InferenceController(args, engine_provider=None, router_providers=[])
    cells = [
        _Cell("prefill", log),
        _Cell("decode", log, fail=fail),
        _Cell("eval", log, offload=False),
        _Cell("dead", log, live=False),
    ]
    controller.servers["default"] = RolloutServer(
        all_server_cells={cell.name: cell for cell in cells},
        args=args,
        context_lock=controller.context_lock,
        engine_provider=None,
        serving_registry=None,
    )
    return controller


@pytest.mark.asyncio
@pytest.mark.parametrize("split", [False, True])
async def test_drain_and_resume_surround_the_whole_memory_handoff(split):
    log = []
    controller = _controller(log)
    if split:
        await controller.offload_kv(drain=True)
        await controller.offload_weights()
    else:
        await controller.offload(tags=["kv_cache"], drain=True)
        assert [event[2] for event in log if event[0] == "release"] == [["kv_cache"]] * 2
    await controller.onload_weights()
    await controller.onload_kv(resume_generation=True)

    phases = ["pause", "flush", "release"]
    if split:
        phases.append("release")
    phases.extend(["restore", "restore", "continue"])
    assert [event[:2] for event in log] == [(phase, name) for phase in phases for name in ("prefill", "decode")]


@pytest.mark.asyncio
@pytest.mark.parametrize("fail", ["pause", "flush"])
async def test_failed_drain_prevents_release(fail):
    log = []
    with pytest.raises(RuntimeError, match=fail):
        await _controller(log, fail).offload(drain=True)
    assert not any(event[0] == "release" for event in log)


@pytest.mark.asyncio
async def test_async_driver_keeps_ownership_of_paused_requests():
    log = []
    controller = _controller(log)
    await controller.offload_kv()
    await controller.onload_kv()
    assert [event[0] for event in log] == ["release", "release", "restore", "restore"]
