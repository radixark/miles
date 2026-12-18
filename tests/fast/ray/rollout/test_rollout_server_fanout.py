from __future__ import annotations

import asyncio
from types import SimpleNamespace

import httpx
import pytest
from tests.fast.ray.rollout.conftest import make_args, make_serving_registry

from miles.ray.rollout import rollout_server as rollout_server_module
from miles.ray.rollout.rollout_server import RolloutServer
from miles.utils.context_lock import ContextLock
from miles.utils.workers.worker_spec import NamedHostAndPorts


class _RecordingCell:
    def __init__(self, *, cell_id: str, needs_offload: bool, addressable: bool = True):
        self.meta = SimpleNamespace(
            needs_offload=needs_offload, cell_id=cell_id, num_gpus_per_engine=1, gpu_offset=0, workers_hash="h"
        )
        self.is_pending_weights_or_serving = addressable
        self.calls: list[tuple[str, dict]] = []

    async def offload(self, tags):
        self.calls.append(("offload", dict(tags=tags)))
        return f"offloaded-{self.meta.cell_id}"

    async def onload(self, tags):
        self.calls.append(("onload", dict(tags=tags)))
        return f"onloaded-{self.meta.cell_id}"

    async def check_weights(self, action, allow_quant_error, selector, skip_list):
        self.calls.append(
            (
                "check_weights",
                dict(action=action, allow_quant_error=allow_quant_error, selector=selector, skip_list=skip_list),
            )
        )
        return f"checked-{self.meta.cell_id}"

    async def abort_all(self):
        self.calls.append(("abort_all", {}))

    async def upsert_lora_adapter(self, lora_name, lora_path):
        self.calls.append(("upsert_lora_adapter", dict(lora_name=lora_name, lora_path=lora_path)))


class _RefusingCell(_RecordingCell):
    async def upsert_lora_adapter(self, lora_name, lora_path):
        request = httpx.Request("POST", "http://engine/load_lora_adapter")
        response = httpx.Response(400, text="cannot load", request=request)
        raise httpx.HTTPStatusError("400 Bad Request", request=request, response=response)


class _StubProvider:
    async def get_addrs(self, worker_name: str) -> NamedHostAndPorts:
        raise AssertionError(f"fanning out to the cells must not resolve {worker_name}")


def _make_server(cells: list[_RecordingCell], **overrides) -> RolloutServer:
    return RolloutServer(
        serving_registry=make_serving_registry(),
        all_server_cells={cell.meta.cell_id: cell for cell in cells},
        args=make_args(colocate=True),
        context_lock=ContextLock("InferenceController"),
        engine_provider=_StubProvider(),
        **overrides,
    )


class TestMemoryFanOut:
    async def test_only_the_cells_sharing_gpus_with_the_trainer_give_memory_back(self):
        """A resident engine told to release would drop the weights nobody is going to reload."""
        colocated = _RecordingCell(cell_id="a", needs_offload=True)
        resident = _RecordingCell(cell_id="b", needs_offload=False)
        srv = _make_server([colocated, resident])

        async with srv.context_lock:
            await srv.offload()

        assert [name for name, _ in colocated.calls] == ["offload"]
        assert resident.calls == []

    @pytest.mark.parametrize("op", ["offload", "onload"])
    async def test_the_requested_tags_reach_every_cell_unchanged(self, op):
        """Resuming the wrong tag set brings back a different slice of the engine's memory."""
        cells = [_RecordingCell(cell_id=str(i), needs_offload=True) for i in range(3)]
        srv = _make_server(cells)

        async with srv.context_lock:
            results = await getattr(srv, op)(tags=["weights"])

        assert results == [f"{op}ed-{i}" for i in range(3)]
        assert all(cell.calls == [(op, dict(tags=["weights"]))] for cell in cells)

    async def test_a_cell_without_an_address_yet_is_left_alone(self):
        """Reconcile can add a gated cell mid-window; dialling it asserts inside the cell and
        takes down a weight update the cell was never part of."""
        gated = _RecordingCell(cell_id="gated", needs_offload=True, addressable=False)
        serving = _RecordingCell(cell_id="serving", needs_offload=True)
        srv = _make_server([gated, serving])

        async with srv.context_lock:
            await srv.offload()

        assert gated.calls == []
        assert [name for name, _ in serving.calls] == ["offload"]


class TestCheckWeightsFanOut:
    async def test_every_addressable_cell_is_checked_with_the_same_arguments(self):
        """Narrowing this to one cell would verify one engine of N and call them all equal."""
        cells = [_RecordingCell(cell_id=str(i), needs_offload=False) for i in range(3)]
        srv = _make_server(cells)

        async with srv.context_lock:
            results = await srv.check_weights(
                action="snapshot", allow_quant_error=True, selector="lora", skip_list=["x"]
            )

        assert results == [(cell.meta, f"checked-{i}") for i, cell in enumerate(cells)]
        assert all(
            cell.calls
            == [
                (
                    "check_weights",
                    dict(action="snapshot", allow_quant_error=True, selector="lora", skip_list=["x"]),
                )
            ]
            for cell in cells
        )

    async def test_named_cells_limit_the_check_to_them(self):
        """A caller naming cells must not wait on another cell, which may be hanging under a fault."""
        cells = [_RecordingCell(cell_id=str(i), needs_offload=False) for i in range(3)]
        srv = _make_server(cells)

        async with srv.context_lock:
            results = await srv.check_weights(action="checksum", cell_ids=["0", "2"])

        assert [meta.cell_id for meta, _body in results] == ["0", "2"]
        assert cells[1].calls == []

    async def test_a_cell_without_an_address_yet_is_not_checked(self):
        """The check runs during the weight update window, which a gated cell has not entered."""
        gated = _RecordingCell(cell_id="gated", needs_offload=False, addressable=False)
        srv = _make_server([gated])

        async with srv.context_lock:
            assert await srv.check_weights(action="snapshot") == []

        assert gated.calls == []


class _NeverAnsweringCell(_RecordingCell):
    async def abort_all(self):
        self.calls.append(("abort_all", {}))
        await asyncio.sleep(3600)


class TestAbortFanOut:
    async def test_every_addressable_cell_is_asked_to_abort(self):
        """A take-over aborts what the previous script left generating, on every engine it can still reach."""
        cells = [_RecordingCell(cell_id="a", needs_offload=False), _RecordingCell(cell_id="b", needs_offload=False)]
        srv = _make_server(cells)

        async with srv.context_lock:
            await srv.abort_all()

        assert all(cell.calls == [("abort_all", {})] for cell in cells)

    async def test_a_cell_that_never_answers_is_given_up_on(self, monkeypatch):
        """The abort runs under the controller's lock, so an engine that never answers would wedge every caller."""
        monkeypatch.setattr(rollout_server_module, "ABORT_ALL_TIMEOUT_SECONDS", 0.01)
        cells = [
            _RecordingCell(cell_id="a", needs_offload=False),
            _NeverAnsweringCell(cell_id="b", needs_offload=False),
        ]
        srv = _make_server(cells)

        async with srv.context_lock:
            with pytest.raises(TimeoutError):
                await srv.abort_all()


class TestLoraUpsertFanOut:
    async def test_one_engines_refusal_is_its_value_and_every_other_addressable_engine_still_loads(self):
        """The gateway records which engines hold the adapter; a raise would hide the ones that loaded it."""
        loaded = _RecordingCell(cell_id="a", needs_offload=False)
        refusing = _RefusingCell(cell_id="b", needs_offload=False)
        gated = _RecordingCell(cell_id="c", needs_offload=False, addressable=False)
        srv = _make_server([loaded, refusing, gated])

        async with srv.context_lock:
            errors = await srv.upsert_lora_adapter("m@@inflight", "/exports/m/3")
            keys = srv.engine_keys()

        assert keys == ["a@h", "b@h"]
        assert set(errors) == {"a@h", "b@h"} and errors["a@h"] is None and "cannot load" in errors["b@h"]
        assert loaded.calls == [("upsert_lora_adapter", dict(lora_name="m@@inflight", lora_path="/exports/m/3"))]
        assert gated.calls == []


class TestPdOrderedGenerationFanOut:
    async def test_prefill_completes_before_decode_starts_for_pause_flush_and_resume(self):
        from miles.backends.sglang_utils.sglang_api_client import WorkerType

        events: list[tuple[str, str, str]] = []

        class _PdCell(_RecordingCell):
            def __init__(self, cell_id: str, worker_type: WorkerType, *, delay: float = 0.0):
                super().__init__(cell_id=cell_id, needs_offload=False)
                self.meta.worker_type = worker_type
                self._delay = delay

            async def pause_generation(self, mode: str):
                events.append((self.meta.cell_id, "pause_generation", "start"))
                if self._delay:
                    await asyncio.sleep(self._delay)
                events.append((self.meta.cell_id, "pause_generation", "end"))
                return f"paused-{self.meta.cell_id}"

            async def flush_cache(self):
                events.append((self.meta.cell_id, "flush_cache", "start"))
                if self._delay:
                    await asyncio.sleep(self._delay)
                events.append((self.meta.cell_id, "flush_cache", "end"))
                return f"flushed-{self.meta.cell_id}"

            async def continue_generation(self):
                events.append((self.meta.cell_id, "continue_generation", "start"))
                if self._delay:
                    await asyncio.sleep(self._delay)
                events.append((self.meta.cell_id, "continue_generation", "end"))
                return f"resumed-{self.meta.cell_id}"

        decode = _PdCell("decode", WorkerType.DECODE)
        prefill = _PdCell("prefill", WorkerType.PREFILL, delay=0.02)
        srv = _make_server([decode, prefill])

        async with srv.context_lock:
            await srv.pause_generation(mode="retract")
            await srv.flush_cache()
            await srv.continue_generation()

        assert events == [
            ("prefill", "pause_generation", "start"),
            ("prefill", "pause_generation", "end"),
            ("decode", "pause_generation", "start"),
            ("decode", "pause_generation", "end"),
            ("prefill", "flush_cache", "start"),
            ("prefill", "flush_cache", "end"),
            ("decode", "flush_cache", "start"),
            ("decode", "flush_cache", "end"),
            ("prefill", "continue_generation", "start"),
            ("prefill", "continue_generation", "end"),
            ("decode", "continue_generation", "start"),
            ("decode", "continue_generation", "end"),
        ]

    @pytest.mark.parametrize("cancel", [True, False])
    async def test_a_stalled_prefill_is_bounded_and_caller_cancellation_stops_dispatch(self, cancel):
        from miles.backends.sglang_utils.sglang_api_client import WorkerType

        started = asyncio.Event()
        resumed = []

        class Cell(_RecordingCell):
            async def continue_generation(self):
                if self.meta.worker_type == WorkerType.PREFILL:
                    started.set()
                    await asyncio.Event().wait()
                resumed.append(self.meta.cell_id)

        prefill = Cell(cell_id="prefill", needs_offload=False)
        prefill.meta.worker_type = WorkerType.PREFILL
        decode = Cell(cell_id="decode", needs_offload=False)
        decode.meta.worker_type = WorkerType.DECODE
        srv = _make_server([prefill, decode])
        srv.args.update_weight_engine_request_timeout = 10 if cancel else 0.05

        async def resume():
            async with srv.context_lock:
                await srv.continue_generation()

        async with asyncio.timeout(2):
            task = asyncio.create_task(resume())
            await started.wait()
            if cancel:
                task.cancel()
            with pytest.raises(asyncio.CancelledError if cancel else TimeoutError):
                await task
        assert resumed == ([] if cancel else ["decode"])
        assert not srv.context_lock.locked

    async def test_prefill_failure_waits_for_all_prefills_and_still_resumes_decode_before_reraising(self):
        from miles.backends.sglang_utils.sglang_api_client import WorkerType

        events: list[str] = []
        slow_prefill_started = asyncio.Event()
        release_slow_prefill = asyncio.Event()

        class _FailingPrefillCell(_RecordingCell):
            def __init__(self):
                super().__init__(cell_id="prefill-bad", needs_offload=False)
                self.meta.worker_type = WorkerType.PREFILL

            async def continue_generation(self):
                events.append("prefill-bad:fail")
                raise RuntimeError("prefill resume failed")

        class _SlowPrefillCell(_RecordingCell):
            def __init__(self):
                super().__init__(cell_id="prefill-slow", needs_offload=False)
                self.meta.worker_type = WorkerType.PREFILL

            async def continue_generation(self):
                events.append("prefill-slow:start")
                slow_prefill_started.set()
                await release_slow_prefill.wait()
                events.append("prefill-slow:end")
                return "resumed-slow"

        class _HealthyDecodeCell(_RecordingCell):
            def __init__(self):
                super().__init__(cell_id="decode", needs_offload=False)
                self.meta.worker_type = WorkerType.DECODE

            async def continue_generation(self):
                events.append("decode:start")
                return "resumed"

        async def _release_after_start():
            try:
                await asyncio.wait_for(slow_prefill_started.wait(), timeout=2)
                await asyncio.sleep(0.02)
            finally:
                release_slow_prefill.set()

        srv = _make_server([_HealthyDecodeCell(), _FailingPrefillCell(), _SlowPrefillCell()])
        releaser = asyncio.create_task(_release_after_start())
        try:
            async with srv.context_lock:
                with pytest.raises(RuntimeError, match="prefill resume failed"):
                    async with asyncio.timeout(3):
                        await srv.continue_generation()
        finally:
            await releaser

        assert "decode:start" in events
        assert events.index("prefill-slow:end") < events.index("decode:start")

    async def test_check_weights_cancels_hanging_peer_when_another_cell_errors(self):
        cancelled = False

        class _FailingCheckCell(_RecordingCell):
            async def check_weights(self, **_kwargs):
                raise RuntimeError("compare failed")

        class _HangingCheckCell(_RecordingCell):
            async def check_weights(self, **_kwargs):
                nonlocal cancelled
                try:
                    await asyncio.sleep(5.0)
                    return {"success": True}
                except asyncio.CancelledError:
                    cancelled = True
                    raise

        srv = _make_server(
            [
                _FailingCheckCell(cell_id="prefill-0", needs_offload=False),
                _HangingCheckCell(cell_id="decode-0", needs_offload=False),
            ]
        )

        async with srv.context_lock:
            with pytest.raises(RuntimeError, match="compare failed"):
                await srv.check_weights(action="compare")
        assert cancelled is True

    async def test_check_weights_timeout_lets_slow_peer_finish_async_cleanup_before_unlock(self):
        cleanup_done = False
        double_cancelled = False
        cleanup_done_before_unlock = False

        class _FastCancelCell(_RecordingCell):
            async def check_weights(self, **_kwargs):
                await asyncio.sleep(5.0)
                return {"success": True}

        class _SlowCleanupCell(_RecordingCell):
            async def check_weights(self, **_kwargs):
                nonlocal cleanup_done, double_cancelled
                try:
                    await asyncio.sleep(5.0)
                    return {"success": True}
                finally:
                    try:
                        await asyncio.sleep(0.05)
                        cleanup_done = True
                    except asyncio.CancelledError:
                        double_cancelled = True
                        raise

        srv = _make_server(
            [
                _FastCancelCell(cell_id="prefill-0", needs_offload=False),
                _SlowCleanupCell(cell_id="decode-0", needs_offload=False),
            ]
        )

        with pytest.raises(TimeoutError):
            async with srv.context_lock:
                try:
                    async with asyncio.timeout(0.02):
                        await srv.check_weights(action="compare")
                finally:
                    cleanup_done_before_unlock = cleanup_done and srv.context_lock.locked

        assert cleanup_done is True
        assert cleanup_done_before_unlock is True
        assert double_cancelled is False
        assert not srv.context_lock.locked
