"""Collection must not block unrelated sessions or read a changing trajectory."""

import asyncio
import gc
import json
import threading
import weakref

import pytest
from tests.fast.rollout.session.test_samples import _make_record
from tests.fast.router import test_session_samples_op as v1
from tests.fast.router import test_session_samples_op_v2 as v2

from miles.rollout.session import core as session_core_module


@pytest.fixture(params=[v1, v2], ids=["v1", "v2"])
async def collection(request):
    fixtures = request.param
    core = fixtures._build_core()
    sid = await fixtures._make_session(core, fixtures._two_turn_records(), fixtures._ACCUMULATED)
    yield core, sid
    await core.close()


async def test_collection_keeps_its_snapshot_during_commit_and_delete(collection, monkeypatch):
    core, sid = collection
    expected = await core.collect_samples(sid, max_seq_len=None)
    started = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    collect = core._collect_samples

    def blocked(*args, **kwargs):
        loop.call_soon_threadsafe(started.set)
        assert release.wait(timeout=5)
        return collect(*args, **kwargs)

    monkeypatch.setattr(core, "_collect_samples", blocked)
    task = asyncio.create_task(core.collect_samples(sid, max_seq_len=None))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        assert (await core.health()).status_code == 200
        assert (await core.create_session()).status_code == 200
        session = core.registry.get_session(sid)
        record = _make_record(v1._ACCUMULATED, [40, 41])
        async with session.lock:
            if isinstance(core, v2.SessionCoreV2):
                session.tree.create_node(
                    session.latest(),
                    delta_messages=[],
                    token_ids=v1._ACCUMULATED + [40, 41],
                    completion_span=(9, 11),
                    committed_at=1,
                    response_id="next",
                    record=record,
                    finish_reason="stop",
                )
            else:
                session.append_record(record)
                session.trajectory_token_ids.append(v1._ACCUMULATED + [40, 41])
        assert (await core.delete_session(sid)).status_code == 204
    finally:
        release.set()
        response = await task
    assert response.status_code == expected.status_code == 200
    assert response.body == expected.body


async def test_cancelled_collection_does_not_outlive_server_shutdown(collection, monkeypatch):
    core, sid = collection
    started = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    collect = core._collect_samples
    calls = []

    def blocked(*args, **kwargs):
        calls.append(args[0])
        loop.call_soon_threadsafe(started.set)
        assert release.wait(timeout=5)
        return collect(*args, **kwargs)

    monkeypatch.setattr(core, "_collect_samples", blocked)
    running = asyncio.create_task(core.collect_samples(sid, max_seq_len=None))
    queued = closing = None
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await running
        assert (await core.delete_session(sid)).status_code == 204

        other = await core.create_session()
        other_sid = json.loads(other.body)["session_id"]
        queued = asyncio.create_task(core.collect_samples(other_sid, max_seq_len=None))
        await asyncio.sleep(0)  # Submit before shutting down: queued work must not start.
        closing = asyncio.create_task(core.close())
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(queued, timeout=5)
        assert not closing.done()
    finally:
        release.set()
        await core.close()
        await asyncio.gather(
            *(task for task in (running, queued, closing) if task is not None), return_exceptions=True
        )
    assert calls == [sid]


async def test_v2_collect_and_delete_reclaim_nodes_without_cyclic_gc_and_trim_heap(monkeypatch):
    core = v2._build_core()
    try:
        sid = await v2._make_session(core, v2._two_turn_records(), v2._ACCUMULATED)
        live_session = core.registry.get_session(sid)
        live_session.tree.nodes[0].delta_messages.extend(
            [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}]
        )
        session_ref = weakref.ref(live_session)
        node_refs = [weakref.ref(node) for node in live_session.tree.nodes]
        del live_session

        snapshot_node_refs: list[weakref.ReferenceType] = []
        session_cls = type(core.registry.get_session(sid))
        orig_snapshot = session_cls.snapshot

        def tracking_snapshot(self):
            snap = orig_snapshot(self)
            snapshot_node_refs.extend(weakref.ref(node) for node in snap.tree.nodes)
            return snap

        monkeypatch.setattr(session_cls, "snapshot", tracking_snapshot)

        reclaimed_at_trim: list[tuple[bool, bool]] = []
        monkeypatch.setattr(
            session_core_module,
            "_libc_malloc_trim",
            lambda _pad: reclaimed_at_trim.append((session_ref() is None, all(ref() is None for ref in node_refs))),
        )

        was_enabled = gc.isenabled()
        gc.disable()
        try:
            collect_response = await core.collect_samples(sid, max_seq_len=None)
            assert collect_response.status_code == 200
            assert snapshot_node_refs
            assert all(ref() is None for ref in snapshot_node_refs)
            assert reclaimed_at_trim == []

            delete_response = await core.delete_session(sid)
            assert delete_response.status_code == 204
            assert reclaimed_at_trim == [(True, True)]
        finally:
            if was_enabled:
                gc.enable()
    finally:
        await core.close()


async def test_v1_delete_releases_session_before_trim_heap(monkeypatch):
    core = v1._build_core()
    try:
        sid = await v1._make_session(core, [_make_record([1, 2], [3, 4], [-0.1, -0.2])], [1, 2, 3, 4])
        session = core.registry.get_session(sid)
        session_ref = weakref.ref(session)
        del session

        loop_thread = threading.get_ident()
        released_off_loop: list[tuple[bool, bool]] = []
        monkeypatch.setattr(
            session_core_module,
            "_libc_malloc_trim",
            lambda _pad: released_off_loop.append((session_ref() is None, threading.get_ident() != loop_thread)),
        )

        delete_response = await core.delete_session(sid)
        assert delete_response.status_code == 204
        assert released_off_loop == [(True, True)]
    finally:
        await core.close()
