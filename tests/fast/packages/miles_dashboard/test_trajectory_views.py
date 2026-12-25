import numpy as np
import polars as pl
import pytest
from fastapi.testclient import TestClient
from tests.fast.packages.miles_dashboard.dummy_dump import dump_dummy_run
from tests.fast.packages.miles_dashboard.dummy_telemetry import SAMPLES_PER_STEP, dump_dummy_telemetry

from miles_dashboard.dump_reader import DumpReader
from miles_dashboard.server import make_app
from miles_dashboard.store import MetricStore, TrajectoryEvent, TrajectoryEventKind


@pytest.fixture
def combined(tmp_path):
    """dump + telemetry in one dir — the same composition serve --demo uses."""
    dump_dummy_run(tmp_path)
    truth = dump_dummy_telemetry(tmp_path)
    return MetricStore.load(tmp_path / "dashboard"), DumpReader(tmp_path), truth


# ------------------------------ lane assembly --------------------------------


def _event(ts, kind, index=1, turn=-1, version="2", detail=""):
    return TrajectoryEvent(
        ts=ts, kind=kind, sample_index=index, group_index=0, turn=turn, weight_version=version, detail=detail
    )


def test_trajectory_lanes_pairs_spans_and_attempts(tmp_path):
    writer = MetricStore(tmp_path)
    kinds = TrajectoryEventKind
    for event in (
        _event(10.0, kinds.ATTEMPT_START),
        _event(11.0, kinds.GEN_START, turn=1),
        _event(15.0, kinds.GEN_END, turn=1),
        _event(15.0, kinds.TOOL_START, turn=1),
        _event(18.0, kinds.TOOL_END, turn=1),
        _event(18.0, kinds.GEN_START, turn=2, version="3"),
        # turn-2 gen never ends: aborted mid-generation, then a second attempt
        _event(19.0, kinds.ATTEMPT_END, detail="aborted"),
        _event(30.0, kinds.ATTEMPT_START),
        _event(31.0, kinds.GEN_START, turn=1, version="4"),
        _event(35.0, kinds.GEN_END, turn=1, version="4"),
        _event(36.0, kinds.ATTEMPT_END, detail="completed"),
    ):
        writer.append(event)
    writer.flush()

    [lane] = MetricStore.load(tmp_path).trajectory_lanes()
    assert lane["sample_index"] == 1
    assert lane["status"] == "completed"
    assert lane["versions"] == [2, 3, 4]
    assert lane["attempts"] == [dict(t0=10.0, t1=19.0), dict(t0=30.0, t1=36.0)]
    by_kind = [(s["kind"], s["t0"], s["t1"], s["turn"]) for s in lane["segments"]]
    assert by_kind == [
        ("gen", 11.0, 15.0, 1),
        ("tool", 15.0, 18.0, 1),
        ("gen", 18.0, 19.0, 2),  # aborted mid-generation: closed by attempt_end
        ("gen", 31.0, 35.0, 1),
    ]


def test_repeated_events_open_no_extra_span(tmp_path):
    """Split samples of one trajectory report their shared turns twice; a repeat is the same event."""
    writer = MetricStore(tmp_path)
    kinds = TrajectoryEventKind
    for event in (
        _event(10.0, kinds.ATTEMPT_START),
        *[_event(11.0, kinds.GEN_START, turn=1)] * 2,
        *[_event(15.0, kinds.GEN_END, turn=1)] * 2,
        *[_event(15.0, kinds.TOOL_START, turn=2)] * 2,
        *[_event(18.0, kinds.TOOL_END, turn=2)] * 2,
        _event(20.0, kinds.ATTEMPT_END, detail="completed"),
    ):
        writer.append(event)
    writer.flush()

    [lane] = MetricStore.load(tmp_path).trajectory_lanes()
    assert [(s["kind"], s["t0"], s["t1"]) for s in lane["segments"]] == [("gen", 11.0, 15.0), ("tool", 15.0, 18.0)]


def test_a_turn_number_reused_after_compaction_pairs_in_order(tmp_path):
    """A compacted trajectory counts its turns again, so one (kind, turn) opens more than once."""
    writer = MetricStore(tmp_path)
    kinds = TrajectoryEventKind
    for event in (
        _event(10.0, kinds.ATTEMPT_START),
        _event(11.0, kinds.GEN_START, turn=3),
        _event(12.0, kinds.GEN_START, turn=3),
        _event(13.0, kinds.GEN_END, turn=3),
        _event(14.0, kinds.GEN_END, turn=3),
        _event(20.0, kinds.ATTEMPT_END, detail="completed"),
    ):
        writer.append(event)
    writer.flush()

    [lane] = MetricStore.load(tmp_path).trajectory_lanes()
    assert [(s["t0"], s["t1"]) for s in lane["segments"]] == [(11.0, 13.0), (12.0, 14.0)]


def test_a_branch_forked_after_a_shared_start_keeps_that_start(tmp_path):
    """Two session branches leave one node: the shared tool start is reported once, the ends differ."""
    writer = MetricStore(tmp_path)
    kinds = TrajectoryEventKind
    for event in (
        _event(10.0, kinds.ATTEMPT_START),
        *[_event(15.0, kinds.TOOL_START, turn=24)] * 2,
        _event(17.0, kinds.TOOL_END, turn=24),
        _event(40.0, kinds.TOOL_END, turn=24),
        _event(50.0, kinds.ATTEMPT_END, detail="completed"),
    ):
        writer.append(event)
    writer.flush()

    [lane] = MetricStore.load(tmp_path).trajectory_lanes()
    assert [(s["t0"], s["t1"]) for s in lane["segments"]] == [(15.0, 17.0), (15.0, 40.0)]


def test_lifecycle_heatmap_row_cap(combined, monkeypatch):
    store, _, truth = combined
    monkeypatch.setattr(MetricStore, "LIFECYCLE_MAX_ROWS", 5)
    result = store.heatmap("lifecycle", x_buckets=50)
    assert len(result["rows"]) == 5
    assert result["rows_total"] == truth.steps * SAMPLES_PER_STEP
    # earliest submits kept (rows are submit-ordered)
    assert [r["sample_index"] for r in result["rows"]] == [0, 1, 2, 3, 4]


def test_lifecycle_heatmap_palette_and_rows(combined):
    store, _, truth = combined
    result = store.heatmap("lifecycle", x_buckets=200)
    assert result["palette"] == ["", "queue", "generating", "tool_wait"]
    assert len(result["rows"]) == truth.steps * SAMPLES_PER_STEP
    matrix = np.frombuffer(result["values"], dtype=np.uint8).reshape(len(result["rows"]), 200)
    assert (matrix == result["palette"].index("generating")).sum() > 0
    assert (matrix == result["palette"].index("tool_wait")).sum() > 0
    # rows are submit-ordered
    firsts = [r["sample_index"] for r in result["rows"][: SAMPLES_PER_STEP + 1]]
    assert firsts == sorted(firsts)


def test_single_turn_gen_closes_at_attempt_end(tmp_path):
    # the generate_and_rm probe alone (single-turn path: no gen_end) must
    # yield a CLOSED gen span; dangling spans painted every sample's end at
    # the consume line (report 2026-07-13)
    writer = MetricStore(tmp_path)
    kinds = TrajectoryEventKind
    for event in (
        _event(10.0, kinds.ATTEMPT_START),
        _event(12.0, kinds.GEN_START),  # turn=-1: attempt-level probe
        _event(50.0, kinds.ATTEMPT_END, detail="completed"),
    ):
        writer.append(event)
    writer.flush()
    [lane] = MetricStore.load(tmp_path).trajectory_lanes()
    assert [(s["kind"], s["t0"], s["t1"]) for s in lane["segments"]] == [("gen", 12.0, 50.0)]


def test_coarse_gen_span_superseded_by_turn_spans(tmp_path):
    writer = MetricStore(tmp_path)
    kinds = TrajectoryEventKind
    for event in (
        _event(10.0, kinds.ATTEMPT_START),
        _event(11.0, kinds.GEN_START),  # coarse attempt-level span
        _event(12.0, kinds.GEN_START, turn=1),
        _event(20.0, kinds.GEN_END, turn=1),
        _event(30.0, kinds.ATTEMPT_END, detail="completed"),
    ):
        writer.append(event)
    writer.flush()
    [lane] = MetricStore.load(tmp_path).trajectory_lanes()
    assert [(s["kind"], s["turn"]) for s in lane["segments"]] == [("gen", 1)]


# --------------------------------- endpoint ----------------------------------


def test_rollout_trajectories_endpoint(combined):
    store, reader, truth = combined
    client = TestClient(make_app(store, reader))

    payload = client.get("/api/rollout/1/trajectories").json()
    lanes = payload["lanes"]
    assert {lane["sample_index"] for lane in lanes} == set(range(SAMPLES_PER_STEP, 2 * SAMPLES_PER_STEP))
    agentic = next(lane for lane in lanes if lane["sample_index"] % 3 == 0)
    plain = next(lane for lane in lanes if lane["sample_index"] % 3 == 1)
    assert len(agentic["versions"]) == 2 and [s["kind"] for s in agentic["segments"]] == ["gen", "tool", "gen"]
    assert len(plain["versions"]) == 1 and [s["kind"] for s in plain["segments"]] == ["gen"]
    assert all(lane["status"] == "completed" for lane in lanes)
    # events land within the step's rollout window, before the consume anchor
    if payload["consume_ts"] is not None:
        assert all(lane["last_ts"] <= payload["consume_ts"] + 1e-6 for lane in lanes)


def test_rollout_trajectories_single_sample_filter(combined):
    store, reader, _ = combined
    client = TestClient(make_app(store, reader))
    payload = client.get("/api/rollout/1/trajectories", params={"sample_index": SAMPLES_PER_STEP + 1}).json()
    [lane] = payload["lanes"]
    assert lane["sample_index"] == SAMPLES_PER_STEP + 1


def test_rollout_trajectories_empty_for_probe_less_runs(tmp_path):
    dump_dummy_run(tmp_path)  # dump only: no telemetry, no events
    client = TestClient(make_app(MetricStore.load(tmp_path / "dashboard"), DumpReader(tmp_path)))
    payload = client.get("/api/rollout/0/trajectories").json()
    assert payload["lanes"] == []


class _LongTrajectoryStore:
    """One consumed sample whose attempt started 6 h before the consume anchor at ts 100000 and ended
    ``end_before_consume_s`` before it."""

    CONSUME = 100_000.0
    START = CONSUME - 6 * 3600

    def __init__(self, end_before_consume_s: float = 3600):
        self.scans: list[float] = []
        self.end = self.CONSUME - end_before_consume_s

    def bubbles(self):
        return [dict(step=3, ts=self.CONSUME)]

    def trajectory_lanes(self, *, t0, t1, sample_indices):
        self.scans.append(t0)
        if t0 > self.end:
            return []  # the sample finished before the scanned window opened
        started_inside = t0 <= self.START
        return [
            dict(
                sample_index=5,
                first_ts=self.START if started_inside else t0,
                attempts=[dict(t0=self.START if started_inside else None, t1=self.end)],
            )
        ]


class _OneSampleReader:
    def summary(self, rollout_id):
        return {"sample_index": pl.Series([5])}


def test_rollout_trajectories_scan_back_to_where_a_long_sample_started():
    """A sample can run for its whole trial timeout and then wait in the buffer: one 4 h viewport cuts it."""
    store = _LongTrajectoryStore()
    payload = TestClient(make_app(store, _OneSampleReader())).get("/api/rollout/3/trajectories").json()

    [lane] = payload["lanes"]
    assert lane["attempts"][0]["t0"] == store.START
    assert store.scans == [store.CONSUME - 4 * 3600, store.CONSUME - 8 * 3600]


def test_rollout_trajectories_scan_back_past_a_window_holding_none_of_the_samples():
    """Consumed samples can all have finished more than one viewport before the consume anchor."""
    store = _LongTrajectoryStore(end_before_consume_s=5 * 3600)
    payload = TestClient(make_app(store, _OneSampleReader())).get("/api/rollout/3/trajectories").json()

    [lane] = payload["lanes"]
    assert lane["attempts"][0]["t0"] == store.START
