"""File-backed store for miles dashboard time series.

The live collector buffers records via ``append()`` and persists them with
``flush()`` as append-only JSONL streams under ``{dump_details}/dashboard/``.
The dashboard server reads the same directory with ``MetricStore.load()`` and
picks up appended lines incrementally with ``follow()`` — a plain byte-offset
tail, correct because every stream is append-only.

Each stream holds one record type (one JSON object per line); see the
``Record`` subclasses for the schemas.

The two high-rate streams (``gpu_util``, ``engine_series``) are held in memory
as columnar polars frames instead of dataclass lists (design doc §17):
~16 B/row instead of ~600 B, vectorized parsing and numpy queries.

High-rate streams (those two plus ``phases``) write hourly partition files
``{stream}/{YYYYMMDD_HH}.jsonl`` (phases keyed by END hour) and parse lazily:
open reads nothing from them; a windowed query parses only the hours it
touches, through an LRU block cache with per-file byte-offset tail refresh.
A v1 flat ``{stream}.jsonl`` still reads as one "legacy" partition. Lane
metadata for selection resolution is folded into ``lane_catalog.json`` at
flush time so it never needs a stream scan.
"""

from __future__ import annotations

import calendar
import collections
import io
import json
import logging
import math
import os
import threading
import time
from collections import OrderedDict, defaultdict, deque
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, ClassVar

try:
    from enum import StrEnum
except ImportError:
    from backports.strenum import StrEnum

import numpy as np
import polars as pl

logger = logging.getLogger(__name__)


class Stream(StrEnum):
    METRICS = "metrics"
    PHASES = "phases"
    TOPOLOGY = "topology"
    GPU_UTIL = "gpu_util"
    ENGINE_SERIES = "engine_series"
    TRAJECTORIES = "trajectories"
    GPU_PROCESSES = "gpu_processes"
    DATA_BUFFER = "data_buffer"

    @property
    def filename(self) -> str:
        return f"{self.value}.jsonl"


@dataclass
class Record:
    stream: ClassVar[Stream]

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> Record:
        return cls(**data)

    def timestamps(self) -> tuple[float, ...]:
        return (self.ts,)


@dataclass
class MetricsRecord(Record):
    """One ``tracking_utils.log()`` payload."""

    stream: ClassVar[Stream] = Stream.METRICS
    ts: float
    step_key: str | None
    step: int | None
    metrics: dict[str, Any]


class Role(StrEnum):
    TRAIN = "train"
    ROLLOUT_MANAGER = "rollout_manager"
    DERIVED = "derived"  # synthesized by the read side, not observed


# phase name synthesized per lane for [meta.start_ts, first observed event)
INITIALIZE_PHASE = "initialize"


@dataclass
class PhaseEvent(Record):
    """One completed timer interval on one process (Timer sink event).

    ``rollout_manager`` events carry no GPUs (the manager is a driver-side
    process); the timeline queries expand them onto rollout-engine lanes."""

    stream: ClassVar[Stream] = Stream.PHASES
    name: str
    t0: float
    t1: float
    node: str
    gpus: list[int]
    rank: int
    role: str  # a Role value

    # t1 sentinel: the interval was still running when this event was written
    # (Timer.start emits it so long phases are visible before they end); the
    # closing event with the real t1 supersedes it on the read side
    OPEN_T1: ClassVar[float] = -1.0

    @property
    def open(self) -> bool:
        return self.t1 == self.OPEN_T1

    def timestamps(self) -> tuple[float, ...]:
        return (self.t0,) if self.open else (self.t0, self.t1)


@dataclass
class EngineInfo:
    addr: str
    worker_type: str
    engine_rank: int
    gpus: list[list]  # [node_ip, gpu_id] pairs
    gpu_uuids: list[str | None]


@dataclass
class TopologySnapshot(Record):
    """Full engine topology; snapshot N is valid until snapshot N+1."""

    stream: ClassVar[Stream] = Stream.TOPOLOGY
    ts: float
    engines: list[EngineInfo]

    @classmethod
    def from_dict(cls, data: dict) -> TopologySnapshot:
        return cls(ts=data["ts"], engines=[EngineInfo(**e) for e in data["engines"]])


@dataclass
class DataBufferSample(Record):
    """One report of ``RolloutDataSourceWithBuffer.get_buffer_length()``
    (design doc's "show the data status in databuffer" ask). Appended once
    per ``RolloutExecutor.get()`` call — a no-op for plain
    ``RolloutDataSource`` runs, which never buffer samples across steps.
    Low-rate and unpartitioned like ``TopologySnapshot``: only the latest
    value matters for display."""

    stream: ClassVar[Stream] = Stream.DATA_BUFFER
    ts: float
    length: int


class TrajectoryEventKind(StrEnum):
    ATTEMPT_START = "attempt_start"
    GEN_START = "gen_start"
    GEN_END = "gen_end"
    TOOL_START = "tool_start"
    TOOL_END = "tool_end"
    ATTEMPT_END = "attempt_end"


@dataclass
class TrajectoryEvent(Record):
    """One lifecycle boundary of one sample's rollout (design §18.3).

    ``sample_index`` is the run-global ``Sample.index`` — the same key the
    dump join uses, so the read side can resolve a consuming step's batch to
    its events. ``turn`` is 1-based for gen/tool segments and -1 for attempt
    boundaries; ``weight_version`` is the engine-reported version of the
    segment ("" when unknown)."""

    stream: ClassVar[Stream] = Stream.TRAJECTORIES
    ts: float
    kind: str  # a TrajectoryEventKind value
    sample_index: int
    group_index: int  # -1 when the sample carries none
    turn: int
    weight_version: str
    detail: str


@dataclass
class GpuSample(Record):
    """One NVML sample of one GPU."""

    stream: ClassVar[Stream] = Stream.GPU_UTIL
    ts: float
    node: str
    gpu: int
    util: int
    mem_mb: int
    power_w: int


@dataclass
class EngineSample(Record):
    """One scraped sglang engine metric value."""

    stream: ClassVar[Stream] = Stream.ENGINE_SERIES
    ts: float
    addr: str
    metric: str
    labels: dict[str, str]
    value: float


@dataclass
class GpuProcessSample(Record):
    """One NVML per-process memory reading on one GPU, at a coarser cadence
    than GpuSample (design doc's GPU/CPU/disk memory-breakdown TODO — this
    covers the GPU side: who is actually holding the VRAM, not just the
    per-GPU aggregate)."""

    stream: ClassVar[Stream] = Stream.GPU_PROCESSES
    ts: float
    node: str
    gpu: int
    pid: int
    name: str
    mem_mb: int


_RECORD_TYPE_OF_STREAM: dict[Stream, type[Record]] = {
    cls.stream: cls
    for cls in (
        MetricsRecord,
        PhaseEvent,
        TopologySnapshot,
        GpuSample,
        EngineSample,
        TrajectoryEvent,
        GpuProcessSample,
        DataBufferSample,
    )
}


@dataclass
class Meta:
    run_name: str
    start_ts: float
    args: dict[str, Any]
    schema_version: int = 1

    FILENAME: ClassVar[str] = "meta.json"


def _hour_key(ts: float) -> str:
    return time.strftime("%Y%m%d_%H", time.gmtime(ts))


def _hour_bounds(key: str) -> tuple[float, float]:
    start = calendar.timegm(time.strptime(key, "%Y%m%d_%H"))
    return float(start), float(start + 3600)


def _read_complete_lines(path: Path, offset: int, end: int | None = None) -> bytes:
    """The newline-terminated lines of ``path`` in [offset, end) (to EOF
    without ``end``). A line still being written is left for a later read once
    its writer ends it."""
    with open(path, "rb") as f:
        f.seek(offset)
        appended = f.read() if end is None else f.read(end - offset)
    return appended[: appended.rfind(b"\n") + 1]


class _PartitionReader:
    """One hourly-partitioned JSONL stream on the read side.

    Files parse lazily at first windowed read into an LRU block cache; a
    cached block picks up appended bytes through a per-file byte offset with
    the same complete-line rule as ``MetricStore.follow``. A v1 flat
    ``{stream}.jsonl`` participates as one "legacy" partition spanning all
    time, so every pre-partition dump dir keeps working.
    """

    LEGACY_KEY: ClassVar[str] = "legacy"

    def __init__(
        self,
        dir: Path,
        legacy_path: Path,
        *,
        parse: Callable[[bytes, Path, int], Any],
        concat: Callable[[list], Any],
        length: Callable[[Any], int],
        line_stamps: Callable[[dict], tuple],
        max_blocks: int,
    ):
        self.dir = dir
        self.legacy_path = legacy_path
        self._parse = parse
        self._concat = concat
        self._length = length
        self._line_stamps = line_stamps
        self._max_blocks = max_blocks
        self._blocks: OrderedDict[str, Any] = OrderedDict()
        self._offsets: dict[str, int] = {}
        self._lock = threading.Lock()

    def files(self) -> list[tuple[str, Path]]:
        out = [(self.LEGACY_KEY, self.legacy_path)] if self.legacy_path.exists() else []
        if self.dir.is_dir():
            out.extend(sorted((path.stem, path) for path in self.dir.glob("*.jsonl")))
        return out

    def has_data(self) -> bool:
        """Whether a complete record exists: a writer mid-append leaves a file
        holding a partial line, which no reader parses yet."""
        for _, path in self.files():
            with open(path, "rb") as f:
                if f.readline().endswith(b"\n"):
                    return True
        return False

    def window(self, t0: float | None, t1: float | None) -> Any:
        """Concatenated block over the partitions intersecting [t0, t1]."""
        blocks = []
        for key, path in self.files():
            if key != self.LEGACY_KEY:
                lo, hi = _hour_bounds(key)
                if (t0 is not None and hi <= t0) or (t1 is not None and lo > t1):
                    continue
            blocks.append(self._block(key, path))
        return self._concat([block for block in blocks if self._length(block)])

    def refresh_cached(self) -> int:
        """Tail-refresh every cached block; returns rows appended. Partitions
        never read remain lazy — they parse fully at their first read."""
        paths = dict(self.files())
        added = 0
        for key in list(self._blocks):
            if key in paths:
                before = self._length(self._blocks[key])
                self._block(key, paths[key])
                added += self._length(self._blocks[key]) - before
        return added

    def _block(self, key: str, path: Path) -> Any:
        # read+parse release the GIL; two fills from one stale offset append the bytes twice
        with self._lock:
            offset = self._offsets.get(key, 0)
            if key in self._blocks and path.stat().st_size <= offset:
                self._blocks.move_to_end(key)
                return self._blocks[key]
            complete_lines = _read_complete_lines(path, offset)
            if complete_lines:
                new = self._parse(complete_lines, path, offset)
                pieces = [self._blocks[key], new] if key in self._blocks else [new]
                self._blocks[key] = self._concat([piece for piece in pieces if self._length(piece)])
                self._offsets[key] = offset + len(complete_lines)
            elif key not in self._blocks:
                self._blocks[key] = self._concat([])
                self._offsets[key] = offset
            self._blocks.move_to_end(key)
            while len(self._blocks) > self._max_blocks:
                evicted, _ = self._blocks.popitem(last=False)
                self._offsets.pop(evicted, None)
            return self._blocks[key]

    def edge_stamps(self) -> list[float]:
        """Global-range candidates from the first line of the oldest file and
        the complete lines in the tail of the newest file holding any — no
        full scan. One flush writes a batch in arrival order, so its last line
        need not be its newest; and the newest file can hold only a line still
        being written, which must not leave the oldest row as the edge."""
        files = [path for _, path in self.files() if path.stat().st_size > 0]
        lines = []
        if files:
            with open(files[0], "rb") as f:
                first_line = f.readline()
            if first_line.endswith(b"\n"):
                lines.append(first_line)
        for path in reversed(files):
            with open(path, "rb") as f:
                f.seek(0, 2)
                tail_start = max(0, f.tell() - 65536)
                f.seek(tail_start)
                tail = f.read()
            # a mid-file seek cuts the first line
            tail_lines = tail[: tail.rfind(b"\n") + 1].splitlines()[1 if tail_start else 0 :]
            if tail_lines:
                lines.extend(tail_lines)
                break
        return [stamp for line in lines for stamp in self._line_stamps(json.loads(line))]


class _AppendCursor:
    """One consumer's read offsets over a partitioned stream, for consumers
    that fold every byte of the stream once rather than cache windows of it."""

    def __init__(self, reader: _PartitionReader):
        self._reader = reader
        self._offsets: dict[str, int] = {}

    def appended(self) -> Iterator[tuple[Path, int, bytes]]:
        """(path, offset, complete lines) per partition that grew since the last
        call, oldest partition first. A partition's offset advances only once the
        consumer's loop body returns, so a fold that raises re-reads the same
        bytes next time.

        Sizes are taken newest partition first, then read up to: flush writes
        partitions oldest first, so a row in a newer partition is never read
        before the older-partition rows written ahead of it (a phase's open
        marker ahead of its close across an hour boundary)."""
        sizes = [(key, path, path.stat().st_size) for key, path in reversed(self._reader.files())]
        for key, path, size in reversed(sizes):
            offset = self._offsets.get(key, 0)
            if size <= offset:
                continue
            complete_lines = _read_complete_lines(path, offset, size)
            if complete_lines:
                yield path, offset, complete_lines
            self._offsets[key] = offset + len(complete_lines)


class _PhaseIndex:
    """What a windowed read of the phases stream cannot answer, across every
    partition: intervals still open (a stall can be older than any window),
    intervals closed after more than ``longer_than_s`` (the close lands past
    any window's upper slack), and each phase's most recent closed durations
    up to ``longer_than_s`` (the stall baseline: a phase every rank is stuck in
    stops closing, so a trailing window of closes would empty out; a longer
    close is a stall that ended, not a sample of the phase's usual length).

    Each partition's bytes are folded in once and later calls read only what
    was appended. An open marker always lands before its close: the sink
    pushes it at ``Timer.start`` while the close waits for a batch."""

    # a few steps' worth of closes at 1024 ranks
    RECENT_CLOSES_PER_PHASE: ClassVar[int] = 4096
    _INTERVAL_KEY_FIELD_PREFIXES: ClassVar[tuple[bytes, ...]] = (b'"name":', b'"t0":', b'"node":', b'"rank":')
    _OPEN_T1_BYTES: ClassVar[bytes] = json.dumps(PhaseEvent.OPEN_T1).encode()

    def __init__(self, reader: _PartitionReader, *, longer_than_s: float):
        self._cursor = _AppendCursor(reader)
        self._longer_than_s = longer_than_s
        # only the few still-open or long lines are ever json-parsed: one writer
        # serializes equal values identically, so the key is matched as bytes
        self._open_line_by_interval_key: dict[tuple[bytes, ...], bytes] = {}
        self._open_event_by_line: dict[bytes, PhaseEvent] = {}
        # keyed like the open lines, so re-reading a chunk after a failed one stays idempotent
        self._long_closed_event_by_interval_key: dict[tuple[bytes, ...], PhaseEvent] = {}
        self._recent_closes_by_raw_name: dict[bytes, deque[tuple[float, float]]] = defaultdict(
            lambda: deque(maxlen=self.RECENT_CLOSES_PER_PHASE)
        )
        self._lock = threading.Lock()

    def events(self) -> list[PhaseEvent]:
        """Every interval still open, and every closed one longer than ``longer_than_s``."""
        with self._lock:
            self._fold_appended()
            open_lines = set(self._open_line_by_interval_key.values())
            self._open_event_by_line = {
                line: self._open_event_by_line.get(line) or PhaseEvent.from_dict(json.loads(line))
                for line in open_lines
            }
            return [*self._open_event_by_line.values(), *self._long_closed_event_by_interval_key.values()]

    def recent_closed_durations(self, *, since_t0: float) -> dict[str, list[float]]:
        """Each phase's last ``RECENT_CLOSES_PER_PHASE`` closed durations up to
        ``longer_than_s``, of intervals that began at or after ``since_t0``."""
        with self._lock:
            self._fold_appended()
            return {
                json.loads(raw_name): [duration for t0, duration in closes if t0 >= since_t0]
                for raw_name, closes in self._recent_closes_by_raw_name.items()
            }

    def _fold_appended(self) -> None:
        for _, _, complete_lines in self._cursor.appended():
            # appended once the chunk folds whole: a re-read after a failure must not count a close twice
            closes = []
            for line in complete_lines.splitlines():
                interval_key = tuple(_raw_field_value(line, field) for field in self._INTERVAL_KEY_FIELD_PREFIXES)
                t1_bytes = _raw_field_value(line, b'"t1":')
                if t1_bytes == self._OPEN_T1_BYTES:
                    self._open_line_by_interval_key[interval_key] = line
                    continue
                self._open_line_by_interval_key.pop(interval_key, None)
                t0, duration = float(interval_key[1]), float(t1_bytes) - float(interval_key[1])
                if duration > self._longer_than_s:
                    self._long_closed_event_by_interval_key[interval_key] = PhaseEvent.from_dict(json.loads(line))
                else:
                    closes.append((interval_key[0], t0, duration))
            for raw_name, t0, duration in closes:
                self._recent_closes_by_raw_name[raw_name].append((t0, duration))


def _raw_field_value(line: bytes, prefix: bytes) -> bytes:
    """The raw value after ``prefix`` in one compact JSON line."""
    start = line.index(prefix) + len(prefix)
    end = line.find(b",", start)
    return line[start : end if end >= 0 else line.rindex(b"}")].strip()


class _ThinnedEngineSeries:
    """Run-long engine series thinned to at most ``2 * SCRAPES_PER_ENGINE``
    scrapes per engine.

    Engine queries stride-sample each series down to ``max_points``, so a
    run-long query needs a few times that many scrapes, not every one: the
    first scrape of each engine per bucket of ``bucket_s`` stands in for the
    bucket. ``bucket_s`` doubles as the run grows, re-thinning the kept rows
    (first-per-2P of first-per-P is first-per-2P of the raw stream), so the
    raw bytes are parsed once. Whole scrapes are kept so dp ranks still fold
    and counters still difference."""

    SCRAPES_PER_ENGINE: ClassVar[int] = 4000

    def __init__(
        self, reader: _PartitionReader, parse: Callable[[bytes, Path, int], pl.DataFrame], empty: pl.DataFrame
    ):
        self._cursor = _AppendCursor(reader)
        self._parse = parse
        self._kept_scrapes = empty
        self._bucket_s = 0.0  # 0 keeps every scrape
        # a scrape can straddle two flushes: its later rows follow the first ones in
        self._last_kept_ts_by_addr: dict[str, float] = {}
        # updated from each append's kept rows, so the bound check never scans the whole view
        self._kept_scrape_count_by_addr: dict[str, int] = {}
        self.version = 0
        self._lock = threading.Lock()

    def kept_scrapes(self) -> tuple[pl.DataFrame, int]:
        with self._lock:
            for path, offset, complete_lines in self._cursor.appended():
                self._append_thinned(self._parse(complete_lines, path, offset))
                self.version += 1
            return self._kept_scrapes, self.version

    def _append_thinned(self, rows: pl.DataFrame) -> None:
        continued = dict(self._last_kept_ts_by_addr)
        kept = self._thin(rows)
        self._kept_scrapes = pl.concat([self._kept_scrapes, kept], rechunk=False)
        # the one scrape a chunk can share with the view is the continued one
        new_scrapes = (
            kept.select("addr", "ts")
            .unique()
            .join(
                pl.DataFrame(
                    dict(addr=list(continued), ts=list(continued.values())), schema=dict(addr=pl.String, ts=pl.Float64)
                ),
                on=["addr", "ts"],
                how="anti",
            )
        )
        for addr, count in new_scrapes.group_by("addr").len().iter_rows():
            self._kept_scrape_count_by_addr[addr] = self._kept_scrape_count_by_addr.get(addr, 0) + count
        while max(self._kept_scrape_count_by_addr.values(), default=0) > 2 * self.SCRAPES_PER_ENGINE:
            self._bucket_s = 2 * self._bucket_s if self._bucket_s else self._compute_initial_bucket_s()
            self._last_kept_ts_by_addr = {}
            self._kept_scrapes = self._thin(self._kept_scrapes)
            self._kept_scrape_count_by_addr = dict(
                self._kept_scrapes.group_by("addr").agg(pl.col("ts").n_unique()).iter_rows()
            )
        self._kept_scrapes = (
            self._kept_scrapes.rechunk() if self._kept_scrapes.n_chunks() > 256 else self._kept_scrapes
        )

    def _compute_initial_bucket_s(self) -> float:
        span = self._kept_scrapes["ts"].max() - self._kept_scrapes["ts"].min()
        return 2.0 ** math.floor(math.log2(max(span / self.SCRAPES_PER_ENGINE, 1.0)))

    def _thin(self, rows: pl.DataFrame) -> pl.DataFrame:
        if not self._bucket_s or rows.is_empty():
            kept = rows
        else:
            scrapes = rows.select("addr", "ts").unique()
            last_kept = pl.DataFrame(
                dict(addr=list(self._last_kept_ts_by_addr), ts=list(self._last_kept_ts_by_addr.values())),
                schema=dict(addr=pl.String, ts=pl.Float64),
            )
            first_per_bucket = (
                scrapes.join(last_kept, on="addr", how="left", suffix="_kept")
                .filter(pl.col("ts_kept").is_null() | (pl.col("ts") > pl.col("ts_kept")))
                .with_columns(bucket=(pl.col("ts") / self._bucket_s).floor())
                .filter(
                    pl.col("ts_kept").is_null() | (pl.col("bucket") > (pl.col("ts_kept") / self._bucket_s).floor())
                )
                .group_by("addr", "bucket")
                .agg(pl.col("ts").min())
                .select("addr", "ts")
            )
            scrapes_to_keep = pl.concat([first_per_bucket, scrapes.join(last_kept, on=["addr", "ts"], how="semi")])
            kept = rows.join(scrapes_to_keep, on=["addr", "ts"], how="semi")
        if not kept.is_empty():
            for addr, ts in kept.group_by("addr").agg(pl.col("ts").max()).iter_rows():
                self._last_kept_ts_by_addr[addr] = max(ts, self._last_kept_ts_by_addr.get(addr, ts))
        return kept


def _read_engine_catalog(path: Path) -> set[str] | None:
    """The cataloged engine metric names, or None when no catalog can be
    trusted: absent, or unreadable. Either way the stream itself answers."""
    if not path.exists():
        return None
    try:
        return set(json.loads(path.read_text())["metrics"])
    except (json.JSONDecodeError, KeyError) as e:
        logger.error("ignoring unreadable %s (%r): engine metric names come from the stream", path, e)
        return None


def _concat_frames(frames: list[pl.DataFrame]) -> pl.DataFrame:
    merged = frames[0] if len(frames) == 1 else pl.concat(frames, rechunk=False)
    # bound chunk fragmentation from long tail sessions
    return merged.rechunk() if merged.n_chunks() > 256 else merged


def _split_by_metric(frame: pl.DataFrame) -> dict[str, pl.DataFrame]:
    return {metric: part for (metric,), part in frame.partition_by("metric", as_dict=True).items()}


def _concat_blocks_by_metric(blocks: list[dict[str, pl.DataFrame]]) -> dict[str, pl.DataFrame]:
    frames_by_metric: dict[str, list[pl.DataFrame]] = {}
    for block in blocks:
        for metric, frame in block.items():
            frames_by_metric.setdefault(metric, []).append(frame)
    return {metric: _concat_frames(frames) for metric, frames in frames_by_metric.items()}


def _dedupe_events(events: list[TrajectoryEvent]) -> list[TrajectoryEvent]:
    """Drop repeats of one lifecycle event. A trajectory split into several training samples
    (one per compacted segment) reports the turns they share once per sample."""
    seen: set[tuple] = set()
    unique = []
    for event in events:
        key = (event.ts, event.kind, event.turn, event.detail)
        if key not in seen:
            seen.add(key)
            unique.append(event)
    return unique


class MetricStore:
    COLUMNAR_STREAMS: ClassVar[tuple[Stream, ...]] = (Stream.GPU_UTIL, Stream.ENGINE_SERIES, Stream.GPU_PROCESSES)
    PARTITIONED_STREAMS: ClassVar[tuple[Stream, ...]] = (
        Stream.GPU_UTIL,
        Stream.ENGINE_SERIES,
        Stream.PHASES,
        Stream.TRAJECTORIES,
        Stream.GPU_PROCESSES,
    )
    MAX_WINDOW_S: ClassVar[float] = 4 * 3600.0
    PARTITION_CACHE_BLOCKS: ClassVar[int] = 24
    CATALOG_FILENAME: ClassVar[str] = "lane_catalog.json"
    ENGINE_CATALOG_FILENAME: ClassVar[str] = "engine_catalog.json"
    FRAME_SCHEMAS: ClassVar[dict[Stream, dict[str, Any]]] = {
        Stream.GPU_UTIL: dict(
            ts=pl.Float64, node=pl.String, gpu=pl.Int64, util=pl.Int64, mem_mb=pl.Int64, power_w=pl.Int64
        ),
        Stream.GPU_PROCESSES: dict(
            ts=pl.Float64, node=pl.String, gpu=pl.Int64, pid=pl.Int64, name=pl.String, mem_mb=pl.Int64
        ),
        # labels dicts are canonicalized to a JSON string column at parse time
        Stream.ENGINE_SERIES: dict(
            ts=pl.Float64, addr=pl.String, metric=pl.String, labels_json=pl.String, value=pl.Float64
        ),
    }

    def __init__(self, dir: Path | str):
        self.dir = Path(dir)
        self.meta: Meta | None = None
        self.records: dict[Stream, list[Record]] = {s: [] for s in Stream if s not in self.PARTITIONED_STREAMS}
        self._buffers: dict[Stream, list[Record]] = {s: [] for s in Stream}
        self._offsets: dict[Stream, int] = {s: 0 for s in Stream if s not in self.PARTITIONED_STREAMS}
        self._readers: dict[Stream, _PartitionReader] = {s: self._make_reader(s) for s in self.PARTITIONED_STREAMS}
        self.unserializable_dropped = 0
        self._phase_index = _PhaseIndex(self._readers[Stream.PHASES], longer_than_s=self.MAX_WINDOW_S)
        self._catalog: dict[str, dict] | None = None  # write-side lane catalog accumulator
        self._thinned_engine_series = _ThinnedEngineSeries(
            self._readers[Stream.ENGINE_SERIES],
            parse=lambda raw, path, offset: self._parse_columnar(Stream.ENGINE_SERIES, raw, path, offset),
            empty=pl.DataFrame(schema=self.FRAME_SCHEMAS[Stream.ENGINE_SERIES]),
        )
        # sync endpoints serve concurrently from FastAPI's threadpool
        self._engine_parts_lock = threading.Lock()
        self._engine_parts_version = -1
        self._engine_parts_cache: dict[tuple[str, bool], dict[tuple[str, str], pl.DataFrame]] = {}
        self._cataloged_engine_metrics: set[str] | None = None  # write-side accumulator
        self._writes_engine_catalog: bool | None = None  # decided at the first merge

    def _make_reader(self, stream: Stream) -> _PartitionReader:
        if stream is Stream.ENGINE_SERIES:
            # every engine query asks for one metric: blocks are kept split by it
            return _PartitionReader(
                self.dir / stream.value,
                self.dir / stream.filename,
                parse=lambda raw, path, offset: _split_by_metric(self._parse_columnar(stream, raw, path, offset)),
                concat=_concat_blocks_by_metric,
                length=lambda frames_by_metric: sum(frame.height for frame in frames_by_metric.values()),
                line_stamps=lambda data: (data["ts"],),
                max_blocks=self.PARTITION_CACHE_BLOCKS,
            )
        if stream in self.COLUMNAR_STREAMS:
            empty = pl.DataFrame(schema=self.FRAME_SCHEMAS[stream])

            def concat_frames(blocks: list, empty: pl.DataFrame = empty) -> pl.DataFrame:
                return _concat_frames(blocks) if blocks else empty

            return _PartitionReader(
                self.dir / stream.value,
                self.dir / stream.filename,
                parse=lambda raw, path, offset, stream=stream: self._parse_columnar(stream, raw, path, offset),
                concat=concat_frames,
                length=lambda frame: frame.height,
                line_stamps=lambda data: (data["ts"],),
                max_blocks=self.PARTITION_CACHE_BLOCKS,
            )
        assert stream in (Stream.PHASES, Stream.TRAJECTORIES), stream
        record_type = _RECORD_TYPE_OF_STREAM[stream]
        return _PartitionReader(
            self.dir / stream.value,
            self.dir / stream.filename,
            parse=lambda raw, path, offset, record_type=record_type: self._parse_object_lines(
                record_type, raw, path, offset
            ),
            concat=lambda blocks: [event for block in blocks for event in block],
            length=len,
            # the record's own timestamps() skips the open-interval t1 sentinel
            line_stamps=lambda data, record_type=record_type: record_type.from_dict(data).timestamps(),
            max_blocks=self.PARTITION_CACHE_BLOCKS,
        )

    # ------------------------------ write side ------------------------------

    def append(self, record: Record) -> None:
        self._buffers[record.stream].append(record)

    def buffered_count(self, stream: Stream) -> int:
        return len(self._buffers[stream])

    def drop_oldest_buffered(self, stream: Stream, *, keep_ratio: float = 0.9) -> int:
        """Drop the oldest buffered (not yet flushed) records of one stream and
        return how many were dropped. Lets the collector bound memory when the
        disk stays unwritable instead of growing without limit."""
        buffer = self._buffers[stream]
        dropped = max(1, int(len(buffer) * (1 - keep_ratio)))
        del buffer[:dropped]
        return dropped

    def write_meta(self, meta: Meta) -> None:
        self.meta = meta
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / Meta.FILENAME).write_text(json.dumps(asdict(meta), indent=1))

    def _encode(self, records: list[Record]) -> str:
        """JSON lines for ``records``, dropping (and counting in
        ``unserializable_dropped``) any a JSON encoder rejects."""
        lines = []
        for record in records:
            try:
                lines.append(json.dumps(record.to_dict(), separators=(",", ":")) + "\n")
            except (TypeError, ValueError):
                self.unserializable_dropped += 1
        return "".join(lines)

    def flush(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        self._merge_catalog()
        self._merge_engine_catalog()
        for stream, buffer in self._buffers.items():
            if not buffer:
                continue
            if stream in self.PARTITIONED_STREAMS:
                subdir = self.dir / stream.value
                subdir.mkdir(exist_ok=True)
                groups: dict[str, list[Record]] = {}
                for record in buffer:
                    # phases key by END hour (the completion append is what
                    # lands on disk, keeping the window lower bound exact);
                    # OPEN markers have no end yet and key by their start
                    if stream is Stream.PHASES:
                        ts = record.t0 if record.open else record.t1
                    else:
                        ts = record.ts
                    groups.setdefault(_hour_key(ts), []).append(record)
                for key, group in sorted(groups.items()):
                    with open(subdir / f"{key}.jsonl", "a") as f:
                        f.write(self._encode(group))
            else:
                with open(self.dir / stream.filename, "a") as f:
                    f.write(self._encode(buffer))
            buffer.clear()

    def _merge_catalog(self) -> None:
        """Fold buffered records into ``lane_catalog.json``: per-lane train
        ranks, engine addrs and roles, so selection resolution and heatmap
        rows never need a stream scan. Atomic rewrite, only when changed."""
        if self._catalog is None:
            path = self.dir / self.CATALOG_FILENAME
            self._catalog = json.loads(path.read_text())["lanes"] if path.exists() else {}
        lanes = self._catalog
        dirty = False

        def entry(node: str, gpu: int) -> dict:
            nonlocal dirty
            key = f"{node}:{gpu}"
            if key not in lanes:
                lanes[key] = dict(ranks=[], engine_addrs=[], roles=[])
                dirty = True
            return lanes[key]

        def add(values: list, value) -> None:
            nonlocal dirty
            if value not in values:
                values.append(value)
                dirty = True

        for event in self._buffers[Stream.PHASES]:
            if event.role != Role.TRAIN:
                continue
            for gpu in event.gpus:
                lane = entry(event.node, gpu)
                add(lane["roles"], Role.TRAIN.value)
                if event.rank >= 0:
                    add(lane["ranks"], event.rank)
        for snapshot in self._buffers[Stream.TOPOLOGY]:
            for engine in snapshot.engines:
                for node, gpu in engine.gpus:
                    lane = entry(node, gpu)
                    add(lane["roles"], "rollout")
                    add(lane["engine_addrs"], engine.addr)
        for sample in self._buffers[Stream.GPU_UTIL]:
            entry(sample.node, sample.gpu)
        if dirty:
            for lane in lanes.values():
                lane["ranks"].sort()
                lane["engine_addrs"].sort()
                lane["roles"].sort()
            staging_path = self.dir / (self.CATALOG_FILENAME + ".tmp")
            staging_path.write_text(json.dumps(dict(version=1, lanes=lanes)))
            os.replace(staging_path, self.dir / self.CATALOG_FILENAME)

    def _merge_engine_catalog(self) -> None:
        """Fold buffered engine metric names into ``engine_catalog.json``, so
        the sglang category needs no stream scan.

        The catalog exists only if it covers the whole stream: a dir whose
        engine stream predates it (written by older code, now resumed) gets
        none, and readers keep scanning. Atomic rewrite, only when changed;
        the accumulator moves only once the rewrite landed, so a failed flush
        rewrites it on retry."""
        path = self.dir / self.ENGINE_CATALOG_FILENAME
        if self._writes_engine_catalog is None:
            catalog = _read_engine_catalog(path)
            if catalog is None and path.exists():
                path.unlink()  # unreadable, so it cannot vouch for the stream; readers scan instead
            self._writes_engine_catalog = catalog is not None or not self._readers[Stream.ENGINE_SERIES].has_data()
            self._cataloged_engine_metrics = catalog or set()
        if not self._writes_engine_catalog:
            return
        names = {sample.metric for sample in self._buffers[Stream.ENGINE_SERIES]}
        if names <= self._cataloged_engine_metrics:
            return
        merged = self._cataloged_engine_metrics | names
        staging_path = self.dir / (self.ENGINE_CATALOG_FILENAME + ".tmp")
        with open(staging_path, "w") as f:
            f.write(json.dumps(dict(version=1, metrics=sorted(merged))))
            f.flush()
            os.fsync(f.fileno())  # a rename can outlive unsynced data across a crash
        os.replace(staging_path, path)
        self._cataloged_engine_metrics = merged

    # ------------------------------ read side -------------------------------

    @classmethod
    def load(cls, dir: Path | str) -> MetricStore:
        store = cls(dir)
        meta_path = store.dir / Meta.FILENAME
        if meta_path.exists():
            store.meta = Meta(**json.loads(meta_path.read_text()))
        store.follow()
        return store

    def follow(self) -> int:
        """Read records appended since the last load()/follow(). Returns the count.

        Only complete lines (terminated by a newline) are consumed, so a
        crash-interrupted partial write at the tail is left for a later call
        once its writer completes it. A malformed *complete* line is real
        corruption and raises — for hour-partitioned streams that happens at
        the first windowed read of the bad partition, since those parse
        lazily; here only already-cached partition blocks refresh.
        """
        num_new = 0
        for stream in self.records:
            path = self.dir / stream.filename
            if not path.exists():
                continue
            complete_lines = _read_complete_lines(path, self._offsets[stream])
            if not complete_lines:
                continue
            record_type = _RECORD_TYPE_OF_STREAM[stream]
            for line in complete_lines.splitlines():
                try:
                    self.records[stream].append(record_type.from_dict(json.loads(line)))
                except (json.JSONDecodeError, TypeError, KeyError) as e:
                    raise ValueError(
                        f"corrupt record in {path} near byte {self._offsets[stream]}: {line[:200]!r}"
                    ) from e
                num_new += 1
            self._offsets[stream] += len(complete_lines)
        for reader in self._readers.values():
            num_new += reader.refresh_cached()
        return num_new

    def _parse_columnar(self, stream: Stream, raw: bytes, path: Path, offset: int) -> pl.DataFrame:
        schema = self.FRAME_SCHEMAS[stream]
        try:
            frame = pl.read_ndjson(io.BytesIO(raw))
            if stream is Stream.ENGINE_SERIES:
                # all-empty labels: read_ndjson drops the column entirely
                dtype = frame.schema.get("labels")
                empty = dtype is None or dtype == pl.Null or (isinstance(dtype, pl.Struct) and not dtype.fields)
                # struct schemas unify per chunk (same-writer key order is stable,
                # so equal label dicts encode to equal strings within a store)
                encoded = pl.lit("{}") if empty else pl.col("labels").struct.json_encode()
                frame = frame.with_columns(encoded.alias("labels_json")).drop("labels", strict=False)
            if set(frame.columns) != set(schema):
                raise ValueError(f"fields {sorted(frame.columns)} != schema {sorted(schema)}")
            return frame.select([pl.col(name).cast(dtype) for name, dtype in schema.items()])
        except (pl.exceptions.PolarsError, ValueError) as e:
            raise ValueError(f"corrupt record in {path} near byte {offset}: {e}") from e

    def _parse_object_lines(self, record_type: type[Record], raw: bytes, path: Path, offset: int) -> list[Record]:
        events = []
        for line in raw.splitlines():
            try:
                events.append(record_type.from_dict(json.loads(line)))
            except (json.JSONDecodeError, TypeError, KeyError) as e:
                raise ValueError(f"corrupt record in {path} near byte {offset}: {line[:200]!r}") from e
        return events

    def trajectory_events(self, t0: float | None = None, t1: float | None = None) -> list[TrajectoryEvent]:
        """Lifecycle events in [t0, t1], keyed by emission ts (no slack here —
        the consuming-step join and its lookback window live in the reader)."""
        return self._window_records(self._readers[Stream.TRAJECTORIES].window(t0, t1), t0, t1)

    @staticmethod
    def _window_records(events: list[TrajectoryEvent], t0: float | None, t1: float | None) -> list[TrajectoryEvent]:
        return [e for e in events if (t0 is None or e.ts >= t0) and (t1 is None or e.ts <= t1)]

    def trajectory_lanes(
        self,
        *,
        t0: float | None = None,
        t1: float | None = None,
        sample_indices: set[int] | None = None,
    ) -> list[dict]:
        """Per-sample lifecycle assembly for the batch-anatomy swimlanes:
        gen/tool segments paired by (kind, turn), attempt windows, and the
        version span observed across segments. A start without an end (still
        running, or clipped by the window) yields t1=None and vice versa."""
        grouped: dict[int, list[TrajectoryEvent]] = {}
        for event in self.trajectory_events(t0, t1):
            if sample_indices is not None and event.sample_index not in sample_indices:
                continue
            grouped.setdefault(event.sample_index, []).append(event)

        span_kinds = {
            TrajectoryEventKind.GEN_START: ("gen", True),
            TrajectoryEventKind.GEN_END: ("gen", False),
            TrajectoryEventKind.TOOL_START: ("tool", True),
            TrajectoryEventKind.TOOL_END: ("tool", False),
        }
        lanes = []
        for index, events in grouped.items():
            events = _dedupe_events(sorted(events, key=lambda e: e.ts))
            segments: list[dict] = []
            # a (kind, turn) key repeats once a compacted trajectory restarts its turn count, so
            # spans open per key in a FIFO and an end closes the oldest one still open
            open_spans: dict[tuple[str, int], collections.deque[dict]] = collections.defaultdict(collections.deque)
            # branches forked from one session node share the start their split samples report
            # once; an end left without an open start belongs to such a branch
            last_start_ts: dict[tuple[str, int], float] = {}
            attempts: list[dict] = []
            attempt_t0: float | None = None
            status = ""
            versions = sorted({int(e.weight_version) for e in events if e.weight_version.isdigit()})
            for event in events:
                if event.kind == TrajectoryEventKind.ATTEMPT_START:
                    attempt_t0 = event.ts
                    last_start_ts.clear()
                elif event.kind == TrajectoryEventKind.ATTEMPT_END:
                    attempts.append(dict(t0=attempt_t0, t1=event.ts))
                    attempt_t0 = None
                    status = event.detail or status
                    # an attempt ending closes whatever it left open: the
                    # single-turn path emits no gen_end (generation ends WITH
                    # the attempt), and an abort mid-turn stops right here —
                    # dangling spans must not render to the consume line
                    for segment in (segment for queue in open_spans.values() for segment in queue):
                        segment["t1"] = event.ts
                        # coarse gen spans open before the first turn finished,
                        # so their start event predates any weight_version; the
                        # attempt_end event carries the version that generated them
                        if not segment["weight_version"]:
                            segment["weight_version"] = event.weight_version
                    open_spans.clear()
                else:
                    base, is_start = span_kinds[TrajectoryEventKind(event.kind)]
                    if is_start:
                        segment = dict(
                            kind=base, t0=event.ts, t1=None, turn=event.turn, weight_version=event.weight_version
                        )
                        open_spans[(base, event.turn)].append(segment)
                        last_start_ts[(base, event.turn)] = event.ts
                        segments.append(segment)
                    else:
                        queue = open_spans[(base, event.turn)]
                        segment = queue.popleft() if queue else None
                        if segment is None:
                            segments.append(
                                dict(
                                    kind=base,
                                    t0=last_start_ts.get((base, event.turn)),
                                    t1=event.ts,
                                    turn=event.turn,
                                    weight_version=event.weight_version,
                                )
                            )
                        else:
                            segment["t1"] = event.ts
                            segment["weight_version"] = event.weight_version or segment["weight_version"]
            if attempt_t0 is not None:
                attempts.append(dict(t0=attempt_t0, t1=None))  # attempt still running
            if any(segment["turn"] > 0 for segment in segments if segment["kind"] == "gen"):
                # per-turn spans (multi_turn / agentic) supersede the coarse
                # attempt-level gen span the generate_and_rm probe emits
                segments = [s for s in segments if not (s["kind"] == "gen" and s["turn"] < 0)]
            lanes.append(
                dict(
                    sample_index=index,
                    group_index=events[0].group_index,
                    first_ts=events[0].ts,
                    last_ts=events[-1].ts,
                    segments=segments,
                    attempts=attempts,
                    status=status,
                    versions=versions,
                )
            )
        lanes.sort(key=lambda lane: lane["first_ts"])
        return lanes

    def phase_events(self, t0: float | None = None, t1: float | None = None) -> list[PhaseEvent]:
        """Unexpanded phase events for [t0, t1] (not the lane-resolved view):
        closed intervals that can overlap the window, every interval still open,
        and every closed interval longer than ``MAX_WINDOW_S``. An open marker
        whose close has landed is not returned; ``iter_records`` has the raw rows."""
        return self._phase_events(t0, t1)

    def _phase_events(self, t0: float | None, t1: float | None) -> list[PhaseEvent]:
        """Closed intervals that can overlap [t0, t1], every interval still open,
        and every closed interval longer than ``MAX_WINDOW_S``. Closes key by end
        hour, so none ending at or after t0 sits in an earlier partition, and the
        upper slack reaches every interval up to ``MAX_WINDOW_S`` long; longer
        ones come from the index alone, so none is returned twice."""
        upper = None if t1 is None else t1 + self.MAX_WINDOW_S
        closed = [
            event
            for event in self._readers[Stream.PHASES].window(t0, upper)
            if not event.open and event.t1 - event.t0 <= self.MAX_WINDOW_S
        ]
        return closed + self._phase_index.events()

    def open_phase_events(self) -> list[PhaseEvent]:
        """Every phase interval opened and not yet closed, however old."""
        return [event for event in self._phase_index.events() if event.open]

    def recent_closed_phase_durations(self, *, since_t0: float) -> dict[str, list[float]]:
        """Each phase's most recent closed durations, of intervals that began at
        or after ``since_t0``, however long ago they closed."""
        return self._phase_index.recent_closed_durations(since_t0=since_t0)

    def has_stream(self, stream: Stream) -> bool:
        if stream in self.PARTITIONED_STREAMS:
            return self._readers[stream].has_data()
        return bool(self.records[stream])

    def iter_records(self, stream: Stream) -> list[Record]:
        """Records as dataclass objects — slow materialization for tests/tools."""
        if stream is Stream.GPU_UTIL:
            frame = self._readers[stream].window(None, None)
            return [GpuSample(**row) for row in frame.iter_rows(named=True)]
        if stream is Stream.ENGINE_SERIES:
            return [
                EngineSample(
                    ts=row["ts"],
                    addr=row["addr"],
                    metric=row["metric"],
                    labels={k: v for k, v in json.loads(row["labels_json"]).items() if v is not None},
                    value=row["value"],
                )
                for frame in self._readers[stream].window(None, None).values()
                for row in frame.iter_rows(named=True)
            ]
        if stream is Stream.PHASES:
            return list(self._readers[stream].window(None, None))
        if stream is Stream.TRAJECTORIES:
            return self.trajectory_events()
        if stream is Stream.GPU_PROCESSES:
            return [GpuProcessSample(**row) for row in self._readers[stream].window(None, None).iter_rows(named=True)]
        return list(self.records[stream])

    @staticmethod
    def _window(frame: pl.DataFrame, t0: float | None, t1: float | None) -> pl.DataFrame:
        if t0 is not None:
            frame = frame.filter(pl.col("ts") >= t0)
        if t1 is not None:
            frame = frame.filter(pl.col("ts") <= t1)
        return frame

    # ------------------------------- queries --------------------------------

    def metric_keys(self) -> list[str]:
        keys: set[str] = set()
        for record in self.records[Stream.METRICS]:
            keys.update(record.metrics.keys())
        return sorted(keys)

    def step_keys(self) -> list[str]:
        return sorted({r.step_key for r in self.records[Stream.METRICS] if r.step_key is not None})

    def step_key_of_metric_key(self) -> dict[str, str]:
        ans: dict[str, str] = {}
        for record in self.records[Stream.METRICS]:
            if record.step_key is None:
                continue
            for key in record.metrics:
                ans[key] = record.step_key
        return ans

    def metric_series(
        self, keys: list[str], *, x_key: str, t0: float | None = None, t1: float | None = None
    ) -> dict[str, dict[str, list]]:
        """Series for each key, restricted to records logged against ``x_key``
        (e.g. "rollout/step") so values from different step axes never mix."""
        out: dict[str, dict[str, list]] = {k: {"x": [], "y": [], "ts": []} for k in keys}
        for record in self.records[Stream.METRICS]:
            if record.step_key != x_key:
                continue
            if (t0 is not None and record.ts < t0) or (t1 is not None and record.ts > t1):
                continue
            for k in keys:
                if k in record.metrics:
                    series = out[k]
                    series["x"].append(record.step)
                    series["y"].append(record.metrics[k])
                    series["ts"].append(record.ts)
        return out

    def time_range(self) -> tuple[float, float] | None:
        stamps = [ts for records in self.records.values() for record in records for ts in record.timestamps()]
        for reader in self._readers.values():
            stamps.extend(reader.edge_stamps())
        if not stamps:
            return None
        return min(stamps), max(stamps)

    # --------------------------- timeline queries ---------------------------

    def lanes(self) -> list[dict]:
        """Every (node, gpu) seen in any stream — one timeline lane each."""
        return [dict(node=entry["node"], gpu=entry["gpu"], index=entry["index"]) for entry in self.lane_index()]

    def topology_windows(self) -> list[dict]:
        """Engine topology snapshots with validity windows: snapshot N is valid
        [ts_N, ts_{N+1}); the last one is open-ended (t1=None)."""
        snapshots = sorted(self.records[Stream.TOPOLOGY], key=lambda s: s.ts)
        return [
            dict(
                t0=snapshot.ts,
                t1=snapshots[i + 1].ts if i + 1 < len(snapshots) else None,
                engines=[asdict(engine) for engine in snapshot.engines],
            )
            for i, snapshot in enumerate(snapshots)
        ]

    def latest_data_buffer_length(self) -> int | None:
        """Most recent ``RolloutDataSourceWithBuffer`` buffer length, or None
        when the run's data source never reported one (plain RolloutDataSource,
        or a dump predating this probe)."""
        records = self.records[Stream.DATA_BUFFER]
        return records[-1].length if records else None

    def phases_by_lane(
        self, *, t0: float | None = None, t1: float | None = None, lanes: set[tuple[str, int]] | None = None
    ) -> list[dict]:
        """Phase intervals resolved onto (node, gpu) lanes.

        Train-side events carry their own GPUs. ``rollout_manager`` events have
        none — the manager is a GPU-less driver process — so they are expanded
        onto every GPU of every rollout engine, clipped at topology-window
        boundaries (an engine restart mid-rollout splits the painted interval).
        """

        def overlaps(a0: float, a1: float) -> bool:
            return (t1 is None or a0 < t1) and (t0 is None or a1 > t0)

        # resolve OPEN intervals (Timer.start markers): a closing event with
        # the real t1 supersedes its open twin; a still-open one is clipped to
        # the newest data timestamp so it renders as a growing in-progress band
        events = list(self._phase_events(t0, t1))
        closed = {(e.node, e.rank, e.name, e.t0) for e in events if not e.open}
        edge = (self.time_range() or (0.0, 0.0))[1]
        events = [
            replace(e, t1=max(edge, e.t0)) if e.open else e
            for e in events
            if not (e.open and (e.node, e.rank, e.name, e.t0) in closed)
        ]

        out = []
        windows = self.topology_windows()
        for event in events:
            if not overlaps(event.t0, event.t1):
                continue
            if event.role == Role.ROLLOUT_MANAGER:
                for window in windows:
                    clip0 = max(event.t0, window["t0"])
                    if event.t1 < 0:
                        # still-open interval: extends to the window edge (the
                        # renderer draws open t1=-1 through to "now")
                        clip1 = -1.0 if window["t1"] is None else window["t1"]
                    else:
                        clip1 = event.t1 if window["t1"] is None else min(event.t1, window["t1"])
                    if clip1 >= 0 and clip0 >= clip1:
                        continue
                    covered = {(node, gpu) for engine in window["engines"] for node, gpu in engine["gpus"]}
                    if not covered:
                        # External engines register without GPU identity; fall
                        # back to every known lane on the engines' nodes.
                        engine_nodes = {_engine_host(engine["addr"]) for engine in window["engines"]}
                        covered = {
                            (lane["node"], lane["gpu"]) for lane in self.lanes() if lane["node"] in engine_nodes
                        }
                    if lanes is not None:
                        covered &= lanes
                    for node, gpu in sorted(covered):
                        out.append(
                            dict(
                                name=event.name,
                                t0=clip0,
                                t1=clip1,
                                node=node,
                                gpu=gpu,
                                rank=event.rank,
                                role=event.role,
                            )
                        )
            else:
                for gpu in event.gpus:
                    if lanes is not None and (event.node, gpu) not in lanes:
                        continue
                    out.append(
                        dict(
                            name=event.name,
                            t0=event.t0,
                            t1=event.t1,
                            node=event.node,
                            gpu=gpu,
                            rank=event.rank,
                            role=event.role,
                        )
                    )
        # synthesize the initialize band: from collector start (meta.start_ts)
        # to each lane's first observed event — model loading / engine startup
        # has GPU util but no Timer instrumentation. Only when the window
        # covers the run start: a later window's first event is not the
        # lane's first event ever
        if self.meta is not None and (t0 is None or t0 <= self.meta.start_ts):
            first_event: dict[tuple[str, int], float] = {}
            for event in out:
                key = (event["node"], event["gpu"])
                first_event[key] = min(first_event.get(key, float("inf")), event["t0"])
            for (node, gpu), first_t0 in first_event.items():
                if lanes is not None and (node, gpu) not in lanes:
                    continue
                if first_t0 > self.meta.start_ts and overlaps(self.meta.start_ts, first_t0):
                    out.append(
                        dict(
                            name=INITIALIZE_PHASE,
                            t0=self.meta.start_ts,
                            t1=first_t0,
                            node=node,
                            gpu=gpu,
                            rank=-1,
                            role=Role.DERIVED,
                        )
                    )
        out.sort(key=lambda e: (e["node"], e["gpu"], e["t0"]))
        return out

    def gpu_series(
        self,
        *,
        t0: float | None = None,
        t1: float | None = None,
        max_points: int = 2000,
        lanes: set[tuple[str, int]] | None = None,
    ) -> dict[str, dict]:
        """Per-lane NVML series, min/max-downsampled on util (the primary
        signal); mem/power take the same indices so all arrays stay aligned."""
        frame = self._window(self._readers[Stream.GPU_UTIL].window(t0, t1), t0, t1)
        out = {}
        for (node, gpu), part in sorted(frame.partition_by(["node", "gpu"], as_dict=True).items()):
            if lanes is not None and (node, gpu) not in lanes:
                continue
            part = part.sort("ts")
            util = part["util"].to_numpy()
            indices, _ = minmax_downsample(np.arange(part.height), util, max_points)
            out[f"{node}:{gpu}"] = dict(
                ts=part["ts"].to_numpy()[indices].tolist(),
                util=util[indices].tolist(),
                mem_mb=part["mem_mb"].to_numpy()[indices].tolist(),
                power_w=part["power_w"].to_numpy()[indices].tolist(),
            )
        return out

    def gpu_processes(
        self, *, t0: float | None = None, t1: float | None = None, lanes: set[tuple[str, int]] | None = None
    ) -> list[dict]:
        """Per-process memory snapshots in [t0, t1] (coarser cadence than
        ``gpu_series``): the timeline hover resolves the nearest snapshot per
        lane client-side, same as it already does for the util/mem series."""
        frame = self._window(self._readers[Stream.GPU_PROCESSES].window(t0, t1), t0, t1)
        if lanes is not None:
            selected_lanes = pl.DataFrame(sorted(lanes), schema=dict(node=pl.String, gpu=pl.Int64), orient="row")
            frame = frame.join(selected_lanes, on=["node", "gpu"], how="semi")
        return frame.to_dicts()

    # cumulative engine families are stored raw; the catalog exposes them as
    # per-interval derived series instead
    ENGINE_RATE_METRICS: ClassVar[dict[str, str]] = {
        "sglang_prompt_tokens_per_s": "sglang_prompt_tokens_total",
        "sglang_generation_tokens_per_s": "sglang_generation_tokens_total",
        "sglang_requests_per_s": "sglang_num_requests_total",
        "sglang_aborted_requests_per_s": "sglang_num_aborted_requests_total",
    }
    ENGINE_MEAN_METRICS: ClassVar[dict[str, str]] = {
        "sglang_ttft_mean_s": "sglang_time_to_first_token_seconds",
        "sglang_inter_token_latency_mean_s": "sglang_inter_token_latency_seconds",
        "sglang_time_per_output_token_mean_s": "sglang_time_per_output_token_seconds",
        "sglang_e2e_latency_mean_s": "sglang_e2e_request_latency_seconds",
    }
    _CUMULATIVE_SUFFIXES: ClassVar[tuple[str, ...]] = ("_total", "_sum", "_count")

    # engine-level aggregation across dp ranks: intensive metrics average,
    # everything else (queue depths, throughputs, cumulative counters) sums
    ENGINE_MEAN_AGGREGATED_METRICS: ClassVar[frozenset[str]] = frozenset(
        {"sglang_token_usage", "sglang_cache_hit_rate", "sglang_kv_transfer_latency_ms"}
    )

    def newest_engine_scrape_ts(self) -> float | None:
        stamps = self._readers[Stream.ENGINE_SERIES].edge_stamps()
        return max(stamps) if stamps else None

    def engine_metric_names(self) -> list[str]:
        """Distinct scraped engine metrics — the L0 sglang category catalog.

        Read from ``engine_catalog.json``; a dir without a usable one falls
        back to the run-long view."""
        raw = _read_engine_catalog(self.dir / self.ENGINE_CATALOG_FILENAME)
        if raw is None:
            raw = set(self._thinned_engine_series.kept_scrapes()[0].get_column("metric").unique())
        names = {name for name in raw if not name.endswith(self._CUMULATIVE_SUFFIXES)}
        names.update(derived for derived, base in self.ENGINE_RATE_METRICS.items() if base in raw)
        names.update(
            derived
            for derived, base in self.ENGINE_MEAN_METRICS.items()
            if base + "_sum" in raw and base + "_count" in raw
        )
        return sorted(names)

    def engine_series(
        self,
        metric: str,
        *,
        t0: float | None = None,
        t1: float | None = None,
        max_points: int = 2000,
        per_dp_rank: bool = False,
        addrs: set[str] | None = None,
    ) -> list[dict]:
        """One series per (engine addr, label set) for the given metric,
        restricted to ``addrs`` when given (None = every engine).

        By default per-dp-rank samples (dp-attention engines export one per
        rank) are folded into one engine-level series — summed, or averaged
        for ``ENGINE_MEAN_AGGREGATED_METRICS``; ``per_dp_rank=True`` keeps
        them apart, with ``dp_rank`` in each series' labels.

        Derived names (``ENGINE_RATE_METRICS`` / ``ENGINE_MEAN_METRICS``) are
        computed from adjacent raw cumulative samples; a counter reset or an
        interval without completions leaves a gap, never a fabricated value."""

        def parts(raw_metric: str) -> dict[tuple[str, str], pl.DataFrame]:
            return self._engine_parts(raw_metric, t0, t1, per_dp_rank=per_dp_rank, addrs=addrs)

        if metric in self.ENGINE_RATE_METRICS:
            return self._derived_series(parts(self.ENGINE_RATE_METRICS[metric]), None, max_points)
        if metric in self.ENGINE_MEAN_METRICS:
            base = self.ENGINE_MEAN_METRICS[metric]
            return self._derived_series(parts(base + "_sum"), parts(base + "_count"), max_points)
        out = []
        for (addr, labels_json), part in parts(metric).items():
            ts, values = stride_downsample(part["ts"].to_numpy(), part["value"].to_numpy(), max_points)
            out.append(dict(addr=addr, labels=_engine_labels(labels_json), ts=ts.tolist(), value=values.tolist()))
        return out

    def _engine_parts(
        self, metric: str, t0: float | None, t1: float | None, *, per_dp_rank: bool, addrs: set[str] | None
    ) -> dict[tuple[str, str], pl.DataFrame]:
        if t0 is None and t1 is None:
            parts = self._engine_parts_cached(metric, per_dp_rank)
            return parts if addrs is None else {key: part for key, part in parts.items() if key[0] in addrs}
        frames_by_metric = self._readers[Stream.ENGINE_SERIES].window(t0, t1)
        empty = pl.DataFrame(schema=self.FRAME_SCHEMAS[Stream.ENGINE_SERIES])
        frame = self._window(frames_by_metric.get(metric, empty), t0, t1)
        if addrs is not None:
            frame = frame.filter(pl.col("addr").is_in(sorted(addrs)))
        if not per_dp_rank:
            frame = self._fold_dp_ranks(frame, metric)
        return {
            key: part.sort("ts")
            for key, part in sorted(frame.partition_by(["addr", "labels_json"], as_dict=True).items())
        }

    def _fold_dp_ranks(self, frame: pl.DataFrame, metric: str) -> pl.DataFrame:
        """Engine-level view: collapse per-dp-rank samples — including
        same-tick duplicates from dumps written before ``dp_rank`` was kept —
        into one value per (addr, ts). Ranks share a scrape ts (one fetch per
        engine yields every rank's sample), so grouping on ts is exact."""
        if frame.is_empty():
            return frame
        # also drop nulls: chunk-level struct unification pads absent labels
        # with null, which would otherwise split one logical series
        stripped = {
            labels_json: json.dumps(
                {k: v for k, v in json.loads(labels_json).items() if k != "dp_rank" and v is not None},
                sort_keys=True,
            )
            for labels_json in frame["labels_json"].unique()
        }
        frame = frame.with_columns(pl.col("labels_json").replace_strict(stripped))
        agg = pl.col("value").mean() if metric in self.ENGINE_MEAN_AGGREGATED_METRICS else pl.col("value").sum()
        return frame.group_by(["ts", "addr", "metric", "labels_json"]).agg(agg.alias("value"))

    def _engine_parts_cached(self, metric: str, per_dp_rank: bool) -> dict[tuple[str, str], pl.DataFrame]:
        frame, version = self._thinned_engine_series.kept_scrapes()
        with self._engine_parts_lock:
            if version != self._engine_parts_version:
                self._engine_parts_cache = {}
                self._engine_parts_version = version
            cache_key = (metric, per_dp_rank)
            parts = self._engine_parts_cache.get(cache_key)
        if parts is None:
            frame = frame.filter(pl.col("metric") == metric)
            if not per_dp_rank:
                frame = self._fold_dp_ranks(frame, metric)
            parts = {
                key: part.sort("ts")
                for key, part in sorted(frame.partition_by(["addr", "labels_json"], as_dict=True).items())
            }
            with self._engine_parts_lock:
                if version == self._engine_parts_version:
                    self._engine_parts_cache[cache_key] = parts
        return parts

    def _derived_series(self, num_parts, den_parts, max_points: int) -> list[dict]:
        """Per-interval derivative: rate when ``den_parts`` is None (dt as the
        denominator), else delta(num)/delta(den) joined on scrape timestamps."""
        out = []
        for (addr, labels_json), num in num_parts.items():
            ts = num["ts"].to_numpy()
            values = num["value"].to_numpy()
            if den_parts is None:
                den_ts, den_values = ts, None
            else:
                den = den_parts.get((addr, labels_json))
                if den is None:
                    continue
                den_ts, den_values = den["ts"].to_numpy(), den["value"].to_numpy()
                shared, num_idx, den_idx = np.intersect1d(ts, den_ts, return_indices=True)
                ts, values, den_values = shared, values[num_idx], den_values[den_idx]
            if len(ts) < 2:
                continue
            d_num = np.diff(values)
            d_den = np.diff(ts) if den_values is None else np.diff(den_values)
            keep = (d_num >= 0) & (d_den > 0)
            point_ts, point_values = ts[1:][keep], d_num[keep] / d_den[keep]
            if not len(point_ts):
                continue
            point_ts, point_values = stride_downsample(point_ts, point_values, max_points)
            out.append(
                dict(addr=addr, labels=_engine_labels(labels_json), ts=point_ts.tolist(), value=point_values.tolist())
            )
        return out

    def engine_addrs_on_lanes(self, lanes: set[tuple[str, int]]) -> set[str]:
        """Engines that ever ran on one of ``lanes``. External engines register
        without GPU identity and match by their addr's host, as in ``phases_by_lane``."""
        addrs = set()
        for window in self.topology_windows():
            for engine in window["engines"]:
                if engine["gpus"]:
                    if any((node, gpu) in lanes for node, gpu in engine["gpus"]):
                        addrs.add(engine["addr"])
                elif any(node == _engine_host(engine["addr"]) for node, _ in lanes):
                    addrs.add(engine["addr"])
        return addrs

    def lane_index(self) -> list[dict]:
        """Per-lane metadata for selection resolution: train ranks observed on
        the lane, engine addrs that ever covered it, and derived roles.

        Reads ``lane_catalog.json`` (merge-written at flush time) when
        present; a legacy dir without one falls back to a full-stream scan.
        """
        path = self.dir / self.CATALOG_FILENAME
        if path.exists():
            lanes = json.loads(path.read_text())["lanes"]
            out = []
            for key, entry in lanes.items():
                node, _, gpu = key.rpartition(":")
                out.append(
                    dict(
                        node=node,
                        gpu=int(gpu),
                        ranks=entry["ranks"],
                        engine_addrs=entry["engine_addrs"],
                        roles=entry["roles"],
                    )
                )
            out.sort(key=lambda entry: (entry["node"], entry["gpu"]))
            for i, entry in enumerate(out):
                entry["index"] = i
            return out

        seen: set[tuple[str, int]] = set(
            self._readers[Stream.GPU_UTIL].window(None, None).select("node", "gpu").unique().iter_rows()
        )
        events = self._phase_events(None, None)
        for event in events:
            for gpu in event.gpus:
                seen.add((event.node, gpu))
        for snapshot in self.records[Stream.TOPOLOGY]:
            for engine in snapshot.engines:
                for node, gpu in engine.gpus:
                    seen.add((node, gpu))
        info: dict[tuple[str, int], dict] = {
            (node, gpu): dict(node=node, gpu=gpu, ranks=set(), engine_addrs=set(), roles=set())
            for node, gpu in sorted(seen)
        }
        for event in events:
            if event.role != Role.TRAIN:
                continue
            for gpu in event.gpus:
                entry = info.get((event.node, gpu))
                if entry is not None:
                    entry["roles"].add(Role.TRAIN.value)
                    if event.rank >= 0:
                        entry["ranks"].add(event.rank)
        for snapshot in self.records[Stream.TOPOLOGY]:
            for engine in snapshot.engines:
                for node, gpu in engine.gpus:
                    entry = info.get((node, gpu))
                    if entry is not None:
                        entry["roles"].add("rollout")
                        entry["engine_addrs"].add(engine.addr)
        return [
            dict(
                node=entry["node"],
                gpu=entry["gpu"],
                index=i,
                ranks=sorted(entry["ranks"]),
                engine_addrs=sorted(entry["engine_addrs"]),
                roles=sorted(entry["roles"]),
            )
            for i, entry in enumerate(info.values())
        ]

    def resolve_lanes(self, grammar: str | None) -> set[tuple[str, int]] | None:
        """Parse the lane-selection grammar into a lane set (None = all lanes).

        Comma-separated selectors: ``rank:5`` / ``rank:0-7`` (train ranks),
        ``g:5`` / ``g:0-31`` (global lane numbers), ``node:<ip>``,
        ``gpu:<node>:<index>``, ``engine:<addr substring>``,
        ``role:train`` / ``role:rollout``, ``every:<stride>`` (equidistant
        global-index sampling), or ``all``. Unknown selector syntax
        raises; a valid selector matching nothing selects nothing.
        """
        if grammar is None or grammar.strip() in ("", "all"):
            return None
        index = self.lane_index()
        selected: set[tuple[str, int]] = set()
        for raw_token in grammar.split(","):
            token = raw_token.strip()
            if not token:
                continue
            kind, _, value = token.partition(":")
            if not value:
                raise ValueError(f"bad lane selector {token!r}: expected kind:value")
            if kind == "rank":
                lo, _, hi = value.partition("-")
                ranks = set(range(int(lo), int(hi if hi else lo) + 1))
                selected |= {(e["node"], e["gpu"]) for e in index if ranks & set(e["ranks"])}
            elif kind == "g":
                # cluster-global lane numbers (the g{index} labels on every view)
                lo, _, hi = value.partition("-")
                positions = set(range(int(lo), int(hi if hi else lo) + 1))
                selected |= {(e["node"], e["gpu"]) for e in index if e["index"] in positions}
            elif kind == "node":
                selected |= {(e["node"], e["gpu"]) for e in index if e["node"] == value}
            elif kind == "gpu":
                node, _, gpu = value.rpartition(":")
                if not node:
                    raise ValueError(f"bad lane selector {token!r}: expected gpu:<node>:<index>")
                selected.add((node, int(gpu)))
            elif kind == "engine":
                selected |= {(e["node"], e["gpu"]) for e in index if any(value in a for a in e["engine_addrs"])}
            elif kind == "every":
                stride = int(value)
                if stride <= 0:
                    raise ValueError(f"bad lane selector {token!r}: stride must be positive")
                selected |= {(e["node"], e["gpu"]) for e in index if e["index"] % stride == 0}
            elif kind == "role":
                if value not in ("train", "rollout"):
                    raise ValueError(f"bad lane selector {token!r}: role must be train or rollout")
                selected |= {(e["node"], e["gpu"]) for e in index if value in e["roles"]}
            else:
                raise ValueError(f"unknown lane selector kind {kind!r} in {token!r}")
        return selected

    HEATMAP_MAGNITUDE_FIELDS: ClassVar[tuple[str, ...]] = ("util", "mem_mb", "power_w")

    def heatmap(
        self,
        metric: str,
        *,
        t0: float | None = None,
        t1: float | None = None,
        x_buckets: int = 1200,
        lanes: set[tuple[str, int]] | None = None,
    ) -> dict:
        """Rank-carpet matrix: one uint8 cell per (lane, time bucket).

        Magnitude metrics take the bucket MAX (activity must not average away);
        ``phase`` paints the covering phase id with non-idle winning over idle.
        Returns rows metadata + the raw bytes; the server frames it as binary.
        """
        assert x_buckets >= 2, f"{x_buckets=}"
        window = self.time_range()
        if window is None:
            return dict(
                rows=[], x_buckets=x_buckets, t0=0.0, t1=0.0, metric=metric, values=b"", scale=None, palette=None
            )
        t0 = window[0] if t0 is None else t0
        t1 = window[1] if t1 is None else t1
        assert t1 > t0, f"empty heatmap window [{t0}, {t1})"
        if metric == "lifecycle":
            return self._lifecycle_heatmap(t0, t1, x_buckets)
        rows = [
            dict(node=entry["node"], gpu=entry["gpu"], index=entry["index"], roles=entry["roles"])
            for entry in self.lane_index()
            if lanes is None or (entry["node"], entry["gpu"]) in lanes
        ]
        row_of = {(lane["node"], lane["gpu"]): i for i, lane in enumerate(rows)}
        matrix = np.zeros((len(rows), x_buckets), dtype=np.uint8)
        span = t1 - t0

        def bucket(ts: float) -> int:
            return min(x_buckets - 1, max(0, int((ts - t0) / span * x_buckets)))

        if metric in self.HEATMAP_MAGNITUDE_FIELDS:
            frame = self._window(self._readers[Stream.GPU_UTIL].window(t0, t1), t0, t1)
            values = np.zeros((len(rows), x_buckets))
            filled = np.zeros((len(rows), x_buckets), dtype=bool)
            for (node, gpu), part in frame.partition_by(["node", "gpu"], as_dict=True).items():
                row = row_of.get((node, gpu))
                if row is None:
                    continue
                buckets = np.clip(((part["ts"].to_numpy() - t0) / span * x_buckets).astype(np.int64), 0, x_buckets - 1)
                np.maximum.at(values[row], buckets, part[metric].to_numpy().astype(float))
                filled[row, buckets] = True
            peak = float(values[filled].max()) if filled.any() else 1.0
            scale = dict(max=100.0 if metric == "util" else peak)
            cell = np.minimum(255, (values[filled] / scale["max"] * 255).astype(np.int64))
            matrix[filled] = cell.astype(np.uint8)
            return dict(
                rows=rows,
                x_buckets=x_buckets,
                t0=t0,
                t1=t1,
                metric=metric,
                values=matrix.tobytes(),
                scale=scale,
                palette=None,
            )

        if metric != "phase":
            raise ValueError(f"unknown heatmap metric {metric!r}")
        idle = {INITIALIZE_PHASE, "train_wait", "sleep"}
        events = self.phases_by_lane(t0=t0, t1=t1, lanes=lanes)
        names = sorted({e["name"] for e in events})
        palette = [""] + names  # id 0 = no phase observed
        phase_id = {name: i + 1 for i, name in enumerate(names)}
        # idle painted first so any active phase in the same bucket wins
        for event in sorted(events, key=lambda e: e["name"] not in idle):
            row = row_of.get((event["node"], event["gpu"]))
            if row is None:
                continue
            b0 = bucket(max(event["t0"], t0))
            b1 = bucket(min(event["t1"], t1))
            matrix[row, b0 : b1 + 1] = phase_id[event["name"]]
        return dict(
            rows=rows,
            x_buckets=x_buckets,
            t0=t0,
            t1=t1,
            metric=metric,
            values=matrix.tobytes(),
            scale=None,
            palette=palette,
        )

    LIFECYCLE_PALETTE: ClassVar[tuple[str, ...]] = ("", "queue", "generating", "tool_wait")
    LIFECYCLE_MAX_ROWS: ClassVar[int] = 1024  # y-cap: thousands of samples must not explode the canvas

    def _lifecycle_heatmap(self, t0: float, t1: float, x_buckets: int) -> dict:
        """Run-wide trajectory carpet: y = samples ordered by first event,
        color = lifecycle state. Queue paints attempt windows first so gen and
        tool segments win the shared buckets. Rows cap at LIFECYCLE_MAX_ROWS
        (submit order, earliest kept); ``rows_total`` reports the uncapped
        count so the frontend can say "showing N/M"."""
        all_lanes = self.trajectory_lanes(t0=t0, t1=t1)
        lanes = all_lanes[: self.LIFECYCLE_MAX_ROWS]
        matrix = np.zeros((len(lanes), x_buckets), dtype=np.uint8)
        span = t1 - t0
        state_id = {name: i for i, name in enumerate(self.LIFECYCLE_PALETTE)}

        def bucket(ts: float) -> int:
            return min(x_buckets - 1, max(0, int((ts - t0) / span * x_buckets)))

        for row, lane in enumerate(lanes):
            for attempt in lane["attempts"]:
                matrix[row, bucket(attempt["t0"] or t0) : bucket(attempt["t1"] or t1) + 1] = state_id["queue"]
            for segment in lane["segments"]:
                cell = state_id["generating" if segment["kind"] == "gen" else "tool_wait"]
                matrix[row, bucket(segment["t0"] or t0) : bucket(segment["t1"] or t1) + 1] = cell
        rows = [dict(sample_index=lane["sample_index"], group_index=lane["group_index"]) for lane in lanes]
        return dict(
            rows=rows,
            rows_total=len(all_lanes),
            x_buckets=x_buckets,
            t0=t0,
            t1=t1,
            metric="lifecycle",
            values=matrix.tobytes(),
            scale=None,
            palette=list(self.LIFECYCLE_PALETTE),
        )

    def fleet(self, *, t0: float | None = None, t1: float | None = None, x_buckets: int = 600) -> dict:
        """Scale-invariant fleet overview: per-bucket phase composition
        (fraction of lanes in each phase) and the util distribution band
        across all lanes. Payload size is O(x_buckets), never O(lanes)."""
        phase = self.heatmap("phase", t0=t0, t1=t1, x_buckets=x_buckets)
        palette = phase["palette"] or []
        n_rows = len(phase["rows"])
        composition = {}
        if n_rows and palette:
            matrix = np.frombuffer(phase["values"], dtype=np.uint8).reshape(n_rows, x_buckets)
            for pid, name in enumerate(palette):
                fractions = (matrix == pid).sum(axis=0) / n_rows
                composition[name or "none"] = [round(float(v), 4) for v in fractions]

        band = dict(p10=[None] * x_buckets, p50=[None] * x_buckets, p90=[None] * x_buckets, min=[None] * x_buckets)
        rt0, rt1 = phase["t0"], phase["t1"]
        frame = self._window(self._readers[Stream.GPU_UTIL].window(rt0, rt1), rt0, rt1)
        if len(frame) and rt1 > rt0:
            # exact percentiles from the raw stream: carpet cells cannot
            # distinguish "no sample" from 0% util
            span = rt1 - rt0
            per_bucket = (
                frame.with_columns(
                    bucket=((pl.col("ts") - rt0) / span * x_buckets).floor().clip(0, x_buckets - 1).cast(pl.Int32)
                )
                .group_by("bucket", "node", "gpu")
                .agg(pl.col("util").max().alias("u"))
                .group_by("bucket")
                .agg(
                    p10=pl.col("u").quantile(0.1),
                    p50=pl.col("u").quantile(0.5),
                    p90=pl.col("u").quantile(0.9),
                    min=pl.col("u").min(),
                )
            )
            for row in per_bucket.iter_rows(named=True):
                for key in ("p10", "p50", "p90", "min"):
                    band[key][row["bucket"]] = float(row[key])

        return dict(
            t0=rt0, t1=rt1, x_buckets=x_buckets, lanes=n_rows, palette=palette, composition=composition, band=band
        )

    def outliers(
        self, criterion: str, *, t0: float | None = None, t1: float | None = None, top_k: int = 16
    ) -> list[dict]:
        """Candidate lanes for the quick-pick buttons; the user confirms the
        selection — the machine only proposes."""
        if criterion == "lowest_util":
            frame = self._window(self._readers[Stream.GPU_UTIL].window(t0, t1), t0, t1)
            grouped = frame.group_by("node", "gpu").agg(pl.col("util").mean().alias("score"))
            scored = [(row["score"], row["node"], row["gpu"]) for row in grouped.iter_rows(named=True)]
            scored.sort()
        elif criterion.startswith("slowest_phase:"):
            phase_name = criterion.removeprefix("slowest_phase:")
            durations: dict[tuple[str, int], list[float]] = {}
            for event in self.phases_by_lane(t0=t0, t1=t1):
                if event["name"] != phase_name:
                    continue
                durations.setdefault((event["node"], event["gpu"]), []).append(event["t1"] - event["t0"])
            scored = [(sum(v) / len(v), node, gpu) for (node, gpu), v in durations.items()]
            scored.sort(reverse=True)
        else:
            raise ValueError(f"unknown outlier criterion {criterion!r}")
        return [dict(node=node, gpu=gpu, score=score) for score, node, gpu in scored[:top_k]]

    def bubbles(self) -> list[dict]:
        """Per-step bubble summary strip: step time and wait ratio from the
        perf metrics, with the wall-clock ts as the timeline zoom anchor."""
        out = []
        for record in self.records[Stream.METRICS]:
            if record.step_key is None or not record.step_key.endswith("rollout/step"):
                continue
            step_time = _metric_by_suffix(record.metrics, "perf/step_time")
            wait_ratio = _metric_by_suffix(record.metrics, "perf/wait_time_ratio")
            if step_time is None and wait_ratio is None:
                continue
            out.append(dict(step=record.step, ts=record.ts, step_time=step_time, wait_ratio=wait_ratio))
        return out


def _metric_by_suffix(metrics: dict[str, float], base_key: str) -> float | None:
    if (value := metrics.get(base_key)) is not None:
        return value
    for key, value in metrics.items():
        if key.endswith(f"/{base_key}"):
            return value
    return None


# ------------------------------ downsampling --------------------------------


def _engine_labels(labels_json: str) -> dict:
    return {k: v for k, v in json.loads(labels_json).items() if v is not None}


def _engine_host(addr: str) -> str:
    """An engine addr's host: an external engine (no GPU identity) runs on the node it names."""
    return addr.split("//")[-1].split(":")[0]


def stride_downsample(xs, ys, max_points: int) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = np.asarray(xs), np.asarray(ys)
    assert max_points >= 2, f"{max_points=}"
    if len(xs) <= max_points:
        return xs, ys
    idx = np.linspace(0, len(xs) - 1, max_points).astype(np.int64)
    return xs[idx], ys[idx]


def minmax_downsample(xs, ys, max_points: int) -> tuple[np.ndarray, np.ndarray]:
    """Bucketed downsampling keeping each bucket's min and max, so spikes and
    dips survive. Output length is at most ``max_points``."""
    xs, ys = np.asarray(xs), np.asarray(ys)
    assert max_points >= 2, f"{max_points=}"
    if len(xs) <= max_points:
        return xs, ys
    num_buckets = max_points // 2
    edges = np.linspace(0, len(xs), num_buckets + 1).astype(np.int64)
    keep: set[int] = set()
    for b in range(num_buckets):
        lo, hi = int(edges[b]), int(edges[b + 1])
        if lo >= hi:
            continue
        segment = ys[lo:hi]
        keep.add(lo + int(np.argmin(segment)))
        keep.add(lo + int(np.argmax(segment)))
    idx = sorted(keep)
    return xs[idx], ys[idx]
