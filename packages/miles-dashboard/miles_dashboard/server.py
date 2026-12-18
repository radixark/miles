"""HTTP API of the miles dashboard.

``make_app(store, reader)`` wires the two read-side data sources — the
:class:`MetricStore` (JSONL telemetry under ``{dump_details}/dashboard/``)
and the :class:`DumpReader` (rollout/train ``.pt`` dumps) — into the REST
API consumed by the SPA. The server is strictly read-only over files on
disk; live viewing is the same app with a follow loop tailing the store
(see ``serve.py``).

Metric catalog: keys from ``metrics.jsonl`` are served as-is; dump-derived
per-step aggregates are namespaced as ``dump/<column>`` so the L0 view works
even for runs where the dashboard backend was not enabled during training.

Error mapping: ``DumpStillWriting`` -> 503 (client retries),
``FileNotFoundError``/``KeyError`` -> 404, ``ValueError`` -> 400.
"""

from __future__ import annotations

import json
import math
import time
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from miles_dashboard.advisory import DEFAULT_LOW_MFU, compute_advisories, mfu_summary
from miles_dashboard.dump_reader import STEP_AGGREGATE_METRICS, DumpReader, DumpStillWriting
from miles_dashboard.sandbox_health import SNAPSHOT_FILENAME, read_snapshot, sandbox_summary
from miles_dashboard.store import MetricStore, Stream

DUMP_METRIC_PREFIX = "dump/"
# the longest a sandbox lives, which bounds a trajectory from its first attempt to its consumption
TRAJECTORY_LOOKBACK_S = 24 * 3600.0

_STATIC_DIR = Path(__file__).parent / "static"


def _attempt_starts_covered(lanes: list[dict], indices: set[int]) -> bool:
    """Every requested sample has a lane whose first attempt started inside the scanned window."""
    return {lane["sample_index"] for lane in lanes} >= indices and all(
        lane["attempts"] and lane["attempts"][0]["t0"] is not None for lane in lanes
    )


@contextmanager
def _translate_errors():
    try:
        yield
    except DumpStillWriting as e:
        raise HTTPException(status_code=503, detail=f"dump still being written: {e}") from e
    except (FileNotFoundError, KeyError) as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


def _json_safe(value):
    """NaN/inf are not valid JSON; per-token GPU outputs can contain them."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    return value


def _table(df) -> dict:
    return dict(columns=df.columns, rows=[_json_safe(row) for row in df.to_dicts()])


def _wandb_url(args: dict) -> str | None:
    """Direct link to the run's wandb page, or None if any piece is missing
    (e.g. wandb disabled, or the run predates the snapshot fields)."""
    team, project, run_id = args.get("wandb_team"), args.get("wandb_project"), args.get("wandb_run_id")
    if not (team and project and run_id):
        return None
    host = (args.get("wandb_host") or "https://wandb.ai").rstrip("/")
    return f"{host}/{team}/{project}/runs/{run_id}"


def make_app(
    store: MetricStore,
    reader: DumpReader,
    *,
    follow: bool = False,
    use_utilization_overview: bool = False,
    low_mfu: float = DEFAULT_LOW_MFU,
) -> FastAPI:
    app = FastAPI(title="miles dashboard", docs_url=None, redoc_url=None)

    @app.get("/api/meta")
    def meta():
        ids = reader.rollout_ids()
        # dump-derived aggregates are the L0 fallback for dump-only dirs; a
        # run with a telemetry stream never advertises them (they torch.load
        # raw sample dumps — the /api/metrics handler still serves explicit
        # requests, but the catalog stays wandb-shaped)
        offline = ids.train and not store.records[Stream.METRICS]
        dump_keys = [DUMP_METRIC_PREFIX + column for column in STEP_AGGREGATE_METRICS] if offline else []
        return dict(
            mode="follow" if follow else "static",
            run_name=store.meta.run_name if store.meta else None,
            start_ts=store.meta.start_ts if store.meta else None,
            wandb_url=_wandb_url(store.meta.args) if store.meta else None,
            data_buffer_length=store.latest_data_buffer_length(),
            time_range=store.time_range(),
            rollout_ids=dict(train=ids.train, eval=ids.eval),
            metric_keys=store.metric_keys() + dump_keys,
            engine_metric_keys=store.engine_metric_names(),
            step_keys=store.step_keys(),
            step_key_of_metric_key=store.step_key_of_metric_key(),
            capabilities=dict(
                has_metrics=store.has_stream(Stream.METRICS),
                has_tokenizer=(reader.dump_dir / "tokenizer").is_dir(),
                has_timeline=store.has_stream(Stream.PHASES) or store.has_stream(Stream.GPU_UTIL),
                has_engine_series=store.has_stream(Stream.ENGINE_SERIES),
                has_sandboxes=(store.dir / SNAPSHOT_FILENAME).is_file(),
                max_window_s=MetricStore.MAX_WINDOW_S,
                use_utilization_overview=use_utilization_overview,
            ),
        )

    def _check_window(t0: float | None, t1: float | None) -> None:
        if t0 is None or t1 is None:
            return
        if t1 <= t0:
            raise ValueError(f"bad window: {t1=} <= {t0=}")
        if t1 - t0 > MetricStore.MAX_WINDOW_S:
            raise ValueError(f"window {t1 - t0:.0f}s exceeds max_window_s {MetricStore.MAX_WINDOW_S:.0f}")

    # ------------------------------ timeline --------------------------------

    @app.get("/api/rollout/{rollout_id}/trajectories")
    def rollout_trajectories(rollout_id: int, sample_index: int | None = None):
        """Batch anatomy: the consuming step's samples resolved to their
        lifecycle lanes. The event scan starts one viewport (4 h) before the
        consume anchor and steps back until every sample's first attempt is in
        it, at most TRAJECTORY_LOOKBACK_S; empty lanes = run predates the
        trajectory probes. ``sample_index`` narrows to one sample (the L2
        page's own lane) without touching the step summary."""
        with _translate_errors():
            indices = (
                {sample_index}
                if sample_index is not None
                else set(reader.summary(rollout_id)["sample_index"].to_list())
            )
            consume = next((b["ts"] for b in store.bubbles() if b["step"] == rollout_id), None)
            if consume is None:
                window = store.time_range()
                consume = window[1] if window else None
            t0 = consume - MetricStore.MAX_WINDOW_S if consume is not None else None
            lanes = store.trajectory_lanes(t0=t0, t1=consume, sample_indices=indices)
            # a sample runs up to its trial timeout and may then wait in the buffer for hours, so
            # one viewport before the consume anchor can cut off where it started: scan back a
            # viewport at a time until every sample's first attempt starts inside the scan
            while (
                consume is not None
                and consume - t0 < TRAJECTORY_LOOKBACK_S
                and not _attempt_starts_covered(lanes, indices)
            ):
                t0 -= MetricStore.MAX_WINDOW_S
                lanes = store.trajectory_lanes(t0=t0, t1=consume, sample_indices=indices)
            return _json_safe(dict(lanes=lanes, consume_ts=consume, t0=t0))

    @app.get("/api/timeline/topology")
    def timeline_topology():
        return dict(lanes=store.lanes(), windows=store.topology_windows())

    @app.get("/api/timeline/phases")
    def timeline_phases(t0: float | None = None, t1: float | None = None, lanes: str | None = None):
        with _translate_errors():
            _check_window(t0, t1)
            return dict(phases=store.phases_by_lane(t0=t0, t1=t1, lanes=store.resolve_lanes(lanes)))

    @app.get("/api/timeline/gpu")
    def timeline_gpu(
        t0: float | None = None, t1: float | None = None, max_points: int = 2000, lanes: str | None = None
    ):
        with _translate_errors():
            _check_window(t0, t1)
            if max_points < 2:
                raise ValueError(f"{max_points=} must be >= 2")
            return dict(lanes=store.gpu_series(t0=t0, t1=t1, max_points=max_points, lanes=store.resolve_lanes(lanes)))

    @app.get("/api/timeline/gpu_processes")
    def timeline_gpu_processes(t0: float | None = None, t1: float | None = None, lanes: str | None = None):
        """Per-process VRAM breakdown, coarser cadence than ``/api/timeline/gpu``
        — the frontend resolves the nearest snapshot per lane client-side, same
        as it already does for the util/mem series."""
        with _translate_errors():
            _check_window(t0, t1)
            return dict(processes=store.gpu_processes(t0=t0, t1=t1, lanes=store.resolve_lanes(lanes)))

    @app.get("/api/advisory")
    def advisory(t0: float | None = None, t1: float | None = None):
        """Heuristic sglang config-tuning suggestions (design doc's config
        tuning advisory ask) — computed lazily on request, not persisted."""
        with _translate_errors():
            _check_window(t0, t1)
            mfu = mfu_summary(store)
            advisories = compute_advisories(store, t0=t0, t1=t1, mfu=mfu, low_mfu=low_mfu)
            return dict(advisories=[asdict(a) for a in advisories], mfu=mfu)

    @app.get("/api/timeline/heatmap")
    def timeline_heatmap(
        metric: str = "util",
        t0: float | None = None,
        t1: float | None = None,
        x_buckets: int = 1200,
        lanes: str | None = None,
    ):
        """Binary rank carpet: [4-byte LE header length][header JSON][uint8
        matrix, row-major] — one byte per (lane, time bucket) cell."""
        with _translate_errors():
            _check_window(t0, t1)
            if not 2 <= x_buckets <= 4000:
                raise ValueError(f"{x_buckets=} out of range [2, 4000]")
            result = store.heatmap(metric, t0=t0, t1=t1, x_buckets=x_buckets, lanes=store.resolve_lanes(lanes))
            values = result.pop("values")
            header = json.dumps(_json_safe(result)).encode()
            return Response(
                content=len(header).to_bytes(4, "little") + header + values,
                media_type="application/octet-stream",
            )

    @app.get("/api/timeline/fleet")
    def timeline_fleet(t0: float | None = None, t1: float | None = None, x_buckets: int = 600):
        with _translate_errors():
            _check_window(t0, t1)
            if not 2 <= x_buckets <= 4000:
                raise ValueError(f"{x_buckets=} out of range [2, 4000]")
            return _json_safe(store.fleet(t0=t0, t1=t1, x_buckets=x_buckets))

    @app.get("/api/timeline/outliers")
    def timeline_outliers(criterion: str, t0: float | None = None, t1: float | None = None, top_k: int = 16):
        with _translate_errors():
            if not 1 <= top_k <= 256:
                raise ValueError(f"{top_k=} out of range [1, 256]")
            return dict(outliers=store.outliers(criterion, t0=t0, t1=t1, top_k=top_k))

    @app.get("/api/timeline/engine_series")
    def timeline_engine_series(
        metric: str,
        t0: float | None = None,
        t1: float | None = None,
        max_points: int = 2000,
        per_dp_rank: bool = False,
        lanes: str | None = None,
    ):
        with _translate_errors():
            _check_window(t0, t1)
            if max_points < 2:
                raise ValueError(f"{max_points=} must be >= 2")
            selected_lanes = store.resolve_lanes(lanes)
            addrs = None if selected_lanes is None else store.engine_addrs_on_lanes(selected_lanes)
            return dict(
                series=store.engine_series(
                    metric, t0=t0, t1=t1, max_points=max_points, per_dp_rank=per_dp_rank, addrs=addrs
                )
            )

    @app.get("/api/sandboxes")
    def sandboxes(stale_after_s: float = 300.0):
        with _translate_errors():
            if not 0 < stale_after_s < math.inf:
                raise ValueError(f"{stale_after_s=} must be positive and finite")
            snapshot = read_snapshot(store.dir / SNAPSHOT_FILENAME)
            snapshot_ts, rows = snapshot if snapshot else (time.time(), [])
            # a finished run is judged at its last snapshot, not at viewing time
            now = time.time() if follow else snapshot_ts
            return sandbox_summary(rows, now=now, stale_after_s=stale_after_s)

    @app.get("/api/timeline/bubbles")
    def timeline_bubbles():
        return dict(bubbles=store.bubbles())

    @app.get("/api/metrics")
    def metrics(keys: str, x: str = "rollout/step", t0: float | None = None, t1: float | None = None):
        with _translate_errors():
            requested = [k for k in keys.split(",") if k]
            if not requested:
                raise ValueError("keys must be a non-empty comma-separated list")
            store_keys = [k for k in requested if not k.startswith(DUMP_METRIC_PREFIX)]
            series = store.metric_series(store_keys, x_key=x, t0=t0, t1=t1)
            dump_keys = [k for k in requested if k.startswith(DUMP_METRIC_PREFIX)]
            if dump_keys:
                aggregates = reader.step_aggregates()
                steps = aggregates["rollout_id"].to_list() if aggregates.height else []
                for key in dump_keys:
                    column = key.removeprefix(DUMP_METRIC_PREFIX)
                    if column not in STEP_AGGREGATE_METRICS:
                        raise ValueError(f"unknown dump metric {key!r}")
                    points = [
                        (step, value)
                        for step, value in zip(steps, aggregates[column].to_list(), strict=True)
                        if value is not None
                    ]
                    series[key] = dict(x=[p[0] for p in points], y=[_json_safe(p[1]) for p in points], ts=[])
            return _json_safe(series)

    @app.get("/api/rollout/{rollout_id}/summary")
    def rollout_summary(rollout_id: int, evaluation: bool = Query(False, alias="eval")):
        with _translate_errors():
            df = reader.summary(rollout_id, evaluation=evaluation)
            return dict(rollout_id=rollout_id, evaluation=evaluation, **_table(df))

    @app.get("/api/rollout/{rollout_id}/groups")
    def rollout_groups(rollout_id: int, evaluation: bool = Query(False, alias="eval")):
        with _translate_errors():
            df = reader.groups(rollout_id, evaluation=evaluation)
            return dict(rollout_id=rollout_id, evaluation=evaluation, **_table(df))

    @app.get("/api/rollout/{rollout_id}/sample/{sample_index}/messages")
    def sample_messages(
        rollout_id: int,
        sample_index: int,
        occurrence: int = Query(0, ge=0),
        evaluation: bool = Query(False, alias="eval"),
    ):
        with _translate_errors():
            return reader.trajectory_messages(
                rollout_id, sample_index, sample_occurrence=occurrence, evaluation=evaluation
            )

    @app.get("/api/rollout/{rollout_id}/sample/{sample_index}/tokens")
    def sample_tokens(
        rollout_id: int,
        sample_index: int,
        occurrence: int = Query(0, ge=0),
        start: int = 0,
        end: int | None = None,
        evaluation: bool = Query(False, alias="eval"),
    ):
        with _translate_errors():
            payload = reader.tokens(
                rollout_id,
                sample_index,
                sample_occurrence=occurrence,
                start=start,
                end=end,
                evaluation=evaluation,
            )
            return _json_safe(payload)

    if _STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=_STATIC_DIR), name="static")

        @app.middleware("http")
        async def _no_stale_frontend(request, call_next):
            # without Cache-Control browsers cache heuristically and keep
            # serving a STALE SPA after a stack upgrade; no-cache forces a
            # revalidation (cheap 304s) so the frontend always matches serve
            response = await call_next(request)
            if request.url.path == "/" or request.url.path.startswith("/static"):
                response.headers["Cache-Control"] = "no-cache"
            return response

        @app.get("/", include_in_schema=False)
        def index():
            return FileResponse(_STATIC_DIR / "index.html")

    return app
