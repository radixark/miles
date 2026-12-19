"""Keeps each SGLang ``/v1/videos`` job on the engine that took it, and counts it as that engine's load.

A video job is submitted, then polled, downloaded and deleted by id, and it exists only in the memory of the engine
that took it, so those calls cannot go through the router's least-busy proxy. A submission answers at once, so an open
job also counts as one of its engine's active requests until it ends.
"""

import json
import logging
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.responses import Response

if TYPE_CHECKING:
    from miles.router.router import MilesRouter

logger = logging.getLogger(__name__)

_TERMINAL_STATUSES = frozenset({"completed", "failed"})
# A client polls every few seconds; a job nobody has polled for this long, or deleted this long ago, counts no more.
IDLE_JOB_SECONDS = 600.0


@dataclass
class _Job:
    worker_url: str
    last_seen: float
    holds_load: bool = True


class VideoJobRoutes:
    def __init__(self, router: "MilesRouter") -> None:
        self._router = router
        self._jobs: dict[str, _Job] = {}
        # Deleted before they ended: an engine may still be running them, so they count until the idle limit.
        self._abandoned: list[_Job] = []
        self._accepted: dict[str, int] = {}

    def register(self, app: FastAPI) -> None:
        """Must run before the router's catch-all proxy is registered."""
        app.post("/v1/videos")(self.submit)
        app.get("/v1/videos/{job_id}")(self.poll)
        app.get("/v1/videos/{job_id}/content")(self.download)
        app.delete("/v1/videos/{job_id}")(self.delete)
        app.get("/list_video_jobs")(self.stats)

    async def submit(self, request: Request) -> Response:
        self._expire_idle()
        refused: list[str] = []
        while (worker_url := self._least_loaded(exclude=refused)) is not None:
            self._router.worker_request_counts[worker_url] += 1
            try:
                result = await self._forward(request, worker_url, "v1/videos")
            except httpx.ConnectError:
                # No connection means no job, so the next engine can take it.
                refused.append(worker_url)
                continue
            except httpx.TransportError as e:
                return _error(503, f"engine {worker_url} may or may not have taken the video job: {e!r}")
            finally:
                self._router._finish_url(worker_url)
            if result["status_code"] == 200 and (job_id := _json(result).get("id")):
                self._accept(job_id, worker_url)
            return self._router.build_proxy_response(result)
        return _error(503, f"no healthy engine took the video job; refused connections: {refused}")

    async def poll(self, job_id: str, request: Request) -> Response:
        job = self._jobs.get(job_id)
        result = await self._to_owner(job, job_id, request, f"v1/videos/{job_id}")
        # Only the status route says that a job ended, or that its engine no longer has it.
        if isinstance(result, dict) and (
            result["status_code"] == 404 or _json(result).get("status") in _TERMINAL_STATUSES
        ):
            self._release(job)
        return self._respond(result)

    async def download(self, job_id: str, request: Request) -> Response:
        path = f"v1/videos/{job_id}/content"
        return self._respond(await self._to_owner(self._jobs.get(job_id), job_id, request, path))

    async def delete(self, job_id: str, request: Request) -> Response:
        job = self._jobs.get(job_id)
        result = await self._to_owner(job, job_id, request, f"v1/videos/{job_id}")
        if not isinstance(result, dict):
            if job is not None:
                self._abandon(job_id)
        elif result["status_code"] == 404:
            self._forget(job_id)
        elif result["status_code"] < 300:
            self._abandon(job_id)
        # Any other answer, such as SGLang's 503 asking to retry the delete, keeps the job for that retry.
        return self._respond(result)

    async def stats(self) -> dict:
        """Per engine: jobs counted as its load, jobs it is known to hold, abandoned ones, and accepted since start."""
        self._expire_idle()
        workers = {
            url: {
                "open_jobs": sum(job.holds_load for job in self._all_jobs() if job.worker_url == url),
                "tracked_jobs": sum(job.worker_url == url for job in self._jobs.values()),
                "abandoned_jobs": sum(job.worker_url == url for job in self._abandoned),
                "accepted_jobs": self._accepted.get(url, 0),
            }
            for url in self._router.worker_request_counts
        }
        return {"workers": workers}

    def drop_worker(self, worker_url: str) -> None:
        self._jobs = {job_id: job for job_id, job in self._jobs.items() if job.worker_url != worker_url}
        self._abandoned = [job for job in self._abandoned if job.worker_url != worker_url]

    async def _to_owner(self, job: _Job | None, job_id: str, request: Request, path: str) -> dict | Response:
        """The engine's answer, or the router's own error response when the engine cannot be asked."""
        if job is None:
            return _error(404, f"the router knows no video job {job_id}")
        job.last_seen = time.monotonic()
        if not self._router_serves(job.worker_url):
            return _error(503, f"engine {job.worker_url}, which took video job {job_id}, is unavailable")
        try:
            return await self._forward(request, job.worker_url, path)
        except httpx.TransportError as e:
            return _error(503, f"engine {job.worker_url}, which took video job {job_id}, did not answer: {e!r}")

    def _all_jobs(self) -> list[_Job]:
        return [*self._jobs.values(), *self._abandoned]

    def _respond(self, result: dict | Response) -> Response:
        return result if isinstance(result, Response) else self._router.build_proxy_response(result)

    def _least_loaded(self, *, exclude: list[str]) -> str | None:
        counts = self._router.worker_request_counts
        candidates = [url for url in counts if self._router_serves(url) and url not in exclude]
        return min(candidates, key=counts.get, default=None)

    def _router_serves(self, worker_url: str) -> bool:
        return worker_url in self._router.worker_request_counts and worker_url not in self._router.dead_workers

    async def _forward(self, request: Request, worker_url: str, path: str) -> dict:
        body = await request.body()
        headers = {
            k: v for k, v in request.headers.items() if k.lower() not in ("content-length", "transfer-encoding")
        }
        response = await self._router.client.request(
            request.method, f"{worker_url}/{path}", params=request.query_params, content=body, headers=headers
        )
        return {
            "request_body": body,
            "response_body": await response.aread(),
            "status_code": response.status_code,
            "headers": dict(response.headers),
        }

    def _accept(self, job_id: str, worker_url: str) -> None:
        if worker_url not in self._router.worker_request_counts:
            return
        self._jobs[job_id] = _Job(worker_url=worker_url, last_seen=time.monotonic())
        self._router.worker_request_counts[worker_url] += 1
        self._accepted[worker_url] = self._accepted.get(worker_url, 0) + 1

    def _release(self, job: _Job) -> None:
        if job.holds_load:
            job.holds_load = False
            self._router._finish_url(job.worker_url)

    def _forget(self, job_id: str) -> None:
        if (job := self._jobs.pop(job_id, None)) is not None:
            self._release(job)

    def _abandon(self, job_id: str) -> None:
        if (job := self._jobs.pop(job_id, None)) is not None and job.holds_load:
            job.last_seen = time.monotonic()
            self._abandoned.append(job)

    def _expire_idle(self) -> None:
        cutoff = time.monotonic() - IDLE_JOB_SECONDS
        for job_id in [job_id for job_id, job in self._jobs.items() if job.last_seen < cutoff]:
            logger.warning(f"[miles-router] Video job {job_id} went {IDLE_JOB_SECONDS:.0f}s unpolled; forgetting it")
            self._forget(job_id)
        for job in [job for job in self._abandoned if job.last_seen < cutoff]:
            self._abandoned.remove(job)
            self._release(job)


def _json(result: dict) -> dict:
    try:
        data = json.loads(result["response_body"])
    except (ValueError, UnicodeDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _error(status_code: int, message: str) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"error": message})
