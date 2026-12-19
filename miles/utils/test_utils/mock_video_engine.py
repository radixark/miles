"""A stand-in for one ``sglang.multimodal_gen`` engine's asynchronous ``/v1/videos`` job API."""

import asyncio
import os
import threading
import time
import uuid
from dataclasses import dataclass, field

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from miles.utils.http_utils import find_available_port
from miles.utils.test_utils.uvicorn_thread_server import UvicornThreadServer

CLIP_BYTES = b"\x00\x00\x00\x18ftypmp42 stub clip"


@dataclass
class _Job:
    body: dict
    done_at: float
    file_path: str | None


@dataclass
class MockVideoEngine:
    """A job finishes ``job_seconds`` (its value at submission) after it; ``negative_prompt`` gets 400, as from H3."""

    job_seconds: float = 0.0
    fail_jobs: bool = False
    # a delete answers in small chunks for this long, as a slow peer would
    delete_trickle_secs: float = 0.0
    # writes clips here instead of the request's output_path, as an engine that ignores it would
    clip_dir_override: str | None = None
    # answers every submission with this status, as an engine refusing the request would
    refuse_status: int | None = None
    clip_bytes: bytes = CLIP_BYTES
    # off: reports clips it never wrote, as an engine whose output directory is not the shared mount would
    write_clips: bool = True
    # off: answers a finished job's content with a 500
    serve_content: bool = True
    host: str = "127.0.0.1"
    port: int = field(default_factory=lambda: find_available_port(31000))
    submissions: list[dict] = field(default_factory=list)
    accepted_ids: list[str] = field(default_factory=list)
    polled_ids: list[str] = field(default_factory=list)
    deleted_ids: list[str] = field(default_factory=list)
    unknown_requests: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._jobs: dict[str, _Job] = {}
        self._lock = threading.Lock()
        self.app = FastAPI()
        self.app.get("/health")(lambda: {"status": "ok"})
        self.app.post("/v1/videos")(self._create)
        self.app.get("/v1/videos/{job_id}")(self._retrieve)
        self.app.get("/v1/videos/{job_id}/content")(self._content)
        self.app.delete("/v1/videos/{job_id}")(self._delete)
        self._server = UvicornThreadServer(self.app, host=self.host, port=self.port)

    @property
    def url(self) -> str:
        return self._server.url

    def start(self) -> "MockVideoEngine":
        self._server.start()
        return self

    def stop(self) -> None:
        self._server.stop()

    @property
    def open_job_ids(self) -> list[str]:
        with self._lock:
            return list(self._jobs)

    async def _create(self, request: Request):
        body = await request.json()
        self.submissions.append(body)
        if self.refuse_status is not None:
            return JSONResponse(status_code=self.refuse_status, content={"detail": "the request is refused"})
        if body.get("negative_prompt"):
            return JSONResponse(status_code=400, content={"detail": "negative_prompt is not supported"})
        job_id = str(uuid.uuid4())
        output_path = self.clip_dir_override or body.get("output_path")
        file_path = os.path.join(output_path, f"{job_id}.mp4") if output_path else None
        with self._lock:
            self._jobs[job_id] = _Job(body=body, done_at=time.monotonic() + self.job_seconds, file_path=file_path)
        self.accepted_ids.append(job_id)
        return self._view(job_id)

    async def _retrieve(self, job_id: str):
        if job_id not in self._jobs:
            self.unknown_requests.append(f"GET {job_id}")
            return JSONResponse(status_code=404, content={"detail": "Video not found"})
        self.polled_ids.append(job_id)
        return self._view(job_id)

    async def _content(self, job_id: str):
        if job_id not in self._jobs:
            self.unknown_requests.append(f"GET {job_id}/content")
            return JSONResponse(status_code=404, content={"detail": "Video not found"})
        if time.monotonic() < self._jobs[job_id].done_at:
            # SGLang answers 404 for a job's content until the job ends.
            return JSONResponse(status_code=404, content={"detail": "Generation is still in-progress"})
        if not self.serve_content:
            return JSONResponse(status_code=500, content={"detail": "the clip is unavailable"})
        return Response(content=self.clip_bytes, media_type="video/mp4")

    async def _delete(self, job_id: str):
        with self._lock:
            job = self._jobs.pop(job_id, None)
        if job is None:
            self.unknown_requests.append(f"DELETE {job_id}")
            return JSONResponse(status_code=404, content={"detail": "Video not found"})
        self.deleted_ids.append(job_id)
        if self.delete_trickle_secs:
            return StreamingResponse(self._trickle(job_id), media_type="application/json")
        return {"id": job_id, "object": "video", "status": "deleted"}

    async def _trickle(self, job_id: str):
        end = time.monotonic() + self.delete_trickle_secs
        yield f'{{"id": "{job_id}", "object": "video", "status": "deleted"'.encode()
        while time.monotonic() < end:
            await asyncio.sleep(0.2)
            yield b" "
        yield b"}"

    def _view(self, job_id: str) -> dict:
        job = self._jobs[job_id]
        done = time.monotonic() >= job.done_at
        if not done:
            return {"id": job_id, "object": "video", "status": "in_progress", "file_path": job.file_path}
        if self.fail_jobs:
            error = {"message": "CUDA out of memory"}
            return {"id": job_id, "object": "video", "status": "failed", "file_path": None, "error": error}
        if self.write_clips and job.file_path is not None and not os.path.exists(job.file_path):
            os.makedirs(os.path.dirname(job.file_path), exist_ok=True)  # as SGLang's save_outputs does
            with open(job.file_path, "wb") as f:
                f.write(self.clip_bytes)
        return {"id": job_id, "object": "video", "status": "completed", "file_path": job.file_path}
