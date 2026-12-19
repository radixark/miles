"""A stand-in for one ``sglang.multimodal_gen`` engine's asynchronous ``/v1/videos`` job API."""

import os
import threading
import time
import uuid
from dataclasses import dataclass, field

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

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
        if body.get("negative_prompt"):
            return JSONResponse(status_code=400, content={"detail": "negative_prompt is not supported"})
        job_id = str(uuid.uuid4())
        output_path = body.get("output_path")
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
        return Response(content=CLIP_BYTES, media_type="video/mp4")

    async def _delete(self, job_id: str):
        with self._lock:
            job = self._jobs.pop(job_id, None)
        if job is None:
            self.unknown_requests.append(f"DELETE {job_id}")
            return JSONResponse(status_code=404, content={"detail": "Video not found"})
        self.deleted_ids.append(job_id)
        return {"id": job_id, "object": "video", "status": "deleted"}

    def _view(self, job_id: str) -> dict:
        job = self._jobs[job_id]
        done = time.monotonic() >= job.done_at
        if not done:
            return {"id": job_id, "object": "video", "status": "in_progress", "file_path": job.file_path}
        if self.fail_jobs:
            error = {"message": "CUDA out of memory"}
            return {"id": job_id, "object": "video", "status": "failed", "file_path": None, "error": error}
        if job.file_path is not None and not os.path.exists(job.file_path):
            with open(job.file_path, "wb") as f:
                f.write(CLIP_BYTES)
        return {"id": job_id, "object": "video", "status": "completed", "file_path": job.file_path}
