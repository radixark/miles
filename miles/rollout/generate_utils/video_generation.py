"""Client that asks a frozen SGLang Diffusion model for one video clip through its router's ``/v1/videos`` jobs.

SGLang serves video as asynchronous jobs: submit, poll until done, delete. The Miles router keeps a job's polls and its
delete on the engine that took it. The engine writes the clip into a directory every node mounts, and only its path
comes back.
"""

import asyncio
import logging
import os
from argparse import Namespace
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import httpx

from miles.utils.file_utils import atomic_write_bytes
from miles.utils.http_utils import GeneralHttpClientProvider
from miles.utils.retry_utils import NonRetryableError, retry

logger = logging.getLogger(__name__)

_ENDPOINT = "/v1/videos"
# How long past its deadline a call may still spend deleting the job it gives up on.
_CLEANUP_GRACE_SECS = 5.0
_TERMINAL_STATUSES = frozenset({"completed", "failed"})
# Request fields every call sets itself, which request defaults may not set either.
_OWNED_FIELDS = frozenset(
    {"prompt", "seed", "seconds", "conditions", "video_path", "output_path", "n", "num_outputs_per_prompt"}
)
# Request fields the client sets from VideoRequest's own fields, which ``VideoRequest.fields`` may not set.
_CLIENT_FIELDS = _OWNED_FIELDS | {"num_inference_steps", "guidance_scale", "negative_prompt"}


@dataclass(frozen=True)
class VideoRequest:
    """One clip. Image paths go as SGLang's ``conditions`` list, the form its MiniMax-H3 pipeline reads; a control
    video goes as SGLang's ``video_path``. ``fields`` carries the model's own request fields, such as H3's ``task``,
    ``target`` and ``reference_resize_mode``, and the engine refuses values it rejects."""

    prompt: str
    seed: int
    seconds: int
    reference_images: tuple[str, ...] = ()
    first_frame: str | None = None
    last_frame: str | None = None
    control_video: str | None = None
    num_inference_steps: int | None = None
    guidance_scale: float | None = None
    negative_prompt: str | None = None
    fields: Mapping[str, Any] = field(default_factory=dict)


class VideoGenerationRefused(NonRetryableError):
    """The engine refused the request (a 4xx), so retrying it cannot help."""


class VideoGenerationUnavailable(RuntimeError):
    """No attempt made a clip before the deadline: engines failed, timed out, lost the job or were unreachable."""


class _TransientError(Exception):
    pass


class _DeadlinePassed(NonRetryableError):
    pass


class _PollFailed(Exception):
    pass


class _ClipNotSaved(NonRetryableError):
    pass


class VideoGenerationClient:
    def __init__(
        self,
        base_url: str,
        *,
        clip_dir: str,
        deadline_secs: float = 1800.0,
        max_retries: int = 2,
        poll_interval_secs: float = 2.0,
        request_timeout_secs: float = 60.0,
        max_poll_failures: int = 5,
        retry_initial_delay_secs: float = 1.0,
        request_defaults: Mapping[str, Any] | None = None,
    ) -> None:
        assert os.path.isabs(clip_dir), f"the clip directory must be an absolute path every node mounts: {clip_dir!r}"
        assert deadline_secs > 0 and max_retries >= 0 and max_poll_failures >= 0
        if clashes := sorted(_OWNED_FIELDS & (request_defaults or {}).keys()):
            raise ValueError(f"request defaults may not set what the client sets for each call: {clashes}")
        self.url = base_url.rstrip("/") + _ENDPOINT
        self._request_defaults = dict(request_defaults or {})
        self.clip_dir = os.path.normpath(clip_dir)
        self._deadline_secs = deadline_secs
        self._max_attempts = max_retries + 1
        self._poll_interval_secs = poll_interval_secs
        self._request_timeout_secs = request_timeout_secs
        self._max_poll_failures = max_poll_failures
        self._retry_initial_delay_secs = retry_initial_delay_secs

    @classmethod
    def for_model(cls, model: Mapping[str, Any], **kwargs) -> "VideoGenerationClient":
        """A client for one entry of an agent function's ``models``; ``kwargs`` win over the entry's settings."""
        settings: dict[str, Any] = {"request_defaults": model.get("request_defaults")}
        if (deadline_secs := model.get("request_timeout_secs")) is not None:
            settings["deadline_secs"] = deadline_secs
        return cls(model["url"], **{**settings, **kwargs})

    async def generate_video(self, request: VideoRequest) -> str:
        """Return the path of one clip in ``clip_dir``; every retry resubmits the same body, seed included."""
        payload = _payload(request, clip_dir=self.clip_dir, request_defaults=self._request_defaults)
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._deadline_secs
        try:
            return await retry(
                lambda _attempt: self._attempt(payload, deadline=deadline),
                initial_delay=self._retry_initial_delay_secs,
                max_attempts=self._max_attempts,
                sleep_fn=lambda delay: asyncio.sleep(max(0.0, min(delay, deadline - loop.time()))),
            )
        except (_TransientError, _DeadlinePassed) as e:
            raise VideoGenerationUnavailable(f"{self.url}: no clip after {self._max_attempts} attempts: {e}") from e
        except _ClipNotSaved as e:
            raise VideoGenerationUnavailable(f"{self.url}: {e}") from e

    async def _attempt(self, payload: dict, *, deadline: float) -> str:
        job_id = await self._submit(payload, deadline=deadline)
        try:
            job = await self._wait(job_id, deadline=deadline)
            if job["status"] == "failed":
                raise _TransientError(f"job {job_id} failed: {job.get('error')!r}")
            return await self._clip_path(job_id, job, deadline=deadline)
        finally:
            await self._delete(job_id, deadline=deadline)

    async def _submit(self, payload: dict, *, deadline: float) -> str:
        response = await self._request("POST", self.url, deadline=deadline, json=payload)
        if response.status_code >= 500:
            raise _TransientError(f"submit answered HTTP {response.status_code}: {response.text[:2000]}")
        if response.status_code != 200:
            raise VideoGenerationRefused(
                f"{self.url} refused the request with {response.status_code}: {response.text[:2000]}"
            )
        job_id = _json(response).get("id")
        if not isinstance(job_id, str) or not job_id:
            raise NonRetryableError(f"{self.url} accepted a job but named no id: {response.text[:200]}")
        return job_id

    async def _wait(self, job_id: str, *, deadline: float) -> dict:
        loop = asyncio.get_running_loop()
        failures = 0
        while True:
            try:
                job = await self._status(job_id, deadline=deadline)
            except _PollFailed as e:
                failures += 1
                if failures > self._max_poll_failures:
                    raise _TransientError(f"{failures} polls of job {job_id} in a row failed, last: {e}") from e
            else:
                failures = 0
                if job.get("status") in _TERMINAL_STATUSES:
                    return job
            await asyncio.sleep(max(0.0, min(self._poll_interval_secs, deadline - loop.time())))

    async def _status(self, job_id: str, *, deadline: float) -> dict:
        try:
            response = await self._request("GET", f"{self.url}/{job_id}", deadline=deadline)
        except _TransientError as e:
            raise _PollFailed(str(e)) from e
        if response.status_code == 404:
            raise _TransientError(f"job {job_id} is gone: {response.text[:200]}")
        if response.status_code != 200:
            raise _PollFailed(f"HTTP {response.status_code}: {response.text[:200]}")
        job = _json(response)
        if not job:
            raise _PollFailed(f"an answer that is not a JSON object: {response.text[:200]}")
        return job

    async def _delete(self, job_id: str, *, deadline: float) -> None:
        """The engine keeps a finished job in memory until it is deleted; the clip file stays."""
        remaining = deadline - asyncio.get_running_loop().time()
        timeout = min(self._request_timeout_secs, max(remaining, _CLEANUP_GRACE_SECS))
        try:
            # Wall-clock, as httpx's own timeout restarts with every chunk a slow peer sends.
            response = await asyncio.wait_for(
                GeneralHttpClientProvider.client().delete(f"{self.url}/{job_id}"), timeout=timeout
            )
        except (TimeoutError, asyncio.TimeoutError, httpx.HTTPError) as e:
            logger.warning(f"Could not delete video job {job_id} within {timeout:.1f}s: {e!r}")
            return
        if response.status_code not in (200, 404):
            logger.warning(f"Deleting video job {job_id} answered {response.status_code}: {response.text[:200]}")

    async def _request(self, method: str, url: str, *, deadline: float, **kwargs) -> httpx.Response:
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            raise _DeadlinePassed(f"the {self._deadline_secs}s deadline passed")
        timeout = min(self._request_timeout_secs, remaining)
        try:
            return await asyncio.wait_for(
                GeneralHttpClientProvider.client().request(method, url, **kwargs), timeout=timeout
            )
        except (TimeoutError, asyncio.TimeoutError) as e:
            raise _TransientError(f"{method} {url} had no answer within {timeout:.0f}s") from e
        except httpx.TransportError as e:
            raise _TransientError(f"{method} {url}: {e!r}") from e

    async def _clip_path(self, job_id: str, job: dict, *, deadline: float) -> str:
        path = job.get("file_path")
        if isinstance(path, str) and os.path.isabs(path) and _is_within(path, self.clip_dir) and os.path.isfile(path):
            return path
        # The engine's file is not on this node, as when its node does not mount clip_dir: fetch it, before the delete.
        response = await self._request("GET", f"{self.url}/{job_id}/content", deadline=deadline)
        if response.status_code != 200:
            raise _TransientError(
                f"job {job_id} completed with its clip at {path!r}, not a file here, and fetching it answered "
                f"HTTP {response.status_code}: {response.text[:200]}"
            )
        suffix = os.path.splitext(path)[1] if isinstance(path, str) else ""
        fetched = os.path.join(self.clip_dir, f"{job_id}{suffix or '.mp4'}")
        try:
            await asyncio.to_thread(_write_clip, fetched, response.content)
        except OSError as e:
            # Not retried: the next clip could not be saved here either.
            raise _ClipNotSaved(f"could not save job {job_id}'s clip at {fetched}: {e!r}") from e
        return fetched


def video_generation_client(args: Namespace, model_name: str, **kwargs) -> VideoGenerationClient:
    """Build a client for the named model's router and its ``--sglang-config`` request settings.

    ``kwargs`` go to ``VideoGenerationClient`` and win over those settings; an unknown name raises
    ``NonRetryableError``, never meaning the policy's model.
    """
    # Imported here: sglang_rollout imports torch, which an agent process importing this module must not load.
    from miles.rollout.sglang_rollout import model_entry

    return VideoGenerationClient.for_model(model_entry(args, model_name), **kwargs)


def _payload(request: VideoRequest, *, clip_dir: str, request_defaults: Mapping[str, Any]) -> dict:
    if not 0 <= request.seed < 2**32:
        raise ValueError(f"the seed must be in [0, 2**32), got {request.seed}")
    if request.seconds < 1:
        raise ValueError(f"a clip lasts at least one whole second, got {request.seconds}")
    if clashes := sorted(_CLIENT_FIELDS & request.fields.keys()):
        raise ValueError(f"fields may not set what VideoRequest sets: {clashes}")
    paths = [*request.reference_images, request.first_frame, request.last_frame, request.control_video]
    if relative := [path for path in paths if path is not None and not os.path.isabs(path)]:
        raise ValueError(f"media paths must be absolute paths the engines can read: {relative}")
    sampling = dict(
        num_inference_steps=request.num_inference_steps,
        guidance_scale=request.guidance_scale,
        negative_prompt=request.negative_prompt,
        video_path=request.control_video,
    )
    # The call's own fields win over the model's request defaults.
    payload = {
        **request_defaults,
        **request.fields,
        **{name: value for name, value in sampling.items() if value is not None},
        "prompt": request.prompt,
        "seed": request.seed,
        "seconds": request.seconds,
        "num_outputs_per_prompt": 1,
        "output_path": clip_dir,
    }
    if conditions := _conditions(request):
        payload["conditions"] = conditions
    return payload


def _conditions(request: VideoRequest) -> list[dict]:
    # Keyframes first, as SGLang's own H3 clients send them; H3 numbers only the references as <Picture k>.
    frames = [(0, request.first_frame), (-1, request.last_frame)]
    keyframes = [
        {"type": "image", "role": "keyframe", "uri": f"file://{path}", "frame_index": index}
        for index, path in frames
        if path is not None
    ]
    references = [{"type": "image", "role": "reference", "uri": f"file://{path}"} for path in request.reference_images]
    return keyframes + references


def _write_clip(path: str, data: bytes) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    atomic_write_bytes(path, data)


def _is_within(path: str, directory: str) -> bool:
    return os.path.commonpath([path, directory]) == directory


def _json(response: httpx.Response) -> dict:
    try:
        data = response.json()
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}
