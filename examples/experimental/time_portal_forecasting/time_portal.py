"""Async client for the parts of Epochal's Time Portal the forecasting environment uses: search and sandboxes."""

import asyncio
import base64
import logging
import os
import random
import time
import uuid
from pathlib import Path
from typing import Any

import httpx

logger = logging.getLogger(__name__)

API = "https://api.epochal.com/v1"
KEY_FILE_ENV = "EPOCHAL_API_KEY_FILE"
DEFAULT_KEY_FILE = "~/.config/epochal/api_key"
_RETRY_STATUS = {429, 500, 502, 503, 504}


class TimePortalError(RuntimeError):
    """A Time Portal request failed for good."""


def read_key() -> str:
    path = Path(os.environ.get(KEY_FILE_ENV) or DEFAULT_KEY_FILE).expanduser()
    try:
        key = path.read_text().strip()
    except OSError as e:
        raise TimePortalError(f"cannot read the Epochal API key from {path}; set {KEY_FILE_ENV}") from e
    if not key:
        raise TimePortalError(f"the Epochal API key file {path} is empty")
    return key


class TimePortal:
    """Search and one sandbox, both frozen at ``as_of``. Use as an async context manager; exit deletes the sandbox."""

    def __init__(
        self,
        as_of: str,
        *,
        boot_budget_s: float = 900.0,
        sandbox_timeout: str = "45m",
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.as_of = as_of
        self.boot_budget_s = boot_budget_s
        self.sandbox_timeout = sandbox_timeout
        self.sandbox_id: str | None = None
        self._http = httpx.AsyncClient(
            headers={"x-api-key": read_key()}, timeout=httpx.Timeout(90.0, connect=20.0), transport=transport
        )

    async def __aenter__(self) -> "TimePortal":
        try:
            await self._boot()
        except BaseException:
            await self.close()
            raise
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()

    async def _request(
        self, method: str, path: str, *, budget_s: float = 120.0, headers: dict[str, str] | None = None, **kwargs: Any
    ) -> httpx.Response:
        """Send with retries on rate limits, server errors and transport errors, for at most ``budget_s`` seconds."""
        deadline = time.monotonic() + budget_s
        delay = 1.0
        while True:
            try:
                response = await self._http.request(method, API + path, headers=headers, **kwargs)
                if response.status_code not in _RETRY_STATUS:
                    return response
                problem = f"HTTP {response.status_code}: {response.text[:200]}"
            except httpx.TransportError as e:
                problem = repr(e)
            if time.monotonic() + delay > deadline:
                raise TimePortalError(f"{method} {path} kept failing: {problem}")
            await asyncio.sleep(delay * random.uniform(0.7, 1.3))
            delay = min(delay * 2, 20.0)

    async def _boot(self) -> None:
        body = {
            "network": "time-portal",
            "vcpus": 1,
            "memory_gib": 2,
            "timeout": self.sandbox_timeout,
            "idle_timeout": "20m",
            "metadata": {"app": "miles-forecasting"},
        }
        headers = {"Accept-Datetime": self.as_of, "Idempotency-Key": uuid.uuid4().hex}
        # a 429 here means the organization's sandbox limit is reached, so wait for another episode to finish
        response = await self._request(
            "POST", "/time-portal/sandbox", budget_s=self.boot_budget_s, headers=headers, json=body
        )
        if response.status_code != 202:
            raise TimePortalError(f"sandbox create: HTTP {response.status_code}: {response.text[:200]}")
        self.sandbox_id = response.json()["id"]
        deadline = time.monotonic() + 300
        while time.monotonic() < deadline:
            response = await self._request("GET", f"/time-portal/sandbox/{self.sandbox_id}", params={"wait": "55s"})
            if response.status_code != 200:
                raise TimePortalError(f"sandbox status: HTTP {response.status_code}: {response.text[:200]}")
            state = response.json()["state"]
            if state == "live":
                return
            if state in ("failed", "ended"):
                raise TimePortalError(f"sandbox {state}: {response.json().get('error')}")
            await asyncio.sleep(1)
        raise TimePortalError("sandbox did not become live within 300 s")

    async def close(self) -> None:
        """Delete the sandbox. A failure is only logged: the sandbox times out by itself, and raising here would
        throw away the finished episode."""
        try:
            if self.sandbox_id is not None:
                await self._request("DELETE", f"/time-portal/sandbox/{self.sandbox_id}", budget_s=60.0)
        except TimePortalError as e:
            logger.warning("sandbox %s was not deleted: %s", self.sandbox_id, e)
        finally:
            self.sandbox_id = None
            await self._http.aclose()

    async def bash(self, command: str, timeout_s: int = 60) -> str:
        """Run a bash script in the sandbox and return its combined output, ending with the exit status if not 0."""
        # on stdin, so the script needs no quoting and may be longer than an argument list allows
        body = {
            "argv": ["bash", "-c", 'exec bash -c "$(cat)" 2>&1 < /dev/null'],
            "stdin_b64": base64.b64encode(command.encode()).decode(),
            "timeout": f"{timeout_s}s",
        }
        base = f"/time-portal/sandbox/{self.sandbox_id}/execs"
        response = await self._request("POST", base, headers={"Idempotency-Key": uuid.uuid4().hex}, json=body)
        if response.status_code != 200:
            raise TimePortalError(f"exec: HTTP {response.status_code}: {response.text[:200]}")
        exec_id = response.json()["id"]
        chunks: list[bytes] = []
        offsets = {"stdout": 0, "stderr": 0}
        deadline = time.monotonic() + timeout_s + 90
        while time.monotonic() < deadline:
            params = {"wait": "55s", "stdout_offset": offsets["stdout"], "stderr_offset": offsets["stderr"]}
            response = await self._request("GET", f"{base}/{exec_id}/output", params=params)
            if response.status_code != 200:
                raise TimePortalError(f"exec output: HTTP {response.status_code}: {response.text[:200]}")
            payload = response.json()
            for frame in payload.get("frames") or []:
                data = base64.b64decode(frame["data_b64"])
                chunks.append(data)
                offsets[frame["stream"]] = frame["offset"] + len(data)
            if end := payload.get("exit"):
                text = b"".join(chunks).decode("utf-8", "replace")
                if end.get("reason") == "exited" and end.get("code") == 0:
                    return text
                return f"{text}\n[{end.get('reason')}, exit code {end.get('code')}]"
        raise TimePortalError("command output did not finish in time")

    async def search(self, query: str, num_results: int = 8) -> list[dict[str, Any]]:
        response = await self._request(
            "POST",
            "/time-portal/search",
            headers={"Accept-Datetime": self.as_of},
            json={"query": query, "num_results": num_results},
        )
        if response.status_code != 200:
            raise TimePortalError(f"search: HTTP {response.status_code}: {response.text[:200]}")
        return response.json().get("results") or []
