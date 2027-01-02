"""Send robot conversations through the OpenAI endpoint of Miles session server v2."""

from __future__ import annotations

import re
import time
from typing import Any

import httpx

from miles.rollout.agentic.session import openai_session_url
from miles.utils.rollout_data_config import lower_limit


class StopEpisode(Exception):
    """The episode has no more context or generation budget."""


class ModelServerError(RuntimeError):
    """Raised when the server did not answer a request with a completion; its message has the status and the body."""


class ChatModel:
    def __init__(
        self,
        base_url: str,
        request_kwargs: dict[str, Any] | None = None,
        *,
        model: str = "default",
        api_key: str | None = None,
        max_seq_len: int | None = None,
        max_generated_tokens: int | None = None,
        timeout_s: float = 1800.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.url = openai_session_url(base_url.rstrip("/")) + "/chat/completions"
        self.request_kwargs = dict(request_kwargs or {})
        self.model = model
        self.max_seq_len = max_seq_len
        self.max_generated_tokens = max_generated_tokens  # of all the episode's replies together
        headers = {"Authorization": f"Bearer {api_key}"} if api_key is not None else None
        self.client = httpx.AsyncClient(timeout=timeout_s, transport=transport, headers=headers)
        # the episode so far, for its record
        self.replies = 0
        self.generated_tokens = 0
        self.context_tokens = 0  # of the conversation after the last reply
        self.generation_seconds: list[float] = []
        self.stop_reason: str | None = None

    async def complete(self, messages: list[dict], *, tools: list[dict] | None) -> dict:
        """One session request, preserving native tool definitions and the unmodified assistant reply."""
        if self.max_seq_len is not None and self.context_tokens >= self.max_seq_len:
            self._stop("context")
        payload = {**self.request_kwargs, "model": self.model, "messages": messages, "stream": False}
        payload["separate_reasoning"] = False
        if tools:
            payload["tools"] = tools
        if self.max_generated_tokens is not None:
            remaining = self.max_generated_tokens - self.generated_tokens
            if remaining <= 0:
                self._stop("tokens")
            payload["max_tokens"] = lower_limit(remaining, payload.get("max_tokens"))
        start = time.monotonic()
        response = await self.client.post(self.url, json=payload)
        if response.status_code == 400:
            # SGLang alone knows the expanded multimodal length. Only retry a rejected
            # request with a smaller output budget. A completed turn is never replayed.
            limit = re.search(r"maximum context length of (\d+) tokens.*?: (\d+) tokens from the input", response.text)
            if limit:
                room = lower_limit(int(limit[1]), self.max_seq_len) - int(limit[2])
                if room <= 0:
                    self._stop("context")
                if "max_tokens" not in payload or room < payload["max_tokens"]:
                    response = await self.client.post(self.url, json={**payload, "max_tokens": room})
            elif "is longer than the model's context length" in response.text:
                self._stop("context")
        self.generation_seconds.append(round(time.monotonic() - start, 2))
        if response.status_code != 200:
            raise ModelServerError(f"{self.url} answered {response.status_code}: {response.text[:2000]}")
        data = response.json()
        usage = data.get("usage") or {}
        self.replies += 1
        self.generated_tokens += int(usage.get("completion_tokens") or 0)
        self.context_tokens = int(usage.get("total_tokens") or 0)
        # A new image can exceed a dataset's lower limit even if it fits the engine.
        # Never execute an action that Miles would truncate from the sample.
        if self.max_seq_len is not None and self.context_tokens > self.max_seq_len:
            self._stop("context")
        return data

    async def close(self) -> None:
        await self.client.aclose()

    def _stop(self, reason: str) -> None:
        self.stop_reason = reason
        raise StopEpisode(reason)
