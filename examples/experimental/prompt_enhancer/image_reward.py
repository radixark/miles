"""ImageReward (RePrompt's own reward) as a reward pool scorer: `scorer_path:
examples.experimental.prompt_enhancer.image_reward.ImageRewardScorer`.

ImageReward needs transformers 4.x, so it cannot load in Miles' environment. Each pool worker starts `scorer_server.py`
under `python`, a venv with `image-reward` (README.md has the pins), on the worker's own device, bound to the worker so
it dies with it, and posts each image to it. A worker whose server has exited exits too, so its pool restarts both.
"""

import base64
import logging
import os
import time

import httpx
import torch

from miles.utils.http_utils import find_available_port
from miles.utils.workers.process_utils import launch_bound_subprocess

logger = logging.getLogger(__name__)

_SERVER_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scorer_server.py")


class ImageRewardScorer:
    def __init__(
        self,
        *,
        device: torch.device,
        python: str,
        server_script: str = _SERVER_SCRIPT,
        startup_timeout_secs: float = 600.0,
        request_timeout_secs: float = 300.0,
    ) -> None:
        port = find_available_port(18200)
        self.url = f"http://127.0.0.1:{port}"
        # The child inherits this worker's visible devices, so the worker's local index names the same GPU.
        argv = [python, server_script, "--host", "127.0.0.1", "--port", str(port), "--device", str(device)]
        self._process = launch_bound_subprocess(argv, envs={})
        self._client = httpx.Client(timeout=request_timeout_secs)
        self._wait_ready(startup_timeout_secs)

    def score_batch(self, images: list[bytes], prompts: list[str]) -> list[float | None]:
        """One ImageReward score per image, or None for an image the server cannot read."""
        return [self._score(image, prompt) for image, prompt in zip(images, prompts, strict=True)]

    def _score(self, image: bytes, prompt: str) -> float | None:
        payload = {"image_b64": base64.b64encode(image).decode(), "prompt": prompt}
        try:
            response = self._client.post(f"{self.url}/score", json=payload)
        except httpx.TransportError:
            if (code := self._process.poll()) is not None:
                # The pool restarts a worker whose actor died, never one whose call raised.
                logger.error(f"scorer_server.py at {self.url} exited with {code}; exiting so the pool restarts this worker")
                os._exit(1)
            raise
        if response.status_code == 400:
            return None
        response.raise_for_status()
        return float(response.json()["image_reward"])

    def _wait_ready(self, timeout_secs: float) -> None:
        deadline = time.monotonic() + timeout_secs
        while time.monotonic() < deadline:
            if (code := self._process.poll()) is not None:
                raise RuntimeError(f"scorer_server.py exited with {code} before it was ready")
            try:
                if self._client.get(f"{self.url}/health", timeout=5).status_code == 200:
                    return
            except httpx.TransportError:
                pass
            time.sleep(1)
        raise TimeoutError(f"scorer_server.py at {self.url} was not ready within {timeout_secs}s")
