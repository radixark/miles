"""Image and video generation as tools an agent function offers its policy.

The policy calls ``generate_image`` or ``generate_video``. The reply is a tool message whose media part holds the path
of a file in the shared media directory, which every engine and trainer rank mounts, and whose text gives that path so
a later call can name the image as a reference. A call the policy can fix (a bad argument, a request the engine
refuses) comes back as a tool error it reads and is listed in the tool's ``errors``; an engine that stays unavailable,
or media that cannot be saved, ends the episode with ``InfraAbort("DiffusionUnavailable")``, so its group is dropped.

Each tool is built from one entry of the ``models`` an agent function is given: its model's router URL and the request
settings of its ``--sglang-config`` entry, so this works in an agent function's own process, which has no ``args``.
"""

import contextlib
import json
import logging
import os
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any

from miles.rollout.agentic.errors import InfraAbort
from miles.rollout.agentic.rollout_limits import rollout_semaphore
from miles.rollout.generate_utils.image_generation import (
    ImageGenerationClient,
    ImageGenerationRefused,
    ImageGenerationUnavailable,
    ImageRequest,
)
from miles.rollout.generate_utils.video_generation import (
    VideoGenerationClient,
    VideoGenerationRefused,
    VideoGenerationUnavailable,
    VideoRequest,
)
from miles.utils.media_refs import agent_shared_media_dir, materialize_media_ref
from miles.utils.retry_utils import NonRetryableError

logger = logging.getLogger(__name__)

IMAGE_TOOL = "generate_image"
VIDEO_TOOL = "generate_video"
_MAX_RETRIES = 2


@dataclass(frozen=True)
class GeneratedMedia:
    kind: str  # "image" or "video"
    path: str
    seed: int
    tool_call_id: str


@dataclass(frozen=True)
class ToolError:
    """A call answered with an error: ``refused`` by the engine (a 4xx, which a run-fixed setting can cause as well as
    the policy), or ``arguments`` the policy sent that the tool rejected before any request."""

    tool: str | None
    cause: str  # "refused" or "arguments"
    message: str
    tool_call_id: str


class _ToolCallError(Exception):
    """A call the policy can correct; its message is the tool's reply."""


class _EngineRefused(_ToolCallError):
    pass


class _DiffusionTool:
    """One tool of one episode: ``spec`` goes in the policy's chat request, ``call`` answers each call of it.

    The n-th request this tool sends, counting from 0, uses seed ``(seed + n) % 2**32``; the policy never picks one,
    and a retry resends the same seed.
    """

    name: str
    _kind: str

    def __init__(self, model: Mapping[str, Any], *, seed: int, media_dir: str | None) -> None:
        media_dir = media_dir or agent_shared_media_dir()
        if media_dir is None or not os.path.isabs(media_dir):
            raise ValueError(f"the media directory must be an absolute path every node mounts, got {media_dir!r}")
        self.media_dir = os.path.normpath(media_dir)
        self.media: list[GeneratedMedia] = []
        self.errors: list[ToolError] = []
        self._seed = seed
        self._requests_sent = 0
        self._model_name = model.get("name") or model["url"]
        self._max_concurrent_requests = model.get("max_concurrent_requests")

    async def call(self, tool_call: Any) -> dict:
        """The tool message answering ``tool_call``, an OpenAI tool call or its dict.

        Raises:
            InfraAbort: The engine stayed unavailable or answered with something that is not media, or the media could
                not be saved.
        """
        tool_call_id, name, raw_arguments = _parse_call(tool_call)
        try:
            if name != self.name:
                raise _ToolCallError(f"unknown tool {name!r}; this tool is {self.name!r}")
            path, seed = await self._generate_media(_arguments(raw_arguments))
        except _ToolCallError as e:
            cause = "refused" if isinstance(e, _EngineRefused) else "arguments"
            if cause == "refused":
                logger.warning(f"{name} call {tool_call_id}: {e}")
            self.errors.append(ToolError(tool=name, cause=cause, message=str(e), tool_call_id=tool_call_id))
            return {"role": "tool", "tool_call_id": tool_call_id, "content": f"Error: {e}"}
        self.media.append(GeneratedMedia(kind=self._kind, path=path, seed=seed, tool_call_id=tool_call_id))
        media_part = {"type": f"{self._kind}_url", f"{self._kind}_url": {"url": path}}
        text_part = {"type": "text", "text": f"{self._kind} saved at {path}"}
        return {"role": "tool", "tool_call_id": tool_call_id, "content": [media_part, text_part]}

    async def _generate_media(self, arguments: dict) -> tuple[str, int]:
        raise NotImplementedError

    async def _send(self, generation: Callable[[], Awaitable[Any]], *, refused: type[NonRetryableError]) -> Any:
        limit = self._max_concurrent_requests
        # Holds a slot for the whole call, retries included, across all of a rollout's agent processes on this host.
        slot = rollout_semaphore(f"diffusion-tool-{self._model_name}", limit) if limit else contextlib.nullcontext()
        async with slot:
            return await _generate(generation(), refused=refused)

    def _next_seed(self) -> int:
        seed = (self._seed + self._requests_sent) % 2**32
        self._requests_sent += 1
        return seed


class ImageTool(_DiffusionTool):
    """``generate_image``: the policy chooses the prompt and the negative prompt; the model's entry sets the rest."""

    name = IMAGE_TOOL
    _kind = "image"

    def __init__(self, model: Mapping[str, Any], *, seed: int, media_dir: str | None = None) -> None:
        super().__init__(model, seed=seed, media_dir=media_dir)
        self.spec = _image_spec()
        self._client = ImageGenerationClient.for_model(model, max_retries=_MAX_RETRIES)

    async def _generate_media(self, arguments: dict) -> tuple[str, int]:
        _check_keys(arguments, required={"prompt"}, optional={"negative_prompt"})
        request = ImageRequest(
            prompt=_text(arguments, "prompt"),
            negative_prompt=_text(arguments, "negative_prompt") if "negative_prompt" in arguments else None,
            seed=self._next_seed(),
        )
        png = await self._send(lambda: self._client.generate_image(request), refused=ImageGenerationRefused)
        try:
            return materialize_media_ref(png, self.media_dir), request.seed
        except OSError as e:
            raise InfraAbort("DiffusionUnavailable", f"could not save the image in {self.media_dir}: {e!r}") from e


class VideoTool(_DiffusionTool):
    """``generate_video``: the policy chooses the prompt, the length and the reference images.

    ``request_fields(seconds, reference_images)`` returns the model's own request fields for one call, such as H3's
    ``target``, from the length and reference paths already checked against this tool's limits. Make it a
    module-level function, so it can be handed to an agent process.
    """

    name = VIDEO_TOOL
    _kind = "video"

    def __init__(
        self,
        model: Mapping[str, Any],
        *,
        seed: int,
        max_seconds: int,
        min_seconds: int = 1,
        min_references: int = 0,
        max_references: int | None = None,
        request_fields: Callable[[int, tuple[str, ...]], Mapping[str, Any]] | None = None,
        media_dir: str | None = None,
    ) -> None:
        if not 1 <= min_seconds <= max_seconds:
            raise ValueError(f"need 1 <= min_seconds <= max_seconds, got {min_seconds} and {max_seconds}")
        if min_references < 0 or (max_references is not None and max_references < min_references):
            raise ValueError(f"need 0 <= min_references <= max_references, got {min_references} and {max_references}")
        super().__init__(model, seed=seed, media_dir=media_dir)
        self._min_seconds, self._max_seconds = min_seconds, max_seconds
        self._min_references, self._max_references = min_references, max_references
        self._request_fields = request_fields
        self.spec = _video_spec(
            min_seconds=min_seconds,
            max_seconds=max_seconds,
            min_references=min_references,
            max_references=max_references,
        )
        self._client = VideoGenerationClient.for_model(model, clip_dir=self.media_dir, max_retries=_MAX_RETRIES)

    async def _generate_media(self, arguments: dict) -> tuple[str, int]:
        _check_keys(arguments, required={"prompt"}, optional={"seconds", "reference_images"})
        seconds = arguments.get("seconds", self._max_seconds)
        if (
            isinstance(seconds, bool)
            or not isinstance(seconds, int)
            or not self._min_seconds <= seconds <= self._max_seconds
        ):
            raise _ToolCallError(
                f"seconds must be a whole number from {self._min_seconds} to {self._max_seconds}, got {seconds!r}"
            )
        prompt = _text(arguments, "prompt")
        reference_images = self._reference_images(arguments.get("reference_images", []))
        request = VideoRequest(
            prompt=prompt,
            reference_images=reference_images,
            seed=self._next_seed(),
            seconds=seconds,
            fields=self._request_fields(seconds, reference_images) if self._request_fields else {},
        )
        path = await self._send(lambda: self._client.generate_video(request), refused=VideoGenerationRefused)
        return path, request.seed

    def _reference_images(self, paths: Any) -> tuple[str, ...]:
        if not isinstance(paths, list) or not all(isinstance(path, str) for path in paths):
            raise _ToolCallError(f"reference_images must be a list of paths, got {paths!r}")
        if (most := self._max_references) is not None and len(paths) > most:
            raise _ToolCallError(f"at most {most} reference image(s), got {len(paths)}")
        if len(paths) < (least := self._min_references):
            raise _ToolCallError(f"at least {least} reference image(s), got {len(paths)}")
        for path in paths:
            # Engines read what a reference names, so it must be a file in the shared media directory.
            if not (os.path.isabs(path) and _is_within(path, self.media_dir) and os.path.isfile(path)):
                raise _ToolCallError(f"reference image {path!r} is not a file in {self.media_dir}")
        return tuple(paths)


async def _generate(generation, *, refused: type[NonRetryableError]):
    try:
        return await generation
    except refused as e:
        raise _EngineRefused(f"the engine refused the request: {e}") from e
    except (ImageGenerationUnavailable, VideoGenerationUnavailable, NonRetryableError) as e:
        raise InfraAbort("DiffusionUnavailable", f"diffusion tool failed: {e}") from e


def _is_within(path: str, directory: str) -> bool:
    return os.path.commonpath([os.path.normpath(path), directory]) == directory


def _parse_call(tool_call: Any) -> tuple[str, str, Any]:
    if isinstance(tool_call, Mapping):
        function = tool_call.get("function") or {}
        return tool_call.get("id"), function.get("name"), function.get("arguments")
    return tool_call.id, tool_call.function.name, tool_call.function.arguments


def _arguments(raw: Any) -> dict:
    if isinstance(raw, str):
        try:
            raw = json.loads(raw) if raw.strip() else {}
        except json.JSONDecodeError as e:
            raise _ToolCallError(f"the arguments are not JSON: {e}") from e
    if not isinstance(raw, dict):
        raise _ToolCallError(f"the arguments must be a JSON object, got {raw!r}")
    return raw


def _check_keys(arguments: dict, *, required: set[str], optional: set[str]) -> None:
    if missing := sorted(required - arguments.keys()):
        raise _ToolCallError(f"missing argument(s) {missing}")
    if unexpected := sorted(arguments.keys() - required - optional):
        raise _ToolCallError(f"unexpected argument(s) {unexpected}")


def _text(arguments: dict, name: str) -> str:
    value = arguments[name]
    if not isinstance(value, str) or not value.strip():
        raise _ToolCallError(f"{name} must be a non-empty string, got {value!r}")
    return value


def _image_spec() -> dict:
    return _function_spec(
        IMAGE_TOOL,
        "Generate one image from a text prompt. The reply shows the image and gives its path.",
        {
            "prompt": {"type": "string", "description": "What the image shows."},
            "negative_prompt": {"type": "string", "description": "What the image must not show."},
        },
        required=["prompt"],
    )


def _video_spec(*, min_seconds: int, max_seconds: int, min_references: int, max_references: int | None) -> dict:
    return _function_spec(
        VIDEO_TOOL,
        "Generate one video clip from a text prompt. The reply shows the clip and gives its path.",
        {
            "prompt": {"type": "string", "description": "What happens in the clip."},
            "seconds": {
                "type": "integer",
                "minimum": min_seconds,
                "maximum": max_seconds,
                "description": f"The clip's length in whole seconds, {max_seconds} if left out.",
            },
            "reference_images": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Paths of images from earlier replies that the clip should show.",
                **({"minItems": min_references} if min_references else {}),
                **({} if max_references is None else {"maxItems": max_references}),
            },
        },
        required=["prompt", "reference_images"] if min_references else ["prompt"],
    )


def _function_spec(name: str, description: str, properties: dict, *, required: list[str]) -> dict:
    parameters = {"type": "object", "properties": properties, "required": required, "additionalProperties": False}
    return {"type": "function", "function": {"name": name, "description": description, "parameters": parameters}}
