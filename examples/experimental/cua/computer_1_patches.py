"""Patches that fit Harbor's computer-1 to Qwen on a desktop its task image already runs.

- Clicks: the generic provider prompts for a 0..999 grid, the one Qwen-VL clicks on, and rescales it to the
  desktop. A point written as a list is read, and a pointer action without one is sent back to the model.
- Desktop: the session drives the image's own desktop on display ``:1`` instead of starting Xvfb, XFCE and
  Chromium. It checks liveness from the X socket, takes PNG screenshots with the image's capture command, refuses
  zoom and the browser actions, and waits for the screen to settle after each action that changes it.
- History: a request carries at most ``keep_screenshots`` screenshots, the current one included.

They replace private Harbor names, which the contract tests pin against the Harbor fork the README installs.
"""

import asyncio
import json
import shlex
from pathlib import PurePosixPath
from types import SimpleNamespace
from typing import Any

_GRID = 1000
_NEEDS_POINT = frozenset(
    {
        "click",
        "double_click",
        "triple_click",
        "right_click",
        "mouse_down",
        "mouse_up",
        "mouse_move",
        "drag",
        "type_text_at",
    }
)
_BROWSER_ACTIONS = frozenset({"zoom", "navigate", "go_back", "go_forward"})
_BROWSER_PROMPT_LINES = (
    " zoom, navigate,",
    '\n    "url": <string, optional, used by navigate>,',
    '\n    "zoom_region": <[x0, y0, x1, y1] in desktop pixels, optional, used by zoom>,',
    '\n- For "zoom": provide "zoom_region" as [x0, y0, x1, y1] in desktop pixels.'
    "\n  The NEXT screenshot is cropped (no resize) to that region, then auto-resets."
    "\n  Use this to inspect a small UI area at native pixel density.",
    '\n- For "navigate": provide the destination URL in "url".',
)
_applied = False


def apply(*, settle_sec: float, capture_command: str, keep_screenshots: int) -> None:
    """Patch computer-1 in this process; the first call's settings hold for the process's life."""
    global _applied
    if _applied:
        return
    _patch_provider()
    _patch_session(settle_sec=settle_sec, capture_command=capture_command)
    _patch_screenshot_history(keep=keep_screenshots)
    _applied = True


def _patch_provider() -> None:
    from harbor.agents.computer_1.providers import generic
    from harbor.agents.computer_1.providers.base import ModelStep
    from harbor.agents.computer_1.runtime import CoordinateSpace

    template = (generic._TEMPLATES_DIR / "computer-1-json.txt").read_text()
    for line in _BROWSER_PROMPT_LINES:
        if template.count(line) != 1:
            raise ValueError(f"computer-1's prompt template no longer holds {line!r} exactly once")
        template = template.replace(line, "")
    provider_class = generic.GenericJsonProvider
    from_agent = provider_class.from_agent.__func__
    parse = provider_class.parse

    def from_agent_on_desktop(cls, agent):
        provider = from_agent(cls, agent)
        provider.desktop_width = provider.desktop_height = _GRID
        provider._prompt_template = template
        provider.screenshot_format = "png"
        return provider

    def parse_on_grid(self, llm_response):
        step = parse(self, llm_response)
        if step.action is None:
            return step
        _read_list_points(step.action, llm_response.content)
        if missing := _missing_point(step.action):
            return ModelStep(
                needs_retry=True,
                feedback=f'ERROR: a {step.action.type!r} action needs integer {missing}, e.g. "x": 500, "y": 300',
                llm_response=llm_response,
            )
        step.action.source = CoordinateSpace.NORMALIZED_0_999.value
        return step

    provider_class.from_agent = classmethod(from_agent_on_desktop)
    provider_class.parse = parse_on_grid


def _scalar_pair(action: dict[str, Any], x_key: str, y_key: str) -> tuple[Any, Any]:
    x, y = action.get(x_key), action.get(y_key)
    if isinstance(x, list) and len(x) == 2 and (y is None or y == x):
        return x[0], x[1]
    if isinstance(x, list) and len(x) == 1 and isinstance(y, list) and len(y) == 1:
        return x[0], y[0]
    return x, y


def _read_list_points(action, reply: str) -> None:
    from harbor.agents.computer_1.providers.generic import _coerce_int, _extract_json_object

    raw = json.loads(_extract_json_object(reply)[0])["action"]
    coordinate = raw.get("coordinate")
    if raw.get("x") is None and isinstance(coordinate, list) and len(coordinate) == 2:
        raw = {**raw, "x": coordinate[0], "y": coordinate[1]}
    for x_key, y_key in (("x", "y"), ("end_x", "end_y")):
        x, y = _scalar_pair(raw, x_key, y_key)
        setattr(action, x_key, _coerce_int(x))
        setattr(action, y_key, _coerce_int(y))


def _missing_point(action) -> str:
    if action.type in _NEEDS_POINT and None in (action.x, action.y):
        return '"x" and "y"'
    if action.type == "drag" and None in (action.end_x, action.end_y):
        return '"end_x" and "end_y"'
    return ""


def _patch_session(*, settle_sec: float, capture_command: str) -> None:
    from harbor.agents.computer_1 import runtime

    session = runtime.Computer1Session
    execute = session.execute
    unchanged_screen = frozenset({"wait", "sleep", *runtime.TERMINAL_ACTION_TYPES})

    async def start(self) -> None:
        if self._started:
            return
        dirs = " ".join(shlex.quote(d) for d in (runtime._RUNTIME_DIR, runtime._SCREENSHOT_DIR, str(self._agent_dir)))
        await self._exec(
            runtime._bash_inline(f"mkdir -p {dirs}"), timeout_sec=60, label="mkdir runtime dirs", retries=2
        )
        await self._wait_for_x11()
        self._started = True

    async def is_session_alive(self) -> bool:
        try:
            result = await self._raw_exec("test -S /tmp/.X11-unix/X1 && echo ok || echo down", timeout_sec=5)
        except Exception:
            return False
        return "ok" in (result.stdout or "")

    async def reset(self) -> None:
        raise RuntimeError("a desktop session has no browser to relaunch")

    async def no_recovery(self, action_type: str, exc: Exception) -> None:
        return None

    async def execute_and_settle(self, action) -> dict[str, Any]:
        if action.type in _BROWSER_ACTIONS:
            raise runtime.RuntimeRequestError(action.type, 400, f"{action.type!r} is not available on this desktop")
        result = await execute(self, action)
        if action.type not in unchanged_screen and settle_sec > 0:
            await asyncio.sleep(settle_sec)
        return result

    async def fetch_screenshot(self, env_path) -> str:
        target = str(env_path)
        if PurePosixPath(target).suffix.lower() != ".png":
            raise ValueError(f"a desktop session writes PNG screenshots, not {target!r}")
        png = shlex.quote(f"{runtime._SCREENSHOT_DIR}/latest.png")
        # set -e stops before the cp, so a failed capture never hands back the previous screen
        script = (
            f"set -e; export DISPLAY={runtime._DEFAULT_DISPLAY}; "
            f"mkdir -p {shlex.quote(runtime._SCREENSHOT_DIR)} {shlex.quote(str(PurePosixPath(target).parent))}; "
            f"{capture_command} {png}; cp {png} {shlex.quote(target)}"
        )
        await self._exec(
            runtime._bash_inline(script), timeout_sec=max(30, self._request_timeout_sec), label="screenshot"
        )
        return target

    session.start = start
    session.is_session_alive = is_session_alive
    session.reset = reset
    session._recover_chromium_if_needed = no_recovery
    session.execute = execute_and_settle
    session.fetch_screenshot = fetch_screenshot


def _images_in(prompt: Any) -> int:
    turns = [prompt] if isinstance(prompt, dict) else prompt if isinstance(prompt, list) else []
    return sum(
        isinstance(part, dict) and part.get("type") == "image_url"
        for turn in turns
        if isinstance(turn, dict) and isinstance(turn.get("content"), list)
        for part in turn["content"]
    )


def _patch_screenshot_history(*, keep: int) -> None:
    from harbor.agents.computer_1.computer_1 import Computer1

    query = Computer1._query_litellm
    fallback_history = Computer1._fallback_message_history

    def trim(agent, messages: list[Any], prompt_images: int) -> None:
        holder = SimpleNamespace(messages=messages)
        agent._compactor._trim_old_screenshots(holder, keep_last=max(0, keep - prompt_images))

    async def query_trimmed(self, chat, prompt, *args, **kwargs):
        trim(self, chat.messages, _images_in(prompt))
        return await query(self, chat, prompt, *args, **kwargs)

    def fallback_history_trimmed(self):
        history = fallback_history(self)
        trim(self, history, int(self._enable_images and self._latest_screenshot_path is not None))
        return history

    Computer1._query_litellm = query_trimmed
    Computer1._fallback_message_history = fallback_history_trimmed
