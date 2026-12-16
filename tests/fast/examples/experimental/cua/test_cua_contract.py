"""Contract tests against the REAL harbor package: what the agent function builds and patches must be something
Harbor's own computer-1 accepts and runs.

Skipped wherever harbor is not installed (CPU CI today); they run in any environment provisioned per the README,
and pin every private Harbor name the patches replace.
"""

import asyncio
import base64
import json
import os
import shlex
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import PurePosixPath
from types import SimpleNamespace

import pytest

harbor = pytest.importorskip("harbor")

import computer_1_patches as patches  # noqa: E402
import cua_agent_function as caf  # noqa: E402
from harbor.agents.computer_1 import runtime  # noqa: E402
from harbor.agents.computer_1.computer_1 import Computer1, Computer1Chat, EpisodeLoggingPaths  # noqa: E402
from harbor.agents.computer_1.providers import generic  # noqa: E402
from harbor.agents.computer_1.providers.base import image_url_part  # noqa: E402
from harbor.agents.computer_1.providers.generic import GenericJsonProvider  # noqa: E402
from harbor.agents.computer_1.runtime import (  # noqa: E402
    Computer1Session,
    ComputerAction,
    DisplayGeometry,
    RuntimeRequestError,
    normalize_completion_action,
)
from harbor.agents.factory import AgentFactory  # noqa: E402
from harbor.llms.base import LLMResponse  # noqa: E402
from harbor.models.trial.config import TrialConfig  # noqa: E402

from miles.utils.media_refs import collect_media_refs  # noqa: E402

_SESSION_SAMPLING = {"temperature": 1.0, "top_p": 1.0, "top_k": -1, "max_tokens": 512}


@pytest.fixture
def tasks_dir(tmp_path, monkeypatch):
    (tmp_path / "task-1").mkdir()
    monkeypatch.setenv("HARBOR_TASKS_DIR", str(tmp_path))
    monkeypatch.setenv("HARBOR_ENV_TYPE", "e2b")
    for var in ("HARBOR_CUA_DESKTOP_SIZE", "HARBOR_AGENT_MAX_ITERATIONS", "HARBOR_MAX_SEQ_LEN"):
        monkeypatch.delenv(var, raising=False)
    return tmp_path


@pytest.fixture
def chat_server():
    requests: list[tuple[str, dict, dict]] = []
    reply = json.dumps(
        {
            "id": "r",
            "object": "chat.completion",
            "created": 0,
            "model": "model",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": '{"analysis": "", "plan": "", "action": {"type": "wait"}}',
                    },
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }
    ).encode()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            requests.append((self.path, {k.lower(): v for k, v in self.headers.items()}, body))
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", requests
    server.shutdown()


_PATCHED = [
    (GenericJsonProvider, "from_agent"),
    (GenericJsonProvider, "parse"),
    *[
        (Computer1Session, name)
        for name in (
            "start",
            "is_session_alive",
            "reset",
            "_recover_chromium_if_needed",
            "execute",
            "fetch_screenshot",
        )
    ],
    (Computer1, "_query_litellm"),
    (Computer1, "_fallback_message_history"),
]
_X_SOCKET_ALIVE = "test -S /tmp/.X11-unix/X1 && echo ok || echo down"
_PNG = "/tmp/computer_1-screenshots/latest.png"


def _computer_1(session_url: str, logs_dir):
    settings = caf.Settings.from_env()
    cfg = caf.build_trial_config(
        {"instance_id": "task-1", "agent_name": "computer-1", "max_seq_len": 4096},
        session_url,
        _SESSION_SAMPLING,
        settings,
    )
    return AgentFactory.create_agent_from_config(cfg.agent, logs_dir=logs_dir)


@pytest.fixture
def patched(tasks_dir, tmp_path, monkeypatch):
    """Harbor's own computer-1 for each test, then patched with the given settings."""
    for owner, name in _PATCHED:
        monkeypatch.setattr(owner, name, owner.__dict__[name])
    monkeypatch.setattr(patches, "_applied", False)

    def build(session_url="http://s/sessions/s1/v1", *, settle_sec=2.0, capture_command="grab", keep_screenshots=2):
        patches.apply(settle_sec=settle_sec, capture_command=capture_command, keep_screenshots=keep_screenshots)
        return _computer_1(session_url, tmp_path)

    return build


def _patched_provider(patched):
    agent = patched()  # before from_agent is looked up, so the patched one is
    return GenericJsonProvider.from_agent(agent)


def _reply(action: dict) -> LLMResponse:
    return LLMResponse(content=json.dumps({"analysis": "", "plan": "", "action": action}))


def _on_full_hd(action):
    return normalize_completion_action(action, DisplayGeometry(desktop_width=1920, desktop_height=1080))


# --- clicks on the 0..999 grid -----------------------------------------------------


def test_grid_clicks_land_on_the_desktop(patched):
    provider = _patched_provider(patched)

    assert "1000x1000 pixels" in provider.record_text("task")
    click = _on_full_hd(provider.parse(_reply({"type": "click", "x": 999, "y": 500})).action)
    assert (click.x, click.y) == (1919, 540)


@pytest.mark.parametrize(
    "action",
    [
        {"type": "click", "x": [499, 284]},
        {"type": "click", "x": [499], "y": [284]},
        {"type": "click", "x": [499, 284], "y": [499, 284]},
        {"type": "click", "coordinate": [499, 284]},
        {"type": "click", "x": ["499", 284.0]},
    ],
)
def test_a_point_written_as_a_list_lands_where_it_pointed(patched, action):
    provider = _patched_provider(patched)

    click = _on_full_hd(provider.parse(_reply(action)).action)
    assert (click.x, click.y) == (959, 307)


@pytest.mark.parametrize(
    "action",
    [
        {"type": "drag", "x": [133, 29], "end_x": [700, 400]},
        {"type": "drag", "x": [133], "y": [29], "end_x": [700], "end_y": [400]},
    ],
)
def test_a_drag_written_as_lists_moves_between_both_points(patched, action):
    provider = _patched_provider(patched)

    drag = _on_full_hd(provider.parse(_reply(action)).action)
    assert (drag.x, drag.y, drag.end_x, drag.end_y) == (255, 31, 1345, 432)


@pytest.mark.parametrize(
    ("action", "missing"),
    [
        ({"type": "click", "x": 992}, '"x" and "y"'),
        ({"type": "click"}, '"x" and "y"'),
        ({"type": "right_click", "x": [1, 2, 3]}, '"x" and "y"'),
        ({"type": "click", "x": [499, 284], "y": [500, 300]}, '"x" and "y"'),
        ({"type": "drag", "x": 133, "y": 29}, '"end_x" and "end_y"'),
        ({"type": "drag", "x": 133, "y": 29, "end_x": [1, 2, 3]}, '"end_x" and "end_y"'),
    ],
)
def test_a_pointer_action_with_no_readable_point_is_retried_not_clicked_at_the_corner(patched, action, missing):
    provider = _patched_provider(patched)

    reply = _reply(action)
    step = provider.parse(reply)
    assert step.needs_retry and step.action is None
    assert missing in step.feedback
    assert step.llm_response is reply


def test_actions_without_a_point_and_scalar_points_parse_as_before(patched):
    provider = _patched_provider(patched)

    key = provider.parse(_reply({"type": "key", "keys": ["ctrl", "s"]}))
    assert not key.needs_retry and key.action.keys == ["ctrl", "s"]
    scroll = provider.parse(_reply({"type": "scroll", "scroll_y": 300}))
    assert not scroll.needs_retry and (scroll.action.x, scroll.action.y) == (None, None)
    reply = _reply({"type": "click", "x": 999, "y": 500})
    click = provider.parse(reply)
    assert click.message == reply.content and click.llm_response is reply


# --- the image's own desktop -------------------------------------------------------


def _recording_environment():
    commands: list[str] = []

    async def exec(command, timeout_sec=None, user=None, **kwargs):
        commands.append(command)
        return SimpleNamespace(stdout="ok", stderr="", return_code=0)

    return SimpleNamespace(exec=exec, default_user=None), commands


def _started(agent):
    environment, commands = _recording_environment()
    asyncio.run(agent.setup(environment))
    started = list(commands)
    commands.clear()
    return agent._session, started, commands


def test_the_session_starts_no_desktop_or_browser(patched):
    _, started, _ = _started(patched())

    assert not [c for c in started for word in ("Xvfb", "startxfce4", "x11vnc", "chromium") if word in c]
    assert len(started) == 2
    assert "mkdir -p" in started[0]
    assert started[1] == "test -S /tmp/.X11-unix/X1 && echo ok || echo wait"


def test_liveness_reads_only_the_x_socket_and_nothing_relaunches_a_browser(patched):
    session, _, commands = _started(patched())

    assert asyncio.run(session.is_session_alive()) is True
    assert commands == [_X_SOCKET_ALIVE]
    assert asyncio.run(session._recover_chromium_if_needed("click", RuntimeError())) is None
    with pytest.raises(RuntimeError, match="no browser"):
        asyncio.run(session.reset())


def test_browser_actions_are_refused_and_screen_changes_settle(patched, monkeypatch):
    session, _, _ = _started(patched(settle_sec=0.25))
    sleeps = []

    async def recorded_sleep(delay, *args, **kwargs):
        sleeps.append(delay)

    monkeypatch.setattr(asyncio, "sleep", recorded_sleep)

    for action in (ComputerAction(type="navigate", url="https://example.com"), ComputerAction(type="zoom")):
        with pytest.raises(RuntimeRequestError, match="not available"):
            asyncio.run(session.execute(action))
    asyncio.run(session.execute(ComputerAction(type="click", x=5, y=5)))
    asyncio.run(session.execute(ComputerAction(type="wait")))
    assert sleeps == [0.25, 1.0]


def test_the_capture_command_takes_a_png_screenshot_and_the_prompt_drops_the_browser(patched):
    agent = patched(capture_command="/opt/lite-eval/bin/capture")
    session, _, commands = _started(agent)
    provider = GenericJsonProvider.from_agent(agent)

    asyncio.run(session.fetch_screenshot("/logs/agent/screenshot_1.png"))
    assert (
        f"; /opt/lite-eval/bin/capture {_PNG}; cp {_PNG} /logs/agent/screenshot_1.png" in shlex.split(commands[0])[2]
    )
    with pytest.raises(ValueError, match="PNG"):
        asyncio.run(session.fetch_screenshot("/logs/agent/screenshot_1.webp"))
    assert provider.screenshot_format == "png"
    assert '"navigate"' not in provider.record_text("task") and "zoom_region" not in provider.record_text("task")


def test_a_failed_capture_never_hands_back_the_previous_screen(patched, tmp_path, monkeypatch):
    shots = tmp_path / "shots"
    shots.mkdir()
    (shots / "latest.png").write_bytes(b"previous screen")
    monkeypatch.setattr(runtime, "_SCREENSHOT_DIR", str(shots))

    async def bash(command, timeout_sec=None, user=None, **kwargs):
        env = {**os.environ, "BASH_FUNC_grab%%": "() { return 1; }"}
        done = subprocess.run(["bash", "-c", command], capture_output=True, text=True, env=env)
        return SimpleNamespace(stdout=done.stdout, stderr=done.stderr, return_code=done.returncode)

    agent = patched(capture_command="grab")
    agent._session = session = Computer1Session(SimpleNamespace(exec=bash, default_user=None), PurePosixPath(tmp_path))
    target = tmp_path / "agent" / "screenshot_2.png"

    with pytest.raises(RuntimeRequestError):
        asyncio.run(session.fetch_screenshot(str(target)))
    assert not target.exists()


def _image_turn(text: str) -> dict:
    return {"role": "user", "content": [{"type": "text", "text": text}, image_url_part("data:image/png;base64,AA==")]}


def _images(messages) -> int:
    return sum(
        part.get("type") == "image_url" for m in messages if isinstance(m["content"], list) for part in m["content"]
    )


def test_a_request_carries_at_most_the_kept_screenshots(patched, chat_server):
    base_url, requests = chat_server
    agent = patched(f"{base_url}/sessions/s1/v1", keep_screenshots=2)
    agent._chat = chat = Computer1Chat(agent._llm)
    for turn in range(3):
        chat.messages.extend([_image_turn(f"screen {turn}"), {"role": "assistant", "content": "click"}])

    asyncio.run(agent._query_litellm(chat, [_image_turn("now")], EpisodeLoggingPaths(None, None, None)))
    agent._latest_screenshot_path = "/logs/agent/screenshot_4.png"

    assert _images(requests[0][2]["messages"]) == 2
    assert _images(agent._fallback_message_history()) == 1


def test_the_private_harbor_names_the_patches_touch_exist(tasks_dir, tmp_path):
    agent = _computer_1("http://s/sessions/s1/v1", tmp_path)
    session = Computer1Session(_recording_environment()[0], PurePosixPath("/logs/agent"))

    assert all(
        hasattr(runtime, name) for name in ("_RUNTIME_DIR", "_SCREENSHOT_DIR", "_DEFAULT_DISPLAY", "_bash_inline")
    )
    assert (generic._TEMPLATES_DIR / "computer-1-json.txt").is_file()
    assert hasattr(GenericJsonProvider.from_agent(agent), "_prompt_template")
    assert all(
        callable(getattr(session, name))
        for name in ("_recover_chromium_if_needed", "_wait_for_x11", "_exec", "_raw_exec")
    )
    assert all(hasattr(session, name) for name in ("_started", "_agent_dir", "_request_timeout_sec"))
    assert all(callable(getattr(agent, name)) for name in ("_query_litellm", "_fallback_message_history"))
    assert callable(agent._compactor._trim_old_screenshots)
    assert all(hasattr(agent, name) for name in ("_enable_images", "_latest_screenshot_path"))


# --- the trial config Harbor gets -------------------------------------------------


def test_the_built_config_is_a_valid_trial_config_harbor_builds_computer_1_from(tasks_dir, tmp_path):
    settings = caf.Settings.from_env()
    cfg = caf.build_trial_config(
        {"instance_id": "task-1", "max_seq_len": 4096}, "http://s/sessions/s1/v1", _SESSION_SAMPLING, settings
    )

    validated = TrialConfig.model_validate(cfg.model_dump())
    assert (validated.agent.name, validated.agent.kwargs["desktop_width"]) == ("computer-1", 1920)
    agent = AgentFactory.create_agent_from_config(cfg.agent, logs_dir=tmp_path)
    assert type(agent) is Computer1 and agent._enable_images is True


def test_every_call_computer_1_makes_carries_miles_sampling_and_the_placeholder_key(
    tasks_dir, tmp_path, monkeypatch, chat_server
):
    monkeypatch.setenv("OPENAI_API_KEY", "a-real-provider-key")
    base_url, requests = chat_server
    agent = _computer_1(f"{base_url}/sessions/s1/v1", tmp_path)
    agent._chat = chat = Computer1Chat(agent._llm)
    screenshot = f"data:image/png;base64,{base64.b64encode(b'screen').decode()}"

    async def every_kind_of_call():
        prompt = [{"role": "user", "content": [{"type": "text", "text": "Begin."}, image_url_part(screenshot)]}]
        await agent._query_litellm(chat, prompt, EpisodeLoggingPaths(None, None, None))
        assert await agent._compactor._build_summary_from_history(chat, "the task") is not None
        assert await agent._compactor._build_short_summary("the task", "the screen") is not None
        await agent._litellm_extract_text_fallback("the task")

    asyncio.run(every_kind_of_call())

    assert len(requests) == 4
    for path, headers, body in requests:
        assert path == "/sessions/s1/v1/chat/completions"
        assert headers["authorization"] == "Bearer dummy"
        assert {key: body.get(key) for key in _SESSION_SAMPLING} == _SESSION_SAMPLING
    assert len(collect_media_refs(requests[0][2]["messages"], str(tmp_path / "media"))["images"]) == 1


def test_harbor_loads_a_lite_osworld_task_dir(tmp_path):
    from argparse import Namespace

    from harbor.models.task.task import Task

    from .test_lite_osworld import make_tasks

    timeouts = Namespace(agent_timeout_sec=1800.0, verifier_timeout_sec=600.0, setup_timeout_sec=300.0)
    make_tasks.write_task_dir(tmp_path, "calc_1", "eval", "Fill the blanks.", timeouts)

    task = Task(tmp_path / "calc_1")
    assert task.instruction == "Fill the blanks."
    assert task.config.environment.healthcheck.command == "/opt/lite-eval/run setup calc_1"
