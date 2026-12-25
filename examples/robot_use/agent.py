"""Miles agent for vision-based LIBERO episodes. The simulator never receives the session address or API key."""

from __future__ import annotations

import asyncio
import json
import os
import re
import tempfile
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from examples.robot_use.data.libero.task import task_dir
from examples.robot_use.data.make_episodes import BACKEND, DATASET
from examples.robot_use.session import ChatModel, StopEpisode
from miles.rollout.agentic.rollout_limits import rollout_semaphore

_WORKER = "examples.robot_use.worker"
_ROOT = Path(__file__).resolve().parents[2]


def _settings(metadata: dict[str, Any]) -> dict:
    interface = metadata["interface"]
    if (
        interface not in ("pyrua-coder", "fast-rua", "zap", "pear")
        or metadata["backend"] != BACKEND
        or metadata["dataset"] != DATASET
    ):
        raise ValueError("expected a LIBERO episode for pyrua-coder, fast-rua, zap or pear")
    match = re.fullmatch(r"(libero_[a-z0-9_]+)/([0-9]+)", metadata["scene"])
    if not match or int(metadata["seed"]) < 0:
        raise ValueError("expected libero_<suite>/<task> and a nonnegative trial")
    suite, task = match[1], int(match[2])
    endpoint = os.getenv("ROBOT_USE_SAM3_ENDPOINT", "").strip()
    if interface == "fast-rua" and not endpoint.startswith(("http://", "https://")):
        raise ValueError("Fast-RUA needs a SAM3 service URL")
    if interface == "zap" and not endpoint:
        raise ValueError("ZAP needs a SAM3 endpoint or an explicit 'sim' setting for offline tests")
    directory = None
    if interface != "fast-rua":
        directory = str(Path(task_dir(os.environ["LIBERO_BUNDLES"], suite, task)).resolve())
    return dict(
        interface=interface,
        sam3_endpoint=endpoint if interface != "pear" and endpoint not in ("", "sim") else None,
        suite=suite,
        task=task,
        seed=int(metadata["seed"]),
        directory=directory,
        thinking=bool(int(os.getenv("ROBOT_USE_THINKING", "0"))),
        max_cells=metadata.get("max_cells"),
        max_turns=metadata["max_turns"],
        episode_timeout_s=metadata["episode_timeout_s"],
    )


def observations(message: dict, history: list[dict]) -> list[dict]:
    """Coder bundles the Python results in one user message. Unwrap them for native tool templates."""
    content = message["content"]
    opening, closing = "<tool_response>\n", "\n</tool_response>"
    if (
        not history
        or not isinstance(content, list)
        or not content
        or not content[0].get("text", "").startswith(opening)
    ):
        return [message]
    calls = history[-1].get("tool_calls") or []
    results, parts = [], []
    for block in content:
        if block["type"] != "text":
            parts.append(block)
            continue
        pieces = block["text"].split(closing)
        for i, piece in enumerate(pieces):
            piece = piece.removeprefix("\n" + opening).removeprefix(opening)
            if piece:
                parts.append({"type": "text", "text": piece})
            if i < len(pieces) - 1:
                index = len(results)
                call_id = calls[index]["id"] if index < len(calls) else f"call_{len(history) - 1}_{index}"
                results.append(dict(role="tool", tool_call_id=call_id, content=parts))
                parts = []
    if parts or not results:
        raise ValueError("incomplete Coder tool response")
    return results


async def _send(process, value):
    process.stdin.write(json.dumps(value).encode() + b"\n")
    await process.stdin.drain()


async def _play(process, model: ChatModel, settings: dict) -> dict:
    await _send(process, settings)
    history = []
    images = 0
    while line := await process.stdout.readline():
        event = json.loads(line)
        if "error" in event:
            raise RuntimeError(f"MuJoCo worker failure: {event['error']}")
        if "result" in event:
            return {**event["result"], "images": images}
        if event.get("system"):
            if history:
                raise ValueError("system prompt must come before the first observation")
            history.append({"role": "system", "content": event["system"]})
        observation = event["observation"]
        if isinstance(observation, list):
            added = observation  # Fast-RUA already separates tool messages and captioned images.
        else:
            added = observations(observation, history) if event["tools"] else [observation]
        images += sum(p["type"] == "image_url" for m in added if isinstance(m["content"], list) for p in m["content"])
        history.extend(added)
        try:
            response = await model.complete(history, tools=event["tools"])
        except StopEpisode:
            return {"success": False, "end_reason": model.stop_reason, "images": images}
        choice = response["choices"][0]
        # A partial action cannot be executed. A fresh prompt would roll back the session.
        if choice.get("finish_reason") == "length":
            return {"success": False, "end_reason": "length", "images": images}
        history.append(choice["message"])
        await _send(process, {"choices": [choice], "usage": response.get("usage", {})})
    raise RuntimeError(f"LIBERO worker exited without a verdict (exit {await process.wait()})")


async def _episode(model: ChatModel, settings: dict) -> dict:
    env = {k: os.environ[k] for k in ("PATH", "LD_LIBRARY_PATH", "LANG") if k in os.environ}
    env.update(
        PYTHONPATH=str(_ROOT),
        # Each process runs a single episode. Avoid per-process compilation of the OSC utilities.
        NUMBA_DISABLE_JIT="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        LP_NUM_THREADS=os.getenv("LP_NUM_THREADS", "2"),
        PYRUA_REUSE_RESPONSES="0",
    )
    if settings["interface"] == "fast-rua":
        root = Path(os.environ["RUA_HARNESS_ROOT"])
        env.update(
            PYTHONPATH=os.pathsep.join((str(_ROOT), str(root.parent / "src"), str(root / "src"))),
            RUA_HARNESS_ROOT=str(root),
            RUA_HARNESS_LIBERO_PYTHON=os.getenv("RUA_HARNESS_LIBERO_PYTHON", os.environ["ROBOT_USE_WORKER_PYTHON"]),
            RUA_HARNESS_LIBERO_ENV=os.getenv("RUA_HARNESS_LIBERO_ENV", ""),
        )
    if settings["interface"] in ("zap", "pear"):
        env["PYTHONPATH"] += os.pathsep + os.environ["ROBOT_USE_PEAR_ROOT"]
    with tempfile.TemporaryDirectory(prefix="robot-use-") as folder:
        process = await asyncio.create_subprocess_exec(
            os.environ["ROBOT_USE_WORKER_PYTHON"],
            "-m",
            _WORKER,
            env={**env, "HOME": folder},
            cwd=folder,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            limit=64 * 1024**2,
        )
        deadline = asyncio.timeout(settings["episode_timeout_s"])
        try:
            async with deadline:
                return await _play(process, model, settings)
        except TimeoutError:
            if not deadline.expired() or not model.replies:
                raise
            return {"success": False, "end_reason": "time"}
        finally:
            if process.returncode is None:
                try:
                    process.kill()
                except ProcessLookupError:
                    pass
            await process.wait()


async def run_agent(
    base_url: str, prompt: Any, request_kwargs: dict, metadata: dict, api_key: str | None = None
) -> dict:
    """Use the session supplied by Miles for all generation. Propagate infrastructure failures unscored."""

    def record(result):
        named = {k: v for k, v in metadata.items() if isinstance(v, (str, int, float, bool))}
        log = Path(os.environ["AGENT_ENV_LOG_DIR"]) / f"episodes_{os.getpid()}.jsonl"
        with log.open("a") as stream:
            print(json.dumps({"time": round(time.time(), 1), **named, **result}), file=stream)

    try:
        result = await _run(base_url, request_kwargs, metadata, api_key)
    except Exception as error:
        record({"end_reason": "infra_error", "error_type": type(error).__name__, "success": None})
        raise
    record(result)
    return result


async def _run(base_url, request_kwargs, metadata, api_key):
    settings = _settings(metadata)
    # Miles already gates the entire generate call. Only add a separate CPU cap if requested.
    places = os.getenv("ROBOT_USE_MAX_PLACES")
    async with rollout_semaphore("robot_use_mujoco", int(places)) if places else nullcontext():
        start = time.monotonic()
        model = ChatModel(
            base_url,
            request_kwargs,
            api_key=api_key,
            max_generated_tokens=int(os.environ["AGENT_ENV_MAX_GENERATED_TOKENS"]),
            max_seq_len=metadata.get("max_seq_len"),
        )
        try:
            result = await _episode(model, settings)
        finally:
            await model.close()
    seconds = time.monotonic() - start
    result.update(
        finish_rule=settings["interface"] == "pyrua-coder",
        success_visible=settings["interface"] != "pyrua-coder",
        segmentation="none" if settings["interface"] == "pear" else ("sam3" if settings["sam3_endpoint"] else "sim"),
        num_turns=model.replies,
        generated_tokens=model.generated_tokens,
        context_tokens=model.context_tokens,
        seconds=round(seconds, 2),
        agent_metrics={"total_tool_time": max(0.0, round(seconds - sum(model.generation_seconds), 2))},
    )
    return result


def check_evaluation(metadata, samples):
    """Miles can collect a partial session after an agent error, or abort before the first reply."""
    if not samples or any(s.status == s.Status.ABORTED or s.metadata.get("success") is None for s in samples):
        raise RuntimeError(f"Incomplete evaluation for {metadata['scene']} trial {metadata['seed']}: no verdict")


async def success_reward(args: Any, sample: Any, **kwargs: Any) -> float | None:
    success = sample.metadata.get("success")
    return float(success) if success is not None else None
