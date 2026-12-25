"""Bridge Miles session turns to Fast-RUA's native LIBERO environment."""

import json
import os
from contextlib import closing
from pathlib import Path

import numpy as np
from examples.robot_use.interfaces.motion import image_part
from fast_rua.agent_loop.protocol import InvalidAction
from fast_rua.envs.rua_harness.libero_gso import LiberoGsoEnv
from pyrualean.qwen_layout import parse_tool_calls, strip_thinking

# The upstream native loop adds this when thinking is off. Its wrapper imports veRL.
_GUIDANCE = (
    "Before the tool call, you can use 1-5 short sentences to analyze the observations\n"
    "and reason about what to do next.\n"
    "Keep this analysis outside the tool call. Then make exactly one native python or finish tool call."
)


def _content(parts):
    return [image_part(np.asarray(p["image"])) if p["type"] == "image" else p for p in parts]


def run(settings, request):
    os.environ.update(
        RUA_HARNESS_RECORDS=str(Path.cwd() / "records"),
        RUA_HARNESS_RL_PROMPT_PROFILE="libero_gso_concise",
        RUA_HARNESS_NATIVE_XML="1",
        RUA_HARNESS_RL_MAX_TURNS=str(settings["max_turns"]),
        RUA_HARNESS_RL_BUDGET_S=str(settings["episode_timeout_s"]),
        RUA_HARNESS_SAM3_URL=settings["sam3_endpoint"],
    )
    env = LiberoGsoEnv(settings["suite"], settings["task"], settings["seed"])
    start = env.open()  # open() closes partial sessions on failure
    with closing(env):
        return _play(env, start, request, settings["thinking"])


def _play(env, start, request, thinking):
    system = start["system_prompt"]
    if not thinking and _GUIDANCE not in system:
        system += "\n\n" + _GUIDANCE
    messages = [{"role": "user", "content": _content(start["content"])}]
    nudges = start["nudges"]
    invalid = 0
    result = start

    def outcome(reason, finish=None):
        return dict(
            success=result["done"] and bool(result["rewards"][-1]),
            end_reason=reason,
            finish=finish,
            native_actions=result["native_steps"],
            python_calls=env.cells,
            invalid_calls=invalid,
        )

    for reply in range(1, start["reply_limit"] + 1):
        response = request(messages, tools=start["native_tools"], system=system if reply == 1 else None)
        message = response["choices"][0]["message"]
        calls = message.get("tool_calls") or parse_tool_calls(
            strip_thinking(message.get("content") or "", thinking=thinking)
        )
        if not calls:
            invalid += 1
            if not nudges:
                return outcome("no_tool_call")
            nudges -= 1
            messages = [{"role": "user", "content": start["nudge_text"]}]
            continue
        messages, pictures = [], []
        for index, call in enumerate(calls):
            fn = call["function"]
            args = fn.get("arguments")
            try:
                if isinstance(args, str):
                    args = json.loads(args)
                action = {"name": fn["name"], "arguments": args}
                result = env.step({"reply_number": reply, "action": action})
            except (InvalidAction, json.JSONDecodeError) as exc:
                invalid += 1
                text = str(exc)
            else:
                if result["done"]:
                    return outcome(result["outcome"], args.get("status"))
                text = result["content"][0]["text"]
                pictures.extend(result["content"][1:])
            messages.append(dict(role="tool", tool_call_id=call.get("id") or f"call_{reply}_{index}", content=text))
        if pictures:
            # Native Fast-RUA sends the last eight caption/image pairs after all tool results.
            intro = {"type": "text", "text": "Pictures from robot.look() in this turn:"}
            messages.append({"role": "user", "content": [intro, *_content(pictures[-16:])]})
    return outcome("turn_limit")
