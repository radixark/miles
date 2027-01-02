"""Exercise both camera feeds and the real controller with scripted replies."""

import asyncio
import base64
import io
import json
import os

import pytest
from examples.robot_use import agent
from PIL import Image


@pytest.mark.skipif(
    not {"ROBOT_USE_WORKER_PYTHON", "LIBERO_BUNDLES", "ROBOT_USE_PEAR_ROOT"} <= os.environ.keys(),
    reason="requires an installed worker, exported LIBERO tasks and the PEAR checkout",
)
@pytest.mark.parametrize("interface", ["zap", "pear"])
def test_visual_worker(monkeypatch, tmp_path, interface):
    monkeypatch.setenv("ROBOT_USE_MAX_PLACES", "1")
    monkeypatch.setenv("AGENT_ENV_LOG_DIR", str(tmp_path))
    monkeypatch.setenv("AGENT_ENV_MAX_GENERATED_TOKENS", "8192")
    monkeypatch.setenv("ROBOT_USE_SAM3_ENDPOINT", "sim")
    seen = []
    pictures = []
    actions = []

    def over_rim(obj, height):
        # Pinch the rim of this 10 cm bowl, then keep the same offset over the plate.
        return dict(tool="move_to", x=obj["x"], y=obj["y"] + 4.7, z=height, yaw=0)

    async def reply(self, messages, *, tools):
        assert tools is None and messages[0]["role"] == "system"
        assert "black bowl" in messages[0]["content"]
        content = messages[-1]["content"]
        frames = [part["image_url"]["url"] for part in content if part["type"] == "image_url"]
        assert len(frames) == 2 and frames[0] != frames[1]
        pictures.append(frames)
        for frame in frames:
            image = Image.open(io.BytesIO(base64.b64decode(frame.split(",")[1])))
            assert image.size == (512, 512) and image.mode == "RGB"
        state = json.loads(content[0]["text"].splitlines()[-1 if interface == "zap" else 0])
        seen.append(state)
        if interface == "pear":
            assert set(state) == {"arm", "gripper"}
            action = {"arm": dict.fromkeys(state["arm"], 0), "gripper": {"width": -1}}
        elif len(seen) == 1:
            assert state["objects"] == {} and state["queries"] == []
            action = {"tool": "change_query", "queries": ["black bowl at table center", "plate"]}
        else:
            if len(seen) == 2:
                assert pictures[0] == pictures[1] and state["arm"] == seen[0]["arm"]
                assert state["queries"] == ["black bowl at table center", "plate"]
                bowl = state["objects"]["black bowl at table center#1"]
                plate = state["objects"]["plate#1"]
                assert abs(bowl["x"] - 58.5) < 1 and abs(bowl["y"] + 1.3) < 1 and 8 < bowl["size"][0] < 12
                actions.extend(
                    [
                        over_rim(bowl, 12),
                        over_rim(bowl, 2.5),
                        {"tool": "set_gripper", "opening": 0},
                        over_rim(bowl, 14),
                        over_rim(plate, 14),
                        over_rim(plate, 6),
                        {"tool": "set_gripper", "opening": 1},
                        over_rim(plate, 13),
                    ]
                )
            action = actions.pop(0)
        msg = {"role": "assistant", "content": f"```json\n{json.dumps(action)}\n```"}
        return {"choices": [{"message": msg, "finish_reason": "stop"}]}

    monkeypatch.setattr(agent.ChatModel, "complete", reply)
    turns = 9 if interface == "zap" else 1
    metadata = dict(
        backend="mujoco",
        dataset="libero",
        interface=interface,
        scene="libero_spatial/2",
        seed=40,
        max_seq_len=34816,
        max_turns=turns,
        episode_timeout_s=120,
    )
    result = asyncio.run(agent.run_agent("http://unused", None, {}, metadata))
    assert result["images"] == 2 * len(seen)
    assert result["native_actions"] > 0 and result["invalid_calls"] == 0
    if interface == "zap":
        assert result["success"] and result["end_reason"] == "success"
    else:
        assert not result["success"] and result["end_reason"] == "turn_budget"
    assert result["segmentation"] == ("sim" if interface == "zap" else "none")
