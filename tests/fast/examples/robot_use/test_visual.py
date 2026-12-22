"""Check the two JSON interfaces without a rendering device or model."""

import math

import pytest

from examples.robot_use import agent
from examples.robot_use.interfaces import motion, pear, zap

POSE = dict(x=50.0, y=5.0, z=10.0, roll=0.0, pitch=0.0, yaw=math.pi - 0.1)


def test_query_replaces_the_list_and_does_not_move():
    text = '<think>ignored</think>\n```json\n{"tool":"change_query","queries":[" bowl ", "bowl","plate"]}\n```'
    assert zap.parse(motion.parse_reply(text), POSE) == ["bowl", "plate"]


@pytest.mark.parametrize("text", ["{}", "```json []```", "```json {}```\n```json {}```", "```json {}``` extra"])
def test_ambiguous_or_unfenced_actions_are_invalid(text):
    with pytest.raises(ValueError):
        motion.parse_reply(text)


def test_absolute_move_preserves_omitted_angles_and_uses_short_yaw_arc():
    action = zap.parse(dict(tool="move_to", x=55, y=3, z=10, yaw=-math.pi + 0.1), POSE)
    assert action["arm"] == pytest.approx(dict(x=5, y=-2, z=0, roll=0, pitch=0, yaw=0.2))
    assert action["gripper"]["width"] == 0
    for opening, width in [(0, -1), (1, 1)]:
        grip = zap.parse(dict(tool="set_gripper", opening=opening), POSE)
        assert not any(grip["arm"].values()) and grip["gripper"]["width"] == width


@pytest.mark.parametrize(
    "call",
    [
        dict(tool="change_query", queries=[]),
        dict(tool="change_query", queries=["plate#2"]),
        dict(tool="change_query", queries=["plate"], x=0),
        dict(tool="move_to", x=1, y=2, z=math.nan),
        dict(tool="set_gripper", opening=True),
        dict(tool="get_scene"),
    ],
)
def test_invalid_zap_calls(call):
    with pytest.raises(ValueError):
        zap.parse(call, POSE)


def test_pear_requires_complete_finite_deltas():
    schema = {"arm": tuple(POSE), "gripper": ("width",)}
    action = {"arm": dict.fromkeys(POSE, 0), "gripper": {"width": 1}}
    assert pear.parse(action, schema) == action
    for gripper in ({}, {"width": math.inf}, {"width": True}):
        with pytest.raises(ValueError):
            pear.parse({**action, "gripper": gripper}, schema)


def test_no_implicit_sim_masks_for_zap(monkeypatch, tmp_path):
    episode = dict(
        backend="mujoco", dataset="libero", scene="libero_spatial/2", seed=40, max_turns=3, episode_timeout_s=60
    )
    monkeypatch.setenv("LIBERO_BUNDLES", str(tmp_path))
    monkeypatch.delenv("ROBOT_USE_SAM3_ENDPOINT", raising=False)
    with pytest.raises(ValueError, match="SAM3"):
        agent._settings(dict(episode, interface="zap"))
    monkeypatch.setenv("ROBOT_USE_SAM3_ENDPOINT", "http://sam3:8455")
    for name in ("zap", "pyrua-coder", "pear"):
        settings = agent._settings(dict(episode, interface=name))
        assert settings["sam3_endpoint"] == (None if name == "pear" else "http://sam3:8455")
