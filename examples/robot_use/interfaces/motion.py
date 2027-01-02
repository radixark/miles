"""Visual ZAP and PEAR use the same cameras and upstream closed-loop motion controller."""

import base64
import io
import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from examples.robot_use.interfaces import pear, zap
from PIL import Image

CAMERAS = {"agentview": "agentview", "wrist": "robot0_eye_in_hand"}
REMINDER = "The current camera frames follow. End your response with one json block containing the next action."


def parse_reply(text):
    reply = text.rpartition("</think>")[-1].strip()
    blocks = re.findall(r"```json\s*(.*?)\s*```", reply, re.DOTALL)
    if len(blocks) != 1 or not reply.endswith("```"):
        raise ValueError("end your response with one fenced json action")
    call = json.loads(blocks[-1])
    if not isinstance(call, dict):
        raise ValueError("expected a JSON object")
    return call


def image_part(color):
    data = io.BytesIO()
    Image.fromarray(color).save(data, format="PNG", compress_level=1)
    url = "data:image/png;base64," + base64.b64encode(data.getvalue()).decode()
    return {"type": "image_url", "image_url": {"url": url}}


def prompt(scene, is_zap, directory):
    template = zap.PROMPT if is_zap else (directory / "system_prompt.md").read_text()
    environment = (directory / "libero/environment_prompt.md").read_text().strip()
    # These two interfaces use the mirrored LIBERO pictures.
    swap = {"left": "right", "right": "left"}
    task = re.sub(r"\b(left|right)\b", lambda m: swap[m[0]], scene.task.spec["language"])
    return (
        template.replace("{environment}", f"## ENVIRONMENT\n\n{environment}\n\n").replace("{instruction}", task),
        task,
    )


def run(settings, request):
    from examples.robot_use.backends.mujoco.cameras import Cameras
    from examples.robot_use.backends.mujoco.scene import MujocoScene
    from examples.robot_use.data.libero.task import Task
    from examples.robot_use.perception import segmenter
    from pear.envs.libero import controller
    from pyrualean.hosts.libero_scene import Frame

    scene = MujocoScene(Task(settings["directory"]))
    scene.open_trial(settings["seed"])
    # PEAR only reads these four robot attributes. The gripper command updates in place.
    scene.robots = [
        SimpleNamespace(
            controller=scene.controller,
            gripper=SimpleNamespace(current_action=scene.gripper_action),
            _ref_joint_pos_indexes=scene.arm_qpos,
            _ref_joint_indexes=scene.arm_joints,
        )
    ]
    is_zap = settings["interface"] == "zap"
    system, task = prompt(scene, is_zap, Path(controller.__file__).resolve().parents[1])
    base = scene.data.body("robot0_base")
    frame = Frame(base.xmat.reshape(3, 3).T.copy(), base.xpos.copy(), np.zeros(3), 0.0)
    cameras = Cameras(scene, frame, mirror=True)
    try:
        masks = segmenter(cameras, settings["sam3_endpoint"]) if is_zap else None
        return play(settings, request, scene, cameras, controller.MotionController, system, task, masks)
    finally:
        cameras.close()


def play(settings, request, scene, cameras, motion, system, task, masks):
    is_zap = settings["interface"] == "zap"
    observation = scene.proprioception()
    steps = invalid = 0
    queries = []
    feedback = f"Task: {task}"
    success = False
    end = "turn_budget"
    views = None
    for turn in range(settings["max_turns"]):
        state = motion.state(scene, observation)
        # Queries and invalid replies leave the scene unchanged. Segment the exact pixels the model saw.
        if views is None:
            views = {name: cameras.view(native) for name, native in CAMERAS.items()}
        if is_zap:
            state.update(queries=queries, objects=zap.objects(queries, views, masks))
            text = feedback + "\n" + json.dumps(state)
        else:
            text = json.dumps(state) + "\n\n" + REMINDER
        content = [{"type": "text", "text": text}]
        for name, view in views.items():
            if not is_zap:
                content.append({"type": "text", "text": f"[{name}]"})
            content.append(image_part(view["color"]))
        answer = request({"role": "user", "content": content}, system=system if turn == 0 else None)
        try:
            call = parse_reply(answer["choices"][0]["message"].get("content") or "")
            if is_zap:
                action = zap.parse(call, motion._measured_quantities(scene, observation))
            else:
                action = pear.parse(call, motion.SCHEMA)
        except ValueError as error:
            invalid += 1
            if not is_zap:
                end = "invalid_action"
                break
            feedback = f"error: {error}"
            continue
        if isinstance(action, list):
            queries = action
            feedback = "Queries updated."
            continue

        before = scene.data.time
        observation, actions, _, done, outcome = motion(scene, observation, action).move(scene.limit - steps)
        views = None
        steps += len(actions)
        if done or steps >= scene.limit:
            success = outcome == "done"
            end = "success" if success else "action_budget"
            break
        feedback = json.dumps(
            {
                "end": {"reached": "done", "stopped": "blocked"}.get(outcome, outcome),
                "native_actions": len(actions),
                "sim_time_used": round(scene.data.time - before, 4),
            }
        )
    return dict(
        success=success, end_reason=end, native_actions=steps, invalid_calls=invalid, solved_within_budget=success
    )
