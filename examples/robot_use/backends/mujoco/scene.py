"""Run the exported LIBERO control loop on MuJoCo without a LIBERO installation."""

from __future__ import annotations

import json
import os

import mujoco
import numpy as np
from examples.robot_use.backends.mujoco.views import MujocoWorld, _id
from robosuite.controllers.osc import OperationalSpaceController
from robosuite.utils.binding_utils import MjSim


class MujocoScene:
    def __init__(self, task) -> None:
        self.task = task
        directory = task.directory
        spec = task.spec
        engine = os.path.join(directory, "mujoco")
        with open(os.path.join(engine, "model.json")) as file:
            self.model_facts = json.load(file)
        # the installed MuJoCo compiles the scene's MJCF: LIBERO's scene to the MJCF's printed digits
        self.model = mujoco.MjModel.from_xml_path(os.path.join(engine, "scene.xml"))
        self.sim = MjSim(self.model)
        self.data = self.sim.data._data
        self.world = MujocoWorld(self.model, self.data, self.model_facts["contact_geoms"])

        model, robot, protocol = self.model, spec["robot"], spec["protocol"]
        joint, actuator = mujoco.mjtObj.mjOBJ_JOINT, mujoco.mjtObj.mjOBJ_ACTUATOR
        arm_joints = [_id(model, joint, name) for name in robot["arm_joints"]]
        self.arm_joints = arm_joints
        arm_qpos = [int(model.jnt_qposadr[index]) for index in arm_joints]
        self.torque_low, self.torque_high = np.array(robot["torque_low"]), np.array(robot["torque_high"])
        self.controller = OperationalSpaceController(
            sim=self.sim,
            eef_name=robot["eef_site"],
            joint_indexes={
                "joints": arm_joints,
                "qpos": arm_qpos,
                "qvel": [int(model.jnt_dofadr[index]) for index in arm_joints],
            },
            actuator_range=(self.torque_low, self.torque_high),
            policy_freq=protocol["control_hz"],
            **spec["controller"]["config"],
        )
        self.controller.initial_joint = np.array(robot["initial_joint"])
        self.arm_qpos = arm_qpos
        self.goal = self.task.goal

        self.substep_n = int(protocol["substep_n"])
        self.limit = int(spec["meta"]["max_native_actions"])
        self.arm_actuators = [_id(model, actuator, name) for name in robot["arm_actuators"]]
        self.grip_actuators = [_id(model, actuator, name) for name in robot["gripper_actuators"]]
        self.grip_step = np.array(robot["gripper_direction"]) * robot["gripper_speed"]
        self.eef_site = self.sim.model.site_name2id(robot["eef_site"])
        self.eef_body = self.sim.model.body_name2id(robot["eef_body"])
        self.gripper_qpos = [int(model.jnt_qposadr[_id(model, joint, name)]) for name in robot["gripper_joints"]]

    def open_trial(self, trial: int) -> None:
        """The trial's initial instant as LIBERO's evaluation builds it, from the task's named states, then its
        stabilization steps."""
        model, data = self.model, self.data
        initial = self.task.initial_state(trial)
        protocol = self.task.spec["protocol"]
        # robosuite builds the controller at the robot's reset posture, before the initial state is set: its goal
        # is the hand's pose there, and its first substep still works from that posture
        mujoco.mj_resetData(model, data)
        data.qpos[self.arm_qpos] = self.controller.initial_joint
        mujoco.mj_forward(model, data)
        self.controller.update(force=True)
        self.controller.reset_goal()
        self.gripper_action = np.zeros(len(self.grip_actuators))
        data.time = initial.time
        for name, (qpos, qvel) in initial.joints.items():
            index = _id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            data.qpos[model.jnt_qposadr[index] : model.jnt_qposadr[index] + len(qpos)] = qpos
            data.qvel[model.jnt_dofadr[index] : model.jnt_dofadr[index] + len(qvel)] = qvel
        mujoco.mj_forward(model, data)
        settle = np.array(protocol["settle"]["action"], dtype=np.float64)
        for _ in range(int(protocol["settle"]["step_n"])):
            self.step(settle)

    def proprioception(self):
        """PEAR and ZAP read the tool pose and finger joints in robosuite observation order."""
        return {
            "robot0_eef_pos": self.data.site_xpos[self.eef_site].copy(),
            "robot0_eef_quat": self.data.xquat[self.eef_body, [1, 2, 3, 0]],
            "robot0_gripper_qpos": self.data.qpos[self.gripper_qpos],
        }

    def step(self, action: np.ndarray) -> tuple[dict, float, bool, dict]:
        """Return the current LIBERO predicate. Each policy decides whether to stop on success."""
        model, data, controller = self.model, self.data, self.controller
        arm_action, gripper_action = action[: controller.control_dim], action[controller.control_dim :]
        for substep in range(self.substep_n):
            mujoco.mj_forward(model, data)
            if substep == 0:
                controller.set_goal(arm_action)
            torques = np.clip(controller.run_controller(), self.torque_low, self.torque_high)
            # the Panda gripper's command moves by its speed per substep, the way the action's sign points
            self.gripper_action[:] = np.clip(self.gripper_action + self.grip_step * np.sign(gripper_action), -1.0, 1.0)
            ctrl_range = model.actuator_ctrlrange[self.grip_actuators]
            bias = 0.5 * (ctrl_range[:, 1] + ctrl_range[:, 0])
            weight = 0.5 * (ctrl_range[:, 1] - ctrl_range[:, 0])
            data.ctrl[self.grip_actuators] = bias + weight * self.gripper_action
            data.ctrl[self.arm_actuators] = torques
            mujoco.mj_step(model, data)
        self.world.set_looks(self.goal.looks_now(self.world))
        success = self.goal.reached(self.world)
        return self.proprioception(), float(success), success, {}
