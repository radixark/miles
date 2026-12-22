"""PyRUA-Coder's arm, kinematics and camera convention on a LIBERO export."""

from __future__ import annotations

import re
from pathlib import Path

import mujoco
import numpy as np
from examples.robot_use.backends.mujoco.cameras import Cameras
from examples.robot_use.backends.mujoco.scene import MujocoScene
from examples.robot_use.data.libero.task import Task
from pyrualean.hosts import libero_dojo, libero_scene


class CoderScene(libero_scene.LiberoScene):
    """Use the Coder motion planner and sensors. MujocoScene owns reset, OSC, steps and goal checks."""

    def __init__(self, directory: Path, trial: int):
        # The upstream constructor loads a different simulator and applies its own settle actions.
        self.env = MujocoScene(Task(str(directory)))
        self.env.open_trial(trial)
        self.model, self.data = self.env.model, self.env.data
        self.mujoco = mujoco
        self.controller = self.env.controller
        self.limit = self.env.limit
        # Use the BDDL instruction verbatim, as Coder does.
        language = re.search(r"\(:language\s+([^)]+)\)", (directory / "task.bddl").read_text())
        self.task_language = language[1].strip() if language else self.env.task.spec["language"]
        self._site, self._hand = self.env.eef_site, self.env.eef_body
        self._fingers = self.env.gripper_qpos
        self.robot_bodies = self._robot_bodies()
        self.frame = self._frame()
        self.kin = libero_scene.PandaKinematics(
            self.model, self.data, self.frame, tip_keep_m=libero_dojo.TIP_KEEP_M, joint_keep_m=libero_dojo.JOINT_KEEP_M
        )
        # Coder expects robosuite 1.5 gripper names. The 1.4 exports have no "right_" infix.
        self.kin.site = self._site
        self.kin.tips = [self.model.body(f"gripper0_finger_joint{i}_tip").id for i in (1, 2)]
        if min(self.kin.joint_ids + self.kin.links) < 0:
            raise ValueError("Coder requires a LIBERO Panda arm")
        self.start_joints = self.joints()
        self.controller.update_initial_joints(self.start_joints)
        self._posture = self.start_joints.copy()
        self.open_gap = self.finger_gap()
        self.steps = 0
        self.actions = []
        self.first_solved_step = None
        self.end_on_success = self.solved = self.concluded = False
        self.rows, self.cols = libero_scene.IMAGE_ROWS, libero_scene.IMAGE_COLS
        self.cameras = Cameras(self.env, self.frame, self.rows, self.cols)

    def _frame(self):
        base = self.data.body("robot0_base")
        self.base_rot = base.xmat.reshape(3, 3).copy()
        center = base.xpos[:2] + self.base_rot[:2, 0] * 0.66
        movable = set(np.flatnonzero((self.model.body_jntnum > 0) & (self.model.body_parentid == 0)))
        table = libero_scene.surface_height(self.model, self.data, center, self.robot_bodies | movable)
        return libero_scene.Frame.of(base.xpos.copy(), self.base_rot, table)

    def conclude(self):
        if not self.concluded:
            self.solved = bool(self.env.goal.reached(self.env.world))
            self.concluded = True
        return self.solved

    def view(self, camera):
        return self.cameras.view(libero_scene.CAMERAS[camera])

    def visible_geoms(self, camera):
        return self.cameras.visible_geoms(libero_scene.CAMERAS[camera])

    def robot_pixels(self, camera):
        ids = self.visible_geoms(camera)
        return (ids >= 0) & np.isin(self.model.geom_bodyid[ids], list(self.robot_bodies))

    def close(self):
        self.cameras.close()
