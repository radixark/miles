"""A LIBERO task bundle contains task.json, task.bddl, states.npz and a mujoco/ directory."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any

import numpy as np

from examples.robot_use.data.libero.goal import Goal

FORMAT = 2


def task_dir(root: str, suite: str, task_id: int) -> str:
    return os.path.join(root, suite, str(task_id))


@dataclass(frozen=True)
class InitialState:
    time: float
    joints: dict[str, tuple[np.ndarray, np.ndarray]]  # name -> (coordinates, velocities)


class Task:
    def __init__(self, directory: str) -> None:
        self.directory = directory
        with open(os.path.join(directory, "task.json")) as file:
            self.spec: dict[str, Any] = json.load(file)
        if self.spec["format"] != FORMAT:
            raise ValueError(f"{directory} is a task of format {self.spec['format']}, this reads {FORMAT}")
        self.trial_n = int(self.spec["trial_n"])
        self.goal = Goal(self.spec["goal"], self.spec["looks"])

    def initial_state(self, trial: int) -> InitialState:
        if not 0 <= trial < self.trial_n:
            raise IndexError(f"trial {trial} outside [0, {self.trial_n})")
        with np.load(os.path.join(self.directory, "states.npz")) as states:
            return InitialState(
                time=float(states["time"][trial]),
                joints={
                    joint["name"]: (
                        np.array(states[f"joint/{joint['name']}/qpos"][trial]),
                        np.array(states[f"joint/{joint['name']}/qvel"][trial]),
                    )
                    for joint in self.spec["joints"]
                },
            )
