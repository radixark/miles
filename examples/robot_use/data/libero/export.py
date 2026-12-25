"""Export LIBERO tasks for CPU MuJoCo. Run this once in the LIBERO Python environment."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
from typing import Any

import numpy as np

from examples.robot_use.data.libero import task as tasks

ACTION_LIMITS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}

# of robosuite's controller configuration, what its OSC class takes
CONTROLLER_ARGUMENTS = (
    "input_max",
    "input_min",
    "output_max",
    "output_min",
    "kp",
    "damping_ratio",
    "impedance_mode",
    "kp_limits",
    "damping_ratio_limits",
    "position_limits",
    "orientation_limits",
    "control_delta",
    "uncouple_pos_ori",
)


def _threshold(function: Any, candidates: list[float]) -> tuple[str, float]:
    """A one-threshold test of a joint coordinate (an object's is_open, turn_on, ...) as (comparison, threshold):
    found by evaluating it either side of each number its object's ranges name."""
    found = []
    for value in sorted(set(candidates)):
        below, at, above = (
            bool(function(x)) for x in (np.nextafter(value, -np.inf), value, np.nextafter(value, np.inf))
        )
        if below != above:
            found.append((("ge" if at else "gt") if above else ("le" if at else "lt"), float(value)))
    if len(found) != 1 or bool(function(-1e9)) == bool(function(1e9)):
        raise NotImplementedError(f"{function} is not one threshold among {candidates}: {found}")

    return found[0]


class TaskExport:
    def __init__(self, root: str, suite: str, task_id: int, trial_n: int | None) -> None:
        from libero.libero.benchmark import get_benchmark

        self.root, self.suite, self.task_id = root, suite, task_id
        self.benchmark = get_benchmark(suite)()
        self.bddl = self.benchmark.get_task_bddl_file_path(task_id)
        self.trial_n = trial_n
        self.directory = tasks.task_dir(root, suite, task_id)
        self.engine_directory = os.path.join(self.directory, "mujoco")
        os.makedirs(self.engine_directory, exist_ok=True)
        self.contact_geoms: dict[str, list[str]] = {}

    def run(self) -> dict[str, Any]:
        import torch
        from libero.libero.envs.env_wrapper import ControlEnv

        # LIBERO publishes NumPy arrays in torch archives. Keep weights-only loading enabled.
        with torch.serialization.safe_globals(
            [np.core.multiarray._reconstruct, np.ndarray, np.dtype, type(np.dtype(np.float64))]
        ):
            states = self.benchmark.get_task_init_states(self.task_id)
        init_states = np.asarray(states[: self.trial_n], dtype=np.float64)
        if init_states.ndim != 2 or not len(init_states):
            raise ValueError("expected a nonempty matrix of LIBERO initial states")

        scene = ControlEnv(
            bddl_file_name=self.bddl, hard_reset=False, use_camera_obs=False, has_offscreen_renderer=False
        )
        try:
            # LIBERO uses a common fixture placement for all trials of the task.
            scene.seed(7)
            scene.reset()
            model = scene.sim.model._model
            joints = self._joints(model, init_states.shape[1])
            task = self._task(scene)
            xml = scene.sim.model.get_xml()
            compiler = re.search(r"<compiler[^>]*>", scene.env.model.get_xml()).group(0)
            task["goal"], task["looks"] = self._goal(scene.env)
            facts = {
                "versions": self._versions(),
                "contact_geoms": self.contact_geoms,
                "xml": self._write_xml(xml, compiler, model),
            }
        finally:
            scene.close()
        task["trial_n"] = len(init_states)
        task["joints"] = [{"name": name, "kind": kind} for name, kind, _, _ in joints]
        named = {"time": init_states[: self.trial_n, 0]}
        for name, _, qpos, qvel in joints:
            named[f"joint/{name}/qpos"] = init_states[: self.trial_n, qpos]
            named[f"joint/{name}/qvel"] = init_states[: self.trial_n, qvel]
        np.savez_compressed(os.path.join(self.directory, "states.npz"), **named)
        with open(os.path.join(self.engine_directory, "model.json"), "w") as file:
            json.dump(facts, file, indent=1)
        shutil.copyfile(self.bddl, os.path.join(self.directory, "task.bddl"))
        with open(os.path.join(self.directory, "task.json"), "w") as file:
            json.dump(task, file, indent=1)

        return {**task, "xml": facts["xml"]}

    @staticmethod
    def _versions() -> dict[str, str]:
        import mujoco
        import robosuite

        return {
            "mujoco": mujoco.__version__,
            "robosuite": robosuite.__version__,
            "numpy": np.__version__,
            "python": sys.version.split()[0],
        }

    @staticmethod
    def _joints(model: Any, state_width: int) -> list[tuple[str, str, slice, slice]]:
        """Per joint of the model its name, kind and where its coordinates and velocities are in one of LIBERO's
        initial states (time, qpos, qvel)."""
        import mujoco

        if state_width != 1 + model.nq + model.nv:
            raise NotImplementedError(f"an initial state of {state_width} numbers for nq={model.nq}, nv={model.nv}")
        widths = {
            mujoco.mjtJoint.mjJNT_FREE: ("free", 7, 6),
            mujoco.mjtJoint.mjJNT_BALL: ("ball", 4, 3),
            mujoco.mjtJoint.mjJNT_SLIDE: ("slide", 1, 1),
            mujoco.mjtJoint.mjJNT_HINGE: ("hinge", 1, 1),
        }
        joints = []
        for index in range(model.njnt):
            kind, qpos_n, qvel_n = widths[mujoco.mjtJoint(model.jnt_type[index])]
            qpos, qvel = 1 + int(model.jnt_qposadr[index]), 1 + model.nq + int(model.jnt_dofadr[index])
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, index)
            joints.append((name, kind, slice(qpos, qpos + qpos_n), slice(qvel, qvel + qvel_n)))
        if None in [name for name, _, _, _ in joints] or len({name for name, _, _, _ in joints}) != len(joints):
            raise NotImplementedError("joints without a name of their own")

        return joints

    def _task(self, scene: Any) -> dict[str, Any]:
        import mujoco
        from robosuite.controllers.osc import OperationalSpaceController

        task = scene.env
        sim = task.sim
        robot = task.robots[0]
        controller = robot.controller
        config = robot.controller_config
        if type(controller) is not OperationalSpaceController or config.get("interpolation") is not None:
            raise NotImplementedError(f"the arm's controller is {type(controller).__name__} with {config}")
        if controller.interpolator_pos is not None or controller.interpolator_ori is not None:
            raise NotImplementedError("an interpolated OSC goal")
        low, high = robot.torque_limits
        gripper = robot.gripper
        probe = type(gripper)()
        probe.current_action = np.zeros(2)
        direction = probe.format_action(np.ones(gripper.dof)) / probe.speed  # the command's change for action +1
        model = sim.model._model

        def names(kind: Any, indices: Any) -> list[str]:
            return [mujoco.mj_id2name(model, kind, int(index)) for index in indices]

        def joints_at(addresses: Any) -> list[str]:
            by_address = {int(address): index for index, address in enumerate(model.jnt_qposadr)}
            return names(mujoco.mjtObj.mjOBJ_JOINT, [by_address[int(address)] for address in addresses])

        return {
            "format": tasks.FORMAT,
            "suite": self.suite,
            "task_id": self.task_id,
            "language": str(self.benchmark.get_task(self.task_id).language),
            "meta": {"max_native_actions": ACTION_LIMITS[self.suite]},
            "source": self._versions(),
            "protocol": {
                "control_hz": task.control_freq,
                "physics_timestep": task.model_timestep,
                "substep_n": int(task.control_timestep / task.model_timestep),
                "settle": {"step_n": 10, "action": [0, 0, 0, 0, 0, 0, -1]},
            },
            "controller": {
                "kind": "robosuite 1.4.0 OperationalSpaceController (osc_pose)",
                "config": {"control_ori": True, **{key: config[key] for key in CONTROLLER_ARGUMENTS if key in config}},
            },
            "robot": {
                "eef_site": controller.eef_name,
                "eef_body": robot.robot_model.eef_name,
                "arm_joints": joints_at(robot._ref_joint_pos_indexes),
                "arm_actuators": names(mujoco.mjtObj.mjOBJ_ACTUATOR, robot._ref_joint_actuator_indexes),
                "torque_low": np.asarray(low).tolist(),
                "torque_high": np.asarray(high).tolist(),
                "initial_joint": np.asarray(controller.initial_joint).tolist(),
                "gripper_joints": joints_at(robot._ref_gripper_joint_pos_indexes),
                "gripper_actuators": list(gripper.actuators),
                "gripper_speed": float(gripper.speed),
                "gripper_direction": np.asarray(direction).tolist(),
            },
        }

    def _goal(self, task: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """The task's goal as clauses over names (libero_task/goal.py), from LIBERO's parsed problem and its object
        classes; and the sites whose look follows a joint."""
        from libero.libero.envs.object_states import ObjectState, SiteObjectState
        from libero.libero.envs.objects.site_object import SiteObject
        from robosuite.models.base import MujocoModel

        sim = task.sim
        states = task.object_states_dict

        def body(name: str) -> str:
            return str(sim.model.body_id2name(task.obj_body_id[name]))

        def touching(*entities: str) -> list[str]:
            for entity in entities:
                thing = task.get_object(entity)
                if not isinstance(thing, MujocoModel):
                    raise NotImplementedError(f"contact with a {type(thing).__name__}")
                self.contact_geoms[entity] = sorted(thing.contact_geoms)
            return list(entities)

        def site_clause(kind: str, state: Any, other: Any) -> dict[str, Any]:
            site = task.object_sites_dict[state.object_name]
            method = {"site_under": "under", "site_in_box": "in_box"}[kind]
            if getattr(type(site), method) is not getattr(SiteObject, method):  # config-access-exempt: a method
                raise NotImplementedError(f"{type(site).__name__}.{method} is not SiteObject's")
            return {
                "kind": kind,
                "site": state.object_name,
                "size": np.asarray(site.size, dtype=np.float64).tolist(),
                "body": body(other.object_name),
            }

        def joint_clause(state: Any, test: str, mode: str) -> dict[str, Any]:
            if type(state) is SiteObjectState:
                joints, owner = task.object_sites_dict[state.object_name].joints, task.get_object(state.parent_name)
            else:
                joints, owner = task.get_object(state.object_name).joints, task.get_object(state.object_name)
            ranges = [float(x) for values in owner.object_properties["articulation"].values() for x in values]
            compare, threshold = _threshold(getattr(owner, test), ranges)  # config-access-exempt: a method by name
            for joint in joints:
                if not isinstance(sim.model.get_joint_qpos_addr(joint), (int, np.integer)):
                    raise NotImplementedError(f"{joint} is not a one-coordinate joint")
            return {"kind": "joint", "mode": mode, "joints": list(joints), "compare": compare, "threshold": threshold}

        clauses = []
        for predicate in task.parsed_problem["goal_state"]:
            name = predicate[0].lower()
            subjects = [states[argument] for argument in predicate[1:]]
            if not all(type(subject) in (ObjectState, SiteObjectState) for subject in subjects):
                raise NotImplementedError(f"object states {[type(subject).__name__ for subject in subjects]}")
            if name == "on":  # On(a, b): b.check_ontop(a)
                other, base = subjects
                if type(base) is ObjectState:
                    clause = {
                        "kind": "on_object",
                        "base": body(base.object_name),
                        "body": body(other.object_name),
                        "contact": touching(base.object_name, other.object_name),
                    }
                elif not hasattr(
                    task.object_sites_dict[base.object_name], "under"
                ):  # config-access-exempt: LIBERO's own test
                    clause = {"kind": "true"}
                else:
                    clause = site_clause("site_under", base, other)
                    parent = task.get_object(base.parent_name)
                    clause["other_height"] = 0.10  # SiteObject.under's default, which LIBERO never overrides
                    clause["contact"] = None if parent is None else touching(base.parent_name, other.object_name)
            elif name == "in":  # In(a, b): b.check_contact(a) and b.check_contain(a); a site is always in contact
                other, base = subjects
                if type(base) is not SiteObjectState:
                    raise NotImplementedError("In with an object as the container")
                clause = site_clause("site_in_box", base, other)
            elif name in ("open", "turnon"):
                clause = joint_clause(subjects[0], {"open": "is_open", "turnon": "turn_on"}[name], "any")
            elif name in ("close", "turnoff"):
                clause = joint_clause(subjects[0], {"close": "is_close", "turnoff": "turn_off"}[name], "all")
            else:
                raise NotImplementedError(f"the predicate {name}")
            clause["source"] = list(predicate)
            clauses.append(clause)

        looks = []
        tracked = {state.object_name for state in task.tracking_object_states_change if state.has_turnon_affordance}
        for name in task.visualization_sites_list:
            thing = task.get_object(name)
            for key, (site_name, visible) in thing.object_properties["vis_site_names"].items():
                look = {"site": site_name, "visible": bool(visible)}
                if name in tracked:
                    flags = []
                    for value in (-1e9, 1e9):
                        thing.turn_on(value)
                        flags.append(thing.object_properties["vis_site_names"][key][1])
                    if flags == [False, True]:  # the site shows while the object is on
                        on = joint_clause(states[name], "turn_on", "any")
                        look = {"site": look["site"], **{k: on[k] for k in ("mode", "joints", "compare", "threshold")}}
                    elif flags[0] != flags[1]:
                        raise NotImplementedError(f"{site_name} shows while {name} is off")
                looks.append(look)

        return clauses, looks

    def _write_xml(self, xml: str, compiler: str, exact: Any) -> dict[str, Any]:
        """scene.xml with its files copied under <root>/assets, named by content; and how the model MuJoCo compiles
        from it differs from the exact one."""
        import mujoco

        assets = os.path.join(self.root, "assets")
        os.makedirs(assets, exist_ok=True)
        copied: dict[str, str] = {}

        def relocate(match: re.Match) -> str:
            source = match.group(1)
            if source not in copied:
                with open(source, "rb") as file:
                    digest = hashlib.sha256(file.read()).hexdigest()[:16]
                name = f"{digest}_{os.path.basename(source)}"
                if not os.path.exists(os.path.join(assets, name)):
                    # exports of several suites run side by side: a file appears under its name whole
                    partial = os.path.join(assets, f".{name}.{os.getpid()}")
                    shutil.copyfile(source, partial)
                    os.replace(partial, os.path.join(assets, name))
                copied[source] = name
            return f'file="{os.path.join("..", "..", "..", "assets", copied[source])}"'

        path = os.path.join(self.engine_directory, "scene.xml")
        # every file is named by its path from the scene: no mesh or texture directory applies
        kept = dict(re.findall(r'(\w+)="([^"]*)"', compiler))
        kept.update(re.findall(r'(\w+)="([^"]*)"', re.search(r"<compiler[^>]*>", xml).group(0)))
        attributes = " ".join(f'{key}="{value}"' for key, value in kept.items() if not key.endswith("dir"))
        xml = re.sub(r"<compiler[^>]*>", f"<compiler {attributes}/>", xml, count=1)
        with open(path, "w") as file:
            file.write(re.sub(r'file="([^"]+)"', relocate, xml))

        compiled = mujoco.MjModel.from_xml_path(path)
        # Keep object IDs stable across export and reload.
        for kind, count in (
            (mujoco.mjtObj.mjOBJ_BODY, exact.nbody),
            (mujoco.mjtObj.mjOBJ_JOINT, exact.njnt),
            (mujoco.mjtObj.mjOBJ_GEOM, exact.ngeom),
            (mujoco.mjtObj.mjOBJ_SITE, exact.nsite),
            (mujoco.mjtObj.mjOBJ_CAMERA, exact.ncam),
            (mujoco.mjtObj.mjOBJ_ACTUATOR, exact.nu),
        ):
            names = [[mujoco.mj_id2name(m, kind, index) for index in range(count)] for m in (exact, compiled)]
            if (exact.nq, exact.nv, exact.nmesh) != (compiled.nq, compiled.nv, compiled.nmesh) or names[0] != names[1]:
                raise RuntimeError(f"scene.xml compiles to other {kind.name} than LIBERO's model")
        differences = {}
        for field in (
            "body_pos",
            "body_quat",
            "body_mass",
            "body_inertia",
            "body_ipos",
            "geom_pos",
            "geom_size",
            "dof_damping",
            "dof_armature",
            "actuator_gainprm",
            "site_rgba",
        ):
            a = getattr(exact, field)  # config-access-exempt: a model array by name
            b = getattr(compiled, field)  # config-access-exempt: a model array by name
            differences[field] = "shape" if a.shape != b.shape else float(np.max(np.abs(a - b), initial=0.0))

        return {"files": len(copied), "compiled_vs_exact_max_abs": differences}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--suite", choices=ACTION_LIMITS, default="libero_goal")
    parser.add_argument("--tasks", default="0-9")
    parser.add_argument("--trials", type=int, default=None, help="trials per task (default: all of LIBERO's)")
    args = parser.parse_args()
    if args.trials is not None and args.trials < 1:
        parser.error("--trials must be positive")
    first, _, last = args.tasks.partition("-")
    if int(first) < 0 or int(last or first) < int(first):
        parser.error("--tasks expects a nonnegative task index or ascending range")
    for task_id in range(int(first), int(last or first) + 1):
        task = TaskExport(args.out, args.suite, task_id, args.trials).run()
        print(
            f"EXPORTED {args.suite}/{task_id} trials={task['trial_n']} goal={[c['source'] for c in task['goal']]} "
            f"looks={len(task['looks'])} xml={task['xml']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
