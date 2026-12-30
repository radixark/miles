"""Numeric evidence for two released tasks. Keep each task's own evaluator and thresholds."""

import importlib
import shutil
import sys

import numpy as np
from examples.robot_use.backends.ovphysx.physics import OvWorld
from examples.robot_use.backends.ovphysx.render import transform
from examples.robot_use.data.robouniverse.task import ARM, BAG, HAND, save_json, source_hashes, validate_actions
from scipy.spatial.transform import Rotation


def peak_force(forces):
    """Keep the observed vector at the largest norm, independently for each door/filter."""
    values = np.asarray(forces)
    indices = np.linalg.norm(values, axis=-1).argmax(axis=0)
    return np.take_along_axis(values, indices[None, ..., None], axis=0)[0]


class OvReplay:
    """Convert raw substeps to the task's control-rate and physics-rate evidence."""

    def __init__(self, bundle):
        self.bundle = bundle
        self.world = OvWorld(bundle.root / "authored.usda", bundle.reset, arm=ARM)
        self.indices = {path: i for i, path in enumerate(bundle.names)}
        self._frames = []
        self._ticks = []

    def reset(self):
        row = self._measure(self.world.reset(), 0.0)
        if self.bundle.case != BAG:
            row["contact_force"] = np.zeros_like(row["contact_force"])
        self._frames.append(row)

    def _measure(self, state, t):
        self.poses = state.poses
        velocity, q, qd, forces = state.velocity, state.q, state.qd, state.forces
        hand = self.poses[self.indices[HAND]]
        if self.bundle.case == BAG:
            i = self.indices["/World/Bag"]
            bag = self.poses[i]
            box = self.poses[self.indices["/World/Box"]]
            vertices = Rotation.from_quat(bag[3:]).apply(self.bundle.reset["vertices"]) + bag[:3]
            return dict(
                timestamp=t,
                bag_position=bag[:3],
                bag_quaternion=bag[[6, 3, 4, 5]],
                bag_velocity=velocity[i, :3],
                bag_angular_velocity=velocity[i, 3:],
                bag_bounds=np.stack([vertices.min(0), vertices.max(0)]),
                contact_forces=forces[0],
                hand_position=hand[:3],
                hand_quaternion=hand[[6, 3, 4, 5]],
                box_position=box[:3],
                box_quaternion=box[[6, 3, 4, 5]],
                joint_position=q,
                joint_velocity=qd,
            )
        ids = [self.indices[path] for path in self.bundle.reset["sensors"]]
        doors = self.poses[ids]
        fingers = [transform(self.poses[self.indices[f"{ARM}/panda_{side}finger"]]) for side in ("left", "right")]
        return dict(
            time=t,
            door_position=doors[:, :3],
            door_quaternion=doors[:, [6, 3, 4, 5]],
            door_velocity=velocity[ids],
            hand_matrix=transform(hand).T,
            finger_tip=np.stack([m[:3, 3] + 0.035 * m[:3, 2] for m in fingers]),
            q=q,
            qd=qd,
            contact_force=forces,
        )

    def step(self, action):
        if not self._frames:
            raise RuntimeError("Reset before stepping")
        target = validate_actions([action], self.bundle.spec["action"])[0]
        for state in self.world.step(target, self.bundle.substeps):
            self._ticks.append(self._measure(state, (len(self._ticks) + 1) * self.world.dt))
        row = self._ticks[-1].copy()
        if self.bundle.case != BAG:
            row["contact_force"] = peak_force([r["contact_force"] for r in self._ticks[-self.bundle.substeps :]])
        self._frames.append(row)

    def records(self):
        return self._frames, self._ticks

    def close(self):
        self.world.close()
        self._frames.clear()
        self._ticks.clear()


def _columns(rows, expected):
    if not rows or len(rows) != expected:
        raise ValueError(f"Expected {expected} measurements, got {len(rows)}")
    columns = {key: np.stack([row[key] for row in rows]) for key in rows[0]}
    if any(not np.isfinite(a).all() for a in columns.values()):
        raise ValueError("Nonfinite physical evidence")
    return columns


def export(bundle, folder, records, substeps):
    count = len(bundle.actions)
    data = _columns(records, count + 1)
    high = _columns(substeps, count * bundle.substeps)
    key = "timestamp" if bundle.case == BAG else "time"
    dt = float(bundle.reset["dt"])
    for actual, expected in [
        (data[key], np.arange(count + 1) * bundle.substeps * dt),
        (high[key], np.arange(1, count * bundle.substeps + 1) * dt),
    ]:
        if not np.allclose(actual, expected, rtol=0, atol=1e-7):
            raise ValueError("Physical evidence does not match control clock")
    if source_hashes(bundle.workspace, bundle.case) != bundle.sources:
        raise ValueError("Task changed during replay")
    folder.mkdir()
    shutil.copyfile(bundle.root / "authored.usda", folder / "scene.usda")
    save_json(folder / "camera_calibration.json", bundle.cameras)
    if bundle.case == BAG:
        data["actions"] = bundle.actions
        data.update({f"physics_{key}": values for key, values in high.items()})
        for name in bundle.sources:
            shutil.copyfile(bundle.workspace / name, folder / name)
        np.save(folder / "bag_local_vertices.npy", bundle.reset["vertices"])
        save_json(
            folder / "metadata.json",
            dict(
                target_path="/World/Bag",
                contact_filter_paths=bundle.reset["filters"][0].tolist(),
                source_files=bundle.sources,
                physics_dt_s=dt,
                control_dt_s=dt * bundle.substeps,
            ),
        )
    else:
        data["controls"] = bundle.actions
        data["timestamps"] = data.pop("time")
        data["joint_positions"], data["joint_velocities"] = data["q"], data["qd"]
        np.savez_compressed(folder / "physics_trace.npz", **high)
        save_json(folder / "source_hashes.json", bundle.sources)
    np.savez_compressed(folder / "robot_trajectory.npz", **data)


def grade(bundle, folder):
    sys.path.insert(0, str(bundle.workspace))
    evaluator = importlib.import_module("evaluator_adapter")
    if evaluator.__file__ != str(bundle.workspace / "evaluator_adapter.py"):
        raise RuntimeError("Unexpected evaluator path")
    result = evaluator.evaluate(run_dir=folder)
    if result["verdict"] not in {"success", "failure", "inconclusive"}:
        raise ValueError("Unknown verdict")
    return result
