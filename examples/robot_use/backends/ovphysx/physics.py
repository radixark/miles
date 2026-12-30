"""One CPU articulation, rigid bodies and contact sensors per OvPhysX scene."""

from contextlib import ExitStack
from dataclasses import dataclass

import numpy as np

DRIVES = {
    35: "stiffnesses",
    36: "dampings",
    39: "max_forces",
    30: "positions",
    31: "velocities",
    32: "position_targets",
    33: "velocity_targets",
}


@dataclass(frozen=True)
class State:
    poses: np.ndarray
    velocity: np.ndarray
    q: np.ndarray
    qd: np.ndarray
    forces: np.ndarray


class OvWorld:
    def __init__(self, stage_path, reset, *, arm):
        self.stage_path = stage_path
        self.initial = reset
        self.arm = arm
        self.dt = float(reset["dt"])
        self._resources = ExitStack()
        self._started = False

    def _attach(self):
        # Only the OvPhysX interpreter needs these binary dependencies.
        import ovphysx
        from ovphysx.samples.python_samples.contact_binding import attach_scene
        from ovphysx.types import TensorType

        reset = self.initial
        self._engine = engine = ovphysx.PhysX()
        self._resources.callback(engine.destroy)
        stage = attach_scene(engine, self.stage_path.resolve(), self.arm.rsplit("/", 1)[-1].lower())
        self._resources.callback(stage.destroy)
        self._resources.callback(self._detach)
        engine.wait_all()
        self._bindings = {}
        for kind in (1, 2, 20, *DRIVES):
            paths = reset["labels"].tolist() if kind < 10 else [self.arm]
            binding = engine.create_tensor_binding(prim_paths=paths, tensor_type=TensorType(kind))
            self._resources.callback(binding.destroy)
            if list(binding.prim_paths) != paths or str(binding.native_device) != "CPU":
                raise RuntimeError(f"Invalid CPU binding {kind}")
            self._bindings[kind] = binding
        if list(self._bindings[30].dof_names) != reset["names"].tolist():
            raise ValueError("Unexpected articulation joint order")
        links = [f"{self.arm}/{name}" for name in self._bindings[20].body_names]
        if sorted(links) != sorted(reset["links"].tolist()):
            raise ValueError("Unexpected articulation link paths")
        self._link_order = [links.index(name) for name in reset["links"]]
        for kind, key in DRIVES.items():
            self._write(kind, reset[key])
        self._write(1, reset["x"])
        self._write(2, reset["v"])
        engine.update_articulations_kinematic()
        sensors, filters = reset["sensors"].tolist(), reset["filters"].tolist()
        self._contact = engine.create_contact_binding(
            sensor_patterns=sensors,
            filter_patterns=sum(filters, []),
            filters_per_sensor=len(filters[0]),
            max_contact_data_count=0,
        )
        self._resources.callback(self._contact.destroy)
        if self._contact.sensor_paths != sensors or self._contact.filter_paths != filters:
            raise ValueError("Contact path mismatch")

    def _detach(self):
        self._engine.wait_task(self._engine.detach_ovstage())

    def _read(self, kind):
        binding = self._bindings[kind]
        result = np.empty(binding.shape, dtype=np.float32)
        binding.read(result)
        return result

    def _write(self, kind, value):
        data = np.array(value, dtype=np.float32, order="C", copy=True).reshape(self._bindings[kind].shape)
        if not np.isfinite(data).all():
            raise ValueError("Nonfinite reset or target")
        self._bindings[kind].write(data)
        # Quaternion sign may differ on an equivalent rigid transform.
        actual = self._read(kind)
        if kind == 1:
            flip = np.sum(actual[:, 3:] * data[:, 3:], axis=1) < 0
            actual[flip, 3:] *= -1
        if not np.allclose(actual, data, rtol=0, atol=1e-6):
            raise ValueError(f"Failed tensor write {kind}")

    def reset(self):
        if self._started:
            raise RuntimeError("Create a new world for each episode")
        self._started = True
        self._attach()
        for _ in range(int(self.initial["settle"])):
            self._engine.step_sync(self.dt)
        return self._measure()

    def _measure(self):
        poses = np.vstack([self._read(1), self._read(20)[0, self._link_order]])
        velocity = self._read(2)
        q, qd = self._read(30)[0], self._read(31)[0]
        forces = np.empty((self._contact.sensor_count, self._contact.filter_count, 3), dtype=np.float32)
        self._contact.read_normal_force_matrix(forces)
        return State(poses, velocity, q, qd, forces)

    def step(self, target, substeps):
        if not self._started or substeps < 1:
            raise RuntimeError("Reset before stepping and provide a positive substep count")
        self._write(32, target)
        states = []
        for _ in range(substeps):
            self._engine.step_sync(self.dt)
            states.append(self._measure())
        return states

    def close(self):
        self._resources.close()
