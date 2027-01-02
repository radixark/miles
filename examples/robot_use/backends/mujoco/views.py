"""Evaluate LIBERO predicates against the current MuJoCo state."""

from __future__ import annotations

import mujoco
import numpy as np


def _id(model: mujoco.MjModel, kind: mujoco.mjtObj, name: str) -> int:
    index = mujoco.mj_name2id(model, kind, name)
    if index < 0:
        raise ValueError(f"the model has no {kind.name} named {name!r}")

    return index


class MujocoWorld:
    """A goal's questions (goal.World) answered from mjData. ``contact_geoms``: per entity the names of
    the geoms whose contacts count as the entity's (robosuite's ``contact_geoms``)."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, contact_geoms: dict[str, list[str]]) -> None:
        self.model, self.data = model, data
        self._geoms = {
            entity: frozenset(_id(model, mujoco.mjtObj.mjOBJ_GEOM, name) for name in names)
            for entity, names in contact_geoms.items()
        }
        self._ids: dict[tuple[mujoco.mjtObj, str], int] = {}

    def _index(self, kind: mujoco.mjtObj, name: str) -> int:
        key = (kind, name)
        if key not in self._ids:
            self._ids[key] = _id(self.model, kind, name)
        return self._ids[key]

    def joint_value(self, joint: str) -> float:
        return float(self.data.qpos[self.model.jnt_qposadr[self._index(mujoco.mjtObj.mjOBJ_JOINT, joint)]])

    def body_position(self, body: str) -> np.ndarray:
        return self.data.xpos[self._index(mujoco.mjtObj.mjOBJ_BODY, body)]

    def site_pose(self, site: str) -> tuple[np.ndarray, np.ndarray]:
        index = self._index(mujoco.mjtObj.mjOBJ_SITE, site)
        return self.data.site_xpos[index], self.data.site_xmat[index].reshape(3, 3)

    def in_contact(self, entity: str, other: str) -> bool:
        """robosuite's check_contact: a contact between a geom of one entity and a geom of the other."""
        geoms_1, geoms_2 = self._geoms[entity], self._geoms[other]
        for contact in self.data.contact[: self.data.ncon]:
            geom_1, geom_2 = int(contact.geom1), int(contact.geom2)
            if (geom_1 in geoms_1 and geom_2 in geoms_2) or (geom_1 in geoms_2 and geom_2 in geoms_1):
                return True

        return False

    def set_looks(self, looks: list[tuple[str, bool]]) -> None:
        """Each site visible or not (LIBERO's set_visualization: the alpha flips between 0 and 1)."""
        for site, visible in looks:
            rgba = self.model.site_rgba[self._index(mujoco.mjtObj.mjOBJ_SITE, site)]
            if (rgba[3] <= 0 and visible) or (rgba[3] > 0 and not visible):
                rgba[3] = 1 - rgba[3]
