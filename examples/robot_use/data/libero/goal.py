"""A LIBERO task's goal: the conjunction of clauses the exporter wrote, each one of LIBERO's predicates with its
objects resolved to names and numbers, evaluated with LIBERO's arithmetic on what a backend's ``World`` answers.
Also the scene's state-dependent looks (a stove's burner), which LIBERO sets after every step."""

from __future__ import annotations

import operator
from typing import Any, Protocol

import numpy as np

_COMPARE = {"lt": operator.lt, "le": operator.le, "gt": operator.gt, "ge": operator.ge}


class World(Protocol):
    """What a goal asks of a simulated scene, by the names of the task's scene description (its MJCF)."""

    def joint_value(self, joint: str) -> float:
        """The coordinate of a hinge or slide joint (radians or metres)."""

    def body_position(self, body: str) -> np.ndarray:
        """A body frame's origin in the world."""

    def site_pose(self, site: str) -> tuple[np.ndarray, np.ndarray]:
        """A site's position and 3x3 rotation matrix in the world."""

    def in_contact(self, entity: str, other: str) -> bool:
        """Whether a collision shape of one entity touches one of the other, as of the last physics step."""


def _joints_pass(world: World, clause: dict[str, Any]) -> bool:
    """LIBERO's is_open / turn_on (any joint passes) and is_close / turn_off (every joint passes)."""
    compare = _COMPARE[clause["compare"]]
    passes = (compare(world.joint_value(joint), clause["threshold"]) for joint in clause["joints"])

    return any(passes) if clause["mode"] == "any" else all(passes)


class Goal:
    def __init__(self, clauses: list[dict[str, Any]], looks: list[dict[str, Any]]) -> None:
        self.clauses = clauses
        self.looks = looks
        for clause in clauses:
            if "size" in clause:
                clause["size"] = np.array(clause["size"], dtype=np.float64)

    def reached(self, world: World) -> bool:
        # every clause is evaluated, as LIBERO's _check_success does
        result = True
        for clause in self.clauses:
            result = self._holds(world, clause) and result

        return bool(result)

    def _holds(self, world: World, clause: dict[str, Any]) -> bool:
        kind = clause["kind"]
        if kind == "true":
            return True
        if kind == "joint":
            return _joints_pass(world, clause)
        other = world.body_position(clause["body"])
        if kind == "on_object":  # ObjectState.check_ontop: ``body`` rests on ``base``
            base = world.body_position(clause["base"])
            return bool(
                (base[2] <= other[2])
                and world.in_contact(*clause["contact"])
                and (np.linalg.norm(base[:2] - other[:2]) < 0.03)
            )

        site_pos, site_mat = world.site_pose(clause["site"])
        size = clause["size"]
        if kind == "site_under":  # SiteObject.under, and SiteObjectState.check_ontop's contact with the parent
            delta = site_mat @ (other - site_pos)
            under = size[2] - 0.005 < delta[2] < size[2] + clause["other_height"] and np.all(
                np.abs(delta[:2]) < size[:2]
            )
            if clause["contact"] is None:
                return bool(under)
            return bool(under and world.in_contact(*clause["contact"]))
        if kind == "site_in_box":  # SiteObject.in_box
            total = np.abs(site_mat @ size)
            upper = site_pos + total
            lower = site_pos - total
            lower[2] -= 0.01
            return bool(np.all(other > lower) and np.all(other < upper))
        raise ValueError(f"unknown goal clause {kind!r}")

    def looks_now(self, world: World) -> list[tuple[str, bool]]:
        """LIBERO's _post_process: per tracked site, whether it shows now (as its object's joints say)."""
        return [
            (look["site"], _joints_pass(world, look) if look.get("joints") else bool(look["visible"]))
            for look in self.looks
        ]
