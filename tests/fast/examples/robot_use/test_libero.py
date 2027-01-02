"""Verify LIBERO object matching, goals and named initial states without a simulator."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from examples.robot_use.data.libero.goal import Goal
from examples.robot_use.data.libero.matching import match_geoms
from examples.robot_use.data.libero.task import FORMAT, Task


def test_visible_object_queries_use_aliases_parts_and_spatial_relations():
    names = ["akita_black_bowl_1_main", "plate_1_main", "akita_black_bowl_2_main", "wooden_cabinet_1_cabinet_top"]
    bodies = {i: SimpleNamespace(name=name) for i, name in enumerate(names)}
    bodies["table"] = SimpleNamespace(id=0)
    model = SimpleNamespace(
        geom_bodyid=[0, 1, 2, 3, 3],
        geom_dataid=[-1, -1, -1, -1, 0],
        geom_type=[0, 0, 0, 0, 7],
        body=bodies.__getitem__,
        mesh=lambda i: SimpleNamespace(name="drawer_handle"),
    )
    scene = SimpleNamespace(
        model=model,
        mujoco=SimpleNamespace(mjtGeom=SimpleNamespace(mjGEOM_MESH=7)),
        data=SimpleNamespace(xpos=np.zeros((1, 3))),
        frame=SimpleNamespace(point=lambda xyz: xyz),
    )
    geom = np.array([[-1, 0, 1, 2, 2, 3, 4]])
    view = {}
    points = np.zeros((*geom.shape, 3))
    points[geom == 2, 0] = 0.3

    def find(query):
        return match_geoms(scene, view, geom, query, world_map=lambda _: points)

    assert find("dish left of the plate") == [0]
    assert find("rightmost black bowl") == [2]
    assert find("bowl in the center of the table") == [0]
    assert find("top drawer handle") == [4]
    assert find("coffee maker") == []


class World:
    """A scene answering a goal's questions from tables."""

    def __init__(self, bodies=None, sites=None, joints=None, contacts=()):
        self.bodies, self.sites, self.joints = bodies or {}, sites or {}, joints or {}
        self.contacts = {frozenset(pair) for pair in contacts}

    def joint_value(self, joint):
        return self.joints[joint]

    def body_position(self, body):
        return np.array(self.bodies[body], dtype=np.float64)

    def site_pose(self, site):
        position, matrix = self.sites[site]
        return np.array(position, dtype=np.float64), np.array(matrix, dtype=np.float64).reshape(3, 3)

    def in_contact(self, entity, other):
        return frozenset((entity, other)) in self.contacts


def test_a_joint_clause_compares_as_libero_s_object_does_at_its_threshold():
    opened = Goal([{"kind": "joint", "mode": "any", "joints": ["door"], "compare": "lt", "threshold": -0.14}], [])
    assert opened.reached(World(joints={"door": -0.15}))
    assert not opened.reached(World(joints={"door": -0.14}))

    closed = Goal([{"kind": "joint", "mode": "all", "joints": ["a", "b"], "compare": "gt", "threshold": 0.0}], [])
    assert closed.reached(World(joints={"a": 0.001, "b": 0.002}))
    assert not closed.reached(World(joints={"a": 0.001, "b": 0.0}))  # every joint must pass


def test_on_a_site_needs_the_height_band_the_footprint_and_the_parent_s_contact():
    clause = {"kind": "site_under", "site": "top", "size": [0.05, 0.04, 0.01], "body": "bowl", "other_height": 0.10}
    sites = {"top": ([0.0, 0.0, 1.0], np.eye(3))}

    def world(bowl, contacts=()):
        return World(bodies={"bowl": bowl}, sites=sites, contacts=contacts)

    free = Goal([{**clause, "contact": None}], [])
    assert free.reached(world([0.02, 0.01, 1.03]))
    assert not free.reached(world([0.06, 0.01, 1.03]))  # off the footprint
    assert not free.reached(world([0.02, 0.01, 1.004]))  # below the band
    assert not free.reached(world([0.02, 0.01, 1.12]))  # above it

    touching = Goal([{**clause, "contact": ["cabinet", "bowl_1"]}], [])
    assert not touching.reached(world([0.02, 0.01, 1.03]))
    assert touching.reached(world([0.02, 0.01, 1.03], contacts=[("bowl_1", "cabinet")]))
    assert not touching.reached(world([0.02, 0.01, 1.03], contacts=[("plate_1", "cabinet")]))


def test_in_a_site_is_its_box_in_the_world_with_a_centimetre_below():
    goal = Goal([{"kind": "site_in_box", "site": "inside", "size": [0.1, 0.05, 0.02], "body": "bowl"}], [])
    turned = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]  # a quarter turn about z
    sites = {"inside": ([1.0, 1.0, 0.5], turned)}

    assert goal.reached(World(bodies={"bowl": [1.04, 1.09, 0.475]}, sites=sites))  # the long side now lies along y
    assert not goal.reached(World(bodies={"bowl": [1.06, 1.0, 0.5]}, sites=sites))
    assert not goal.reached(World(bodies={"bowl": [1.0, 1.0, 0.465]}, sites=sites))


def test_on_an_object_needs_contact_three_centimetres_and_not_being_below():
    goal = Goal([{"kind": "on_object", "base": "plate", "body": "bowl", "contact": ["plate_1", "bowl_1"]}], [])
    touch = [("bowl_1", "plate_1")]

    assert goal.reached(World(bodies={"plate": [0.0, 0.0, 0.9], "bowl": [0.02, 0.0, 0.92]}, contacts=touch))
    assert not goal.reached(World(bodies={"plate": [0.0, 0.0, 0.9], "bowl": [0.02, 0.0, 0.92]}))
    assert not goal.reached(World(bodies={"plate": [0.0, 0.0, 0.9], "bowl": [0.04, 0.0, 0.92]}, contacts=touch))
    assert not goal.reached(World(bodies={"plate": [0.0, 0.0, 0.9], "bowl": [0.02, 0.0, 0.89]}, contacts=touch))


def test_a_goal_is_every_clause_and_a_look_follows_its_joint():
    joint = {"kind": "joint", "mode": "any", "joints": ["knob"], "compare": "ge", "threshold": 0.5}
    looks = [{"site": "burner", **{key: joint[key] for key in ("mode", "joints", "compare", "threshold")}}]
    goal = Goal([joint, {"kind": "true"}], [*looks, {"site": "lamp", "visible": True}])

    assert goal.reached(World(joints={"knob": 0.5})) and not goal.reached(World(joints={"knob": 0.49}))
    assert goal.looks_now(World(joints={"knob": 0.6})) == [("burner", True), ("lamp", True)]
    assert goal.looks_now(World(joints={"knob": 0.1})) == [("burner", False), ("lamp", True)]


def test_a_task_gives_each_trial_s_initial_state_by_joint_name(tmp_path):
    spec = {
        "format": FORMAT,
        "trial_n": 2,
        "goal": [{"kind": "true"}],
        "looks": [],
        "joints": [{"name": "bowl_joint", "kind": "free"}, {"name": "knob", "kind": "hinge"}],
    }
    (tmp_path / "task.json").write_text(json.dumps(spec))
    free = np.arange(14, dtype=np.float64).reshape(2, 7)
    np.savez(
        tmp_path / "states.npz",
        **{
            "time": np.array([0.0, 0.5]),
            "joint/bowl_joint/qpos": free,
            "joint/bowl_joint/qvel": np.zeros((2, 6)),
            "joint/knob/qpos": np.array([[0.1], [0.2]]),
            "joint/knob/qvel": np.array([[0.0], [0.3]]),
        },
    )

    task = Task(str(tmp_path))
    initial = task.initial_state(1)

    assert task.trial_n == 2 and task.goal.reached(World()) and initial.time == 0.5
    assert list(initial.joints) == ["bowl_joint", "knob"]
    assert np.array_equal(initial.joints["bowl_joint"][0], free[1]) and initial.joints["knob"][1].tolist() == [0.3]
    (tmp_path / "task.json").write_text(json.dumps({**spec, "format": FORMAT - 1}))
    with pytest.raises(ValueError, match="format"):
        Task(str(tmp_path))
    for trial in (-1, 2):
        with pytest.raises(IndexError):
            task.initial_state(trial)
