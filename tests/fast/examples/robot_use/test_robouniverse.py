"""Synthetic contracts only. No task downloads, Kit, OvPhysX or GPU."""

import json
import socket
from types import SimpleNamespace

import numpy as np
import pytest
from examples.robot_use.backends.ovphysx import render
from examples.robot_use.backends.ovphysx.physics import State
from examples.robot_use.backends.ovphysx.render import calibration
from examples.robot_use.data.robouniverse.evidence import OvReplay, export, peak_force
from examples.robot_use.data.robouniverse.task import (
    ARM,
    BAG,
    DOORS,
    HAND,
    render_cameras,
    source_hashes,
    steps_for,
    validate_actions,
)


def test_task_clock():
    assert steps_for(0.05, 1 / 120) == 6
    assert steps_for(1 / 12, 1 / 120) == 10
    with pytest.raises(ValueError):
        steps_for(0.051, 1 / 120)


@pytest.mark.parametrize("actions", [[], [0] * 9, [[0] * 8], [[np.nan] * 9], [[1.1] * 9]])
def test_reject_malformed_commands(actions):
    with pytest.raises(ValueError):
        validate_actions(actions, dict(lower=[-1] * 9, upper=[1] * 9))


def test_sources_checked_before_import(tmp_path):
    for filename in (
        "env_backend.py",
        "sim_backend.py",
        "scene.py",
        "env_spec.json",
        "drive_config.json",
        "reference_controller.py",
        "verify.py",
        "evaluator_adapter.py",
    ):
        (tmp_path / filename).write_text("raise RuntimeError()")
    with pytest.raises(ValueError, match="Unexpected task sources"):
        source_hashes(tmp_path, BAG)


@pytest.mark.parametrize(
    "case,key", [(BAG, "camera_to_parent_usd_row_matrix"), (DOORS, "camera_to_parent_row_matrix")]
)
def test_camera_follows_hand_in_same_pose_packet(case, key):
    local = np.eye(4)
    local[3, 0] = 0.1
    params = {key: local, "K": [[80, 0, 50], [0, 80, 40], [0, 0, 1]]}
    cameras = {"external": dict(params, parent_frame="world"), "wrist": dict(params, parent_frame=HAND)}
    bundle = SimpleNamespace(case=case, names=[HAND], cameras=cameras)
    poses = np.array([[2, 3, 4, 0, 0, 1, 0]])
    normalized = render_cameras(bundle)
    k, external = calibration(normalized["external"], bundle.names, poses)
    _, wrist = calibration(normalized["wrist"], bundle.names, poses)
    np.testing.assert_allclose(k[:2, 2], [49.5, 39.5])
    np.testing.assert_allclose(external[:3, 3], [0.1, 0, 0])
    np.testing.assert_allclose(wrist[:3, 3], [1.9, 3, 4])
    assert params["K"][0][2] == 50


def test_render_worker_reads_scene_once_then_ordered_pose_packets(monkeypatch):
    cameras = {"outside": {}, "tool": {}}
    poses = np.array([[1, 0, 0, 0, 0, 0, 1], [2, 0, 0, 0, 0, 0, 1]], dtype="<f4")

    class FakeView:
        def __init__(self, stage_path, names, mounts):
            assert stage_path == "scene.usda" and names == ["body"]
            assert list(mounts) == list(cameras)

        def draw(self, packet):
            yield bytes([int(packet[0, 0])])

    monkeypatch.setattr(render, "View", FakeView)
    parent, child = socket.socketpair()
    with parent, child:
        header = json.dumps(["scene.usda", ["body"], cameras]).encode()
        parent.sendall(header + b"\n" + poses.tobytes())
        parent.shutdown(socket.SHUT_WR)
        render._serve(child.detach())
        with parent.makefile("rb") as stream:
            assert stream.read() == bytes([1, 2])


def test_force_uses_whole_vectors_per_pair():
    a = [[[4, 3, 0], [1, 2, 0]]]
    b = [[[0, 0, 4], [0, -6, 0]]]
    np.testing.assert_array_equal(peak_force([a, b]), [[[4, 3, 0], [0, -6, 0]]])


def test_reject_repeated_physics_tick(tmp_path):
    bundle = SimpleNamespace(case=BAG, reset={"dt": 0.01}, actions=[0], substeps=2)
    with pytest.raises(ValueError, match="clock"):
        export(bundle, tmp_path / "evidence", [dict(timestamp=0), dict(timestamp=0.02)], [dict(timestamp=0.01)] * 2)


def test_door_evidence_preserves_ticks_and_writes_target_once(tmp_path, monkeypatch):
    doors = ["/World/TopLeft", "/World/TopRight"]
    names = doors + [HAND, f"{ARM}/panda_leftfinger", f"{ARM}/panda_rightfinger"]
    bundle = SimpleNamespace(
        root=tmp_path,
        case=DOORS,
        names=names,
        reset=dict(dt=0.01, sensors=doors, settle=1),
        spec=dict(action=dict(lower=[-1] * 9, upper=[1] * 9)),
        substeps=2,
    )
    replay = OvReplay(bundle)
    world = replay.world
    ticks, writes = [], []
    poses = np.tile([0.0, 0, 0, 0, 0, 0, 1], (5, 1))
    samples = iter(
        State(poses, np.zeros((2, 6)), np.zeros(9), np.zeros(9), np.full((2, 3, 3), force)) for force in (1, 4, 2)
    )
    monkeypatch.setattr(world, "_attach", lambda: None)
    monkeypatch.setattr(world, "_engine", SimpleNamespace(step_sync=ticks.append), raising=False)
    monkeypatch.setattr(world, "_measure", lambda: next(samples))
    monkeypatch.setattr(world, "_write", lambda kind, target: writes.append(kind))
    replay.reset()
    replay.step(np.zeros(9))
    frames, high = replay.records()
    assert ticks == [0.01] * 3 and writes == [32]
    assert [row["time"] for row in high] == [0.01, 0.02]
    np.testing.assert_array_equal(frames[0]["contact_force"], 0)
    np.testing.assert_array_equal(frames[1]["contact_force"], 4)
    np.testing.assert_array_equal(high[-1]["contact_force"], 2)
    replay.close()
