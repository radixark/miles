"""Load a trusted, prepared RoboUniverse task and its recorded joint targets."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ARM = "/World/Franka"
HAND = ARM + "/panda_hand"
BAG = "000356_pick_place"
DOORS = "001652_drawer_slide"
# Einsia/RoboUniverse-10K, revision 0775b4832b70997eb9b138072566cff5d13b254a.
# Only these two workspace APIs and measured-state evidence formats are supported.
TASKS = {
    BAG: ("sim_backend", "d2d7191027924c86926fa302f084012a2f1493477a21af14ddbc88da79f1d4c2"),
    DOORS: ("physics_backend", "356d07c1d2cade208d2bdb78b9bb86f3fd6d77d5f9f4d2fa3f89eda4af7e16fc"),
}
VIEWS = ("external", "wrist")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, data):
    def scalar(value):
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(f"Invalid JSON value {type(value)}")

    path.write_text(json.dumps(data, indent=2, allow_nan=False, default=scalar) + "\n")


def source_hashes(workspace, case):
    if case not in TASKS:
        raise ValueError(f"Unsupported task {case}")
    module, expected = TASKS[case]
    names = [
        "env_backend.py",
        f"{module}.py",
        "scene.py",
        "env_spec.json",
        "drive_config.json",
        "reference_controller.py",
        "verify.py",
        "evaluator_adapter.py",
    ]
    if case == DOORS:
        names.append("scene_definition.json")
    hashes = {name: digest(workspace / name) for name in names}
    # Hash the ordered sha256sum listing so changes to the controller or scene fail before import.
    listing = "".join(f"{value}  {name}\n" for name, value in hashes.items())
    if hashlib.sha256(listing.encode()).hexdigest() != expected:
        raise ValueError(f"Unexpected task sources for {case}")
    return hashes


def steps_for(seconds, dt):
    if not np.isfinite([seconds, dt]).all() or dt <= 0:
        raise ValueError("Invalid physical clock")
    count = round(seconds / dt)
    if count < 1 or not np.isclose(count * dt, seconds, atol=1e-9, rtol=0):
        raise ValueError(f"Invalid step interval {seconds} at dt={dt}")
    return count


def validate_actions(actions, spec):
    commands = np.asarray(actions, dtype=np.float64)
    if commands.ndim != 2 or commands.shape[1] != 9 or not len(commands):
        raise ValueError("Expected at least one nine-joint target")
    if not np.isfinite(commands).all() or np.any(commands < spec["lower"]) or np.any(commands > spec["upper"]):
        raise ValueError("Nonfinite or out-of-bounds target")
    return commands


@dataclass(frozen=True)
class Bundle:
    root: Path
    workspace: Path
    case: str
    sources: dict
    spec: dict
    reset: dict
    cameras: dict
    actions: np.ndarray
    substeps: int

    @property
    def names(self):
        return self.reset["labels"].tolist() + self.reset["links"].tolist()

    @classmethod
    def load(cls, root):
        root = root.resolve()
        info = json.loads((root / "manifest.json").read_text())
        task = Path(info["task"])
        ws = task / "environment/sim/workspace"
        if info["format"] != 1 or info["seed"] != 0 or source_hashes(ws, task.name) != info["sources"]:
            raise ValueError("Input revision or source mismatch")
        for name in ("authored.usda", "reset.npz", "cameras.json", "actions.npy"):
            if digest(root / name) != info["sha256"][name]:
                raise ValueError(f"Checksum mismatch for {name}")
        with np.load(root / "reset.npz", allow_pickle=False) as data:
            reset = dict(data)
        cameras = json.loads((root / "cameras.json").read_text())
        spec = json.loads((ws / "env_spec.json").read_text())
        dt = spec["timing"]["physics_dt_s"]
        period = spec["timing"]["control_dt_s"]
        if not np.isclose(dt, float(reset["dt"]), rtol=0, atol=1e-9) or int(reset["settle"]) <= 0:
            raise ValueError("Inconsistent physical clock")
        if reset["names"].tolist() != spec["action"]["names"] or set(cameras) != set(VIEWS):
            raise ValueError("Invalid joint or camera mapping")
        actions = np.load(root / "actions.npy", allow_pickle=False)
        return cls(
            root,
            ws,
            task.name,
            info["sources"],
            spec,
            reset,
            cameras,
            validate_actions(actions, spec["action"]),
            steps_for(period, dt),
        )


def render_cameras(bundle):
    """Normalize the pinned tasks' USD row matrices without changing their exported calibration."""
    key = "camera_to_parent_usd_row_matrix" if bundle.case == BAG else "camera_to_parent_row_matrix"
    cameras = {}
    for name in VIEWS:
        params = bundle.cameras[name]
        if params["parent_frame"] != (HAND if name == "wrist" else "world"):
            raise ValueError("Unexpected camera mount")
        cameras[name] = dict(params, camera_to_parent=np.asarray(params[key], dtype=float).T.tolist())
    return cameras
