"""Replay one prepared RoboUniverse bundle in a fresh OvPhysX process."""

import argparse
from contextlib import closing, nullcontext
from importlib.metadata import version
from pathlib import Path

import numpy as np
from examples.robot_use.backends.ovphysx.render import renderer
from examples.robot_use.data.robouniverse import evidence
from examples.robot_use.data.robouniverse.task import VIEWS, Bundle, digest, render_cameras, save_json


def _observe(bundle, frames, output, step):
    sample = {}
    for name in VIEWS:
        rgb, depth, k, pose = frames[name]
        params = bundle.cameras[name]
        shape = params["height"], params["width"]
        if rgb.shape != (*shape, 3) or rgb.dtype != np.uint8:
            raise ValueError(f"Invalid {name} RGB at step {step}")
        if depth.shape != shape or not np.isfinite(depth).all() or not np.any(depth > 0):
            raise ValueError(f"Invalid {name} depth at step {step}")
        if step in (0, len(bundle.actions)):
            if rgb.std() <= 1:
                raise ValueError(f"Flat {name} RGB at step {step}")
            sample[f"{name}_rgb"] = rgb
            sample[f"{name}_depth"] = depth
            sample[f"{name}_K"] = k
            sample[f"{name}_camera_to_world"] = pose
    if sample:
        np.savez(output / f"frame_{step}.npz", **sample)


def replay(bundle, output, warp_python=None):
    output.mkdir(parents=True, exist_ok=False)
    camera = nullcontext()
    if warp_python:
        camera = renderer(bundle.root / "authored.usda", bundle.names, render_cameras(bundle), warp_python)
    folder = output / "evidence"
    with closing(evidence.OvReplay(bundle)) as world, camera as draw:
        world.reset()
        for step in range(len(bundle.actions) + 1):
            if step:
                world.step(bundle.actions[step - 1])
            poses = world.poses
            if (
                poses.shape != (len(bundle.names), 7)
                or not np.isfinite(poses).all()
                or not np.allclose(np.linalg.norm(poses[:, 3:], axis=1), 1, atol=1e-4)
            ):
                raise ValueError(f"Invalid pose at step {step}")
            if draw:
                _observe(bundle, draw(poses), output, step)
        evidence.export(bundle, folder, *world.records())

    root = Path(__file__).resolve().parents[2]
    save_json(
        folder / "collector.json",
        dict(
            ovphysx=version("ovphysx"),
            camera="warp" if warp_python else "none",
            manifest_sha=digest(bundle.root / "manifest.json"),
            sources={
                str(path.relative_to(root)): digest(path)
                for package in ("data/robouniverse", "backends/ovphysx")
                for path in sorted((root / package).glob("*.py"))
            },
        ),
    )
    result = evidence.grade(bundle, folder)
    save_json(output / "grade.json", result)
    return result["verdict"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warp-python", type=Path, help="Enable synchronous external and wrist RGB-D")
    args = parser.parse_args()
    print(replay(Bundle.load(args.bundle), args.output.resolve(), args.warp_python))


if __name__ == "__main__":
    main()
