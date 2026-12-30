"""One synchronous Newton/Warp CUDA renderer per episode, shared implementation across interpreters."""

import json
import os
import socket
import subprocess
import sys
from contextlib import contextmanager

import numpy as np
from scipy.spatial.transform import Rotation


def transform(pose):
    result = np.eye(4)
    result[:3, :3] = Rotation.from_quat(pose[3:]).as_matrix()
    result[:3, 3] = pose[:3]
    return result


def calibration(params, names, poses):
    pose = np.asarray(params["camera_to_parent"], dtype=float)
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise ValueError("Invalid camera mount")
    parent = params["parent_frame"]
    if parent != "world":
        pose = transform(poses[names.index(parent)]) @ pose
    # USD uses pixel edges, the observation indexes pixel centres starting at zero.
    intrinsic = np.array(params["K"], dtype=float)
    intrinsic[:2, 2] -= 0.5
    return intrinsic, pose


class View:
    def __init__(self, stage_path, names, cameras):
        # Isolate CUDA, Newton and USD from Kit and the CPU physics interpreter.
        import newton as nt
        import warp as wp
        from pxr import Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.Open(stage_path)
        stage.SetEditTarget(stage.GetSessionLayer())
        for prim in list(stage.Traverse()):
            if prim.IsInstance():
                prim.SetInstanceable(False)
        for prim in list(stage.Traverse()):
            if prim.IsA(UsdPhysics.Joint):
                prim.SetActive(False)
            elif prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
            if prim.HasAPI(UsdPhysics.CollisionAPI) and (
                not prim.IsA(UsdGeom.Gprim) or UsdGeom.Imageable(prim).ComputeVisibility() != "invisible"
            ):
                prim.RemoveAPI(UsdPhysics.MeshCollisionAPI)
                prim.RemoveAPI(UsdPhysics.CollisionAPI)
        builder = nt.ModelBuilder()
        builder.add_usd(stage, load_visual_shapes=True, hide_collision_shapes=True, skip_mesh_approximation=True)
        if len(set(names)) != len(names) or any(builder.body_label.count(p) != 1 for p in names):
            raise ValueError("Missing or ambiguous body mapping")
        self.indices = [builder.body_label.index(p) for p in names]
        device = "cuda:0"
        self.names = names
        self.cameras = cameras
        self.model = builder.finalize(device=device)
        self.state = self.model.state()
        self.body = self.state.body_q.numpy().copy()
        sensor = nt.sensors.SensorTiledCamera
        self.camera = sensor(
            self.model,
            default_render_config=sensor.RenderConfig(
                enable_textures=True, enable_shadows=True, enable_backface_culling=False
            ),
        )
        self.camera.utils.create_default_light(enable_shadows=True)
        self.outputs = {}
        for name, params in cameras.items():
            w, h = params["width"], params["height"]
            k = params["K"]
            rays = self.camera.utils.compute_camera_rays_pinhole_opencv(w, h, k[0][0], k[1][1], k[0][2], k[1][2])
            # Match the near plane even when the wrist housing intersects the pinhole.
            near, far = params.get("clipping_m", (0.008, 100.0))
            vectors = rays.numpy()
            if not (vectors[..., 1, 2] < 0).all():
                raise ValueError("Expected USD rays along negative Z")
            vectors[..., 0, :] = vectors[..., 1, :] * (-near / vectors[..., 1, 2:])
            rays.assign(vectors)
            rgb = self.camera.utils.create_color_image_output(w, h, 1)
            depth = wp.empty((1, 1, h, w), dtype=wp.float32, device=device)
            tf = wp.empty((1, 1), dtype=wp.transformf, device=device)
            self.outputs[name] = (rays, rgb, depth, tf, w, h, near, far)

    def draw(self, poses):
        self.body[self.indices] = poses
        self.state.body_q.assign(self.body)
        self.model.bvh_refit_shapes(self.state)
        for name, (rays, color, depth, tf, w, h, near, far) in self.outputs.items():
            _, pose = calibration(self.cameras[name], self.names, poses)
            q = Rotation.from_matrix(pose[:3, :3]).as_quat()
            tf.assign(np.r_[pose[:3, 3], q].astype("f")[None, None, :])
            self.camera.update(self.state, tf, rays, color_image=color, forward_depth_image=depth)
            d = depth.numpy().reshape(h, w)
            rgb = color.numpy().view("u1").reshape(h, w, 4)[:, :, :3].copy()
            rgb[d > far - near] = 0
            yield rgb.tobytes()
            yield np.where(np.isfinite(d) & (d >= 0) & (d <= far - near), d + near, 0).astype("<f4").tobytes()


def _serve(fd):
    with socket.socket(fileno=fd) as sock, sock.makefile("rb") as incoming:
        stage_path, names, cameras = json.loads(incoming.readline())
        view = View(stage_path, names, cameras)
        while packet := incoming.read(len(names) * 28):
            poses = np.frombuffer(packet, dtype="<f4").reshape(len(names), 7)
            for payload in view.draw(poses):
                sock.sendall(payload)


@contextmanager
def renderer(stage_path, names, cameras, python):
    """Use a private socket with one fixed-size request in flight. Never retry an action."""
    parent, child = socket.socketpair()
    with parent, child:
        parent.settimeout(240)
        command = [python, "-m", __name__, str(child.fileno())]
        # Launch before importing Kit. Preserve the scheduler's CUDA visibility.
        env = {k: v for k, v in os.environ.items() if k not in {"LD_PRELOAD", "PYTHONPATH", "PYTHONHOME"}}
        process = subprocess.Popen(command, pass_fds=(child.fileno(),), env=env)
        child.close()
        try:
            # Send static, validated scene metadata once. Both endpoints use this camera order.
            header = json.dumps([str(stage_path), names, cameras], allow_nan=False)
            parent.sendall(header.encode() + b"\n")
            with parent.makefile("rb") as incoming:

                def draw(poses):
                    if poses.shape != (len(names), 7) or not np.isfinite(poses).all():
                        raise ValueError("Invalid pose packet")
                    parent.sendall(np.ascontiguousarray(poses, dtype="<f4").tobytes())
                    frames = {}
                    for name, info in cameras.items():
                        w, h = info["width"], info["height"]
                        color = np.frombuffer(incoming.read(w * h * 3), dtype="u1").reshape(h, w, 3)
                        depth = np.frombuffer(incoming.read(w * h * 4), dtype="<f4").reshape(h, w)
                        frames[name] = (color, depth, *calibration(info, names, poses))
                    return frames

                yield draw
        finally:
            parent.close()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        if process.returncode:
            raise RuntimeError(f"Warp worker exited with status {process.returncode}")


if __name__ == "__main__":
    _serve(int(sys.argv[1]))
