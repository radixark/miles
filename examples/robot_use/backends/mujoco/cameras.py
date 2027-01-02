"""RGB-D observations in the calling interface's coordinate system."""

import mujoco
import numpy as np

from examples.robot_use.backends.mujoco.render import SceneRenderer


class Cameras:
    def __init__(self, scene, frame, rows=512, cols=512, *, mirror=False):
        self.model, self.data, self.frame = scene.model, scene.data, frame
        self.mujoco = mujoco
        self.rows, self.cols = rows, cols
        self.renderer = SceneRenderer(self.model, self.data)
        self.mirror = mirror
        self.views = {}

    def view(self, camera):
        camera_id = self.model.camera(camera).id
        rgb, buffer = self.renderer.pixels(camera_id, self.cols, self.rows, depth=True)
        near = float(self.model.vis.map.znear) * float(self.model.stat.extent)
        far = float(self.model.vis.map.zfar) * float(self.model.stat.extent)
        depth = near / (1.0 - np.asarray(buffer, dtype=np.float64) * (1.0 - near / far))
        focal = 0.5 * self.rows / np.tan(self.model.cam_fovy[camera_id] * np.pi / 360)
        pose = np.eye(4)
        pose[:3, :3] = self.frame.rotation(self.data.cam_xmat[camera_id].reshape(3, 3))
        pose[:3, 3] = self.frame.point(self.data.cam_xpos[camera_id])
        # PEAR mirrors both images. Apply the same reflection to masks and backprojection.
        fx, cx = focal, self.cols / 2
        if self.mirror:
            rgb, depth = rgb[:, ::-1], depth[:, ::-1]
            fx, cx = -focal, self.cols - 1 - cx
        view = {
            "color": np.ascontiguousarray(rgb[::-1]),
            "depth": np.ascontiguousarray(depth[::-1]),
            "intrinsic_matrix": [[fx, 0, cx], [0, focal, self.rows / 2], [0, 0, 1]],
            "extrinsic_matrix": pose.tolist(),
            "shape": [self.rows, self.cols, 3],
        }
        self.views[camera] = view
        return view

    def visible_geoms(self, camera):
        view = self.views[camera]
        if "geom" not in view:
            camera_id = self.model.camera(camera).id
            ids, _ = self.renderer.pixels(camera_id, self.cols, self.rows, segmentation=True)
            view["geom"] = ids[::-1, ::-1] if self.mirror else ids[::-1]
        return view["geom"]

    def close(self):
        self.renderer.context.free()
        self.renderer.gl.free()
