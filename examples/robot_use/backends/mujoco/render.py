"""A scene's cameras drawn with MuJoCo's own renderer, set up as robosuite sets its offscreen context up (the same
scene options, camera and buffers), so a frame's pixels are the LIBERO backend's on the same GL device."""

from __future__ import annotations

import mujoco
import numpy as np


class SceneRenderer:
    MAX_GEOM_N = 1000

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        self.model = model
        self.data = data
        self.gl = mujoco.GLContext(640, 480)  # MUJOCO_GL's context class; MuJoCo 4 has no mujoco.gl_context
        self.gl.make_current()
        self.scene = mujoco.MjvScene(model, maxgeom=self.MAX_GEOM_N)
        self.camera = mujoco.MjvCamera()
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FIXED
        self.options = mujoco.MjvOption()
        self.options.geomgroup[0] = 0  # the collision shapes are not drawn, the visual ones are
        self.options.geomgroup[1] = 1
        self.perturb = mujoco.MjvPerturb()
        self.context = self._context()

    def _context(self) -> mujoco.MjrContext:
        context = mujoco.MjrContext(self.model, mujoco.mjtFontScale.mjFONTSCALE_150)
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, context)
        return context

    def pixels(self, camera_id: int, width: int, height: int, *, depth: bool = False, segmentation: bool = False):
        """Draw raw bottom-up buffers at the requested camera resolution."""
        self.gl.make_current()
        viewport = mujoco.MjrRect(0, 0, width, height)
        if width > self.context.offWidth or height > self.context.offHeight:
            self.model.vis.global_.offwidth = max(width, self.model.vis.global_.offwidth)
            self.model.vis.global_.offheight = max(height, self.model.vis.global_.offheight)
            self.context.free()
            self.context = self._context()
        self.camera.fixedcamid = camera_id
        mujoco.mjv_updateScene(
            self.model, self.data, self.options, self.perturb, self.camera, mujoco.mjtCatBit.mjCAT_ALL, self.scene
        )
        if segmentation:
            self.scene.flags[mujoco.mjtRndFlag.mjRND_SEGMENT] = 1
            self.scene.flags[mujoco.mjtRndFlag.mjRND_IDCOLOR] = 1
        mujoco.mjr_render(viewport, self.scene, self.context)
        if segmentation:
            self.scene.flags[mujoco.mjtRndFlag.mjRND_SEGMENT] = 0
            self.scene.flags[mujoco.mjtRndFlag.mjRND_IDCOLOR] = 0
        rgb = np.empty((height, width, 3), dtype=np.uint8)
        buffer = np.empty((height, width), dtype=np.float32) if depth else None
        mujoco.mjr_readPixels(rgb, buffer, viewport, self.context)
        if not segmentation:
            return rgb, buffer

        # the id colours -> the model's geom ids (robosuite's decoding)
        wide = rgb.astype(np.int32)  # NumPy 2 does not widen uint8 for a Python integer
        ids = wide[:, :, 0] + wide[:, :, 1] * (2**8) + wide[:, :, 2] * (2**16)
        ids[ids >= (self.scene.ngeom + 1)] = 0
        geom_of_id = np.full(self.scene.ngeom + 1, -1, dtype=np.int32)
        for index in range(self.scene.ngeom):
            geom = self.scene.geoms[index]
            if geom.segid != -1:
                geom_of_id[geom.segid + 1] = geom.objid
        return geom_of_id[ids], buffer
