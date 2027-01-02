"""Segmentation backends shared by PyRUA-Coder and ZAP."""

import numpy as np
from examples.robot_use.data.libero.matching import match_geoms
from pyrualean.hosts.libero_scene import world_map
from pyrualean.hosts.sam3_local import Segmented
from pyrualean.hosts.sam3_service import Remote


class VisibleMasks:
    """Resolve text queries against visible simulator geometry, for both visual interfaces."""

    failure = None

    def __init__(self, scene):
        self.scene = scene

    def segment(self, color, *, text_prompt, min_score):
        camera = next(k for k, v in self.scene.views.items() if v["color"] is color)
        view = self.scene.views[camera]
        geom = self.scene.visible_geoms(camera)
        ids = match_geoms(self.scene, view, geom, text_prompt, world_map=world_map)
        if not ids or min_score > 1.0:
            return Segmented(False)
        mask = np.isin(geom, ids)
        y, x = np.nonzero(mask)
        return Segmented(True, 1.0, [float(x.min()), float(y.min()), float(x.max() + 1), float(y.max() + 1)], mask)


class RemoteMasks(Remote):
    """Keep a service failure visible to the host even if a Python cell catches it."""

    failure = None

    def segment(self, *args, **kwargs):
        if self.failure is not None:
            raise self.failure
        try:
            return super().segment(*args, **kwargs)
        except Exception as error:
            self.failure = error
            raise


def segmenter(cameras, endpoint):
    return RemoteMasks(endpoint) if endpoint else VisibleMasks(cameras)
