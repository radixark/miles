"""One CPU-only Coder episode. The parent owns the authenticated Miles session."""

from contextlib import closing
from pathlib import Path

from examples.robot_use import python_runtime
from examples.robot_use.perception import segmenter
from pyrualean import play
from pyrualean.harness import check_coder_robot
from pyrualean.hosts import libero_dojo, libero_dojo_tools
from pyrualean.robots import get_adapter


def run(settings, request):
    from examples.robot_use.interfaces.pyrua_coder.scene import CoderScene

    with python_runtime.workspace() as root, closing(
        CoderScene(Path(settings["directory"]), settings["seed"])
    ) as scene:
        masks = segmenter(scene.cameras, settings["sam3_endpoint"])

        # PyRUA converts cell exceptions into observations. Never send a service
        # error to the policy or score a finish from the same turn.
        def checked_request(*args, **kwargs):
            if masks.failure is not None:
                raise masks.failure
            return request(*args, **kwargs)

        cell = libero_dojo.Cell(settings["suite"], settings["task"], settings["seed"], max_episode_steps=scene.limit)
        toolkit = libero_dojo_tools.LiberoToolkit(scene, masks, root)
        card = libero_dojo.dump_card(toolkit, cell, root)
        backend = libero_dojo.make_backend(toolkit)
        adapter = get_adapter("libero_xpl")
        arm, ended = python_runtime.run_python(
            settings,
            checked_request,
            root=root,
            prompt=play.build_prompt(card, adapter=adapter, max_calls=settings["max_cells"], episode_end="finish"),
            images=list(card.images.values()),
            robot=check_coder_robot(adapter.robot_cls)(backend),
            episode_over=backend.episode_over,
        )
        if masks.failure is not None:
            raise masks.failure
        return python_runtime.outcome(scene, arm, ended)
