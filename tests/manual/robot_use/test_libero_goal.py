"""Run with pytest in the configured official LIBERO export environment, without rendering."""

import json
import os
from contextlib import closing
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def bundles(tmp_path_factory):
    # Tasks in a suite share most of their meshes and textures.
    return tmp_path_factory.mktemp("libero")


@pytest.mark.skipif(not os.getenv("LIBERO_CONFIG_PATH"), reason="requires the official LIBERO export environment")
@pytest.mark.parametrize("suite", ["libero_goal", "libero_spatial", "libero_object"])
@pytest.mark.parametrize("task_id", range(10))
def test_exported_goal_matches_libero(bundles, suite, task_id):
    from examples.robot_use.backends.mujoco.views import MujocoWorld
    from examples.robot_use.data.libero.export import TaskExport
    from examples.robot_use.data.libero.task import Task
    from libero.libero.envs.env_wrapper import ControlEnv

    export = TaskExport(str(bundles), suite, task_id, trial_n=1)
    export.run()
    goal = Task(export.directory).goal
    facts = json.loads((Path(export.engine_directory) / "model.json").read_text())
    with closing(
        ControlEnv(bddl_file_name=export.bddl, hard_reset=False, use_camera_obs=False, has_offscreen_renderer=False)
    ) as env:
        env.seed(7)
        env.reset()
        # Read identical contacts and transforms from LIBERO's own simulation.
        model, data = env.sim.model._model, env.sim.data._data
        world = MujocoWorld(model, data, facts["contact_geoms"])
        [clause] = goal.clauses
        seen = set()

        def compare():
            env.sim.forward()
            expected = bool(env.check_success())
            assert goal.reached(world) == expected, clause
            seen.add(expected)

        compare()
        if clause["kind"] == "joint":
            for offset in (-1e-7, 0, 1e-7):
                data.joint(clause["joints"][0]).qpos[0] = clause["threshold"] + offset
                compare()
        else:
            target = data.site(clause["site"]).xpos if "site" in clause else data.body(clause["base"]).xpos
            joint = model.body(clause["body"]).jntadr[0]
            # Contact can last only a few mm below the site origin. Probe both
            # the centre and an offset that crosses the object-on-object radius.
            for dx in (0, 0.04):
                for mm in range(-10, 161):
                    data.joint(joint).qpos[:3] = target + [dx, 0, mm / 1000]
                    compare()
        assert seen == {False, True}, clause
