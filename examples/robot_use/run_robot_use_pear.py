"""Train or evaluate visual PEAR on LIBERO with Miles sessions.

Args:
    --libero-bundles: exported tasks, initial states and MuJoCo assets.
    --worker-python: absolute path to the simulator interpreter.
    --pear-root: checkout of the PEAR controller and prompts.
    --eval-episode-file: user-selected manifest, evaluated in full unless --eval-episodes is given.

Example:
    python examples/robot_use/run_robot_use_pear.py --mode eval --libero-bundles /scratch/bundles \
        --worker-python /scratch/robot/bin/python --pear-root /scratch/pear --eval-episodes 2
"""

from dataclasses import dataclass

import typer

from examples.robot_use import launch
from miles.utils.external_utils import command_utils


@dataclass
class ScriptArgs(launch.Recipe):
    interface = "pear"
    pear_root: str = "/scratch/pear"


def prepare(args: ScriptArgs):
    launch.prepare(args)


def execute(args: ScriptArgs):
    launch.execute(args, __file__)


@command_utils.dataclass_cli
def main(args: ScriptArgs):
    prepare(args)
    execute(args)


if __name__ == "__main__":
    typer.run(main)
