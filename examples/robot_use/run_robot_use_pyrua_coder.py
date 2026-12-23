"""Train or evaluate PyRUA-Coder or Fast-RUA on LIBERO using Miles sessions.

Args:
    --worker-python: Python with the Coder branch installed (see README.md).
    --libero-bundles: exported tasks for PyRUA-Coder.
    --fast-rua-root: select native Fast-RUA using this absolute repository path instead of bundles.
    --libero-env: simulator environment file for Fast-RUA. Pass its SAM3 service via --sam3-endpoint.
    --max-places: optional CPU process cap per rollout executor, in addition to Miles concurrency.
    --max-cells: PyRUA-Coder Python calls per episode. --max-turns bounds all replies, including finish.

Example:
    python examples/robot_use/run_robot_use_pyrua_coder.py --libero-bundles /scratch/bundles \
        --worker-python /scratch/robot/bin/python --model-dir /scratch/models --output-dir /scratch/runs \
        --eval-interval 1 --eval-episodes 8 \
        --extra-args "--num-rollout 1 --rollout-batch-size 2 --n-samples-per-prompt 4"

Qwen4-35B-A3B (four training and four rollout GPUs, one episode per microbatch):
    python examples/robot_use/run_robot_use_pyrua_coder.py --model-name Qwen4-35B-A3B \
        --libero-bundles /scratch/bundles --model-dir /scratch/models --worker-python /scratch/robot/bin/python \
        --output-dir /scratch/runs --async-train fully --concurrent-episodes 2 \
        --context-length 32768 --episode-tokens 8192 --max-turns 12 --max-cells 12 --eval-interval 0 \
        --extra-args "--num-rollout 2 --rollout-batch-size 2 --n-samples-per-prompt 4 --num-steps-per-rollout 1 \
        --rollout-max-response-len 1024 --sglang-mem-fraction-static 0.76 --save-interval 2"

To reuse a converted checkpoint, pass --extra-args "--ref-load /path/to/torch_dist".
Reuse the same --run-id and --output-dir to resume from a training checkpoint.
"""

from dataclasses import dataclass
from pathlib import Path

import typer

from examples.robot_use import launch
from miles.utils.external_utils import command_utils


@dataclass
class ScriptArgs(launch.Recipe):
    interface = "pyrua-coder"
    max_cells: int = 24
    eval_max_cells: int = 24
    sam3_endpoint: str | None = None
    fast_rua_root: str = ""
    libero_env: str = ""

    def __post_init__(self):
        if self.fast_rua_root:
            if not Path(self.fast_rua_root).is_absolute() or self.libero_bundles:
                raise ValueError("pass an absolute --fast-rua-root without --libero-bundles")
            self.interface = "fast-rua"
            self.max_cells = self.eval_max_cells = None  # Fast-RUA budgets replies.
            self.sam3_endpoint = self.sam3_endpoint or "http://127.0.0.1:18300"
        super().__post_init__()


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
