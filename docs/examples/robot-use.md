---
title: "Robot use on LIBERO"
description: "Train and evaluate visual ZAP, PEAR and PyRUA-Coder on LIBERO with CPU MuJoCo and Miles sessions."
# Generated from examples/robot_use/README.md by scripts/tools/sync_example_docs.py. Edit that README, not this file.
---
Train or evaluate a vision model on LIBERO with Miles and CPU MuJoCo.
Run the commands from the root of your Miles checkout.

| Interface | Launcher | Actions | Perception |
| --- | --- | --- | --- |
| [ZAP](https://zero-real.github.io/) · [paper](https://arxiv.org/abs/2610.35817) | [run_robot_use_zap.py](https://github.com/radixark/miles/blob/main/examples/robot_use/run_robot_use_zap.py) | `change_query`, `move_to`, `set_gripper` | Two RGB images and SAM3 queries with depth |
| [PEAR](https://mit-han-lab.github.io/pear-blog/) · [paper](https://arxiv.org/abs/2611.18562) · [code](https://github.com/mit-han-lab/pear) | [run_robot_use_pear.py](https://github.com/radixark/miles/blob/main/examples/robot_use/run_robot_use_pear.py) | JSON deltas for arm and gripper | Two RGB images and robot state |
| [PyRUA-Coder](https://dagroup-pku.github.io/PyRUA-Lean/coder/) · [paper](https://arxiv.org/abs/2612.17172) · [code](https://github.com/DAGroup-PKU/PyRUA-Lean/tree/Coder) | [run_robot_use_pyrua_coder.py](https://github.com/radixark/miles/blob/main/examples/robot_use/run_robot_use_pyrua_coder.py) | Python and `finish` | RGB-D tools with simulator masks by default or SAM3 |

## Setup

On each worker host, install Mesa EGL on Linux and create a separate Python environment.
Run generated Python in an isolated job. The worker subprocess alone does not provide isolation.

```bash
python3.11 -m venv /scratch/robot
/scratch/robot/bin/python -m pip install numpy==1.26.4 mujoco==3.3.0 robosuite==1.4.0 \
    'pyrualean @ git+https://github.com/DAGroup-PKU/PyRUA-Lean.git@fbabc0e341b0aad39cde12dd5c49e34a112846b3'
```

For ZAP and PEAR only, also install the PEAR controller on each worker host.

```bash
git clone https://github.com/mit-han-lab/pear.git /scratch/pear
git -C /scratch/pear checkout d604856a1b16fdccd47e22a27d4dd935e3a62014
```

ZAP needs a reachable [SAM3 service](https://github.com/DAGroup-PKU/PyRUA-Lean/blob/fbabc0e341b0aad39cde12dd5c49e34a112846b3/install/sam3.sh).
Pass its URL with `--sam3-endpoint`, or use `--sam3-endpoint sim` for a smoke test with simulator masks.

## Export tasks once

The exporter uses official LIBERO to bundle each MJCF scene with its assets, initial states and goal conditions.
All three interfaces reuse these bundles on CPU MuJoCo with robosuite's controller, so workers need no LIBERO installation.

Skip this step if you already have the bundles. Set `LIBERO_PYTHON` to the interpreter in a separate
[LIBERO environment](https://github.com/Lifelong-Robot-Learning/LIBERO/tree/8f1084e3132a39270c3a13ebe37270a43ece2a01)
and `LIBERO_CONFIG_PATH` to its configuration directory. Make the output available to all workers.

```bash
for suite in libero_goal libero_spatial libero_object; do
    "$LIBERO_PYTHON" -m examples.robot_use.data.libero.export --out /scratch/bundles --suite "$suite"
done
```

## Quick start

Run both examples in the Miles environment. Put the Hugging Face checkpoint under
`/scratch/models/<model-name>`. Use the launcher's `--help` to see the default model and GPU settings.

### Evaluate PyRUA-Coder on eight episodes

```bash
python -m examples.robot_use.run_robot_use_pyrua_coder \
    --mode eval --run-id coder-eval --eval-episodes 8 \
    --model-dir /scratch/models --output-dir /scratch/runs \
    --libero-bundles /scratch/bundles --worker-python /scratch/robot/bin/python
```

Check `/scratch/runs/coder-eval/sim/` for episode results. PyRUA-Coder scores a success only
when it calls `finish` with success and the final scene satisfies the task.

### Train PyRUA-Coder for one GRPO iteration

```bash
python -m examples.robot_use.run_robot_use_pyrua_coder \
    --mode train --run-id coder-train --eval-interval 1 --eval-episodes 8 \
    --extra-args "--num-rollout 1 --rollout-batch-size 2 --n-samples-per-prompt 4 --save-interval 1" \
    --model-dir /scratch/models --output-dir /scratch/runs \
    --libero-bundles /scratch/bundles --worker-python /scratch/robot/bin/python
```

To use custom splits, pass `--train-episode-file` and `--eval-episode-file` with JSON files
in the same format as the [bundled manifests](https://github.com/radixark/miles/tree/main/examples/robot_use/data/libero/episodes).
Pass native Miles flags together in one `--extra-args` string, including any optimizer or sampling overrides.
