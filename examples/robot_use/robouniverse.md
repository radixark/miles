# RoboUniverse replay with OvPhysX and Warp

Replay recorded Franka targets on CPU and run the task's original evaluator.
Optionally render external and wrist RGB-D with a separate Newton/Warp process.
This is open-loop replay, independent of Miles training and policy serving.

## Inputs

Start with a trusted, prepared format-1 bundle for `000356_pick_place` or
`001652_drawer_slide` from `Einsia/RoboUniverse-10K` revision
`0775b4832b70997eb9b138072566cff5d13b254a`, seed 0. The raw task archive
alone is insufficient. The reference bundles were prepared offline with
Isaac Sim 5.1. This example ships neither the exporter nor the assets.
Replay requires no Isaac installation.

- `manifest.json` records the absolute task directory, source hashes and
  checksums of the four files below. Keep the original task workspace and
  referenced USD assets accessible at their recorded paths.
- `authored.usda` and `reset.npz` contain the scene and pre-settle state,
  including drives, sensor mappings and the settling tick count.
- `cameras.json` contains calibration. `actions.npy` contains one nine-joint
  target per control interval from the reference controller.

[Bundle.load](data/robouniverse/task.py) checks the pinned sources and inputs.
External USD dependencies are outside this check. The evaluator runs with
your permissions. Use only reviewed files and workspaces.

## Run

Use a fresh Linux process per episode from the Miles root. On minimal Linux
images, provide `libGL.so.1` (Debian package `libgl1`). The OvStage library
loads it even for CPU-only replay. Set `OV` to a
Python 3.12 interpreter with `ovphysx==0.8.1.45833638316`,
`physx-usd-schemas==25.11.3.46979832480`, `newton-usd-schemas==0.9.0`,
NumPy and SciPy. For RGB-D, assign one visible GPU and set `WARP` to a
separate Python 3.12 interpreter with `newton==1.6.1`, `warp-lang==1.20.1`,
`newton-usd-schemas==0.9.0`, `usd-core==26.11`, NumPy, SciPy, Pillow and trimesh.

```bash
module=examples.robot_use.data.robouniverse
"$OV" -m "$module" --bundle "$BUNDLE" --output "$OUT/cpu"
"$OV" -m "$module" --bundle "$BUNDLE" --output "$OUT/warp" --warp-python "$WARP"
```

Each output directory must be new. Inspect `grade.json` and `evidence/` together.
The upstream source audit only covers the task files. `collector.json` records
the separate measurement code. Warp uses logical GPU 0 and the same pose packet
for both cameras at reset and after every control. The first and last frames
include RGB, forward depth in metres (zero for misses), intrinsics at integer
pixel centres and USD camera-to-world matrices. There is no fallback simulator.
