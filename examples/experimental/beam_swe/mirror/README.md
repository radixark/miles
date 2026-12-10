# Mirror training recipe

This recipe prepares Mirror tasks and trains Beam through the OpenEnv WebSocket
API. Miles owns task selection, the frozen split, model inference, captured
trajectories, optimization, and evaluation. OpenEnv owns command execution and
grading. Miles does not call a sandbox provider directly.

## Reproduction status and dependencies

Reproducing the run requires access to the dataset, every pinned image, the
verifier, and the original Beam model checkpoint with its native tokenizer.

Use the OpenEnv Docker backend from the [Beam SWE setup](../SETUP.md).

## Evaluation results

A recorded LoRA run used 16 training GPUs and 32 inference GPUs. Evaluation
covered 14 held-out tasks with eight attempts per task:

| Evaluation | Completed training updates | Passing attempts | Mean@8 |
| --- | ---: | ---: | ---: |
| Initial | 0 | 38 / 112 | 33.9% |
| Latest recorded | 95 | 68 / 112 | 60.7% |

The run recorded 100 training updates and 20 evaluations. Its latest evaluation
was at update 95; no evaluation at update 100 was recorded. Training has not
been rerun with the cleaned release images.

![Mirror LoRA held-out test-pass rate over completed training updates](../assets/mirror-evaluation.png)

Mean@8 includes all eight requested attempts per task; unscored attempts count
as non-passing. The latest evaluation includes one unscored attempt. The figure
shows all 20 recorded evaluations without smoothing.

## Pinned inputs

| Input | Version or source |
| --- | --- |
| Dataset | [`reflection/swe-mirror-gym`](https://huggingface.co/datasets/reflection/swe-mirror-gym), revision `b5469078d64af7b67adcc8904721e2ffc2f80cc8` |
| Server/client baseline | OpenEnv revision `6e5c73c0231dae82878c1a94c43e155527e26105` |
| Image digests | The dataset table at the pinned HF revision |
| Frozen task membership | [mirror-split.json](../data/mirror-split.json), in the same format as the Mypy split |
| Model | Original Beam checkpoint and native tokenizer; record its exact revision before launching |

The dataset revision pins the table and task files.
The HF table places all 127 tasks in its `test` split; `mirror-split.json` records
our separate training and evaluation membership. Updated success columns do not
change this frozen split. The HF table contains immutable image digests from the
Hugging Face container registry.
The exact model revision is not distributed by this recipe; a model path alone
is insufficient to reproduce weights from a previous run.

## Prepare the dataset

From the Miles repository root, use Python 3.12 with the Miles dependencies
installed (`huggingface_hub` and `pyarrow` are required). Authenticate with an
account that can read the dataset:

```bash
hf auth login
python examples/experimental/beam_swe/mirror/prepare.py work/mirror-runtime
```

Preparation downloads only the table and verifier files at
the revision recorded in `mirror-split.json`. To use an existing local HF
snapshot, pass `--source /path/to/snapshot`.
The destination must not already exist.

Preparation reads task IDs,
instructions, image digests, and task paths from the table. Reference solutions
are neither downloaded nor copied. A full source snapshot also contains reference
solutions; keep it outside model sessions.

Each generated task directory contains `instruction.md`, `task.toml` with the
catalogue's pinned Docker image and an 1800-second verifier deadline, and `tests/`.
The verifier writes `/logs/verifier/reward.txt`, which the Docker backend reads.
The current dataset uses corrected standalone images and verifier files;
historical model scores were not recomputed on those images.

The frozen selection contains 67 tasks with at least one success across Beam,
DeepSeek, and Sonnet, with eight attempts per model in the selection run. Sort
by source commit timestamp, then task ID: the earliest 53 tasks train the model;
the latest 14 are held out. The other 60 tasks had no successes in that selection
run and remain excluded. This evaluates a previously solved subset, not all 127
tasks. Preparation preserves the recorded memberships; it does not rerun selection.

The split was frozen on November 20, 2026, using historical evaluation results
that predate the pinned dataset revision above. Preparation preserves this
selection rather than recomputing it from updated results.
`mirror-split.json` is the only file that defines membership.

Outputs:

- `train.jsonl`, `heldout.jsonl`, and `split.json`: copy these to the same absolute
  path on every Miles worker. Memberships are disjoint, and the rollout adapter
  checks every task against them.
- `tasks/`: keep these on the trusted OpenEnv server. Model
  sessions must not have access to verifier assets or reference solutions.
- `train.json`, `test.json`, `excluded.json`, and `all.json`: records for inspection
  and other consumers; `all.json` contains all 127 tasks.

## Connect to OpenEnv

Follow the [server installation](../SETUP.md#install-on-a-docker-host) instructions in the
Beam SWE setup guide, using its pinned revision. Skip the
Mypy dataset and image preparation; use the Mirror directory prepared above.
Start the existing server with Docker mode and point it at that directory:

```bash
export PYTHONPATH="$OPENENV_SRC/envs"
export TB2_MODE=docker
export TB2_TASKS_DIR="$PWD/work/mirror-runtime/tasks"
export TB2_OUTPUT_DIR="$PWD/work/mirror-runs"
export MAX_CONCURRENT_ENVS=2
ulimit -n 65536
"$SERVER_ROOT/.venv/bin/python" -m tbench2_env.server.app \
  --host 127.0.0.1 --port 8003
```

Install the same pinned OpenEnv checkout on the workers and pass its `envs`
directory to the launcher with `--extra-python-paths`, as the
[setup guide](../SETUP.md#connect-the-training-launcher) describes. Set
`OPENENV_URL` to the server address reachable from those
workers. Follow the setup guide's network access precautions before exposing it.
Start with two sessions, then measure resource usage before raising capacity.
The pinned version can retain a Docker session while an operation continues after
a client disconnect. Validate interrupted-session cleanup before a long run.
Authenticate image pulls on the Docker host; do not pass registry credentials,
the Docker socket, or host credential directories into model containers.
The model receives only the command tool; Miles controls reset and evaluation.

Run the smoke check from the worker network before launching:

```bash
python examples/experimental/beam_swe/mirror/smoke.py \
  --url "$OPENENV_URL" --expected-reward 0
```

A separate controlled check can pass `--patch /path/to/reference.patch
--expected-reward 1`. Keep this oracle check outside training and never provide
reference patches to model sessions. Validate concurrent session isolation and
cleanup at the intended capacity with the backend's own checks.

## Train and evaluate

Use the model preparation from the [Beam SWE guide](../README.md). This
example configures six nodes with eight H200 GPUs each: 16 training GPUs and
two inference engines of 16 GPUs each. Start fresh adapters from the original
Beam checkpoint and its native tokenizer, not from a trained adapter. Set
`MODEL_DIR`, `RECORDS_DIR`, `OUTPUT_DIR`, `MASTER_ADDR`, and `OPENENV_URL` for
your installation; `MODEL_DIR` is the directory that holds `Beam-1.0-501B-A23B/`.
Use a new output directory. The exact starting model revision
must be supplied separately; this recipe does not distribute the model.

Set `WANDB_TEAM`, `WANDB_PROJECT`, and `WANDB_GROUP` to your destination and a
new run group. Authenticate W&B on the Ray job's driver and all trusted training
and rollout workers, for example with `wandb login` under their runtime users.
Keep those credentials outside OpenEnv task containers. The command enables
online logging explicitly and unsets `WANDB_API_KEY` for the launcher, which
would otherwise pass that key to the job as `--wandb-key`; launch commands and
job metadata are recorded. The workers' credentials must therefore be available
independently of that variable.

```bash
env -u WANDB_API_KEY python examples/experimental/beam_swe/run_beam_swe.py train \
  --model-dir "$MODEL_DIR" --lora --lora-rank 16 --lora-alpha 32 \
  --num-nodes 6 --trainer-nodes 2 \
  --prompt-data "$RECORDS_DIR/train.jsonl" \
  --eval-prompt-data "$RECORDS_DIR/heldout.jsonl" \
  --split-json "$RECORDS_DIR/split.json" \
  --openenv-env-url "$OPENENV_URL" --openenv-message-timeout-s 2100 \
  --sandbox-concurrency 128 --openenv-max-turns 40 \
  --num-rollout 100 --rollout-batch-size 8 --n-samples-per-prompt 8 \
  --global-batch-size 64 --max-weight-staleness 4 \
  --context-length 65536 --response-length 16000 \
  --learning-rate 1e-4 --attention-backend flash \
  --rollout-temperature 0.7 --rollout-seed 42 \
  --eval-before-train --eval-interval 5 --eval-samples-per-prompt 8 \
  --checkpoint-interval 1 --output-dir "$OUTPUT_DIR" \
  --extra-args "--swe-eval-max-retries 0 --use-wandb --wandb-mode online --wandb-team ${WANDB_TEAM:?Set WANDB_TEAM} --wandb-project ${WANDB_PROJECT:?Set WANDB_PROJECT} --wandb-group ${WANDB_GROUP:?Set WANDB_GROUP}"
```

The LoRA launcher uses rank 16, alpha 32, zero dropout, a cosine learning-rate
schedule from `1e-4` to `1e-5`, 10 warmup updates, and a decay horizon of 400
updates. The 100-update run stops before that decay horizon. Expert parallelism
uses all 16 training GPUs, with expert tensor parallelism set to one.

This command configures training through the OpenEnv API using the Docker
setup above. Matching training flags alone does not establish equivalent grading
behavior across deployments.

The command requests evaluation before the first optimizer update and every
five updates, with 8 attempts on each of the 14 held-out tasks. It configures
checkpoint saves after each update. The configured 128 concurrent episodes do
not change the batch of 64 accepted samples.
The existing reward filter can exclude constant-reward groups, so retained
training samples are not an unbiased estimate of performance.

The client message timeout is separate from server command, verifier, and
sandbox lifetime limits. Record each limit and any server patches for the run;
a client flag does not change them. The generated `task.toml` sets the Docker
verifier deadline to 1800 seconds.

Verify online metric delivery in W&B after startup. Policy requests have zero
retries and a 1200-second deadline; the episode deadline is 5400 seconds.
The command also disables retries for unscored evaluation episodes.
Keep credentials out of model sessions. Record the Miles revision, model
revision, split hash and dataset revision, generated arguments, server revision, and overrides
alongside the run. Submission alone does not verify training progress.

## Metrics and validation limits

This is a chronological split within one project, selected using historical
model outcomes for both training and held-out tasks. It does not measure
performance on an independent project or on all Mirror tasks. The original
checks found no shared task IDs or identical reference patches between train
and eval. Those checks do not rule out semantic overlap or cherry-picked changes.
Fourteen held-out tasks give noisy estimates; report changes for each task as
well as the aggregate.

Evaluate the exact starting checkpoint at step zero. Historical model results
are context, not a replacement for that baseline. Keep the agent, tools, budgets,
and sampling settings the same across checkpoints. Do not use held-out
trajectories, rewards, reference patches, or verifier internals for optimization
or checkpoint selection. Use a fixed training budget, or select checkpoints
using a validation subset drawn only from the training tasks.

Mean@8 is the fraction of requested evaluation attempts that pass the task
verifier, using eight attempts per task. Count missing rewards as non-passing
attempts for this aggregate and report their count separately.
Missing rewards remain excluded from optimization. The command above disables
evaluation retries explicitly. The launcher otherwise defaults to two retries for unscored evaluation episodes; see the
[Beam SWE guide](../README.md#evaluation). Report the setting with results.

The Docker backend stages tests only when evaluation starts and runs the
verifier inside the agent's container. It does not provide a separate grading
environment. A successful smoke check does not by itself establish reproduction
of a historical training run.

Preparation is tested with synthetic Parquet tables and task directories, including
overlapping splits, unpinned images, and exclusion of reference solutions. A live Docker run with the released images is still required before
claiming end-to-end reproducibility. Check an untouched task, a known valid patch,
concurrent session isolation, and cleanup on the intended host.
