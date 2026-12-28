# Train on SWE-Gym with Beam

For the frozen Mirror 53-training / 14-held-out split, see the
[Mirror training recipe](mirror/README.md), including its backend and data-access
requirements. The mypy Docker recipe below remains available.

This guide prepares **245 mypy tasks for training and 8 for evaluation** and
launches the filtered B300 recipe. The exact task lists are saved in
`examples/experimental/beam_swe/data/mypy-full-split.json`.

Miles trains and serves the model. The agent sends tool actions to a shared
OpenEnv server, which creates isolated Docker sessions and grades task patches.
This recipe uses 40 turns, a 5,400-second episode budget, and 64 concurrent agents.
Model API calls have a 1,200-second timeout to allow long responses to finish.
Automatic model API retries are disabled. When the OpenEnv server is full, the
agent retries session setup with jittered backoff for up to 30 minutes within
the episode budget. Once the task has reset, the agent never replays an action
in a new sandbox.

## Recorded evaluation

The recorded full-parameter experiment used the 245/8 task split and eight
attempts per evaluation task. Mean@8 rose from **18.8% (12/64)** before training
to **95.3% (61/64)** after 400 completed training updates.

![Mypy held-out test-pass rate during full-parameter training](assets/mypy-evaluation.png)

The figure shows all 81 recorded evaluations without smoothing. Mean@8 is the
fraction of requested attempts that pass the task verifier. Unscored attempts
count as non-passing; all 64 attempts were scored in every evaluation shown.
These results concern selected tasks within the mypy repository. Training has
not been rerun with the cleaned release images.

These raw test scores are not a clean measure of independently produced fixes.
Analysis of the run found attempts that copied fixes from Git history or newer
mypy packages; they pass the tests and received reward 1. Copying became much
more common after update 250, with an early case at update 20. The image
preparation in the [setup guide](SETUP.md) resets each checkout to its base
commit but does not remove later Git history, remote references or cached pip
downloads, and package downloads can still expose existing fixes.

## Before you start

Run the preparation commands from the Miles repository root. You need Git, uv,
Python 3.12, the pinned SWE-Gym source records, and writable data directories.
The shared OpenEnv host needs Docker and enough space for all 253 task images.
Training uses an existing Ray cluster with **12 eight-GPU B300 nodes**:
64 training GPUs and 32 inference GPUs. The SWE launcher requires separate
training and inference GPUs and an existing Ray cluster: it starts no Ray and
does not colocate engines with trainers, in LoRA mode too. Run it on the Ray
head node: it submits the job to the Ray dashboard at `127.0.0.1:8265`, unless
`RAY_ADDRESS` names another address. Use the image of the
[Beam recipe page](../../../docs/models/reflection/beam.md).

Follow [environment setup](SETUP.md) for the server and worker connections.
Start from a verified original Beam checkpoint. The launcher reads it from
`Beam-1.0-501B-A23B/` under `--model-dir`, where the Beam recipe's `prepare`
puts it; `--model-id` names another directory. Use new output directories
for preparation and training. Copy the required assets to each host when data
preparation, the OpenEnv server, and training run on different machines.

## 1. Prepare the 245/8 split

`data/mypy-full-split.json` fixes the 245 training and eight held-out IDs.
Four additional candidates are explicitly excluded: `python__mypy-10572` has two required cached
tests skipped; `python__mypy-9742`, `python__mypy-9903`, and `python__mypy-9906`
fail `testTypedPkgSimpleEditableEgg`. The packaging-related root cause is not yet
confirmed. Do not weaken the expected tests to admit these tasks.
Reference-solution validation passed for 213/217 new tasks; the original 40
tasks were not execution-revalidated.

The source assets combine the mypy tasks from the pinned SWE-Gym Lite snapshot
with selected full-dataset records. Download the Lite snapshot with:

```bash
python -m examples.experimental.beam_swe.download_tasks --output-dir /data/harbor
```

This converts the Lite dataset; only the mypy directories named by the split
are used below. To convert selected full-dataset records, provide a JSON array of source records
from SWE-Gym revision `bb94ed9e39bbeb96a7fcbfb533b80f25a7fd59cb`:

```bash
python -m examples.experimental.beam_swe.download_tasks \
  --records-json /data/selected-records.json \
  --source-revision bb94ed9e39bbeb96a7fcbfb533b80f25a7fd59cb \
  --output-dir /data/harbor-full-selected
```

The converter normalizes literal test lists and saves the normalized records
and hash. Existing task directories are never overwritten.

Assemble the 217 converted candidates and the original 40 task directories in
`/data/mypy-all/tasks`, preserving the original task assets. Then prepare:

```bash
python -m examples.experimental.beam_swe.prepare \
  --tasks-dir /data/mypy-all/tasks \
  --output-dir /data/beam-swe/mypy-full245 \
  --source-revision "full:bb94ed9e39bbeb96a7fcbfb533b80f25a7fd59cb;lite:f70b1a29ab120eb0a0ee7a1deb029825e735b2b0" \
  --split-json examples/experimental/beam_swe/data/mypy-full-split.json
```

Use the explicit split. It excludes all four failed
candidates from prompts and training copies,
while retaining their source fingerprints and exclusion IDs for audit.

The prepared directory contains:

| Output | Purpose |
| --- | --- |
| `train.jsonl` | All 245 training prompts |
| `heldout.jsonl` | The 8 held-out prompts, kept separate from training |
| `train_tasks/` | The 245 complete task directories for reference checks |
| `manifest.json` | Task membership, source provenance, and file hashes |

## 2. Check the task environments

On a Docker-capable Harbor host, reference solutions can be checked with:

```bash
harbor jobs start -p /data/beam-swe/mypy-full245/train_tasks -a oracle
```

Each selected task should complete with reward 1. Save logs and per-task results;
investigate failures or missing results before training. The validation coverage
reported above does not imply that all 245 tasks were rerun together.

Verify the prepared files against their source snapshot with:

```bash
python -m examples.experimental.beam_swe.prepare \
  --tasks-dir /data/mypy-all/tasks \
  --output-dir /data/beam-swe/mypy-full245 --verify
```

## 3. Start shared OpenEnv

Follow [environment setup](SETUP.md) to install the pinned OpenEnv revision,
prepare the 253 selected Docker tasks, and run
a real-task smoke test. The guide also configures private connections from every
rollout worker. Check cleanup after interrupted sessions before increasing capacity.

Start production sessions with explicit `TB2_MODE=docker`,
`MAX_CONCURRENT_ENVS=64`, and `nofile=65536`. Each worker must reach the server
at the URL passed to the launcher. Verification runs inside the agent's task
container, with trusted tests temporarily staged there.

## 4. Train and evaluate

With `WANDB_API_KEY` set in its environment, the launcher turns W&B logging on
and passes the key to the job as `--wandb-key`, as every Miles launcher does;
launch commands and job metadata are recorded. To keep the key out of them,
unset `WANDB_API_KEY` for the launcher, authenticate the Ray job's driver and all
trusted training and rollout workers yourself, for example with `wandb login`
under their runtime users, and pass `--use-wandb`, `--wandb-project`, and
`--wandb-group` through `--extra-args`, with your own project and group names.
Keep credentials outside OpenEnv task containers.

Each batch contains **8 accepted task groups × 8 trajectories = 64 samples**.
Constant-reward groups (0/8 or 8/8) are discarded and replaced before training.
Each batch receives one optimizer update. Fully asynchronous generation keeps
up to 64 agents active with maximum weight staleness 4; weights are published
after each update.

Run an initial evaluation before training, then evaluate every five updates.
Each evaluation uses all eight held-out tasks with eight attempts each. Retry
only unscored episodes, at most twice; valid rewards of 0 or 1 are final and
exhausted attempts remain missing in the sample data. See [Evaluation](#evaluation)
for retry behavior and aggregate scoring.

The budget is 500 updates. Context length is 65,536 tokens, maximum response
length is 16,000 tokens, temperature is 0.7, and learning rate is 2e-6.
The following command spells out the launcher's B300 defaults. Adapt the paths
to your installation:

```bash
MASTER_ADDR=<ray-head-ip> python -m examples.experimental.beam_swe.run_beam_swe train \
  --model-dir /root/models --num-nodes 12 --trainer-nodes 8 \
  --prompt-data /data/beam-swe/mypy-full245/train.jsonl \
  --eval-prompt-data /data/beam-swe/mypy-full245/heldout.jsonl \
  --openenv-env-url http://127.0.0.1:8004 --openenv-max-turns 40 \
  --sandbox-concurrency 64 --max-weight-staleness 4 \
  --num-rollout 500 --rollout-batch-size 8 --n-samples-per-prompt 8 \
  --global-batch-size 64 \
  --context-length 65536 --response-length 16000 \
  --learning-rate 2e-6 --attention-backend flash \
  --rollout-temperature 0.7 --rollout-seed 42 \
  --eval-before-train --eval-interval 5 --eval-samples-per-prompt 8 \
  --checkpoint-interval 5 \
  --output-dir /data/beam-swe/b300-40turns-64agents-filtered
```

Inspect the generated arguments before submission, then verify optimizer
progress, reward integrity, token/log-probability provenance, loss masks, and
weight publication. Keep held-out results separate from training rewards.

Before the first rollout the adapter's `preflight` imports `tbench2_env`, reads
the split file and waits up to two minutes for the OpenEnv server's `/health`,
all from the rollout process; a failure stops the run there. An error that only
some episodes hit, such as a task missing from the split, aborts those episodes
only, and a group with an aborted episode never reaches training.

The exception is a grade outside the verifier contract: a task graded without
its `tests/test.sh`, or a verifier reward other than 0 or 1. The task would
repeat it on every episode, so the run stops on the first one and names it.

## H200 LoRA variant (48 GPUs)

Pass `--lora` to use **six eight-GPU H200 nodes**: 16 trainers
(TP8, EP16, expert-TP1, CP1) and two TP16 inference engines (32 inference GPUs).
This reduces the allocation from 96 to 48 GPUs. It retains the frozen 245/8 split, 40-turn
budget, 64 concurrent agents, variance filtering, batch size 64, and the same
initial and periodic held-out evaluations.

```bash
MASTER_ADDR=<ray-head-ip> python -m examples.experimental.beam_swe.run_beam_swe train \
  --lora --num-nodes 6 --trainer-nodes 2 \
  --model-dir /root/models \
  --prompt-data /data/beam-swe/mypy-full245/train.jsonl \
  --eval-prompt-data /data/beam-swe/mypy-full245/heldout.jsonl \
  --openenv-env-url http://env-host:8003 \
  --output-dir /data/beam-swe/h200-lora-40turns-64agents
```

SWE reuses the parallelism, optimizer and adapter code in `scripts/run_beam.py`.
SWE's `--lora` and the math recipe's `--train-mode lora` both use rank 16,
alpha 32 and zero dropout. The Beam LoRA registry selects
attention and output-gate projections, dense MLPs, and per-expert factors.
Routers, embeddings, and the LM head remain frozen. Expert tensor parallelism
must stay at one. The optimizer stays in GPU memory; NVMe-streamed optimizer
state is incompatible with this adapter path. Only adapter weights are
broadcast to inference.

The LoRA learning rate warms up over 10 updates to 1e-4, then follows a cosine
decay to 1e-5 at update 400. `--learning-rate` changes the peak; the minimum
is one tenth of the peak. `--lora-rank` and `--lora-alpha` configure the adapter.
Routing replay remains off, matching SWE; the math LoRA example enables it.

**Validation status:** the earlier 32-H200 configuration (16 training GPUs and
one TP16 inference engine) has completed at least 167 optimizer
updates with the 65,536-token context, 16,000-token response cap, flash training
attention, and adapter publication to inference. Its evaluation after 165 updates
scored 28/64 attempts with no missing rewards. This validates the exercised
training and inference path, not convergence or checkpoint resume. Checkpoint
saving was disabled in that run. LoRA reduces optimizer memory but does not
remove frozen base weights, activations, or inference KV cache.
The current 48-GPU configuration adds a second TP16 inference engine.

For a storage-minimal run, add `--checkpoint-interval 0 --no-save-debug-data`.
This disables checkpoint/optimizer saves and rollout, trainer, and event dumps;
W&B metrics and ordinary process logs remain available. No recovery checkpoint
will be produced.

Start from the original HF base and a new output directory. This is a separate
experiment, not a continuation of the full-parameter checkpoint. Checkpoints
are adapters under `checkpoints/iter_*/adapter`; this launcher rejects
`--resume` in LoRA mode, since resuming an adapter has not been exercised with
this recipe's fully asynchronous rollouts. No GPU workload is launched by
preparing this recipe.

## Evaluation

The generator retries unscored evaluation episodes up to two additional attempts.
Use `--extra-args '--swe-eval-max-retries 0'` to disable retries or supply a
different non-negative limit. A sandbox failure, aborted collection, or missing
episode reward starts a fresh native model session and sandbox episode using
the original task, prompt, sample index and sampling parameters. A valid reward
of zero is final; retries do not search for success. Inference weights remain
fixed throughout an evaluation, including retries.

Final samples record `eval_retry_count`, `eval_retry_exhausted`, and
`eval_failed_attempts`. Failed attempts retain their collected tokens and
metadata in the evaluation dump; only the final attempt counts toward the
64 requested evaluation samples. Exhausted attempts remain aborted with no
reward. Miles' standard aggregate logger counts missing rewards as zero, so
inspect `eval/swe-post-update-none_reward_ratio` alongside the score.
Cancellation and errors raised by Miles' own generator propagate. An exception
inside the agent function does not: Miles logs it and the attempt stays
unscored.

Each OpenEnv attempt has a 5,400-second episode limit. Additional attempts can
extend evaluation time during infrastructure failures.

To omit the initial evaluation, pass `--no-eval-before-train`. To disable all
evaluation, pass both `--skip-evaluation` and `--no-eval-before-train`.
Keep the held-out dataset separate from training data.

## Checkpoints and reproducibility

Model and optimizer checkpoints are saved every five updates under
`<output-dir>/checkpoints`. Keep enough disk space for the preceding checkpoint and the save in progress;
validate a new checkpoint before removing superseded files.

Keep source revisions, converter patches, normalized source records,
fingerprints, dependency locks, and the prepared manifest. Record model and
runtime revisions, image IDs, sampling settings, and seeds. The held-out IDs
were originally selected using previous success counts, so this is not a blind
holdout. Never expose reference solutions or host credentials to agent sessions.

The [setup guide](SETUP.md#interrupted-sessions) describes the limitations of
cleanup after interrupted Docker sessions.
These checks do not launch GPU training.
