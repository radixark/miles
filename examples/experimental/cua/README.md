# Computer-use agent training with Harbor's computer-1

This example trains a vision-language model as a computer-use agent (CUA). Each rollout is one Harbor trial of
Harbor's `computer-1` harness: it shows the policy a screenshot of a desktop sandbox, the policy answers with one
JSON action (click, type, key, scroll, ...), and after the last turn the task's verifier scores the desktop's end
state. GRPO then trains on those scores.

It builds on the [in-process Harbor example](../harbor/README.md), whose install, sandbox backends, task dirs,
timeouts and failure semantics it reuses unchanged. What this directory adds:

| File | What it does |
| --- | --- |
| `cua_agent_function.py` | The agent function. It runs a computer-1 trial through the Harbor example's trial setup, with computer-1's model binding, an optional agent or verifier class, and the patches below. |
| `computer_1_patches.py` | Opt-in patches to computer-1: clicks on Qwen's 0..999 grid, and driving a desktop the task image already runs. |
| `cua_launch.py` | The launcher wiring: the Harbor example's, with this agent function and screenshots carried as session images. |
| `run_qwen3_8_27b_cua.py` | The Qwen3.8-27B recipe. |

## How the screenshots reach the trainer

computer-1 calls the model from the rollout worker, through litellm, at the trial's session URL. Every call carries
Miles's sampling parameters, so a trial samples the way the trainer expects.

The screenshots travel as session images. The launcher runs the tree session server
(`--use-session-server v2 --multimodal-token-space-processing`) with SGLang's token-space processor: SGLang expands
each image in token space, and every trainer rank rebuilds the same tensors from the media files. Those files go in
`--media-dir`, a directory every engine and trainer rank reads (by default `<output-dir>/<run-id>/media`). Where
Miles, the engines and the trainer ranks share no filesystem, pass `--inline-media` instead.

## 1. Install Harbor and provision the sandboxes

Follow sections 1 and 2 of the [Harbor example](../harbor/README.md#1-install-harbor-in-the-rollout-environment):
the same Harbor install, the same `HARBOR_ENV_TYPE` and provider key. The task images must run a desktop. With the
default settings computer-1 starts Xvfb, XFCE and Chromium itself. With `HARBOR_CUA_DESKTOP=existing` it drives the
desktop the image already runs on display `:1` instead; the image then needs `xdotool` on its `PATH`, plus
ImageMagick's `import` and `convert` unless `HARBOR_CUA_CAPTURE_COMMAND` takes the screenshot.

## 2. Prepare tasks and data

`--harbor-tasks-dir` holds one Harbor task dir per `metadata.instance_id`, as in the Harbor example. Each task's
`tests/` scores the end state, unless `HARBOR_VERIFIER_IMPORT_PATH` names a verifier class to use instead. The
training and held-out JSONL files carry one row per task, with `prompt` (the instruction) and `metadata`
(`instance_id`, and `agent_name: computer-1` or no `agent_name`). Before it starts, the launcher checks that every row
of both files has a task dir.

## 3. Launch

```bash
HARBOR_ENV_TYPE=e2b HARBOR_ENV_KWARGS='{"prebuilt_template_id": "<desktop-template>"}' \
HARBOR_CUA_DESKTOP=existing HARBOR_CUA_SETTLE_SEC=2.0 HARBOR_CUA_KEEP_SCREENSHOTS=2 \
HARBOR_AGENT_KWARGS='{"desktop_width": 1920, "desktop_height": 1080, "window_width": 1920, "window_height": 1080}' \
HARBOR_VERIFIER_TIMEOUT_SEC=600 \
python examples/experimental/cua/run_qwen3_8_27b_cua.py \
    --prompt-data /root/datasets/cua/train.jsonl \
    --eval-prompt-data /root/datasets/cua/eval.jsonl \
    --harbor-tasks-dir /root/datasets/cua/tasks \
    --session-server-external-host <head-node-address>
```

Without `--skip-prepare`, the launcher first downloads `Qwen/Qwen3.8-27B` into `--model-dir`. Training reads it in
bridge mode, so there is no conversion step. The defaults are one 8-GPU node: TP 4 with sequence parallel, trainer
and engines colocated, one GPU per engine.

| Setting | Default | Flag or env var |
| --- | --- | --- |
| Thinking | off | (chat-template kwarg) |
| Turns per trial | 30 | `--max-turns`, `HARBOR_AGENT_MAX_ITERATIONS` |
| Click grid | 0..999 | `--coordinate-space`, `HARBOR_CUA_COORDINATE_SPACE` |
| Reply cap | 1,024 tokens | `--max-response-len`, also sent to computer-1 as `AGENT_MAX_OUTPUT_TOKENS` |
| Context window | 32,768 tokens | `--max-seq-len`, also sent as `AGENT_MAX_INPUT_TOKENS` |
| Per rollout | 32 prompts x 8 samples, 2 optimizer steps | `--rollout-batch-size`, `--n-samples-per-prompt`, `--num-steps-per-rollout` |
| Rollouts | 30, held-out eval and a save every 5 | `--num-rollout`, `--eval-interval`, `--save-interval` |
| Algorithm | GRPO, lr 1e-6, TIS, no KL, clip 0.2 / 0.28 | `--extra-args` |

Other `train.py` arguments go in `--extra-args`. They come last on the command line, so a flag repeated there wins.

On B300, also pass `--extra-args "--sglang-mm-feature-transport cuda_ipc --sglang-attention-backend triton"`. SGLang
picks `cuda_ipc` by default only on Hopper. Without it, every call's pixels are copied through host memory on the
engine's tokenizer event loop, which also answers `/health`, and under desktop load the router can stop routing to
the engine. SGLang's `fa3` attention does not run on SM 10.

### Agent worker

A desktop trial costs one Python process and its screenshots on the rollout host. To keep that load off the GPU box,
run the trials on a CPU machine: start an agent worker there, as in
[section 5 of the Harbor example](../harbor/README.md#5-optional-run-the-trials-on-a-cpu-box), and launch with
`--agent-worker http://<cpu-box>:11100`. The worker host needs this checkout, with both example directories on its
`PYTHONPATH`, and reads its own task dirs.

## 4. Settings

The env-var reference is in each module's header, next to the code that reads it:

- `cua_agent_function.py`: `HARBOR_AGENT_IMPORT_PATH`, `HARBOR_AGENT_KWARGS` (computer-1's own options, such as the
  desktop size), `HARBOR_VERIFIER_IMPORT_PATH`, `HARBOR_VERIFIER_KWARGS`.
- `computer_1_patches.py`: `HARBOR_CUA_COORDINATE_SPACE`, `HARBOR_CUA_DESKTOP`, `HARBOR_CUA_SETTLE_SEC`,
  `HARBOR_CUA_SCREENSHOT_SIZE`, `HARBOR_CUA_CAPTURE_COMMAND`, `HARBOR_CUA_KEEP_SCREENSHOTS`.
- `../harbor/harbor_agent_function.py`: everything else (sandbox backend, task and trial dirs, timeouts).

An unknown value of any of these stops the run at startup, before the first rollout.

## Validation

These settings trained Qwen3.8-27B for 30 rollouts on 369 synthetic LibreOffice tasks from Lite.OSWorld, on 4x B300
with the trials on an agent worker. Held-out success on 117 OSWorld LibreOffice tasks (8 samples each) rose from
0.506 to 0.613 (+0.107, standard error 0.017). That run used this directory's agent function and patches while they
still lived in the Harbor example, with a hand-written `train.py` command line. That command line differs from this
launcher's in three ways. It dropped prompt groups whose rewards were all equal, where this launcher drops groups
with an aborted trial. It passed `--use-miles-router`. It carried the B300 flags above. This launcher has not yet
been run end to end.

The tests are under `tests/fast/examples/experimental/cua/`. `test_cua_contract.py` runs only where Harbor is
installed. It pins every private Harbor name the patches replace.
