# Computer-use agent: Qwen3.8-27B on Lite.OSWorld

This example trains Qwen3.8-27B as a computer-use agent with GRPO. Each rollout is one trial of Harbor's
`computer-1` harness on a desktop sandbox: the policy sees a screenshot, answers with one JSON action (click, type,
key, scroll, ...), and after the last turn the task's own evaluator scores the desktop. The tasks are
[CUA-Lite](https://github.com/cua-lite/cua-lite)'s Lite.OSWorld: OSWorld-style LibreOffice tasks that CUA-Lite sets
up and scores inside the sandbox.

It runs on the [in-process Harbor example](../harbor/README.md), whose install, sandbox backends, timeouts and
failure semantics it reuses unchanged.

```
cua/
├── run_qwen3_8_27b_cua.py   the launcher
├── cua_agent_function.py    the agent function: one computer-1 trial per sample
├── computer_1_patches.py    fits computer-1 to Qwen's click grid and to the image's own desktop
└── lite_osworld/            the tasks
    ├── build_template.py    builds the desktop sandbox template
    ├── make_tasks.py        writes the Harbor task dirs and the training rows
    ├── train.libreoffice.txt, eval.libreoffice.txt
    └── task.py, capture.py, docker   copied into the template: setup and scoring, screenshots, CUA-Lite's transport
```

The screenshots reach the trainer as session images. The tree session server keeps them in token space, SGLang
expands them, and every trainer rank rebuilds the same tensors from the media files in `--media-dir` (by default
`<output-dir>/<run-id>/media`). Pass `--inline-media` instead where the engines and trainer ranks share no
filesystem.

## 1. Install Harbor and the sandbox backend

Follow sections 1 and 2 of the [Harbor example](../harbor/README.md#1-install-harbor-in-the-rollout-environment). The
commands below use E2B, or AgentENV through its E2B API (`HARBOR_ENV_TYPE=e2b`).

## 2. Build the template, the tasks and the data

The desktop template starts from CUA-Lite's Lite.OSWorld image. It adds CUA-Lite's setup and evaluator, OSWorld's
metrics, the held-out tasks' gold files, and `task.py`, `capture.py` and `docker`. Build it from the rollout
environment, which has Miles and the `e2b` SDK. It uses the same endpoint (`E2B_API_URL`) and key as the trials:
`E2B_API_KEY`, else the file `E2B_API_KEY_FILE` names, else `~/.config/e2b/api_key`.

```bash
python examples/experimental/cua/lite_osworld/build_template.py --name miles-lite-osworld
```

`make_tasks.py` writes one Harbor task dir per listed task. Its healthcheck runs the task's setup, `tests/test.sh`
its evaluator and `solution/solve.sh` its oracle, all inside the sandbox. It also writes the launcher's JSONL rows.
The lists hold 369 synthetic training tasks (those the base model solves 1 to 3 times in 4) and the 117 held-out
OSWorld tasks. Each instruction comes from CUA-Lite, so run it where CUA-Lite imports with its catalogs, at the commit
`build_template.py` pins:

```bash
git clone https://github.com/cua-lite/cua-lite && git -C cua-lite checkout 2af69268c0573f4c12aac391cc03125e6d5c7974
git clone https://github.com/cua-lite/OSWorld && git -C OSWorld checkout 3b33421192da4de61abe52c8da5f7a8432633837
pip install -e './cua-lite[gym]' openpyxl
(cd cua-lite && export OSWORLD_EXAMPLES="$PWD/../OSWorld/evaluation_examples/examples" &&
    bash lite/gym/envs/lite/osworld/scripts/utils/assets.sh pull &&
    bash lite/gym/envs/lite/osworld/scripts/utils/tasks.sh ensure &&
    python ../examples/experimental/cua/lite_osworld/make_tasks.py \
        --tasks-dir /root/datasets/cua/tasks --data-dir /root/datasets/cua \
        ../examples/experimental/cua/lite_osworld/train.libreoffice.txt \
        ../examples/experimental/cua/lite_osworld/eval.libreoffice.txt)
```

These commands assume the clones sit in the Miles checkout's root. They write `train.libreoffice.jsonl` and
`eval.libreoffice.jsonl` into `/root/datasets/cua`, where the launcher looks by default.

The task dirs call files the template installs, so after a change to `lite_osworld/`, rebuild the template and
regenerate the task dirs together.

## 3. Launch

```bash
HEAD_NODE_ADDRESS=10.0.0.1  # the address the rollout workers reach the session servers on
HARBOR_ENV_TYPE=e2b python examples/experimental/cua/run_qwen3_8_27b_cua.py \
    --eval-prompt-data /root/datasets/cua/eval.libreoffice.jsonl \
    --session-server-external-host "$HEAD_NODE_ADDRESS"
```

Without `--skip-prepare`, the launcher first downloads `Qwen/Qwen3.8-27B` into `--model-dir`. Training reads it in
bridge mode, so there is no conversion step. The defaults fit one 8-GPU node: TP 4 with sequence parallel, with the
trainer and engines colocated and one GPU per engine.

| Setting | Default | Change it with |
| --- | --- | --- |
| Thinking | off | |
| Turns per trial | 30 | `--max-turns` |
| Reply cap, context window | 1,024 and 32,768 tokens | `--max-response-len`, `--max-seq-len` (the launcher tells computer-1 too) |
| Per rollout | 32 prompts x 8 samples, 2 optimizer steps | `--rollout-batch-size`, `--n-samples-per-prompt`, `--num-steps-per-rollout` |
| Rollouts | 30, with held-out eval and a save every 5 | `--num-rollout`, `--eval-interval`, `--save-interval` |
| Algorithm | GRPO, lr 1e-6, TIS, no KL, clip 0.2 / 0.28 | `--extra-args` |
| Sandbox template | `miles-lite-osworld` | `HARBOR_ENV_KWARGS` |
| Desktop | 1920x1080; 2 s to settle after an action; 2 screenshots per request | `HARBOR_CUA_*`, see `cua_agent_function.py` |

Other `train.py` arguments go in `--extra-args`. They come last, so a flag repeated there wins. The exceptions are
the reply cap, the window and the turn cap, which computer-1 must see as well: the launcher refuses them there, and
their env vars in `--extra-env-vars` or a different value in the shell.

On B300, also pass `--extra-args "--sglang-mm-feature-transport cuda_ipc --sglang-attention-backend triton"`. SGLang
picks `cuda_ipc` by default only on Hopper. Without it, every call's pixels are copied through host memory on the
engine's tokenizer event loop, which also answers `/health`, and under desktop load the router can stop routing to
the engine. SGLang's `fa3` attention does not run on SM 10.

To keep the trials' CPU load off the GPU box, run them on an agent worker, as in
[section 5 of the Harbor example](../harbor/README.md#5-optional-run-the-trials-on-a-cpu-box), and launch with
`--agent-worker http://<cpu-box>:11100`. The worker host needs this checkout, with both example directories on its
`PYTHONPATH`, and its own task dirs.

## Validation

The recipe comes from a run of Qwen3.8-27B on 4x B300, with the trials on an agent worker. That run used this
directory's computer-1 binding, patches and tasks before they moved here, with its own `train.py` command line. Over 30
rollouts on the 369 training tasks, held-out success on the 117 OSWorld tasks (8 samples each) rose from 0.506 to
0.613 (+0.107, standard error 0.017).

That run is evidence for the recipe, not for this launcher, which has run only a one-step smoke: 4 prompts x 4
samples, 5 turns, on 8x H200 with SGLang 1.0. Its command line differed from this launcher's in these ways:

- It dropped prompt groups whose rewards were all equal. This launcher keeps them, with only Miles's default filters
  (aborted trials, missing rewards).
- It pruned the training pool to 94 tasks after rollout 15.
- It used rollout seed 2870 (the default is 42).
- It passed `--use-miles-router`, `--rollout-health-check-timeout 30`, `--sglang-server-concurrency 32` and fixed
  CUDA-graph batch sizes.
- It carried the B300 flags above.

The tests are in `tests/fast/examples/experimental/cua/`. `test_cua_contract.py` runs where Harbor is installed, and
pins every private Harbor name the patches replace.
