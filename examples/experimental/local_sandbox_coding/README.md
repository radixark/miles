# Local-sandbox coding agent

A coding agent whose sandbox is a set of processes on the rollout host: no Docker daemon, no agent server, no
cloud sandbox account, no dataset download. It is meant for checking an agentic setup end to end (tool calls,
session recording, rewards, training on multi-turn samples) on any machine that can run miles.

Each episode gets a temp directory holding one small Python task. The policy works on it through six tools
(`bash`, `read_file`, `write_file`, `edit_file`, `run_tests`, `submit`) served by the miles session server. Every
tool call of a reply runs, in order (`submit` ends the episode at once). A reply cut at the per-turn token cap
(`--rollout-max-response-len`) runs none of its calls: the model gets a message saying so and replies again, and
`CODING_AGENT_MAX_CUT_REPLIES` such replies in a row (default 3) end the episode as `reply_cut`. (The session
server has to allow continuing a cut turn, its default for the template families that can close one.) When
the episode ends, hidden unit tests grade the workspace: reward 1 when all pass, else 0.3 x the share of the
initially failing tests that pass now.

| File | Role |
|---|---|
| `local_sandbox.py` | the sandbox: commands, file access, test runs, isolation modes |
| `coding_agent.py` | one episode per sample (`--custom-agent-function-path`), plus the startup check miles calls once |
| `coding_generate.py` | generate wrapper that aborts an episode that failed before grading, plus the reward hook |
| `make_tasks.py` | writes the prompt data: 26 functions x {`fix`, `implement`} = 52 tasks with visible and hidden tests |

## Isolation and its limits

**This contains a model's mistakes. It is not a security boundary**: do not run code you would not run on the
host. Use a container or VM sandbox (the other agentic examples) for untrusted tasks.

Always: each command runs in its own session with a wall-clock timeout that kills its process group, rlimits (CPU
time, address space, 16 MiB per file, open files) and an environment without the agent's variables. bash reads the
command from a descriptor, so it is not in any process's arguments. The file tools open paths inside the workspace
component by component and refuse symlinks, hard links and special files.

`CODING_SANDBOX_ISOLATION` adds one of:

| Mode | Needs | Commands run | Network | Processes that outlive their command |
|---|---|---|---|---|
| `uid+netns` | root with `CAP_SYS_ADMIN` | as an unprivileged uid of the episode's own | none | killed when the episode ends |
| `uid` | root | as an unprivileged uid of the episode's own | host's | killed when the episode ends |
| `userns` | unprivileged user namespaces, util-linux `unshare` | as the agent's user | none | killed with the command |
| `none` | nothing | as the agent's user | host's | not found |

The default, `auto`, takes the first of `uid+netns`, `uid` (as root) or `userns` (otherwise) that passes a probe,
and fails the run at startup when none does. It never picks `none`, or `userns` as root (which keeps root's file
access); name those to accept them. Naming a mode also turns a host that cannot run it into a startup error
instead of a weaker mode. The startup check logs the mode, and each sample records it in
`metadata["sandbox_isolation"]`.

What the uid modes keep from an episode's commands, and `userns` and `none` do not (there every command has the
agent's own uid, so file permissions separate nothing; hiding paths would take a mount namespace per command, which
this example does not set up):

- **Other episodes.** An episode's directory (workspace, home, the hidden tests staged for grading) can be entered
  only by the agent and that episode's uid, and the directory that holds them cannot be listed. Processes the
  episode left running are killed before its hidden tests are staged.
- **The prompt data**, which holds every task's hidden tests: `make_tasks.py` writes it with mode 0600, and the
  startup check fails the run if the sandbox uid can read it. In `userns` and `none` the startup line says that
  commands can read it.

What no mode does:

- **Hide the host's other files.** Commands read whatever their uid can read: world-readable files in the uid
  modes, everything the agent's user can read (credentials included) in `userns` and `none`. That covers a
  world-readable checkout of this directory: `make_tasks.py` contains the reference solutions of its tasks, and
  they are public anyway.
- **Give commands a `/tmp` of their own.** `$TMPDIR` and `$HOME` are inside the episode's directory, and the umask
  keeps what a command creates to its user, so in the uid modes another episode cannot read a scratch file left in
  `/tmp`. The directory itself is shared: two episodes that pick one name collide, and an episode can leave a
  readable file for a later one on purpose.
- **Protect what the run itself writes.** Logs, rollout dumps and checkpoints of samples hold tasks and other
  episodes' conversations, and are as readable as the run leaves them.
- **Isolate the run's own services in the modes with network** (`uid`, `none`): commands can reach the session
  server and the engines on the host.
- **Bound total disk or memory.** The limits are per file and per process; only the uid modes bound the number of
  processes (128).
- **Protect the grader from the code it grades.** The hidden tests import the submitted module into the test
  process, so code written to tamper with `unittest` or to read the test file can forge a pass. Honest mistakes
  (a module that exits, hangs, prints a result line or skips) score 0.

The uid modes need the Python interpreter and `CODING_SANDBOX_WORK_ROOT` to be reachable by other users (not
under a private home directory), take uids from `CODING_SANDBOX_UID_BASE` (4096 of them; one that already has
processes is skipped) and keep their locks in `<tmp>/coding-sandbox-uids`. An agent process that is killed
outright leaves its episode directory behind in `coding-sandboxes-<agent uid>/` under the work root.

## Run

```bash
cd examples/experimental/local_sandbox_coding
python make_tasks.py --out /root/datasets/coding_tasks.jsonl   # --kinds fix for the easier half
```

There is no launcher: take the model, backend and hardware flags from a recipe that runs on your machine, put this
directory on the job's `PYTHONPATH` (`--extra-python-paths` of a `command_utils` launcher), and replace the
recipe's dataset and reward flags (`--prompt-data`, `--input-key`, `--label-key`, `--apply-chat-template`,
`--rm-type`) with:

```bash
--prompt-data /root/datasets/coding_tasks.jsonl --input-key messages
--custom-generate-function-path coding_generate.generate
--custom-agent-function-path coding_agent.run_agent
--custom-rm-path coding_generate.reward_func
--dynamic-sampling-filter-path miles.rollout.filter_hub.common_filters.apply_aborted_filter
--use-session-server v1 --tito-model <family of the model>
--max-seq-len 16384 --rollout-max-response-len 512
```

plus the tool-call setup of the model. For Qwen3.5: `--tito-model qwen35 --sglang-tool-call-parser qwen3_coder
--sglang-reasoning-parser qwen3 --apply-chat-template-kwargs '{"enable_thinking": false}'`.

`--max-seq-len` is what stops an episode before its sample would be truncated; the trainer has to fit a row of
that length. Commands run on the host of the rollout process, `CODING_SANDBOX_MAX_PARALLEL_COMMANDS` at a time
(default: its CPU count). The knobs are listed at the top of `local_sandbox.py` and `coding_agent.py`.

Expect, in the rollout log, one startup line such as

```text
coding sandbox isolation: uid+netns (commands run as an unprivileged uid of the episode's own, without network)
```

and per sample `metadata` with `reward`, `solved`, `tests_passed` / `tests_total`, `exit_status` (`submitted`,
`no_tool_call`, `reply_cut`, `max_turns`, `context_limit`, `session_refused`, `episode_timeout`), `turns`,
`tool_calls`, `malformed_tool_calls`, `cut_replies` and `cut_tool_calls` (calls in cut replies, not run).

## Measured

With an earlier version of this code (same tools, tasks and reward; before the port to this directory), Qwen3.5-0.8B
on 16 TPU chips, `fix` tasks, 64 episodes x 4 rollouts, isolation `uid+netns`: 174 of 256 episodes solved, mean
reward 0.65-0.77 per rollout, 4 finite GRPO steps. The code in this directory has been run only by its CPU tests,
not on an accelerator.

## Tests

```bash
pytest tests/fast/examples/experimental/local_sandbox_coding -q
```

No GPU and no network beyond the tokenizer of `Qwen/Qwen3-0.6B`. The sandbox tests run once per isolation mode the
host supports and skip the others with the reason; run them as root to cover the uid modes.
