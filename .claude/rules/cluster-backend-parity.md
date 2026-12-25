---
paths:
  - "scripts/**/*.py"
  - "tests/e2e/**/*.py"
  - "miles/utils/external_utils/command_utils/**/*.py"
  - "tools/lint_backend_parity.py"
---

# Cluster Backend Parity

One launcher or e2e test runs unchanged on Ray and on Kubernetes. The backend
comes from the environment (`MILES_SCRIPT_CLUSTER_BACKEND`, read by
`ScriptArgs.from_env` and `default_config()`), and it decides where each call
runs. So whatever a script wants that place to see goes through the arguments
of the backend call. The script's own process state (its `os.environ`, cwd,
`/tmp`, GPUs, `localhost`) is for what the script itself reads: on Kubernetes
no other process sees it.

## Where each call runs

| Call | Ray | Kubernetes |
|---|---|---|
| `exec_command_cpu`, `hf_download_dataset` | the driver's shell | the driver's shell, in a pod without GPUs |
| `exec_command_gpu`, `exec_command_gpu_once`, `fp8_cast_bf16`, `convert_checkpoint` | the driver's shell, with every GPU of the node | a new Job pod with the call's `num_gpus_per_node` GPUs |
| `exec_command_multi_node`, `convert_checkpoint(multinode=True)` | a Ray task on each live node of a running cluster, `CUDA_VISIBLE_DEVICES` unset | an indexed Job of `num_nodes` pods |
| `execute_train` | `ray start` and `ray job submit` | a Helm release |

`execute_train` takes some inputs that only one backend reads:
`before_ray_job_submit` and `megatron_path` (Kubernetes imports the chart's
`/root/Megatron-LM`) are Ray's; `extra_manifests` and `--hot-restart` are
Kubernetes'.

## What crosses, and how

| To hand over | Use | Works only on Ray |
|---|---|---|
| env to a command | `command_env_vars=` of the call; a `{{node_rank}}`-style placeholder goes in the command itself | `os.environ[...] = ...`, `.update`, `.setdefault`, `os.putenv` |
| env to the training job | `extra_env_vars=`, or `--extra-env-vars` | the same writes |
| an import path | `extra_python_paths=` of `execute_train`, or `--extra-python-paths` ahead of those: ahead of the repo and Megatron-LM in the training job, each looked up where it runs | `PYTHONPATH` in any env, a driver-side `Path.exists()` check |
| files | `--model-dir`, `--data-dir`, `--output-dir` and the repo, which every pod mounts | `/tmp`, a cwd-relative path, another `/root/...` |
| GPUs | `num_gpus_per_node=` of the call; on Ray the command may see more | `torch.cuda`, `nvidia-smi` or `--hardware auto` in the driver |
| nodes | `num_nodes=` | Ray's count of its live nodes |
| addresses | `{{master_addr}}`, `{{node_ip}}`, `backend.api_server_host(config)` | `localhost` for a process that runs elsewhere |
| the backend | `ScriptArgs.from_env(...)` in a test | `ScriptArgs(...)` or `ExecuteTrainConfig(...)` in a test, which keep the default, Ray |

- **A driver write reaches only the driver.** On Ray a GPU command is the
  driver's child and inherits it, so the script passes there and loses the
  variable silently on Kubernetes or on another node.
- **Name `--hardware` where a launch may run on Kubernetes.** `auto` detects
  from a GPU of the driver, and a Kubernetes driver has none.
- **A colocated engine on Kubernetes runs inside the trainer's pods.** A GPU
  belongs to one pod there, so the engines that share the trainer's GPUs are
  processes of the trainer pods, and a trainer pod may hold any part of a
  node. An engine either fits in one trainer pod or spans whole ones: when it
  is wider than a trainer pod, pass `--num-gpus-per-node` equal to the
  trainer's GPUs per pod (`--actor-num-gpus-per-node`). The launch refuses
  more than one trainer cell and train fault tolerance, since the engines
  restart with the trainer pods that host them. This is the default,
  `--kubernetes-colocate-mode same-pod`; do not write a launcher or test for
  the other mode, `pairing`, which is unmaintained.
- **A multi-node command on Ray needs a running cluster:** an external one
  (`MILES_SCRIPT_EXTERNAL_RAY=1`) or the one an earlier `execute_train`
  started.
- **Branch on `cluster_backend` only for what one backend lacks.** A test whose
  setup differs by backend (engines started beside the trainer on Ray,
  installed as manifests on Kubernetes) branches there; a test of a
  Kubernetes-only capability asserts the backend.

## Exemptions

The lint reads syntax: it sees a write to `os.environ`, not who reads the
variable or whether the code can run on Kubernetes, so it rejects every write.
The write is correct when the reader is the script's own process or a child
that process starts itself, and wrong when the reader is a GPU command, a
multi-node command or the training job. A correct one says who reads it, on
the statement:
`# backend-parity-exempt: <who reads it, or why Ray only>`.

| Reader | Why the write reaches it | Example |
|---|---|---|
| code the driver imports and runs: the Ray backend | same process | `MASTER_ADDR`, the head of a multi-node Ray launch |
| a child the driver starts: `ray start`, a command from `exec_command_cpu` | inherits the driver's env on both backends | `CUDA_VISIBLE_DEVICES` for `ray start` |
| nothing on Kubernetes: the code runs on Ray only | no Kubernetes run reaches the statement | a launcher for hardware without a Kubernetes path, the legacy API |

Before adding one, name the process that reads the variable. If it is not in
this table, the value needs a channel from "What crosses, and how" instead.
A reader in the table still takes a call argument where one exists: the Ray
backend probes NVLink only when neither env names `NCCL_NVLS_ENABLE`, so a
launcher puts it in `extra_env_vars`; a layer count or rotary base is a model
type of its own in `scripts/models/`, derived with `load_sibling_model_args`.

## Enforcement

`tools/lint_backend_parity.py` (pre-commit hook `backend-parity`) rejects, in
`scripts/` and `tests/e2e/`, writes to `os.environ`, `PYTHONPATH` in an env,
a multi-node call without `num_nodes`, and a launch config an e2e test builds
itself, unless the statement carries an exemption ("Exemptions" above). The
other rows of the table are not linted.

`tests/e2e/short/test_backend_parity.py` (Ray) and
`tests/e2e/short/test_backend_parity_k8s.py` (Kubernetes) run one body that
drives each channel above through the real backend and asserts it arrived,
then launches `scripts/run_qwen3_4b.py` from its CLI unchanged and asserts
that every trainer rank and every SGLang engine got the run's env and import
path. A change to `command_utils` that touches a channel reruns both.
