---
title: "Small NCCL M2N example"
description: "Four-GPU smoke example for M2N weight refits, concurrent trainer PP stages, and residual broadcasts."
# Generated from examples/nccl_m2n/README.md by scripts/tools/sync_example_docs.py. Edit that README, not this file.
---
Run Qwen3-0.6B in BF16 on **four GPUs on one node**, including GB300.
Two trainer GPUs (TP1/PP2) send weights to two rollout GPUs (one TP2 engine).
This exercises PP ownership, concurrent refits, dense resharding, residual
broadcasts, and generation with CUDA graphs enabled. Use the unit tests for
MoE and FP8 layout coverage.

## Weight refit flow

The implementation sends M2N-routed weights first, then broadcasts the remaining
weights. PP stages within an M2N transfer wave can overlap.

```mermaid
flowchart TD
    subgraph Setup["Setup — once per connection"]
        A["Inspect trainer and rollout layouts<br/>TP / CP / PP / EP and rollout replicas"]
        B["Build routing manifest<br/>Select M2N weights and broadcast remainder"]
        C["Initialize one M2N communicator per trainer PP stage<br/>and separate broadcast groups"]
        A --> B --> C
    end

    C --> D["Pause SGLang generation<br/>begin_weight_update"]
    D --> E["Read latest trainer weight tensors"]
    E --> F["Select next PP-stage wave<br/>bounded by m2n_pp_concurrency"]
    F --> G["One /plugin_weight_update per rollout engine<br/>nccl_m2n receives the selected PP groups"]

    subgraph Wave["Concurrent M2N wave — two stages shown"]
        H["Trainer PP stage i<br/>local weight shards"]
        I["Trainer PP stage j<br/>local weight shards"]
        J["SGLang CUDA stream i<br/>reshard into rollout layout<br/>write stage i layers"]
        K["SGLang CUDA stream j<br/>reshard into rollout layout<br/>write stage j layers"]
        H -->|"M2N communicator i"| J
        I -->|"M2N communicator j"| K
    end

    G --> H
    G --> I
    J --> L["Wait for all transfers and copies in this wave"]
    K --> L
    L --> M{"More PP stages?"}
    M -->|Yes| F

    M -->|No| N["Export remaining weights<br/>gather shards and convert to HF format<br/>exclude weights already routed through M2N"]
    N --> O["NCCL broadcast remaining weights<br/>SGLang loads them into the model"]
    O --> P["end_weight_update<br/>run post-load and quantization processing<br/>M2N FP8 buffers remain in place"]
    P --> Q["Publish weight version<br/>resume generation"]
```

For Qwen3-0.6B, the M2N path carries dense MLP gate/up/down weights; attention,
embeddings, output head, and normalization weights use broadcast. Supported FP8
expert transfers additionally carry quantized weights and their scales.

## Prepare

Use matching Miles and SGLang builds on the trainer and rollout workers.
SGLang must register the `nccl_m2n` handler for `/plugin_weight_update`.
The [CUDA 13 Dockerfile](https://github.com/radixark/miles/blob/main/docker/Dockerfile), Rubin and archived CUDA 12
recipes share the [NCCL extension pin](https://github.com/radixark/miles/blob/main/docker/nccl-extensions.txt).
For images pinned to older SGLang revisions, select a revision with the
handler when building. In a custom environment, run the following from the
Miles checkout on both sides, using `cu12` for CUDA 12.

```bash
python -m pip install -c docker/nccl-extensions.txt "nccl-extensions[cu13]"
```

The M2N mode sets `NCCL_CUMEM_ENABLE=1` before launching workers. Set it
before starting any externally managed engines as well.

```bash
export MEGATRON_PATH=/root/Megatron-LM
export MODEL_DIR=/root/models
export HF_CHECKPOINT="$MODEL_DIR/Qwen3-0.6B"
export TRAIN_CHECKPOINT="$MODEL_DIR/Qwen3-0.6B_torch_dist"
export DATA_DIR=/root/datasets
export PYTHONPATH="$PWD:$MEGATRON_PATH${PYTHONPATH:+:$PYTHONPATH}"

hf download Qwen/Qwen3-0.6B --local-dir "$HF_CHECKPOINT"
hf download --repo-type dataset zhuzilin/dapo-math-17k \
  --local-dir "$DATA_DIR/dapo-math-17k"
MODEL_ARGS_TEXT="$(python3 miles/utils/external_utils/model_args_utils.py qwen3-0.6B)"
read -r -a MODEL_ARGS <<< "$MODEL_ARGS_TEXT"
torchrun --standalone --nproc-per-node 2 tools/convert_hf_to_torch_dist.py \
  "${MODEL_ARGS[@]}" --hf-checkpoint "$HF_CHECKPOINT" \
  --save "$TRAIN_CHECKPOINT" --pipeline-model-parallel-size 2
```

Skip checkpoint download/conversion or dataset download when the corresponding
files already exist. Use a fresh output directory for conversion. Do not run
conversion alongside training on these GPUs.

## Run

Use an existing Ray head with four free GPUs or start one in the allocated
container. Set `MILES_SCRIPT_EXTERNAL_RAY=1` to leave that cluster running
undisturbed. Without it the standard launcher stops and starts Ray locally.

```bash
# Skip this command if Ray is already running.
ray start --head --num-gpus 4 --disable-usage-stats --dashboard-host 127.0.0.1
export MILES_SCRIPT_EXTERNAL_RAY=1
python scripts/run_qwen3_0_6b_nccl_m2n.py \
  --model-dir "$MODEL_DIR" --data-dir "$DATA_DIR" --megatron-path "$MEGATRON_PATH"
```

The launcher checks the initial weights against the HF-loaded rollout model
(`--check-weight-update-equal`) and runs two rollout, training and refit
iterations. Check that both PP groups transfer and that
`train/train_rollout_logprob_abs_diff` stays near the broadcast baseline.
The initial equality check cannot detect stale CUDA graph pointers on later refits.

Use `--prompt-data` to supply a different JSONL file with `prompt` and `label`
fields, `RAY_ADDRESS` for a different dashboard, and `--extra-args` for
additional training arguments. To compare sequential refits with broadcast
using the default checkpoint and dataset directories, run

```bash
python scripts/run_qwen3_0_6b_nccl_m2n.py --m2n-pp-concurrency 1
python scripts/run_qwen3_0_6b_nccl_m2n.py --update-weight-transfer-mode broadcast
```

## Existing DeepSeek V4 launcher

`scripts/run_deepseek_v4.py` now exposes both options directly. Broadcast remains
the default for BF16 and FP8. M2N requires disaggregated rollout. This example
uses a prepared Flash checkpoint on sixteen four-GPU GB300 nodes, with eight
nodes each for training and rollout.

```bash
python scripts/run_deepseek_v4.py train \
  --model-name DeepSeek-V4-Flash-FP8 --hardware GB300 \
  --num-nodes 16 --num-gpus-per-node 4 --rollout-num-nodes 8 \
  --update-weight-transfer-mode nccl-m2n --m2n-pp-concurrency 2
```

Existing model/data path options and `--extra-args` still apply. The concurrency
option controls how many trainer PP stages transfer at once.

## M2N unit tests

Run the M2N unit tests from Miles and SGLang.

```bash
# From Miles:
pytest -q tests/fast/backends/megatron_utils/test_nccl_m2n_manifest.py \
  tests/fast/utils/test_arguments.py -k nccl_m2n

# From the matching SGLang checkout:
pytest -q test/registered/unit/rl/test_nccl_m2n_receiver.py \
  test/registered/unit/managers/test_scheduler_weight_version_tracking.py
```
