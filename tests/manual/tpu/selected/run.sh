#!/usr/bin/env bash
set -euo pipefail
script_dir=$(dirname "$0")
repo_root=$(cd "$script_dir/../../../.." && pwd)
export PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}"
export MILES_ACCELERATOR=tpu SGLANG_PLATFORM=tpu
export LIBTPU_INIT_ARGS="${LIBTPU_INIT_ARGS:---xla_tpu_use_associative_scan_emitter=false}"
export TORCHINDUCTOR_FORCE_DISABLE_CACHES=1
export TORCH_TPU_JOB_DEVICE_IDS="${TORCH_TPU_JOB_DEVICE_IDS:-0}"
export SGLANG_TPU_ENABLE_TRUE_ON_POLICY=1 SGLANG_TPU_USE_SEQ_ALONG_LANE_KV=1
for model in "$@"; do
    case "$model" in
        DeepSeek-V3.1|DeepSeek-R1-0528) test=ds ;;
        DeepSeek-V4-Flash|GLM-5.3-Flash) test=hybrid ;;
        gemma-4-31B-it|gemma-4-26B-A4B-it) test=gem ;;
        Qwen3.5-35B-A3B|Qwen3.5-122B-A10B|Qwen3.5-397B-A17B) test=q35 ;;
        Qwen4-35B-A3B) test=qw ;;
        Kimi-K3) test=kimi ;;
        *) echo "Unknown case $model" >&2; exit 1 ;;
    esac
    python3 -u "$script_dir/$test.py" "$model"
done
