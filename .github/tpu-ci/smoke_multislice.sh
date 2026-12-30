#!/usr/bin/env bash
# Multi-slice TPU CI pod entrypoint (render_jobset.py): run one role (trainer or rollout) of
# scripts/tpu/run_multislice_tpu_sync.py on its own v7x 2x2x1 host.
# Env: MILES_SHA, ROLE (trainer|rollout), MODEL_NAME, WEIGHT_TRANSFER_PROTOCOL (tpu-sync|tpu-delta),
# RECIPE, ENABLE_METRIC_GATE (true|false), FULLY_ASYNC (true|false), SGLANG_ADMIN_API_KEY, POD_IP, JOBSET_NAME,
# optional COMPILE_CACHE_ROOT.
set -uo pipefail

# GKE treats a JobSet with two TPU ReplicatedJobs as one Multislice workload and injects MEGASCALE_*
# coordination env spanning both slices; clear it so each slice initializes as an independent PjRt client.
for v in $(compgen -e | grep '^MEGASCALE'); do unset "$v"; done

# core files of crashed TPU processes run to tens of GB
ulimit -c 0
export PYTHONUNBUFFERED=1
# keep caches off the container's root overlay: filling it gets the pod evicted
export HF_HOME=/data/hf XDG_CACHE_HOME=/tmp/cache

cd /root/miles || exit 1
if ! git fetch -q --depth 1 origin "$MILES_SHA" || ! git checkout -q FETCH_HEAD; then
  echo "FAIL: cannot check out miles ${MILES_SHA}"
  exit 1
fi
# the image installed miles' dependencies; only the source changes here
pip install -q --no-deps -e . || { echo "FAIL: pip install miles"; exit 1; }
echo "== miles $(git rev-parse HEAD) role=${ROLE} model=${MODEL_NAME} protocol=${WEIGHT_TRANSFER_PROTOCOL} metric_gate=${ENABLE_METRIC_GATE:-false} fully_async=${FULLY_ASYNC:-false} recipe=${RECIPE} =="

export PYTHONPATH="/root/miles${PYTHONPATH:+:$PYTHONPATH}"
script="scripts/tpu/run_multislice_tpu_sync.py"
common_args=(--model-name "$MODEL_NAME" --model-dir /data/models --data-dir /data/datasets)
if [ -n "${COMPILE_CACHE_ROOT:-}" ]; then
  # one directory per torch and torch_tpu build: a patched torch_tpu rebuild keeps the wheel's version, not its RECORD
  build=$(python3 -c 'import hashlib, importlib.metadata as m
key = m.version("torch") + m.distribution("torch_tpu").read_text("RECORD")
print(hashlib.sha256(key.encode()).hexdigest()[:16])') \
    || { echo "FAIL: cannot read torch's version or torch_tpu's RECORD"; exit 1; }
  common_args+=(--compile-cache-dir "${COMPILE_CACHE_ROOT}/torch_tpu-${build}")
  echo "compile cache: ${COMPILE_CACHE_ROOT}/torch_tpu-${build}"
fi

python3 "$script" prepare --model-name "$MODEL_NAME" --model-dir /data/models --data-dir /data/datasets \
  || { echo "FAIL: ${script} prepare"; exit 1; }

if [ "$ROLE" = rollout ]; then
  python3 "$script" sglang "${common_args[@]}" --recipe "$RECIPE"
  rc=$?
  # JobSet successPolicy terminates the rollout pod once the trainer exits cleanly.
  if [ "$rc" -eq 143 ]; then
    echo "== rollout terminated cleanly (SIGTERM) =="
    exit 0
  fi
  exit "$rc"
fi

if [ "$ROLE" != trainer ]; then
  echo "FAIL: unknown ROLE=${ROLE}"
  exit 1
fi

rollout_host="${JOBSET_NAME}-rollout-0-0.${JOBSET_NAME}.tpu-ci.svc.cluster.local"
rollout_ip=""
for _ in $(seq 1 120); do
  if rollout_ip=$(python3 -c 'import socket, sys; print(socket.gethostbyname(sys.argv[1]))' "$rollout_host" 2>/dev/null); then
    break
  fi
  echo "waiting for DNS ${rollout_host} ..."
  sleep 5
done
if [ -z "$rollout_ip" ]; then
  echo "FAIL: timed out resolving rollout pod DNS ${rollout_host}"
  exit 1
fi
echo "== resolved rollout_ip=${rollout_ip} trainer_ip=${POD_IP} =="

# Match the GPU TorchTitan and single-host ICI Qwen3-4B recipe.
extra_args="--ci-test --ci-disable-kl-checker --no-enable-sample-ownership-checker --rollout-max-response-len 1024 --rollout-max-prompt-len 7168 --apply-chat-template-kwargs '{\"enable_thinking\":false}'"
train_args=(
  "${common_args[@]}"
  --recipe "$RECIPE"
  --weight-transfer-protocol "$WEIGHT_TRANSFER_PROTOCOL"
  --head-ip "$POD_IP"
  --rollout-hosts "$rollout_ip"
)
if [ "${FULLY_ASYNC:-false}" = true ]; then
  train_args+=(--fully-async)
  extra_args="${extra_args} --max-weight-staleness 4 --use-tis"
fi
if [ "${ENABLE_METRIC_GATE:-false}" = true ]; then
  rm -rf /tmp/tpu-ci-metrics && mkdir -p /tmp/tpu-ci-metrics
  export MILES_CI_GATE_RECORD_DIR=/tmp/tpu-ci-metrics
fi

python3 "$script" train "${train_args[@]}" --extra-args "$extra_args"
rc=$?
echo "== trainer exited rc=${rc} =="
if [ "$rc" -eq 0 ] && [ "${ENABLE_METRIC_GATE:-false}" = true ]; then
  python3 -m tests.ci.tpu_metrics "$RECIPE" /dev/termination-log || exit 1
fi
exit "$rc"
