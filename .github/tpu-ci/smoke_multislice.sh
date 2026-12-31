#!/usr/bin/env bash
# Multi-slice TPU CI pod entrypoint (render_jobset.py): run one role (trainer or rollout) of
# scripts/tpu/run_multislice_tpu_sync.py on its own v7x 2x2x1 host.
# Env: MILES_SHA, ROLE (trainer|rollout), MODEL_NAME, WEIGHT_TRANSFER_PROTOCOL (tpu-sync|tpu-delta),
# RECIPE, ENABLE_METRIC_GATE (true|false), FULLY_ASYNC (true|false), SGLANG_ADMIN_API_KEY, POD_IP, JOBSET_NAME,
# optional TRAINER_HOSTS (default 1), ROLLOUT_HOSTS_DNS (comma-separated rollout FQDNs), COMPILE_CACHE_ROOT.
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
if [ -n "${TWS_REF:-}" ]; then
  tws_dir=/tmp/tpu-weight-sync
  rm -rf "$tws_dir"
  git init -q "$tws_dir"
  git -C "$tws_dir" remote add origin https://github.com/radixark/tpu-weight-sync.git
  if ! git -C "$tws_dir" fetch -q --depth 1 origin "$TWS_REF" || ! git -C "$tws_dir" checkout -q FETCH_HEAD; then
    echo "FAIL: cannot check out tpu-weight-sync ${TWS_REF}"
    exit 1
  fi
  pip install -q --no-build-isolation --no-deps -e "$tws_dir" || { echo "FAIL: pip install tpu-weight-sync@${TWS_REF}"; exit 1; }
  echo "== overridden tpu-weight-sync $(git -C "$tws_dir" rev-parse HEAD) =="
fi
echo "== miles $(git rev-parse HEAD) role=${ROLE} model=${MODEL_NAME} protocol=${WEIGHT_TRANSFER_PROTOCOL} metric_gate=${ENABLE_METRIC_GATE:-false} fully_async=${FULLY_ASYNC:-false} trainer_hosts=${TRAINER_HOSTS:-1} recipe=${RECIPE} =="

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
  # Put sglang in its own process group so SIGTERM reaches bash/sglang.launch_server under run_shell_command.
  setsid python3 "$script" sglang "${common_args[@]}" --recipe "$RECIPE" &
  sglang_pid=$!
  trap 'kill -TERM -- "-$sglang_pid" 2>/dev/null || kill -TERM "$sglang_pid" 2>/dev/null || true' TERM INT
  while true; do
    wait "$sglang_pid"
    rc=$?
    kill -0 "$sglang_pid" 2>/dev/null || break
  done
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

resolve_host_ip() {
  local host=$1
  local ip=""
  for _ in $(seq 1 120); do
    if ip=$(python3 -c 'import socket, sys; print(socket.gethostbyname(sys.argv[1]))' "$host" 2>/dev/null); then
      echo "$ip"
      return 0
    fi
    echo "waiting for DNS ${host} ..." >&2
    sleep 5
  done
  echo "FAIL: timed out resolving DNS ${host}" >&2
  return 1
}

tcp_port_open() {
  python3 -c 'import socket, sys; socket.create_connection((sys.argv[1], int(sys.argv[2])), timeout=2).close()' \
    "$1" "$2" 2>/dev/null
}

if [ "${TRAINER_HOSTS:-1}" -gt 1 ]; then
  rank="${TPU_WORKER_ID:-${JOB_COMPLETION_INDEX:-}}"
  if [ -z "$rank" ]; then
    echo "FAIL: neither TPU_WORKER_ID nor JOB_COMPLETION_INDEX is set for multi-node trainer"
    exit 1
  fi
  IFS=',' read -r -a trainer_hosts_arr <<< "${TPU_WORKER_HOSTNAMES:-}"
  if [ "${#trainer_hosts_arr[@]}" -ne "$TRAINER_HOSTS" ]; then
    echo "FAIL: expected ${TRAINER_HOSTS} entries in TPU_WORKER_HOSTNAMES, got '${TPU_WORKER_HOSTNAMES:-}'"
    exit 1
  fi
  resolved_trainer_ips=()
  for host in "${trainer_hosts_arr[@]}"; do
    ip=$(resolve_host_ip "$host") || exit 1
    resolved_trainer_ips+=("$ip")
  done
  trainer_ips=$(IFS=,; echo "${resolved_trainer_ips[*]}")
  head_ip="${resolved_trainer_ips[0]}"
  echo "== multinode trainer rank=${rank} trainer_ips=${trainer_ips} head_ip=${head_ip} =="

  if [ "$rank" -ne 0 ]; then
    worker_pid=""
    trap 'ray stop --grace-period 20 || true; [ -n "$worker_pid" ] && kill -TERM "$worker_pid" 2>/dev/null || true; [ -n "$worker_pid" ] && wait "$worker_pid" 2>/dev/null || true; exit 0' TERM INT
    head_ready=0
    for _ in $(seq 1 180); do
      if tcp_port_open "$head_ip" 6379; then
        head_ready=1
        break
      fi
      echo "waiting for Ray head ${head_ip}:6379 ..."
      sleep 5
    done
    if [ "$head_ready" -ne 1 ]; then
      echo "FAIL: timed out waiting for Ray head ${head_ip}:6379"
      exit 1
    fi
    python3 "$script" worker --trainer-hosts "$trainer_ips" --worker-ip "$POD_IP" &
    worker_pid=$!
    while true; do
      if ! kill -0 "$worker_pid" 2>/dev/null; then
        wait "$worker_pid"
        wrc=$?
        echo "== trainer worker rank=${rank} exited rc=${wrc} =="
        if [ "$wrc" -eq 0 ] || [ "$wrc" -eq 143 ]; then
          exit 0
        fi
        # When head finishes cleanly and stops Ray GCS, raylet exits non-zero; treat closed head GCS as clean teardown.
        sleep 5
        if ! tcp_port_open "$head_ip" 6379; then
          echo "== Ray head ${head_ip}:6379 closed after worker exit; treating as clean teardown =="
          exit 0
        fi
        exit "$wrc"
      fi
      if ! tcp_port_open "$head_ip" 6379; then
        sleep 5
        if ! tcp_port_open "$head_ip" 6379; then
          echo "== Ray head ${head_ip}:6379 closed; stopping worker rank=${rank} =="
          ray stop --grace-period 30 || true
          kill -TERM "$worker_pid" 2>/dev/null || true
          wait "$worker_pid" 2>/dev/null || true
          exit 0
        fi
      fi
      sleep 10
    done
  fi
fi

if [ -n "${ROLLOUT_HOSTS_DNS:-}" ]; then
  IFS=',' read -r -a rollout_hosts_arr <<< "$ROLLOUT_HOSTS_DNS"
else
  rollout_hosts_arr=("${JOBSET_NAME}-rollout-0-0.${JOBSET_NAME}.tpu-ci.svc.cluster.local")
fi
resolved_rollout_ips=()
for host in "${rollout_hosts_arr[@]}"; do
  ip=$(resolve_host_ip "$host") || exit 1
  resolved_rollout_ips+=("$ip")
done
rollout_ips=$(IFS=,; echo "${resolved_rollout_ips[*]}")
echo "== resolved rollout_ips=${rollout_ips} pod_ip=${POD_IP} =="

# Match the GPU TorchTitan and single-host ICI Qwen3-4B recipe (prompt len 1024 and thinking-off are launcher defaults).
extra_args="--ci-test --ci-disable-kl-checker --no-enable-sample-ownership-checker --rollout-max-response-len 1024"
train_args=(
  "${common_args[@]}"
  --recipe "$RECIPE"
  --weight-transfer-protocol "$WEIGHT_TRANSFER_PROTOCOL"
  --rollout-hosts "$rollout_ips"
)
if [ "${FULLY_ASYNC:-false}" = true ]; then
  train_args+=(--fully-async)
  extra_args="${extra_args} --max-weight-staleness 4 --use-tis"
fi
if [ "${ENABLE_METRIC_GATE:-false}" = true ]; then
  rm -rf /tmp/tpu-ci-metrics && mkdir -p /tmp/tpu-ci-metrics
  export MILES_CI_GATE_RECORD_DIR=/tmp/tpu-ci-metrics
fi

if [ "${TRAINER_HOSTS:-1}" -le 1 ]; then
  python3 "$script" train "${train_args[@]}" --head-ip "$POD_IP" --extra-args "$extra_args"
  rc=$?
  echo "== trainer exited rc=${rc} =="
  if [ "$rc" -eq 0 ] && [ "${ENABLE_METRIC_GATE:-false}" = true ]; then
    python3 -m tests.ci.tpu_metrics "$RECIPE" /dev/termination-log || exit 1
  fi
  exit "$rc"
fi

python3 "$script" train "${train_args[@]}" --trainer-hosts "$trainer_ips" --extra-args "$extra_args"
rc=$?
echo "== trainer head exited rc=${rc} =="
ray stop --grace-period 60 || true
exit "$rc"
