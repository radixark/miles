#!/usr/bin/env bash
# Runners that pin overlapping CUDA_VISIBLE_DEVICES on one host (e.g. one runner set per repository)
# take one flock per device under GPU_LEASE_DIR and hold it until Runner.Worker exits, so their
# jobs never run on the same GPU at once.
set -euo pipefail
: "${GPU_LEASE_DIR:?}"
IFS=, read -ra gpus <<<"${CUDA_VISIBLE_DEVICES:?runner must pin CUDA_VISIBLE_DEVICES}"
# Ascending order keeps runners with overlapping device sets from deadlocking.
mapfile -t gpus < <(printf '%s\n' "${gpus[@]}" | sort -n)

worker=$PPID
until [ "$(cat "/proc/$worker/comm")" = Runner.Worker ]; do
  worker=$(awk '/^PPid:/ {print $2}' "/proc/$worker/status")
  [ "$worker" -gt 1 ] || { echo "GPU job lock must run beneath Runner.Worker" >&2; exit 1; }
done
# The start time tells the worker apart from a later process that reuses its pid; an exited worker
# counts as gone before it is reaped.
started=$(cut -d' ' -f22 "/proc/$worker/stat")
worker_alive() { awk -v started="$started" '$3 != "Z" && $22 == started {alive = 1} END {exit !alive}' "/proc/$worker/stat" 2>/dev/null; }

hold() {
  for gpu in "${gpus[@]}"; do
    exec {lock}>>"$GPU_LEASE_DIR/gpu-$gpu.lock"
    until flock -n "$lock"; do
      worker_alive || exit 0
      sleep 1
    done
  done
  echo acquired
  exec >/dev/null
  while worker_alive; do sleep 1; done
}

echo "Waiting for GPUs $CUDA_VISIBLE_DEVICES"
# `exec` drops the step's stdio for good: a redirect on the call would keep a saved copy open.
read -r _ < <(exec </dev/null 2>/dev/null; hold)
echo "GPUs $CUDA_VISIBLE_DEVICES acquired; held until Runner.Worker exits"
