#!/usr/bin/env bash
# TPU CI pod entrypoint (render_jobset.py): run one scripts/tpu launcher's recipe on the pod's v7x 2x2x1 host.
# Env: MILES_SHA, LAUNCHER (run_<LAUNCHER>_torchtitan.py), MODEL_NAME (the launcher's --model-name, may be empty),
# TRUE_ON_POLICY, FP8, EP, OPD, ENABLE_METRIC_GATE, FULLY_ASYNC and EVAL_CHECK (true or false), RECIPE,
# COMPILE_CACHE_ROOT (set with the cache mounted). Exits with train's code, or 1 if sglang or opd-teacher dies first.
set -uo pipefail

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
echo "== miles $(git rev-parse HEAD) launcher=${LAUNCHER} model=${MODEL_NAME:-default} true_on_policy=${TRUE_ON_POLICY} fp8=${FP8} ep=${EP} opd=${OPD:-false} metric_gate=${ENABLE_METRIC_GATE:-false} fully_async=${FULLY_ASYNC:-false} eval_check=${EVAL_CHECK:-false} recipe=${RECIPE} =="

# the launchers import `scripts.tpu`, which only the repo root on the path provides
export PYTHONPATH="/root/miles${PYTHONPATH:+:$PYTHONPATH}"
script="scripts/tpu/run_${LAUNCHER}_torchtitan.py"
args=(--recipe "$RECIPE" --model-dir /data/models --data-dir /data/datasets)
if [ -n "${MODEL_NAME:-}" ]; then
  args+=(--model-name "$MODEL_NAME")
fi
extra_args=""
if [ "${EVAL_CHECK:-false}" != true ]; then
  extra_args="--rollout-max-response-len 1024"
fi
if [ "$TRUE_ON_POLICY" = true ]; then
  # --ci-test fails the rollout whose trainer log-probs differ from the engine's (log_utils.py); bitwise equality does
  # not need long responses, and short ones keep the one-core engine's rollouts brief. Equal log-probs after an update
  # already prove the synced weights, and sglang's weight checker counts Qwen3.5's int64 rotary_emb.axis_map buffer
  args+=(--true-on-policy)
  extra_args="--ci-test --ci-disable-weight-update-checker --no-enable-sample-ownership-checker ${extra_args}"
fi
if [ "$FP8" = true ]; then
  # every command takes both flags: the launcher refuses --train-fp8 without --rollout-fp8
  args+=(--rollout-fp8 --train-fp8)
fi
if [ "$EP" = true ]; then
  # TPU trainer EP is 1 or every trainer rank: the host's four trainer devices
  extra_args="${extra_args} --expert-model-parallel-size 4"
fi
if [ "${OPD:-false}" = true ]; then
  args+=(--opd)
fi
if [ "${FULLY_ASYNC:-false}" = true ]; then
  args+=(--fully-async)
  extra_args="${extra_args} --max-weight-staleness 4 --use-tis"
fi
need_ci_flags=false
if [ "${ENABLE_METRIC_GATE:-false}" = true ]; then
  rm -rf /tmp/tpu-ci-metrics && mkdir -p /tmp/tpu-ci-metrics
  export MILES_CI_GATE_RECORD_DIR=/tmp/tpu-ci-metrics
  if [ "$TRUE_ON_POLICY" != true ]; then
    need_ci_flags=true
  fi
fi
if [ "${EVAL_CHECK:-false}" = true ]; then
  if [ "$TRUE_ON_POLICY" != true ]; then
    need_ci_flags=true
  fi
  # Leave --ci-metric-checker-expect-num unset: step-0 AIME baseline is ~0.20-0.23, so dispose() asserts any() passes.
  extra_args="${extra_args} --ci-metric-checker-key eval/aime --ci-metric-checker-threshold 0.28"
fi
if [ "$need_ci_flags" = true ]; then
  extra_args="--ci-test --ci-disable-kl-checker --no-enable-sample-ownership-checker ${extra_args}"
fi
extra_args="${extra_args# }"
# ScriptArgs.extra_args is a single string, so pass all extra flags together once
if [ -n "$extra_args" ]; then
  args+=(--extra-args "$extra_args")
fi
if [ -n "${COMPILE_CACHE_ROOT:-}" ]; then
  # one directory per torch and torch_tpu build: a patched torch_tpu rebuild keeps the wheel's version, not its RECORD
  build=$(python3 -c 'import hashlib, importlib.metadata as m
key = m.version("torch") + m.distribution("torch_tpu").read_text("RECORD")
print(hashlib.sha256(key.encode()).hexdigest()[:16])') \
    || { echo "FAIL: cannot read torch's version or torch_tpu's RECORD"; exit 1; }
  args+=(--compile-cache-dir "${COMPILE_CACHE_ROOT}/torch_tpu-${build}")
  echo "compile cache: ${COMPILE_CACHE_ROOT}/torch_tpu-${build}"
fi

# the engine serves the checkpoint, so it must be on disk before sglang starts
python3 "$script" prepare "${args[@]}" || { echo "FAIL: ${script} prepare"; exit 1; }

# the engine refuses weight updates without an admin key; engine and trainer read this one
SGLANG_ADMIN_API_KEY=$(python3 -c 'import secrets; print(secrets.token_hex(16))') || exit 1
export SGLANG_ADMIN_API_KEY

python3 "$script" sglang "${args[@]}" > >(sed -u 's/^/[sglang] /') 2>&1 &
engine=$!
teacher=""
if [ "${OPD:-false}" = true ]; then
  python3 "$script" opd-teacher "${args[@]}" > >(sed -u 's/^/[opd-teacher] /') 2>&1 &
  teacher=$!
fi
# train hosts the shared-slice TCPStore (slice_rank == 0) and both sides wait on the join barrier, so start train now
python3 "$script" train "${args[@]}" &
trainer=$!

while kill -0 "$trainer" 2>/dev/null; do
  if ! kill -0 "$engine" 2>/dev/null; then
    wait "$engine"
    echo "FAIL: sglang exited (rc=$?) before training finished"
    [ -n "$teacher" ] && kill -TERM "$teacher" 2>/dev/null || true
    kill -TERM "$trainer" 2>/dev/null || true
    exit 1
  fi
  if [ -n "$teacher" ] && ! kill -0 "$teacher" 2>/dev/null; then
    wait "$teacher"
    echo "FAIL: opd-teacher exited (rc=$?) before training finished"
    kill -TERM "$engine" "$trainer" 2>/dev/null || true
    exit 1
  fi
  sleep 10
done
wait "$trainer"
rc=$?
echo "== train exited rc=${rc} =="
# the pod's exit ends the servers; SIGTERM first so they can release the slice cleanly
kill -TERM "$engine" 2>/dev/null || true
[ -n "$teacher" ] && kill -TERM "$teacher" 2>/dev/null || true
if [ "$rc" -eq 0 ] && [ "${ENABLE_METRIC_GATE:-false}" = true ]; then
  python3 -m tests.ci.tpu_metrics "$RECIPE" /dev/termination-log || exit 1
fi
exit "$rc"
