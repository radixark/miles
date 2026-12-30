#!/usr/bin/env bash
# Submit a rendered JobSet (render_jobset.py), wait for Kueue to admit it, stream its pod's log and exit with its
# verdict. Adapted from sgl-project/sglang-torchtpu .github/workflows/_tpu-test.yml.
#
# Usage: run_jobset.sh <jobset.json> <label> <run-budget-seconds>
# Env: WIF_PROVIDER and CI_SA (to re-mint the cluster token), plus the GitHub OIDC request variables.
set -euo pipefail

job_file=$1
label=$2
run_budget_s=$3
ns=tpu-ci
# a hosted runner's job dies at 6 hours; queueing comes out of the same budget
job_ceiling_s=21600

# The kubeconfig holds a one-hour token minted at job start and org policy forbids longer ones; a job that queues
# outlives it, so re-mint it from a fresh GitHub OIDC token (the exchange google-github-actions/auth does).
refresh_cluster_token() {
  local oidc sts sa_token user
  oidc="$(curl -sSf -H "Authorization: bearer ${ACTIONS_ID_TOKEN_REQUEST_TOKEN}" \
    "${ACTIONS_ID_TOKEN_REQUEST_URL}&audience=https://iam.googleapis.com/${WIF_PROVIDER}" \
    | python3 -c 'import json,sys; print(json.load(sys.stdin)["value"])')" || return 1
  sts="$(curl -sSf -X POST https://sts.googleapis.com/v1/token \
    -H 'Content-Type: application/json' \
    -d "{\"audience\":\"//iam.googleapis.com/${WIF_PROVIDER}\",
         \"grantType\":\"urn:ietf:params:oauth:grant-type:token-exchange\",
         \"requestedTokenType\":\"urn:ietf:params:oauth:token-type:access_token\",
         \"scope\":\"https://www.googleapis.com/auth/cloud-platform\",
         \"subjectTokenType\":\"urn:ietf:params:oauth:token-type:jwt\",
         \"subjectToken\":\"${oidc}\"}" \
    | python3 -c 'import json,sys; print(json.load(sys.stdin)["access_token"])')" || return 1
  # userinfo.email: without it GKE sees a numeric id and RBAC denies
  sa_token="$(curl -sSf -X POST \
    "https://iamcredentials.googleapis.com/v1/projects/-/serviceAccounts/${CI_SA}:generateAccessToken" \
    -H "Authorization: Bearer ${sts}" -H 'Content-Type: application/json' \
    -d '{"scope":["https://www.googleapis.com/auth/cloud-platform","https://www.googleapis.com/auth/userinfo.email"],"lifetime":"3600s"}' \
    | python3 -c 'import json,sys; print(json.load(sys.stdin)["accessToken"])')" || return 1
  user="$(kubectl config view --minify -o jsonpath='{.contexts[0].context.user}')"
  kubectl config set-credentials "$user" --token "$sa_token" >/dev/null
  echo "refreshed cluster credentials at $(date -u +%FT%TZ)"
}

# refresh every 40 minutes, or 45 s after a failed attempt
next_refresh=$(($(date +%s) + 2400))
maybe_refresh() {
  [ "$(date +%s)" -ge "$next_refresh" ] || return 0
  if refresh_cluster_token; then
    next_refresh=$(($(date +%s) + 2400))
  else
    echo "credential refresh failed; retrying in 45s"
    next_refresh=$(($(date +%s) + 45))
  fi
}

created_jobsets=()
patched_job_file=""
cleanup_jobsets() {
  local js
  for js in "${created_jobsets[@]}"; do
    kubectl -n "$ns" delete "$js" --ignore-not-found --wait=false || true
  done
  if [ -n "$patched_job_file" ]; then
    rm -f "$patched_job_file"
  fi
}
# a cancelled run's runner gets SIGTERM; exit through the EXIT trap so all JobSets go too
trap cleanup_jobsets EXIT
trap 'exit 143' TERM INT

# No Workload means Kueue is not managing the JobSet: it would run with no admission control. Fail closed.
wait_for_workload() {
  local js_name=$1
  local uid wl_sel
  uid="$(kubectl -n "$ns" get "$js_name" -o jsonpath='{.metadata.uid}')"
  wl_sel="kueue.x-k8s.io/job-uid=${uid}"
  for _ in $(seq 1 15); do
    [ -n "$(kubectl -n "$ns" get workloads -l "$wl_sel" -o name 2>/dev/null)" ] && return 0
    sleep 2
  done
  echo "❌ ${label}: no Kueue Workload for ${js_name##*/}; check the queue-name label and the LocalQueue"
  kubectl -n "$ns" get localqueues 2>/dev/null || true
  return 1
}

companion_name=""
companion_sel=""
primary_job_file="$job_file"
if [ -n "${COMPANION_JOBSET_FILE:-}" ]; then
  companion_name="$(kubectl -n "$ns" create -f "$COMPANION_JOBSET_FILE" -o name)"
  created_jobsets+=("$companion_name")
  echo "created companion ${companion_name}"
  wait_for_workload "$companion_name" || exit 1
  companion_short="${companion_name##*/}"
  companion_sel="jobset.sigs.k8s.io/jobset-name=${companion_short}"
  patched_job_file="${RUNNER_TEMP:-/tmp}/jobset-patched-$$.json"
  sed "s/__ROLLOUT_JOBSET_NAME__/${companion_short}/g" "$job_file" > "$patched_job_file"
  primary_job_file="$patched_job_file"
fi

name="$(kubectl -n "$ns" create -f "$primary_job_file" -o name)"
created_jobsets+=("$name")
echo "created ${name}"
short="${name##*/}"
sel="jobset.sigs.k8s.io/jobset-name=${short}"
wait_for_workload "$name" || exit 1

dump_and_fail_jobset() {
  local js_name=$1
  local js_sel=$2
  local tag=$3
  echo "❌ ${tag} FAILED"
  kubectl -n "$ns" get pods -l "$js_sel" -o wide || true
  kubectl -n "$ns" logs -l "$js_sel" --all-containers --tail=150 2>/dev/null || true
  kubectl -n "$ns" get events --sort-by=.lastTimestamp 2>/dev/null | tail -n 40 || true
  kubectl -n "$ns" describe "$js_name" | tail -n 100 || true
  if [ "$js_name" = "$name" ] && [ -n "$companion_name" ]; then
    echo "--- companion rollout diagnostics (${companion_name}) ---"
    kubectl -n "$ns" get pods -l "$companion_sel" -o wide || true
    kubectl -n "$ns" logs -l "$companion_sel" --all-containers --prefix=true --tail=100 2>/dev/null || true
    kubectl -n "$ns" describe "$companion_name" | tail -n 60 || true
  fi
  exit 1
}

# What is left of the runner's 6 hours after the run itself, image pull (900 s) and setup (600 s) goes to queueing.
admit_s=$((job_ceiling_s - run_budget_s - 900 - 600))
echo "budgets for ${label}: admission ${admit_s}s, runtime ${run_budget_s}s"
echo "workloads in ${ns}:"
kubectl -n "$ns" get workloads 2>/dev/null || true
admit_deadline=$(($(date +%s) + admit_s))
auth_fails=0
while true; do
  primary_conditions="$(kubectl -n "$ns" get "$name" -o jsonpath='{.status.conditions[?(@.status=="True")].type}' 2>/dev/null || true)"
  if [[ " $primary_conditions " == *" Failed "* ]]; then
    dump_and_fail_jobset "$name" "$sel" "$label"
  fi
  if [ -n "$companion_name" ]; then
    companion_conditions="$(kubectl -n "$ns" get "$companion_name" -o jsonpath='{.status.conditions[?(@.status=="True")].type}' 2>/dev/null || true)"
    if [[ " $companion_conditions " == *" Failed "* ]]; then
      dump_and_fail_jobset "$companion_name" "$companion_sel" "${label} (companion rollout)"
    fi
  fi
  # a dead kubectl looks like "no pods yet" with errors suppressed; count failures and re-mint credentials
  if pods="$(kubectl -n "$ns" get pods -l "$sel" -o name 2>&1)"; then
    auth_fails=0
    if [ -n "$pods" ]; then
      if [ -z "$companion_sel" ]; then
        break
      fi
      if companion_phases="$(kubectl -n "$ns" get pods -l "$companion_sel" -o jsonpath='{.items[*].status.phase}' 2>&1)"; then
        if [ -n "$companion_phases" ] && [[ " $companion_phases " != *" Failed "* ]]; then
          break
        fi
      fi
    fi
  else
    auth_fails=$((auth_fails + 1))
    if [ "$auth_fails" -ge 3 ]; then
      refresh_cluster_token || echo "credential refresh failed; will retry"
      auth_fails=0
    fi
  fi
  maybe_refresh
  if [ "$(date +%s)" -ge "$admit_deadline" ]; then
    echo "❌ ${label} NOT ADMITTED after ${admit_s}s: no CI host freed up"
    kubectl -n "$ns" get workloads 2>/dev/null || true
    exit 1
  fi
  sleep 10
done

# admitted; the pod still binds and pulls the image, which is not charged to the run
running_deadline=$(($(date +%s) + 900))
until kubectl -n "$ns" get pods -l "$sel" -o jsonpath='{.items[*].status.phase}' 2>/dev/null | grep -q Running; do
  if [ "$(date +%s)" -ge "$running_deadline" ]; then
    echo "⚠️ ${label}: no pod Running 900s after admission; continuing"
    break
  fi
  sleep 5
done
kubectl -n "$ns" get pods -l "$sel" -o wide || true
if [ -n "$companion_sel" ]; then
  kubectl -n "$ns" get pods -l "$companion_sel" -o wide || true
fi
deadline=$(($(date +%s) + run_budget_s))

# Stream the pod's log, re-attaching while the JobSet runs: the log is all that leaves the pod.
refresh_cluster_token || echo "credential refresh failed; continuing with the current token"
next_refresh=$(($(date +%s) + 2400))
log="${RUNNER_TEMP:-/tmp}/tpu-pod-logs.txt"
rm -f "$log"
since=""
last_log_rc=0
while kubectl -n "$ns" get "$name" >/dev/null 2>&1 && [ "$(date +%s)" -lt "$deadline" ]; do
  conditions="$(kubectl -n "$ns" get "$name" -o jsonpath='{.status.conditions[?(@.status=="True")].type}' 2>/dev/null || true)"
  [[ " $conditions " == *" Completed "* || " $conditions " == *" Failed "* ]] && break
  if [ -n "$companion_name" ]; then
    companion_conditions="$(kubectl -n "$ns" get "$companion_name" -o jsonpath='{.status.conditions[?(@.status=="True")].type}' 2>/dev/null || true)"
    if [[ " $companion_conditions " == *" Failed "* ]]; then
      dump_and_fail_jobset "$companion_name" "$companion_sel" "${label} (companion rollout)"
    fi
  fi
  if [ -n "$since" ]; then
    if [ "$last_log_rc" -eq 124 ]; then
      # Periodic timeout expired to poll companion status; only refresh token on normal 40-minute cadence.
      maybe_refresh
    else
      echo "--- [$(date +%T)] log stream ended while ${label} is still running; re-attaching ---"
      refresh_cluster_token || echo "credential refresh failed; continuing with the current token"
      next_refresh=$(($(date +%s) + 2400))
    fi
    range=(--since-time="$since")
  else
    range=(--tail=-1)
  fi
  last_log_rc=0
  if [ -n "$companion_name" ]; then
    # Bound kubectl logs -f so companion rollout failures are detected within ~2 minutes instead of blocking for an hour.
    timeout 120 kubectl -n "$ns" logs -f -l "$sel" --all-containers=true --prefix=true --pod-running-timeout=15m "${range[@]}" 2>&1 \
      | tee -a "$log" || last_log_rc=${PIPESTATUS[0]}
  else
    kubectl -n "$ns" logs -f -l "$sel" --all-containers=true --pod-running-timeout=15m "${range[@]}" 2>&1 \
      | tee -a "$log" || last_log_rc=${PIPESTATUS[0]}
  fi
  since="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  [ "$last_log_rc" -eq 124 ] || sleep 10
done

# verdict: the JobSet's Completed or Failed condition
auth_fails=0
while [ "$(date +%s)" -lt "$deadline" ]; do
  maybe_refresh
  if [ -n "$companion_name" ]; then
    companion_conditions="$(kubectl -n "$ns" get "$companion_name" -o jsonpath='{.status.conditions[?(@.status=="True")].type}' 2>/dev/null || true)"
    if [[ " $companion_conditions " == *" Failed "* ]]; then
      dump_and_fail_jobset "$companion_name" "$companion_sel" "${label} (companion rollout)"
    fi
  fi
  if ! conditions="$(kubectl -n "$ns" get "$name" -o jsonpath='{.status.conditions[?(@.status=="True")].type}' 2>/dev/null)"; then
    auth_fails=$((auth_fails + 1))
    [ "$auth_fails" -eq 3 ] && { refresh_cluster_token || true; }
    if [ "$auth_fails" -ge 12 ]; then
      echo "❌ ${label}: lost cluster access while polling; JobSet outcome unknown"
      exit 1
    fi
    sleep 5
    continue
  fi
  auth_fails=0
  if [[ " $conditions " == *" Completed "* ]]; then
    if [ -n "${TPU_GATE_RECORD:-}" ]; then
      # An earlier pod may have been evicted during admission; multi-slice jobs also run a rollout pod.
      for attempt in 1 2 3; do
        if kubectl -n "$ns" get pods -l "${sel},miles-tpu-role=trainer" --field-selector=status.phase=Succeeded -o json \
          | jq -r '[.items[].status.containerStatuses[] | select(.name=="test") | .state.terminated.message // empty | select(length > 0)] | first // empty' > "$TPU_GATE_RECORD" \
          && [ -s "$TPU_GATE_RECORD" ]; then
          break
        fi
        [ "$attempt" -lt 3 ] || { echo "❌ Cannot retrieve TPU gate record for ${label}"; exit 1; }
        sleep 5
      done
      [ -s "$TPU_GATE_RECORD" ] || { echo "❌ Missing TPU gate record for ${label}"; exit 1; }
    fi
    echo "✅ ${label} PASSED"
    exit 0
  fi
  if [[ " $conditions " == *" Failed "* ]]; then
    dump_and_fail_jobset "$name" "$sel" "$label"
  fi
  sleep 5
done
echo "❌ ${label} TIMED OUT after ${run_budget_s}s"
kubectl -n "$ns" get pods -l "$sel" -o wide || true
kubectl -n "$ns" describe "$name" | tail -n 100 || true
exit 1
