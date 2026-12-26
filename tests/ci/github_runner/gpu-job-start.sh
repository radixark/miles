#!/usr/bin/env bash
set -euo pipefail
hooks=$(dirname "$0")
"$hooks/remove-foreign-checkouts.sh"
exec "$hooks/gpu-job-lock.sh"
