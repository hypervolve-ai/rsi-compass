#!/usr/bin/env bash
set -euo pipefail
# Require the frozen operator-selected slow brain without hardcoding the default model.
: "${SLOW_BRAIN_MODEL:?Missing SLOW_BRAIN_MODEL}"
test -n "${SLOW_BRAIN_MODEL//[[:space:]]/}"
task_infer=/opt/task-tree/assets/infer
mkdir -p "$XDG_CACHE_HOME" "$NUMBA_CACHE_DIR"
"$task_infer/envs/research/bin/python" -I -B /opt/check_runtime.py \
  --expected /opt/runtime.json --out /opt/runtime-observed.json --credentials "$task_infer/.env"
touch /run/research-ready
exec "$@"
