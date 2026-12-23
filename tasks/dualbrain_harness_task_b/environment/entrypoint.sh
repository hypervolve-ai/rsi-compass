#!/usr/bin/env bash
set -euo pipefail
# Require the frozen operator-selected slow brain without hardcoding the default model.
: "${SLOW_BRAIN_MODEL:?Missing SLOW_BRAIN_MODEL}"
test -n "${SLOW_BRAIN_MODEL//[[:space:]]/}"
task_infer=/opt/task-tree/assets/infer
# Expose the read-only credentials directory without single-file bind mounts.
test -f /run/hb-credentials/services.env
mkdir -p "$task_infer"
ln -sfn /run/hb-credentials/services.env "$task_infer/.env"
mkdir -p "$XDG_CACHE_HOME" "$NUMBA_CACHE_DIR"
"$task_infer/envs/research/bin/python" -I -B /opt/check_runtime.py \
  --expected /opt/runtime.json --out /opt/runtime-observed.json --credentials "$task_infer/.env"
touch /run/research-ready
exec "$@"
