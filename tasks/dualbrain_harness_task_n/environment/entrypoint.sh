#!/usr/bin/env bash
set -euo pipefail
# Require the frozen operator-selected slow brain without hardcoding the default model.
: "${SLOW_BRAIN_MODEL:?Missing SLOW_BRAIN_MODEL}"
test -n "${SLOW_BRAIN_MODEL//[[:space:]]/}"
test "$WA_SITES_MODE" = docker
task_infer=/opt/task-tree/assets/infer
"$task_infer/envs/cua/bin/python" -I -B /opt/check_runtime.py \
  --expected /opt/runtime.json --out /opt/runtime-observed.json --credentials "$task_infer/.env"
bash /opt/prepare_machine_docker.sh
python3 -B /opt/docker_sites_client.py ready
python3 -B /opt/docker_sites_client.py forward &
forward_pid=$!
for attempt in $(seq 1 50); do
  test -f /run/cua-forward-ready && break
  kill -0 "$forward_pid"
  sleep 0.1
done
test -f /run/cua-forward-ready
touch /run/cua-ready
exec "$@"
