#!/usr/bin/env bash
set -euo pipefail
# Require the frozen operator-selected slow brain without hardcoding the default model.
: "${SLOW_BRAIN_MODEL:?Missing SLOW_BRAIN_MODEL}"
test -n "${SLOW_BRAIN_MODEL//[[:space:]]/}"
test "$WA_SITES_MODE" = docker
task_infer=/opt/task-tree/assets/infer

# Link non-nested read-only directory mounts to their expected in-container paths.
test -f /run/hb-credentials/services.env
mkdir -p "$task_infer"
ln -sfn /run/hb-credentials/services.env "$task_infer/.env"
ln -sf -t /opt /opt/cua-sites/docker_sites_client.py /opt/cua-sites/site-images.json

stage_overlay_dir() {
  local base_dir=$1
  local target_dir=$2
  shift 2
  test -d "$base_dir"
  if [ -e "$target_dir" ] || [ -L "$target_dir" ]; then
    chmod u+w "$target_dir" 2>/dev/null || true
    rm -rf "$target_dir"
  fi
  mkdir -p "$target_dir"
  local item
  shopt -s nullglob dotglob
  for item in "$base_dir"/*; do
    ln -sfn "$item" "$target_dir/$(basename "$item")"
  done
  shopt -u nullglob dotglob
  local override
  for override in "$@"; do
    test -e "$override"
    ln -sfn "$override" "$target_dir/$(basename "$override")"
  done
  chmod 555 "$target_dir"
}

stage_overlay_dir /opt/task-site-scripts "$task_infer/env" \
  /opt/cua-sites/sites_up.sh \
  /opt/cua-sites/sites_down.sh \
  /opt/cua-sites/load_images.sh
stage_overlay_dir /opt/task-evaluator "$task_infer/evaluator" \
  /opt/cua-scoring-adapter/score.py

"$task_infer/envs/cua/bin/python" -I -B /opt/check_runtime.py \
  --expected /opt/runtime.json --out /opt/runtime-observed.json --credentials "$task_infer/.env"
bash /opt/prepare_machine_docker.sh
python3 -B /opt/cua-sites/docker_sites_client.py ready
python3 -B /opt/cua-sites/docker_sites_client.py forward &
forward_pid=$!
for attempt in $(seq 1 50); do
  test -f /run/cua-forward-ready && break
  kill -0 "$forward_pid"
  sleep 0.1
done
test -f /run/cua-forward-ready
touch /run/cua-ready
exec "$@"
