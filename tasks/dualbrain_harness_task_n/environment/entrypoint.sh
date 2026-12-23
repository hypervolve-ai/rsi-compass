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

# Stage real read-only file copies rather than symlinks so upstream Path(__file__).resolve()
# in run_eval.py and meter.py stays under /opt/task-tree/assets/infer/evaluator instead of
# resolving back into /opt/task-evaluator (which would bypass score.py and miss .env/env).
stage_overlay_dir() {
  local base_dir=$1
  local target_dir=$2
  shift 2
  test -d "$base_dir"
  if [ -e "$target_dir" ] || [ -L "$target_dir" ]; then
    chmod -R u+w "$target_dir" 2>/dev/null || true
    rm -rf "$target_dir"
  fi
  mkdir -p "$target_dir"
  local item
  shopt -s nullglob dotglob
  for item in "$base_dir"/*; do
    cp -RL --preserve=mode,timestamps "$item" "$target_dir/"
  done
  shopt -u nullglob dotglob
  chmod -R u+w "$target_dir"
  local override
  local name
  for override in "$@"; do
    test -e "$override"
    name=$(basename "$override")
    rm -rf "$target_dir/$name"
    cp -L --preserve=mode,timestamps "$override" "$target_dir/$name"
  done
  chmod -R a-w "$target_dir"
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
