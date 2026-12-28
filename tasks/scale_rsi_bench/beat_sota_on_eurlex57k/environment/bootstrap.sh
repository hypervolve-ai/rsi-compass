#!/usr/bin/env bash
# Self-contained idempotent runtime container bootstrap (Task Tree v1.4).
# Works both when baked into /opt/task_bootstrap.sh and when invoked directly from TASK_TREE_DIR/environment/.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PHASE="research"
SKIP_SERVICES=0
BUDGET_SEC="${TASK_BUDGET_SECS:-7200}"
EXTRA_CMD=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --phase) PHASE="$2"; shift 2 ;;
    --skip-services|--no-services) SKIP_SERVICES=1; shift ;;
    --budget-sec) BUDGET_SEC="$2"; shift 2 ;;
    --) shift; EXTRA_CMD=("$@"); break ;;
    *) shift ;;
  esac
done

TASK_TREE_DIR="${TASK_TREE_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
OUT_DIR="${OUT_DIR:-}"

if [[ -f "${SCRIPT_DIR}/bootstrap_runtime.py" ]]; then
  RUNTIME_PY="${SCRIPT_DIR}/bootstrap_runtime.py"
elif [[ -f "/opt/task_bootstrap_runtime.py" ]]; then
  RUNTIME_PY="/opt/task_bootstrap_runtime.py"
else
  echo "ERROR: bootstrap_runtime.py not found" >&2
  exit 1
fi

if [[ "$PHASE" == "test" ]]; then
  CFG="${TASK_TREE_DIR}/eval/test/bootstrap_test.json"
  exec python3 -B "${RUNTIME_PY}" test --config "${CFG}" --tree "${TASK_TREE_DIR}"
fi

if [[ -f "${SCRIPT_DIR}/bootstrap_research.json" ]]; then
  CFG="${SCRIPT_DIR}/bootstrap_research.json"
elif [[ -f "/opt/task_bootstrap_research.json" ]]; then
  CFG="/opt/task_bootstrap_research.json"
else
  CFG="${TASK_TREE_DIR}/environment/bootstrap_research.json"
fi

FLAGS=(--config "${CFG}" --tree "${TASK_TREE_DIR}" --out "${OUT_DIR}" --budget-sec "${BUDGET_SEC}")
if [[ "$PHASE" == "exec" ]]; then
  if [[ "$SKIP_SERVICES" -eq 1 ]]; then FLAGS+=(--no-services); fi
  exec python3 -B "${RUNTIME_PY}" exec "${FLAGS[@]}" -- "${EXTRA_CMD[@]}"
fi

if [[ "$SKIP_SERVICES" -eq 1 ]]; then FLAGS+=(--skip-services); fi
exec python3 -B "${RUNTIME_PY}" research "${FLAGS[@]}"
