#!/usr/bin/env bash
# Verifier entry point for Scale RSI Bench tasks: delegates to grade.py, which executes the
# staged upstream evaluator verbatim and writes separate verifier/status.json metadata.
set -euo pipefail
mkdir -p /logs/verifier
if [[ -f /opt/task-tests/grade.py ]]; then
    exec python3 -B -I /opt/task-tests/grade.py
fi
exec python3 -B -I "$(dirname -- "$0")/grade.py"
