#!/usr/bin/env bash
set -euo pipefail
mkdir -p /logs/verifier
if [[ -f /opt/task-tests/grade.py ]]; then
    exec python3 -B -I /opt/task-tests/grade.py
fi
exec python3 -B -I "$(dirname -- "$0")/grade.py"
