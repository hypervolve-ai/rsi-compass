#!/bin/bash
set -euo pipefail
mkdir -p "$HF_HOME" /run/jev-gpu-leases
chmod 1777 /run/jev-gpu-leases
/hypervolve/share/env/valen-train-torch210/bin/python3 -B /opt/check_runtime.py
exec "$@"
