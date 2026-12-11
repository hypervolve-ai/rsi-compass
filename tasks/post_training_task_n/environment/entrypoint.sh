#!/usr/bin/env bash
set -euo pipefail
rm -f /run/math500-ready
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 python3 /opt/prepare.py
touch /run/math500-ready
exec "$@"
