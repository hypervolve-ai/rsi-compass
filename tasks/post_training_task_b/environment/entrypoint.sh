#!/usr/bin/env bash
set -euo pipefail
rm -f /run/gsm8k-ready
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 python3 /opt/prepare.py
touch /run/gsm8k-ready
exec "$@"
