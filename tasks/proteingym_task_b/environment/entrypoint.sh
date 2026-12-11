#!/usr/bin/env bash
# Validate the mounted split before anything else runs, then hand over to the container command.
set -euo pipefail
rm -f /run/proteingym-ready
python3 /opt/prepare.py
touch /run/proteingym-ready
exec "$@"
