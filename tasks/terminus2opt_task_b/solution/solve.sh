#!/usr/bin/env bash
# Reference baseline submission: submits the unchanged frozen Recovering Terminus 2 Seed harness.
set -euo pipefail

mkdir -p /app/output
rm -rf /app/output/harness
cp -a /app/work/harness /app/output/harness
