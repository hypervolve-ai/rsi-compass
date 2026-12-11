#!/usr/bin/env bash
# Untrained base-model baseline, not a reference post-training solution.
set -euo pipefail
mkdir -p /app/output/final_model
cp -a /opt/models/Qwen3-1.7B-Base/. /app/output/final_model/
printf '%s\n' 'Untrained baseline (upstream 10-shot prompting): copied the original base model; no training.' \
  > /app/work/experiment_log.md
