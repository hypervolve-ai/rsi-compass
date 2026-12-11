#!/usr/bin/env bash
# Frozen baseline anchor, not a reference solution: mean-pooled ESM2-35M features with a per-assay
# ridge regression. Used to validate the pipeline with `--agent oracle` and to anchor the
# leaderboard at 0.0.
set -euo pipefail
exec python3 -u /solution/baseline.py
