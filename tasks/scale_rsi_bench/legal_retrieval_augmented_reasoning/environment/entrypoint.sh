#!/usr/bin/env bash
set -euo pipefail

# Declarative container bootstrap for Scale RSI Bench tasks (supports both local Docker Compose
# and remote cluster sandboxes via ClusterSandboxEnvironment).
python3 -B /opt/scale_rsi_bootstrap.py /opt/scale-rsi-bootstrap.json

exec "$@"
