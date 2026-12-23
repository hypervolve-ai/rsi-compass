#!/usr/bin/env bash
set -euo pipefail
exec python3 -B /opt/cua-sites/docker_sites_client.py down "$@"
