#!/usr/bin/env python3
"""Prepare or verify pinned assets for
`scale_rsi_rebuild_training_environments_from_agent_traces`."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[2]))

from infra.env_config import configured_entry
from tasks.scale_rsi_bench.common.assets import prepare_main
from tasks.scale_rsi_bench.common.spec import spec_for

SPEC = spec_for("scale_rsi_rebuild_training_environments_from_agent_traces")


@configured_entry
def main(argv=None):
    return prepare_main(SPEC, argv)


if __name__ == "__main__":
    raise SystemExit(main())
