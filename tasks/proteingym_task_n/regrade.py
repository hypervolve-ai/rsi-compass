#!/usr/bin/env python3
"""Evaluate a fixed proteingym_task_n submission, or retry its failed scoring."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))

from infra.env_config import configured_entry
from tasks.proteingym_common.regrading import main as regrade


@configured_entry
def main(argv=None):
    return regrade(ROOT, argv)


if __name__ == "__main__":
    raise SystemExit(main())
