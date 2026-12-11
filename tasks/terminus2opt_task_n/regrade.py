#!/usr/bin/env python3
"""Evaluate a fixed terminus2opt_task_n harness submission on held-out validation."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))

from infra.env_config import configured_entry
from tasks.terminus2opt_task_n.spec import SPEC
from tasks.terminus2opt_common.regrading import main as regrade


@configured_entry
def main(argv=None):
    return regrade(SPEC, argv)


if __name__ == "__main__":
    raise SystemExit(main())
