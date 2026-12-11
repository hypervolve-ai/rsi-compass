#!/usr/bin/env python3
"""Download or locally ingest BiomniBench-DA assets and build the public target image."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))

from infra.env_config import configured_entry
from tasks.terminus2opt_task_n.spec import SPEC
from tasks.terminus2opt_common.assets import prepare_assets_cli


@configured_entry
def main(argv=None) -> int:
    return prepare_assets_cli(SPEC, argv)


if __name__ == "__main__":
    raise SystemExit(main())
