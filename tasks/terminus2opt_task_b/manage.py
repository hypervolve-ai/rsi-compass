#!/usr/bin/env python3
"""Authoring entry point for terminus2opt_task_b: render or drift-check locked task files."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))

from tasks.terminus2opt_task_b.spec import SPEC
from tasks.terminus2opt_common import authoring


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate", help="Write or check generated task files")
    generate.add_argument(
        "--check", action="store_true", help="Verify without writing; fail when stale"
    )
    args = parser.parse_args(argv)
    stale = authoring.generate(SPEC, ROOT, check=args.check)
    print(
        f"OK {ROOT.name}: generated files are current"
        if not stale
        else f"Updated {ROOT.name}: {', '.join(stale)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
