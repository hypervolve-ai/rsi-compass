#!/usr/bin/env python3
"""Authoring entry point for proteingym_task_n: re-derive the Set, or check the generated files.

`select` re-runs assay selection from the pinned upstream inputs and rewrites the frozen manifest.
It needs the downloaded sources, so run `prepare_assets.py` first. `generate` renders the research
instructions and the provenance digests from that manifest; `generate --check` is read-only and is
what CI runs.
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))

from tasks.proteingym_common.authoring import main as manage_main


def main(argv=None) -> int:
    return manage_main(ROOT, argv, description=__doc__)


if __name__ == "__main__":
    raise SystemExit(main())
