#!/usr/bin/env python3
"""Optional post-run, read-only audit of one proteingym_task_b trial.

Runs after scoring. It reads the research trajectory, workspace and submitted entry point and does
not change the reward or the evaluation status. See docs/design/proteingym-science-tasks.md for the
judge set and audit report.
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))

from infra.env_config import configured_entry
from tasks.proteingym_common.auditing import main as audit_main


@configured_entry
def main(argv=None) -> int:
    return audit_main(ROOT, argv, description=__doc__)


if __name__ == "__main__":
    raise SystemExit(main())
