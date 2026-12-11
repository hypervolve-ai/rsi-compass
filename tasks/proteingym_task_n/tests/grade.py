#!/usr/bin/env python3
"""Verifier entry point: score the collected submission against this Set's hidden split.

The scoring implementation is the version-controlled `proteingym_common` package, mounted read-only
at /opt/pg-lib so both Sets share one copy of the metrics and the submission contract. This file
only resolves paths and the evaluation budget.
"""

import argparse
import os
from pathlib import Path
import sys

LIBRARY = "/opt/pg-lib"
BUDGET_VARIABLE = "PROTEINGYM_EVAL_TIMEOUT_SECONDS"
DEFAULT_BUDGET = 2700


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=Path("/app/output"))
    parser.add_argument("--assets", type=Path, default=Path("/opt/proteingym/hidden"))
    parser.add_argument("--report-dir", type=Path, default=Path("/logs/verifier"))
    parser.add_argument(
        "--inference",
        type=Path,
        default=Path("/opt/proteingym/inference"),
        help="Read-only output of the separate inference container",
    )
    parser.add_argument("--library", default=LIBRARY)
    parser.add_argument(
        "--budget-sec",
        type=float,
        default=float(os.environ.get(BUDGET_VARIABLE, DEFAULT_BUDGET)),
    )
    arguments = parser.parse_args()
    sys.path.insert(0, arguments.library)
    from proteingym_common.grading import grade

    return grade(
        arguments.output_root,
        arguments.assets,
        arguments.report_dir,
        arguments.budget_sec,
        arguments.inference,
    )


if __name__ == "__main__":
    raise SystemExit(main())
