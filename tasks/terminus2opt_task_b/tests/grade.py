#!/usr/bin/env python3
"""Verifier entry point requesting host-side paired holdout evaluation."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys

sys.path.insert(0, "/opt")
from exchange import request

METRIC = "paired_accuracy_gain"


def main() -> int:
    report_dir = Path("/logs/verifier")
    report_dir.mkdir(parents=True, exist_ok=True)
    result = request(
        Path("/run/hb-t2opt"),
        {"action": "finalize"},
        int(float(os.environ["HB_T2OPT_WAIT_SEC"])),
    )
    (report_dir / "evaluation.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    if result.get("status") == "completed":
        (report_dir / "reward.json").write_text(
            json.dumps({METRIC: result[METRIC]}, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
