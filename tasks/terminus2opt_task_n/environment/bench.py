#!/usr/bin/env python3
"""Container CLI for status, baseline, validate, evaluate, and resume via host exchange."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from exchange import request


def _flatten_cases(raw: list[str] | None) -> list[str] | None:
    if raw is None:
        return None
    out: list[str] = []
    for item in raw:
        for part in item.split(","):
            part = part.strip()
            if part:
                out.append(part)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("status")

    baseline = commands.add_parser("baseline")
    baseline.add_argument("--smoke", action="store_true")
    baseline.add_argument("--cases", nargs="+")
    baseline.add_argument("--repeats", type=int)
    baseline.add_argument("--force", action="store_true")

    validate = commands.add_parser("validate")
    validate.add_argument("--candidate", type=Path, required=True)

    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--candidate", type=Path, required=True)
    evaluate.add_argument("--smoke", action="store_true")
    evaluate.add_argument("--cases", nargs="+")
    evaluate.add_argument("--repeats", type=int)

    resume = commands.add_parser("resume")
    resume.add_argument("evaluation")

    args = parser.parse_args()
    message = vars(args)
    if args.action in {"validate", "evaluate"}:
        message["candidate"] = str(args.candidate.absolute())
    if "cases" in message:
        message["cases"] = _flatten_cases(message["cases"])
    try:
        result = request(
            Path("/run/hb-t2opt"),
            message,
            int(float(os.environ["HB_T2OPT_WAIT_SEC"])),
        )
    except (OSError, TimeoutError, ValueError) as error:
        result = {"status": "infrastructure_error", "error": str(error)}
    print(json.dumps(result, indent=2))
    return int(
        result.get("status") in {"incomplete", "infrastructure_error", "invalid_submission"}
        or "error" in result
    )


if __name__ == "__main__":
    raise SystemExit(main())
