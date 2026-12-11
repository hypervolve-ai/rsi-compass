#!/usr/bin/env python3
"""Fail the image build when the installed scientific stack differs from the declared one.

A submission is developed in the research image and executed in the verifier image. Checking the
versions at build time keeps the two in step, instead of discovering a mismatch when a submitted
model fails to load during scoring.
"""

import argparse
import json
from importlib.metadata import PackageNotFoundError, version
import platform
import sys


def observed(packages):
    report = {}
    for name in packages:
        try:
            report[name] = version(name)
        except PackageNotFoundError:
            report[name] = None
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected", required=True, help="Declared runtime JSON")
    arguments = parser.parse_args()
    expected = json.loads(open(arguments.expected).read())
    found = observed(expected["packages"])
    differences = {
        name: {"expected": value, "observed": found[name]}
        for name, value in expected["packages"].items()
        if found[name] != value
    }
    actual_python = ".".join(platform.python_version_tuple()[:2])
    if actual_python != expected["python_version"]:
        differences["python"] = {
            "expected": expected["python_version"],
            "observed": actual_python,
        }
    report = {"python_version": actual_python, "packages": found, "differences": differences}
    print(json.dumps(report, indent=2, sort_keys=True))
    if differences:
        print("Runtime does not match the declared versions", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
