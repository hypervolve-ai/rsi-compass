"""Check the measured PTB ML runtime without using a GPU or changing packages."""

import argparse
import hashlib
import importlib.util
import json
import platform
from importlib.metadata import version
from pathlib import Path


def check(expected):
    actual = {"python": platform.python_version(), "packages": {}, "source_sha256": {}}
    if actual["python"] != expected["python"]:
        raise ValueError(f"Python drift: {actual['python']} != {expected['python']}")
    for package, wanted in expected["packages"].items():
        actual["packages"][package] = version(package)
        if actual["packages"][package] != wanted:
            raise ValueError(f"Runtime drift: {package}={actual['packages'][package]} != {wanted}")
    for name, wanted in expected["source_sha256"].items():
        package, relative = name.split("/", 1)
        spec = importlib.util.find_spec(package)
        path = Path(spec.origin).parent / relative
        actual["source_sha256"][name] = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual["source_sha256"][name] != wanted:
            raise ValueError(f"Evaluator source drift: {name}")
    return actual


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(check(json.loads(args.expected.read_text())), indent=2))
