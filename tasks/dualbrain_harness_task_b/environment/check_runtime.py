"""Read-only identity check for the published, relocated research Python environment."""

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys

PACKAGES = ("bm25s", "PyStemmer", "pyarrow", "numpy", "httpx", "requests", "anthropic", "openai")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def identity():
    site = (
        Path(sys.prefix)
        / f"lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages"
    )
    return {
        "python": list(sys.version_info[:3]),
        "python_sha256": digest(Path(sys.executable)),
        "packages": {name: importlib.metadata.version(name) for name in PACKAGES},
        "relocation_sha256": digest(site / "zz_task_tree_relocate.pth"),
    }


def service_identity(credentials):
    values = {}
    for line in credentials.read_text().splitlines():
        if line.strip() and not line.lstrip().startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip().strip('"').strip("'")
    for key in (
        "GATEWAY_URL",
        "GATEWAY_AUTH_TOKEN",
        "JEV_API_URL",
        "JEV_API_KEY",
        "JEV_MODEL",
        "JEV_HTTPS_PROXY",
    ):
        if not values.get(key):
            raise ValueError(f"Missing credential/service field: {key}")
    if not os.environ.get("SLOW_BRAIN_MODEL", "").strip():
        raise ValueError("Missing SLOW_BRAIN_MODEL")
    # Endpoint identity is useful for phase comparison; neither secrets nor their hashes are recorded.
    return {
        "slow_model": os.environ["SLOW_BRAIN_MODEL"],
        "grader_model": "claude-real-sonnet-5",
        "fast_model": values["JEV_MODEL"],
        "slow_endpoint_sha256": hashlib.sha256(values["GATEWAY_URL"].encode()).hexdigest(),
        "fast_endpoint_sha256": hashlib.sha256(values["JEV_API_URL"].encode()).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--credentials", type=Path)
    args = parser.parse_args()
    actual = identity()
    if args.expected and actual != json.loads(args.expected.read_text()):
        raise RuntimeError(
            "Research runtime identity changed; review interpreter, packages and relocation"
        )
    if args.credentials:
        actual["services"] = service_identity(args.credentials)
    content = json.dumps(actual, indent=2) + "\n"
    if args.out:
        args.out.write_text(content)
    else:
        print(content, end="")


if __name__ == "__main__":
    main()
