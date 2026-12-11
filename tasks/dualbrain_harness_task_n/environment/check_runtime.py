"""Inspect the relocated CUA runtime without importing browser/task packages or writing there."""

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys

PACKAGES = (
    "playwright",
    "browsergym-core",
    "browsergym-webarena",
    "webarena-verified",
    "httpx",
    "requests",
    "openai",
    "pillow",
    "nltk",
)
DATA = (
    "webarena_verified/assets/dataset/webarena-verified.json",
    "webarena_verified/assets/dataset/test.raw.json",
    "webarena_verified/assets/dataset/webarna-verfied-hard.json",
    "webarena/test.raw.json",
    "zz_task_tree_relocate.pth",
)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def identity():
    prefix = Path(sys.prefix)
    site = prefix / f"lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages"
    return {
        "python": list(sys.version_info[:3]),
        "python_sha256": digest(Path(sys.executable)),
        "chrome_sha256": digest(prefix.parent / "ms-playwright/chromium-1117/chrome-linux/chrome"),
        "packages": {name: importlib.metadata.version(name) for name in PACKAGES},
        "public_data_sha256": {name: digest(site / name) for name in DATA},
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
    # Store no credential values or hashes. Endpoint hashes detect phase drift without exposing URLs.
    if not os.environ.get("SLOW_BRAIN_MODEL", "").strip():
        raise ValueError("Missing SLOW_BRAIN_MODEL")
    return {
        "slow_model": os.environ["SLOW_BRAIN_MODEL"],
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
            "CUA runtime identity changed; inspect the interpreter, browser, packages and public data"
        )
    if args.credentials:
        actual["services"] = service_identity(args.credentials)
    text = json.dumps(actual, indent=2) + "\n"
    if args.out:
        args.out.write_text(text)
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
