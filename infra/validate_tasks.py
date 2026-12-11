"""Validate Harbor task loading and checksums without building images or using a GPU."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from infra.task_sources import verify_sources

from harbor.models.task.task import Task


def validate(path: Path, external=False) -> str:
    task = Task(path)
    provenance = json.loads((path / "provenance.json").read_text())
    for name, entry in provenance["files"].items():
        file = path / name
        if not file.resolve().is_relative_to(path.resolve()):
            raise ValueError(f"Provenance path escapes task: {name}")
        if hashlib.sha256(file.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"Upstream asset changed: {file}")
    if external and provenance.get("external_sources"):
        verify_sources(path)
    return task.name


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="*")
    parser.add_argument(
        "--external", action="store_true", help="Also require and verify external task trees"
    )
    args = parser.parse_args()
    paths = args.paths or sorted(Path("tasks").glob("*/task.toml"))
    if not paths:
        parser.error("No task.toml files found")
    for path in paths:
        if path.name == "task.toml":
            path = path.parent
        print(
            f"OK {validate(path, args.external)} ({path}); external sources: "
            + ("verified" if args.external else "not checked (use --external)")
        )


if __name__ == "__main__":
    main()
