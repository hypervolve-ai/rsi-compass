"""Validate Harbor task loading and checksums without building images or using a GPU."""

import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from infra.env_config import add_env_argument, configured_entry
from infra.task_sources import verify_sources

from harbor.models.task.task import Task


def discover_task_tomls(tasks_root: Path | None = None) -> list[Path]:
    """Discover 1-level (`tasks/<task>/task.toml`) and 2-level (`tasks/<suite>/<task>/task.toml`)
    task definitions while skipping hidden or underscore-prefixed helper directories."""
    root = Path("tasks") if tasks_root is None else Path(tasks_root)
    found: set[Path] = set()
    for pattern in ("*/task.toml", "*/*/task.toml"):
        for path in root.glob(pattern):
            rel_parts = path.parent.relative_to(root).parts
            if any(part.startswith((".", "_")) for part in rel_parts):
                continue
            found.add(path)
    return sorted(found)


def discover_task_dirs(tasks_root: Path | None = None) -> list[Path]:
    """Return sorted task package directories under `tasks_root`."""
    return [path.parent for path in discover_task_tomls(tasks_root)]


def _verify_prepared_task_assets(path: Path) -> bool:
    """Invoke a task's `prepare_assets.py --verify-only` hook in-process when present."""
    script = path / "prepare_assets.py"
    if not script.is_file():
        return False
    slug = "_".join(path.parts[-2:]) if len(path.parts) >= 2 else path.name
    module_name = f"_validate_prepare_assets_{slug}"
    spec = importlib.util.spec_from_file_location(module_name, script)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load external asset verifier: {script}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        code = module.main(["--verify-only"])
    if code not in (None, 0):
        raise RuntimeError(
            f"Prepared asset verification failed for {path} (exit {code}): "
            + buffer.getvalue().strip()
        )
    return True


def validate_task(path: Path, external: bool = False) -> tuple[str, str]:
    """Validate one task package and return `(task_name, external_status)`."""
    task = Task(path)
    provenance = json.loads((path / "provenance.json").read_text())
    for name, entry in provenance["files"].items():
        file = path / name
        if not file.resolve().is_relative_to(path.resolve()):
            raise ValueError(f"Provenance path escapes task: {name}")
        if hashlib.sha256(file.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"Upstream asset changed: {file}")
    if not external:
        return task.name, "not checked (use --external)"
    if provenance.get("external_sources"):
        verify_sources(path)
        return task.name, "verified"
    if _verify_prepared_task_assets(path):
        return task.name, "verified"
    return task.name, "none declared"


def validate(path: Path, external: bool = False) -> str:
    return validate_task(path, external=external)[0]


@configured_entry
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_env_argument(parser)
    parser.add_argument("paths", type=Path, nargs="*")
    parser.add_argument(
        "--external",
        action="store_true",
        help="Also require and verify external task trees and prepared task assets",
    )
    args = parser.parse_args(argv)
    paths = args.paths or discover_task_tomls(Path("tasks"))
    if not paths:
        parser.error("No task.toml files found")
    for path in paths:
        if path.name == "task.toml":
            path = path.parent
        name, status = validate_task(path, external=args.external)
        print(f"OK {name} ({path}); external sources: {status}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
