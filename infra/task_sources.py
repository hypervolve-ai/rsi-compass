"""Verify external task materials and freeze them outside agent-writable storage."""

from collections.abc import Mapping
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile


def inventory(root: Path, exclude=()) -> dict:
    """Hash a task source tree, skipping directory names the caller declares as caches.

    A published tree can carry ``__pycache__`` from whoever ran its code last; those bytes depend on
    the interpreter that imported them, so a source record opts out of them by name rather than
    locking them.
    """
    if not root.is_dir():
        raise FileNotFoundError(f"Task source directory missing: {root}")
    excluded = set(exclude)
    files, directories = {}, []
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if excluded & set(relative.parts):
            continue
        name = relative.as_posix()
        if path.is_symlink():
            raise ValueError(f"Task sources must not contain symlinks: {path}")
        if path.is_dir():
            directories.append(name)
        elif path.is_file():
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            files[name] = {"sha256": digest, "executable": bool(path.stat().st_mode & 0o111)}
        else:
            raise ValueError(f"Unsupported task source: {path}")
    return {"files": files, "directories": directories}


def verify(root: Path, expected: dict, exclude=()) -> None:
    actual = inventory(root, exclude)
    if actual != expected:
        changed = sorted(
            name
            for name in actual["files"].keys() | expected["files"].keys()
            if actual["files"].get(name) != expected["files"].get(name)
        )
        raise ValueError(f"Task source drift at {root}: {changed or 'directory layout changed'}")


def source_records(task: Path) -> dict:
    return json.loads((task / "provenance.json").read_text())["external_sources"]


def resolve_source_path(record: dict, environ: Mapping[str, str] | None = None) -> Path:
    """Resolve an external source root, checking task-specific env_aliases before legacy env."""
    env = os.environ if environ is None else environ
    base: str | None = None
    for key in (*record.get("env_aliases", ()), record["env"]):
        value = env.get(key)
        if value:
            base = value
            break
    if base is None:
        base = record["default_path"]
    return (Path(base) / record.get("subpath", ".")).resolve()


def source_paths(task: Path, environ: Mapping[str, str] | None = None) -> dict[str, Path]:
    return {
        name: resolve_source_path(record, environ) for name, record in source_records(task).items()
    }


def expected_inventory(task: Path, record: dict) -> dict:
    if "inventory" in record:
        return record["inventory"]
    path = task / record["inventory_path"]
    if not path.resolve().is_relative_to(task.resolve()):
        raise ValueError("Source inventory escapes task")
    # Support gzipped JSON manifests so large file-level inventories stay compact in Git.
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            return json.load(stream)
    return json.loads(path.read_text(encoding="utf-8"))


def verify_sources(task: Path, paths: dict[str, Path] | None = None) -> dict[str, Path]:
    paths = paths if paths is not None else source_paths(task)
    for name, record in source_records(task).items():
        verify(paths[name], expected_inventory(task, record), record.get("exclude", ()))
    return paths


def snapshot_paths(task: Path, destination: Path) -> dict[str, Path]:
    """Resolve immutable copies and the original, read-only large inputs for a trial."""
    records = source_records(task)
    originals = json.loads((destination / "sources.json").read_text())["sources"]
    return {
        name: destination / name if record.get("snapshot", True) else Path(originals[name])
        for name, record in records.items()
    }


def snapshot_sources(task: Path, destination: Path) -> dict[str, Path]:
    """Copy once per trial; never hardlink mutable published files or write upstream."""
    # Compose resolves relative bind sources against the task build directory,
    # while Harbor may supply a trial path relative to the repository root.
    destination = destination.absolute()
    records = source_records(task)
    if destination.exists():
        return verify_sources(task, snapshot_paths(task, destination))
    sources = verify_sources(task)
    frozen = {
        name: destination / name if record.get("snapshot", True) else sources[name]
        for name, record in records.items()
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".task-sources-", dir=destination.parent) as temp:
        staging = Path(temp) / "snapshot"
        staging.mkdir()
        for name, source in sources.items():
            if not records[name].get("snapshot", True):
                continue  # Large immutable model/data inputs remain read-only bind mounts.
            exclude = records[name].get("exclude", ())
            ignore = shutil.ignore_patterns(*exclude) if exclude else None
            shutil.copytree(source, staging / name, symlinks=True, ignore=ignore)
            verify(staging / name, expected_inventory(task, records[name]), exclude)
        (staging / "sources.json").write_text(
            json.dumps(
                {
                    "sources": {name: str(path) for name, path in sources.items()},
                    "records": records,
                },
                indent=2,
            )
            + "\n"
        )
        staging.rename(destination)
    return frozen
