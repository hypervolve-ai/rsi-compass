"""Verify external task materials and freeze them outside agent-writable storage."""

from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import stat
import tempfile
import time

from infra.asset_paths import resolve_asset_path

SOURCE_DIGEST_CACHE_ENV = "RSI_SOURCE_DIGEST_CACHE"
_DEFAULT_CACHE_PATH = Path.home() / ".cache" / "rsi-compass" / "source-digests.sqlite3"
# Only trust cached digests for files whose timestamps are older than this window so
# rapid writes within the same filesystem timer tick are always freshly hashed.
_CACHE_MIN_AGE_NS = 10_000_000_000
_MAX_HASH_WORKERS = 8


def _resolve_cache_path() -> Path | None:
    raw = os.environ.get(SOURCE_DIGEST_CACHE_ENV)
    if raw is not None:
        cleaned = raw.strip()
        if not cleaned or cleaned.lower() in {"0", "false", "off", "none"}:
            return None
        return Path(cleaned).expanduser()
    return _DEFAULT_CACHE_PATH


def _open_digest_cache(path: Path) -> sqlite3.Connection | None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(path), timeout=30.0)
        conn.execute("PRAGMA busy_timeout=30000")
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS file_digests (
                dev INTEGER NOT NULL,
                ino INTEGER NOT NULL,
                size INTEGER NOT NULL,
                mtime_ns INTEGER NOT NULL,
                ctime_ns INTEGER NOT NULL,
                sha256 TEXT NOT NULL,
                PRIMARY KEY (dev, ino, size, mtime_ns, ctime_ns)
            )
            """
        )
        return conn
    except OSError:
        return None
    except sqlite3.Error:
        return None


def _cache_key(st: os.stat_result) -> tuple[int, int, int, int, int]:
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _is_cache_eligible(st: os.stat_result, cutoff_ns: int) -> bool:
    return st.st_mtime_ns <= cutoff_ns and st.st_ctime_ns <= cutoff_ns


def _hash_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _scan_tree(root: Path, exclude=()) -> tuple[list[str], list[tuple[str, Path, os.stat_result]]]:
    if not root.is_dir():
        raise FileNotFoundError(f"Task source directory missing: {root}")
    excluded = set(exclude)
    directories: list[str] = []
    entries: list[tuple[str, Path, os.stat_result]] = []
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if excluded & set(relative.parts):
            continue
        name = relative.as_posix()
        st = path.lstat()
        mode = st.st_mode
        if stat.S_ISLNK(mode):
            raise ValueError(f"Task sources must not contain symlinks: {path}")
        if stat.S_ISDIR(mode):
            directories.append(name)
        elif stat.S_ISREG(mode):
            entries.append((name, path, st))
        else:
            raise ValueError(f"Unsupported task source: {path}")
    return directories, entries


def _hash_entries(
    entries: list[tuple[str, Path, os.stat_result]], *, use_cache: bool = False
) -> dict[str, dict[str, object]]:
    files: dict[str, dict[str, object]] = {}
    if not entries:
        return files

    cutoff_ns = time.time_ns() - _CACHE_MIN_AGE_NS
    conn: sqlite3.Connection | None = None
    if use_cache:
        cache_path = _resolve_cache_path()
        if cache_path is not None:
            conn = _open_digest_cache(cache_path)

    to_hash: list[tuple[str, Path, os.stat_result, bool]] = []
    # Deduplicate hardlinked files (identical dev+ino+size+timestamps) within one scan.
    seen_keys: dict[tuple[int, int, int, int, int], str] = {}
    pending_by_key: dict[tuple[int, int, int, int, int], list[tuple[str, bool]]] = {}

    try:
        for name, path, st in entries:
            executable = bool(st.st_mode & 0o111)
            key = _cache_key(st)
            eligible = use_cache and _is_cache_eligible(st, cutoff_ns)
            if key in seen_keys:
                files[name] = {"sha256": seen_keys[key], "executable": executable}
                continue
            if conn is not None and eligible:
                try:
                    row = conn.execute(
                        "SELECT sha256 FROM file_digests "
                        "WHERE dev=? AND ino=? AND size=? AND mtime_ns=? AND ctime_ns=?",
                        key,
                    ).fetchone()
                except sqlite3.Error:
                    row = None
                if row is not None:
                    digest = str(row[0])
                    seen_keys[key] = digest
                    files[name] = {"sha256": digest, "executable": executable}
                    continue
            if key in pending_by_key:
                pending_by_key[key].append((name, executable))
            else:
                pending_by_key[key] = [(name, executable)]
                to_hash.append((name, path, st, eligible))

        if to_hash:
            if len(to_hash) >= 4:
                workers = min(_MAX_HASH_WORKERS, os.cpu_count() or 4, len(to_hash))
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    digests = list(pool.map(_hash_file, (item[1] for item in to_hash)))
            else:
                digests = [_hash_file(item[1]) for item in to_hash]

            cache_rows: list[tuple[int, int, int, int, int, str]] = []
            for (_name, _path, st, eligible), digest in zip(to_hash, digests, strict=True):
                key = _cache_key(st)
                seen_keys[key] = digest
                for target_name, target_exec in pending_by_key[key]:
                    files[target_name] = {"sha256": digest, "executable": target_exec}
                if conn is not None and eligible:
                    cache_rows.append((*key, digest))

            if conn is not None and cache_rows:
                try:
                    with conn:
                        conn.executemany(
                            "INSERT OR REPLACE INTO file_digests "
                            "(dev, ino, size, mtime_ns, ctime_ns, sha256) "
                            "VALUES (?, ?, ?, ?, ?, ?)",
                            cache_rows,
                        )
                except sqlite3.Error:
                    pass
    finally:
        if conn is not None:
            try:
                conn.close()
            except sqlite3.Error:
                pass

    return {name: files[name] for name, _, _ in entries}


def inventory(root: Path, exclude=(), *, use_cache: bool = False) -> dict:
    """Hash a task source tree, skipping directory names the caller declares as caches.

    A published tree can carry ``__pycache__`` from whoever ran its code last; those bytes depend on
    the interpreter that imported them, so a source record opts out of them by name rather than
    locking them.
    """
    directories, entries = _scan_tree(root, exclude)
    files = _hash_entries(entries, use_cache=use_cache)
    return {"files": files, "directories": directories}


def verify(root: Path, expected: dict, exclude=(), *, use_cache: bool = False) -> None:
    directories, entries = _scan_tree(root, exclude)
    expected_files = expected.get("files", {})
    actual_meta = {name: bool(st.st_mode & 0o111) for name, _, st in entries}

    # Reject layout, file-set, or executable-bit drift before hashing large trees.
    missing_or_extra = sorted(name for name in actual_meta.keys() ^ expected_files.keys())
    if missing_or_extra:
        raise ValueError(f"Task source drift at {root}: {missing_or_extra}")
    exec_changed = sorted(
        name
        for name, is_exec in actual_meta.items()
        if bool(expected_files[name].get("executable", False)) != is_exec
    )
    if exec_changed:
        raise ValueError(f"Task source drift at {root}: {exec_changed}")
    if directories != expected.get("directories", []):
        raise ValueError(f"Task source drift at {root}: directory layout changed")

    actual = {"files": _hash_entries(entries, use_cache=use_cache), "directories": directories}
    if actual != expected:
        changed = sorted(
            name
            for name in actual["files"].keys() | expected_files.keys()
            if actual["files"].get(name) != expected_files.get(name)
        )
        raise ValueError(f"Task source drift at {root}: {changed or 'directory layout changed'}")


def source_records(task: Path) -> dict:
    return json.loads((task / "provenance.json").read_text())["external_sources"]


def resolve_source_path(record: dict, environ: Mapping[str, str] | None = None) -> Path:
    """Resolve an external source root, honoring env overrides before local/shared discovery."""
    return resolve_asset_path(
        record["default_path"],
        env_keys=(*record.get("env_aliases", ()), record["env"]),
        subpath=record.get("subpath", "."),
        environ=environ,
    )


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


def verify_sources(
    task: Path, paths: dict[str, Path] | None = None, *, use_cache: bool = False
) -> dict[str, Path]:
    paths = paths if paths is not None else source_paths(task)
    for name, record in source_records(task).items():
        # Never cache mutable snapshotted code/eval sources; only cache read-only bulk inputs.
        allow_cache = bool(use_cache and not record.get("snapshot", True))
        verify(
            paths[name],
            expected_inventory(task, record),
            record.get("exclude", ()),
            use_cache=allow_cache,
        )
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
        return verify_sources(task, snapshot_paths(task, destination), use_cache=True)
    sources = verify_sources(task, use_cache=True)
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
