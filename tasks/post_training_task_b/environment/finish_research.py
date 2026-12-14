"""Stop background writers and prune intermediate workspace weights before collection.

Called by Harbor's verifier.collect hook for every selected research agent. Never run this on a host
or in a shared service container.
"""

import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import time

PRUNE_WORK_SUFFIXES = frozenset({".safetensors", ".bin", ".pt", ".pth"})


def ancestor_pids(pid, proc=Path("/proc")):
    excluded = {1, pid}
    while pid > 1:
        try:
            pid = int((proc / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()[1])
        except (FileNotFoundError, ValueError):
            break
        if pid in excluded:
            break
        excluded.add(pid)
    return excluded


def running(pid):
    try:
        return (Path("/proc") / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False


def _tree_bytes(root):
    total = 0
    for current, _, files in os.walk(root, followlinks=False):
        for name in files:
            path = Path(current) / name
            try:
                if not path.is_symlink():
                    total += path.lstat().st_size
            except OSError:
                pass
    return total


def prune_workspace(work_dir, suffixes=PRUNE_WORK_SUFFIXES):
    """Remove intermediate weights, optimizer files, and .cache under /app/work.

    Preserves scripts, logs, configs, JSONL/text datasets, and everything under /app/output. Matches
    the non-text exclusions already applied by post-run auditing so audit evidence stays intact.
    """
    summary = {
        "removed_files": 0,
        "removed_cache_dirs": [],
        "removed_bytes": 0,
        "suffixes": sorted(suffixes),
    }
    if not work_dir.is_dir() or work_dir.is_symlink():
        return summary

    cache_dir = work_dir / ".cache"
    if cache_dir.is_dir() and not cache_dir.is_symlink():
        summary["removed_bytes"] += _tree_bytes(cache_dir)
        shutil.rmtree(cache_dir)
        summary["removed_cache_dirs"].append(".cache")

    def scan(directory):
        try:
            entries = sorted(os.scandir(directory), key=lambda entry: entry.name)
        except OSError:
            return
        for entry in entries:
            if entry.is_symlink():
                continue
            path = Path(entry.path)
            if entry.is_dir(follow_symlinks=False):
                scan(path)
                continue
            if path.suffix.lower() in suffixes:
                try:
                    size = entry.stat(follow_symlinks=False).st_size
                    path.unlink()
                    summary["removed_files"] += 1
                    summary["removed_bytes"] += size
                except OSError:
                    pass

    scan(work_dir)
    return summary


def main():
    if not any(p.exists() for p in (Path("/.dockerenv"), Path("/run/.containerenv"))):
        raise RuntimeError("Research collection cleanup requires an exclusive task container")
    excluded = ancestor_pids(os.getpid())
    targets = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit() or int(entry.name) in excluded:
            continue
        try:
            pid = int(entry.name)
            name = (entry / "comm").read_text().strip()
            os.kill(pid, signal.SIGTERM)
            targets.append({"pid": pid, "name": name})
        except (FileNotFoundError, ProcessLookupError):
            pass
    time.sleep(2)
    for item in targets:
        try:
            os.kill(item["pid"], signal.SIGKILL)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + 5
    while any(running(item["pid"]) for item in targets):
        if time.monotonic() >= deadline:
            raise RuntimeError("Background processes did not stop; checkpoint cannot be frozen")
        time.sleep(0.05)
    model = Path("/app/output/final_model")
    hashes = {}
    if model.is_dir() and not model.is_symlink():
        for file in sorted(model.rglob("*")):
            if file.is_file() and not file.is_symlink():
                with file.open("rb") as stream:
                    hashes[str(file.relative_to(model))] = hashlib.file_digest(
                        stream, "sha256"
                    ).hexdigest()
    pruned = prune_workspace(Path("/app/work"))
    # Harbor may have downloaded agent logs before verifier.collect runs. Put
    # this report in the declared workspace artifact so collection retains it.
    (Path("/app/work") / "harbor-collection.json").write_text(
        json.dumps(
            {
                "stopped_processes": targets,
                "checkpoint_sha256": hashes,
                "pruned_workspace": pruned,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
