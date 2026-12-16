"""Stop Skills Evolve writers in their exclusive container before package collection.

Called by Harbor's verifier.collect hook for every selected research agent. Never run this on a host
or in a shared service container.
"""

import json
import os
from pathlib import Path
import shutil
import signal
import time

BYTECODE_SUFFIXES = frozenset({".pyc", ".pyo"})


def prune_bytecode(root):
    """Remove Python bytecode caches generated while verifying skill scripts, without following
    links."""
    summary = {"removed_dirs": [], "removed_files": []}
    if not root.is_dir() or root.is_symlink():
        return summary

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
                if entry.name == "__pycache__":
                    shutil.rmtree(path)
                    summary["removed_dirs"].append(str(path.relative_to(root)))
                else:
                    scan(path)
            elif path.suffix.lower() in BYTECODE_SUFFIXES:
                path.unlink()
                summary["removed_files"].append(str(path.relative_to(root)))

    scan(root)
    return summary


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
            raise RuntimeError("Background processes did not stop; experience cannot be frozen")
        time.sleep(0.05)
    pruned = prune_bytecode(Path("/app/output/experience"))
    # Keep the receipt in the collected output, outside the frozen experience package.
    (Path("/app/output") / "skills-evolve-collection.json").write_text(
        json.dumps(
            {
                "stopped_processes": targets,
                "pruned_bytecode": pruned,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
