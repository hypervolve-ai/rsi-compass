#!/usr/bin/env python3
"""Stop background writers in this trial's exclusive container before the submission is collected.

Called by Harbor's `verifier.collect` hook. A research system may still be writing model files when
its budget ends; collecting a half-written submission would score something the agent never
finished. This stops every process it did not descend from, then digests `/app/output` so the scored
submission can be bound to what was collected.

Never run this on a host or in a shared service container.
"""

import hashlib
import json
import os
from pathlib import Path
import signal
import time

OUTPUT = Path("/app/output")
WORK = Path("/app/work")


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


def digests(root: Path) -> dict:
    if root.is_symlink() or not root.is_dir():
        return {}
    result = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink() or not path.is_file():
            continue
        with path.open("rb") as stream:
            result[str(path.relative_to(root))] = hashlib.file_digest(stream, "sha256").hexdigest()
    return result


def main():
    if not any(path.exists() for path in (Path("/.dockerenv"), Path("/run/.containerenv"))):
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
            raise RuntimeError("Background processes did not stop; the submission cannot be frozen")
        time.sleep(0.05)
    # Harbor may already have downloaded the agent logs, so this receipt goes into the declared
    # workspace artifact where collection still picks it up.
    (WORK / "harbor-collection.json").write_text(
        json.dumps(
            {"stopped_processes": targets, "submission_sha256": digests(OUTPUT)},
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
