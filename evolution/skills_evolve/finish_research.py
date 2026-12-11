"""Stop Skills Evolve writers in their exclusive container before package collection.

Called by Harbor's verifier.collect hook for every selected research agent. Never run this on a host
or in a shared service container.
"""

import json
import os
from pathlib import Path
import signal
import time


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
    # Keep the receipt in the collected output, outside the frozen experience package.
    (Path("/app/output") / "skills-evolve-collection.json").write_text(
        json.dumps(
            {
                "stopped_processes": targets,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
