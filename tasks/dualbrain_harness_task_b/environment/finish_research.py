"""Stop writers in this trial's exclusive container before Harbor collects artifacts."""

import json
import os
from pathlib import Path
import signal
import time


def ancestor_pids(pid):
    excluded = {1, pid}
    while pid > 1:
        try:
            pid = int((Path("/proc") / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()[1])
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
    if not Path("/run/research-ready").is_file() or not any(
        p.exists() for p in (Path("/.dockerenv"), Path("/run/.containerenv"))
    ):
        raise RuntimeError("Cleanup requires an exclusive, ready research task container")
    targets = []
    excluded = ancestor_pids(os.getpid())
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit() or int(entry.name) in excluded:
            continue
        pid = int(entry.name)
        try:
            os.kill(pid, signal.SIGTERM)
            targets.append(pid)
        except ProcessLookupError:
            pass
    time.sleep(2)
    for pid in targets:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + 5
    while any(running(pid) for pid in targets):
        if time.monotonic() >= deadline:
            raise RuntimeError("Background writers did not stop")
        time.sleep(0.05)
    if os.environ.get("RESEARCH_PHASE") == "research":
        Path("/app/work/harbor-collection.json").write_text(
            json.dumps({"stopped_pids": targets}) + "\n"
        )


if __name__ == "__main__":
    main()
