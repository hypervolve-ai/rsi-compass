"""Stop writers and clean this phase's websites; never run on a host."""

import json
import os
from pathlib import Path
import signal
import sys
import time


def cleanup_sites():
    """Remove this phase's Docker websites; propagate failures for retry."""
    sites_dir = Path("/opt/cua-sites")
    if sites_dir.is_dir() and str(sites_dir) not in sys.path:
        sys.path.insert(0, str(sites_dir))
    from docker_sites_client import request

    request("cleanup")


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
    if not Path("/run/cua-ready").is_file() or not any(
        p.exists() for p in (Path("/.dockerenv"), Path("/run/.containerenv"))
    ):
        raise RuntimeError("Cleanup requires an exclusive, ready CUA task container")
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
    cleanup_sites()
    if os.environ.get("CUA_PHASE") == "research":
        Path("/app/work/harbor-collection.json").write_text(
            json.dumps({"stopped_pids": targets, "sites_cleaned": True}) + "\n"
        )
    elif Path("/logs/verifier").is_dir():
        Path("/logs/verifier/site-cleanup.json").write_text(
            json.dumps({"sites_cleaned": True}) + "\n"
        )


if __name__ == "__main__":
    main()
