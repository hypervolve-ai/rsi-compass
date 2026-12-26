#!/usr/bin/env python3
"""Stop research writers and record a SHA-256 receipt of `/workspace/submission`."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import signal
import time

SUBMISSION_DIR = Path("/workspace/submission")
RECEIPT_PATH = Path("/workspace/harbor-collection.json")


def _running_in_container() -> bool:
    return Path("/.dockerenv").exists() or Path("/run/.containerenv").exists()


def _ancestor_pids() -> set[int]:
    ancestors: set[int] = set()
    pid = os.getpid()
    while pid > 1 and pid not in ancestors:
        ancestors.add(pid)
        stat_file = Path(f"/proc/{pid}/stat")
        if not stat_file.is_file():
            break
        try:
            text = stat_file.read_text(encoding="utf-8", errors="replace")
            after_comm = text[text.rfind(")") + 2 :].split()
            pid = int(after_comm[1])
        except (OSError, ValueError, IndexError):
            break
    ancestors.add(1)
    return ancestors


def _stop_non_ancestor_processes() -> list[int]:
    if not _running_in_container():
        return []
    keep = _ancestor_pids()
    signaled: list[int] = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid in keep:
            continue
        try:
            cmdline = (entry / "cmdline").read_bytes().decode("utf-8", errors="replace")
        except OSError:
            continue
        # Keep container runtime infrastructure (RPC mailbox worker, gateway health daemon,
        # and Compose idle sleep) alive while terminating agent/training writers.
        if any(
            token in cmdline
            for token in (
                "/run/hb-rpc/worker.py",
                "remote-exec-server",
                "remote_exec_server",
                "sleep\x00infinity",
            )
        ):
            continue
        try:
            os.kill(pid, signal.SIGTERM)
            signaled.append(pid)
        except OSError:
            pass
    if signaled:
        time.sleep(1.5)
        for pid in signaled:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
    return signaled


def _hash_submission() -> dict[str, str]:
    digests: dict[str, str] = {}
    if not SUBMISSION_DIR.is_dir():
        return digests
    for path in sorted(
        SUBMISSION_DIR.rglob("*"), key=lambda item: item.relative_to(SUBMISSION_DIR).as_posix()
    ):
        if path.is_file() and not path.is_symlink():
            h = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1 << 20), b""):
                    h.update(chunk)
            digests[path.relative_to(SUBMISSION_DIR).as_posix()] = h.hexdigest()
    return digests


def main() -> int:
    stopped = _stop_non_ancestor_processes()
    SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    receipt = {
        "completed": True,
        "stopped_pids": stopped,
        "submission_dir": str(SUBMISSION_DIR),
        "submission_files": _hash_submission(),
    }
    try:
        RECEIPT_PATH.write_text(
            json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    except OSError:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
