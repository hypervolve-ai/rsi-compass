#!/usr/bin/env python3
"""Run a process group on exclusively leased GPUs already assigned to this container."""

import argparse
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def acquire(devices, count, directory):
    while True:
        held = []
        for device in devices:
            stream = (directory / device).open("a")
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                stream.close()
                continue
            held.append((device, stream))
            if len(held) == count:
                return held
        for _, stream in held:
            stream.close()
        time.sleep(0.2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", type=int)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("Provide -- COMMAND ...")
    devices = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], text=True
    ).split()
    count = args.gpus if args.gpus is not None else len(devices)
    if not 1 <= count <= len(devices):
        parser.error(f"--gpus must be between 1 and {len(devices)}")
    process = None

    def stop(signum, _frame):
        if process is not None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            except ProcessLookupError:
                pass
        raise SystemExit(128 + signum)

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, stop)
    directory = Path("/run/jev-gpu-leases")
    directory.mkdir(exist_ok=True, mode=0o777)
    held = acquire(devices, count, directory)
    try:
        process = subprocess.Popen(
            command,
            start_new_session=True,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(d for d, _ in held)},
        )
        return process.wait()
    finally:
        if process is not None:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        for _, stream in held:
            stream.close()


if __name__ == "__main__":
    sys.exit(main())
