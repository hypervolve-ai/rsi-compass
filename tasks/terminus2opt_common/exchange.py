"""Request/reply transport between outer Harbor containers and the host supervisor."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import re
import stat
import tempfile
import time
from typing import Any
from uuid import uuid4

REQUEST_NAME = re.compile(r"[0-9a-f]{32}\.request")
REQUEST_LIMIT = 16384


def publish(path: Path, data: Any) -> None:
    with tempfile.NamedTemporaryFile(
        mode="w", dir=path.parent, delete=False, encoding="utf-8"
    ) as output:
        temporary = Path(output.name)
        try:
            json.dump(data, output, allow_nan=False)
            output.close()
            temporary.chmod(0o644)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def request(root: Path, message: dict[str, Any], timeout: int) -> dict[str, Any]:
    request_id = uuid4().hex
    publish(root / "in" / f"{request_id}.request", message)
    response = root / "out" / f"{request_id}.json"
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            return json.loads(response.read_bytes())
        except FileNotFoundError:
            time.sleep(0.15)
    raise TimeoutError("The Terminus2OPT evaluator did not respond within the phase budget")


def create(root: Path) -> None:
    inbox = root / "in"
    inbox.mkdir(parents=True, exist_ok=True)
    inbox.chmod(0o733)
    (root / "out").mkdir(exist_ok=True)


def take(path: Path) -> dict[str, Any]:
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as stream:
            entry = os.fstat(stream.fileno())
            if not stat.S_ISREG(entry.st_mode) or entry.st_nlink != 1:
                raise ValueError("Expected a plain request file")
            data = stream.read(REQUEST_LIMIT + 1)
        if len(data) > REQUEST_LIMIT:
            raise ValueError("Request exceeds the transport size limit")
        return json.loads(data)
    finally:
        try:
            path.unlink(missing_ok=True)
        except IsADirectoryError:
            pass


async def serve(root: Path, handler) -> None:
    while True:
        for path in sorted((root / "in").iterdir()):
            if not REQUEST_NAME.fullmatch(path.name):
                continue
            response = root / "out" / f"{path.stem}.json"
            try:
                message = take(path)
            except FileNotFoundError:
                continue
            except (OSError, ValueError, RecursionError):
                publish(response, {"error": "Invalid evaluation request"})
                continue
            if not response.exists():
                publish(response, await handler(message))
        await asyncio.sleep(0.15)
