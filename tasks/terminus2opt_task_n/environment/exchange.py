"""Container-side request/reply helper for the phase-scoped host exchange mount."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import time
from typing import Any
from uuid import uuid4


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
