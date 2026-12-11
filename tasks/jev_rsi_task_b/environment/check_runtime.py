"""Check the read-only Valen interpreter without importing a submitted model."""

import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys

expected = json.loads(Path("/opt/runtime.json").read_text())
actual = {name: importlib.metadata.version(name) for name in expected["packages"]}
if actual != expected["packages"] or sys.version_info[:2] != (3, 12):
    raise RuntimeError(f"Valen runtime changed: {actual}, Python {sys.version}")
with Path(sys.executable).open("rb") as stream:
    binary = hashlib.file_digest(stream, "sha256").hexdigest()
if binary != expected["python_sha256"]:
    raise RuntimeError("Valen Python binary changed")
Path("/opt/runtime-observed.json").write_text(
    json.dumps({"python": sys.version, "packages": actual, "python_sha256": binary}, indent=2)
)
Path("/run/jev-ready").touch()
