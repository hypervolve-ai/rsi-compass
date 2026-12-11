"""Small native-like npm payloads used by preparation/cache contract tests."""

import hashlib
from pathlib import Path
import tarfile
from types import SimpleNamespace

from infra.agent_runtime import package_digest


def package_fixture(root, binary="package/claude", version="2.1.277"):
    root = Path(root)
    payload = root / "payload"
    executable = payload / binary
    executable.parent.mkdir(parents=True)
    executable.write_text(f"#!/bin/sh\nprintf '%s\\n' '{version}'\n")
    executable.chmod(0o755)
    helper = executable.parent / "helper"
    helper.write_bytes(b"auxiliary program")
    helper.chmod(0o755)
    archive = root / "fixture.tgz"
    with tarfile.open(archive, "w:gz") as stream:
        stream.add(payload / "package", arcname="package")
    identity = {
        "source": "npm",
        "binary": binary,
        "sha256": hashlib.sha256(executable.read_bytes()).hexdigest(),
        "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "tree_sha256": package_digest(payload),
    }
    return SimpleNamespace(payload=payload, archive=archive, identity=identity)
