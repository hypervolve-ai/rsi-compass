"""Bounded, redacted, read-only snapshots of evidence explicitly selected by a caller."""

import hashlib
from pathlib import Path

from infra.agent_runtime import tree_digest, write_identity


MAX_FILE = 2 * 1024**2
MAX_EVIDENCE = 32 * 1024**2


def within_root(path, root):
    path, root = Path(path), Path(root)
    try:
        relative = path.relative_to(root)
    except ValueError:
        return False
    return (
        ".." not in relative.parts
        and path.resolve().is_relative_to(root.resolve())
        and not any((root / part).is_symlink() for part in (relative, *relative.parents))
    )


class EvidenceSnapshot:
    def __init__(
        self, source, destination, *, secrets=(), max_file=MAX_FILE, max_total=MAX_EVIDENCE
    ):
        self.source, self.destination = Path(source), Path(destination)
        self.secrets, self.max_file, self.max_total = tuple(secrets), max_file, max_total
        self.files, self.omitted, self.total = {}, [], 0
        self.frozen = False
        self.destination.mkdir(parents=True, exist_ok=False)

    def _relative(self, relative):
        if self.frozen:
            raise ValueError("Evidence snapshot is already frozen")
        relative = Path(relative)
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or relative == Path(".")
            or relative.parts[0] == "evidence.json"
        ):
            raise ValueError(f"Unsafe or reserved evidence output path: {relative}")
        if str(relative) in self.files:
            raise ValueError(f"Duplicate evidence output path: {relative}")
        return relative

    def omit(self, relative):
        self.omitted.append(str(self._relative(relative)))

    def _reject(self, relative, required, reason):
        if required:
            raise ValueError(f"Required evolution evidence {reason}: {relative}")
        self.omit(relative)

    def copy(self, source, relative, *, required=False):
        """Copy a selected text file, returning original text for task-owned validation."""
        source, relative = Path(source), self._relative(relative)
        if not within_root(source, self.source) or not source.is_file():
            self._reject(relative, required, "is missing or unsafe")
            return None
        if source.stat().st_size > (self.max_total if required else self.max_file):
            self._reject(relative, required, "exceeds the evidence limit")
            return None
        try:
            text = source.read_text()
        except UnicodeError:
            self._reject(relative, required, "is not text")
            return None
        return text if self.add_text(relative, text, required=required) else None

    def add_text(self, relative, text, *, required=False):
        relative = self._relative(relative)
        for secret in self.secrets:
            text = text.replace(secret, "[REDACTED]")
        size = len(text.encode("utf-8"))
        if (
            size > (self.max_total if required else self.max_file)
            or self.total + size > self.max_total
        ):
            self._reject(relative, required, "exceeds the evidence limit")
            return False
        target = self.destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
        self.files[str(relative)] = hashlib.sha256(target.read_bytes()).hexdigest()
        self.total += size
        return True

    def freeze(self, **metadata):
        if self.frozen:
            raise ValueError("Evidence snapshot is already frozen")
        if {"files", "omitted", "tree_sha256"} & metadata.keys():
            raise ValueError("Evidence metadata cannot override file identity")
        record = {"files": self.files, "omitted": self.omitted, **metadata}
        write_identity(self.destination / "evidence.json", record)
        # The runtime additionally mounts this directory read-only, including for root exec.
        for path in self.destination.rglob("*"):
            path.chmod(0o555 if path.is_dir() else 0o444)
        self.destination.chmod(0o555)
        self.frozen = True
        return {"tree_sha256": tree_digest(self.destination), **record}
