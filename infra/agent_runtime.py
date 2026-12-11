"""Validated executable artifacts and an atomic, process-safe host preparation cache."""

import asyncio
from contextlib import asynccontextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tarfile
import tempfile

from pydantic import BaseModel, ConfigDict, Field, model_validator


DEFAULT_CACHE = Path(__file__).resolve().parents[1] / ".runs/agent-cache"
CLI_ARTIFACTS = json.loads(Path(__file__).with_name("agent_cli_artifacts.json").read_text())
DEFAULT_CLAUDE_VERSION = CLI_ARTIFACTS["claude-code"]["version"]
DEFAULT_CLAUDE_SHA256 = CLI_ARTIFACTS["claude-code"]["sha256"]
DEFAULT_CODEX_VERSION = CLI_ARTIFACTS["codex"]["version"]


def tree_digest(root: Path) -> str:
    """Digest of a directory's regular files and their relative paths, independent of mtime.

    Symlinks are refused rather than followed, so the digest always describes the bytes that will be
    copied and a link cannot redirect a frozen snapshot to content outside it.
    """
    root = Path(root)
    combined = hashlib.sha256()
    for path in sorted(root.rglob("*"), key=lambda item: str(item.relative_to(root))):
        if path.is_symlink():
            raise ValueError(f"Snapshot may not contain links: {path.relative_to(root)}")
        if path.is_file():
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            combined.update(str(path.relative_to(root)).encode() + b"\0" + digest.encode() + b"\n")
    return combined.hexdigest()


class ExperienceSpec(BaseModel):
    """A frozen instruction file and optional skills, pinned by tree digest."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)
    path: Path
    tree_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    def instruction_file(self) -> str:
        entries = [name for name in ("CLAUDE.md", "AGENTS.md") if (self.path / name).is_file()]
        if len(entries) != 1:
            raise ValueError(
                f"Experience package must contain exactly one of CLAUDE.md or AGENTS.md: {self.path}"
            )
        return entries[0]

    def verify(self) -> list[str]:
        """Check the package on the host and return its file list."""
        root = Path(self.path)
        instruction = self.instruction_file()
        files = sorted(str(path.relative_to(root)) for path in root.rglob("*") if path.is_file())
        outside = [name for name in files if name != instruction and not name.startswith("skills/")]
        if outside:
            raise ValueError(
                f"Experience package may only hold CLAUDE.md or AGENTS.md and skills/: {outside}"
            )
        actual = tree_digest(root)
        if actual != self.tree_sha256:
            raise ValueError(
                f"Experience package changed after it was frozen: {root}\n"
                f"  expected {self.tree_sha256}\n  found    {actual}"
            )
        return files


class RuntimeSpec(BaseModel):
    """Pinned npm archive, executable and complete payload identities."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)
    sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    archive_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    tree_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    cache_dir: Path = DEFAULT_CACHE

    @model_validator(mode="after")
    def validate_cache(self):
        for name in ("sha256", "archive_sha256", "tree_sha256"):
            if name in self.model_fields_set and getattr(self, name) is None:
                raise ValueError(f"{name} cannot be null")
        if not self.cache_dir.is_absolute():
            raise ValueError(
                "Cache path must be absolute; task launchers resolve config-relative paths"
            )
        return self


def resolve_runtime(options, harness):
    """Fill the reviewed default lock; require a complete identity for another version."""
    if options.skip_install:
        raise ValueError(
            "Omit skip_install: preparation automatically reuses verified installations"
        )
    default = CLI_ARTIFACTS[harness]
    if options.version is None:
        options.version = default["version"]
    if not re.fullmatch(r"\d+\.\d+\.\d+(?:-[A-Za-z0-9.-]+)?", options.version):
        raise ValueError("Preparation requires a pinned CLI version")
    fields = ("sha256", "archive_sha256", "tree_sha256")
    if options.version != default["version"] and any(
        getattr(options.runtime, name) is None for name in fields
    ):
        raise ValueError(
            "A custom CLI version requires runtime sha256, archive_sha256 and tree_sha256"
        )
    for name in fields:
        if getattr(options.runtime, name) is None:
            setattr(options.runtime, name, default[name])
    return options


def npm_artifact(harness, version):
    """Platform packages used by the official npm CLI entry points on Linux x86_64."""
    artifact = {**CLI_ARTIFACTS[harness], "version": version}
    artifact["npm_version"] = version + ("-linux-x64" if harness == "codex" else "")
    package = artifact["npm_package"]
    artifact["url"] = (
        f"https://registry.npmjs.org/{package}/-/{package.rsplit('/', 1)[-1]}-"
        f"{artifact['npm_version']}.tgz"
    )
    return artifact


def package_digest(root):
    """Bind all payload files and executable bits, including Codex resource programs."""
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Agent package must be a regular directory")
    combined = hashlib.sha256()
    for path in sorted(root.rglob("*"), key=lambda item: item.relative_to(root).as_posix()):
        if path.is_symlink() or not (path.is_dir() or path.is_file()):
            raise ValueError("Agent package contains a link or special file")
        if path.is_file():
            combined.update(
                path.relative_to(root).as_posix().encode()
                + b"\0"
                + file_hash(path).encode()
                + b"\0"
                + str(bool(path.stat().st_mode & 0o111)).encode()
                + b"\n"
            )
    return combined.hexdigest()


def verify_package(root, identity):
    if package_digest(root) != identity["tree_sha256"]:
        raise ValueError("Agent package tree SHA-256 differs from the requested artifact")
    verify_file(Path(root) / identity["binary"], identity["sha256"])


def unpack_package(archive, destination, identity):
    verify_file(archive, identity["archive_sha256"])
    with tarfile.open(archive, "r:gz") as stream:
        for member in stream.getmembers():
            path = Path(member.name)
            if path.is_absolute() or ".." in path.parts or not (member.isfile() or member.isdir()):
                raise ValueError("Unsafe npm package member")
        stream.extractall(destination, filter="data")
    verify_package(destination, identity)


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_file(path, expected):
    path = Path(path)
    if not path.is_file() or path.is_symlink() or file_hash(path) != expected:
        raise ValueError("Agent executable is missing, linked or has an unexpected SHA-256")


@asynccontextmanager
async def cache_lock(path):
    with path.open("a") as stream:
        while True:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                await asyncio.sleep(0.05)
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


async def _complete_io(function, *args):
    # A cancelled to_thread continues writing. Wait before removing its private staging tree.
    task = asyncio.create_task(asyncio.to_thread(function, *args))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        try:
            await task
        except Exception:
            pass  # Cancellation remains the primary failure; the caller removes staging.
        raise


async def cached_package(cache_dir, identity, prepare):
    """Publish a complete npm payload atomically; check every file on each cache hit."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    destination = cache_dir / key
    async with cache_lock(cache_dir / (key + ".lock")):
        payload = destination / "payload"
        if destination.exists() or destination.is_symlink():
            if (
                destination.is_symlink()
                or json.loads((destination / "identity.json").read_text()) != identity
            ):
                raise ValueError("Agent cache identity differs from the requested artifact")
            await _complete_io(verify_file, destination / "package.tgz", identity["archive_sha256"])
            await _complete_io(verify_package, payload, identity)
            return payload, True
        staging = Path(tempfile.mkdtemp(prefix=".prepare-", dir=cache_dir))
        try:
            candidate = staging / "package.tgz"
            await prepare(candidate)
            await _complete_io(unpack_package, candidate, staging / "payload", identity)
            (staging / "identity.json").write_text(json.dumps(identity, indent=2) + "\n")
            os.replace(staging, destination)
        finally:
            if staging.exists():
                shutil.rmtree(staging)
        return payload, False


def write_identity(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write("\n")
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
