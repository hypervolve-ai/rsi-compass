"""Mutable candidate genome operations, template rendering, and ExperienceSpec freezing.

Each evolution node owns a self-contained genome directory:

    genome/
      experience/        # Optional ExperienceSpec tree (CLAUDE.md or AGENTS.md + skills/)
      improve.md         # Optional self-editable meta-improvement prompt (used by hyperagent)

Keeping ``experience/`` as a standard ``ExperienceSpec`` subtree guarantees full compatibility with
all standalone task launchers and both ``PreparedClaude`` and ``PreparedCodex`` without altering
``infra/`` contracts, while keeping ``improve.md`` beside it allows hyperagent nodes to evolve
their own improvement instructions while remaining inert during task evaluation.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import re
import shutil

from evolution.skills_evolve.evidence import MAX_EVIDENCE
from evolution.skills_evolve.runtime import BYTECODE_SUFFIXES, freeze_experience
from infra.agent_runtime import ExperienceSpec, tree_digest

EXPERIENCE_DIR = "experience"
IMPROVE_FILE = "improve.md"
MAX_GENOME_FILES = 200
MAX_IMPROVE_BYTES = 256 * 1024

_PLACEHOLDER_RE = re.compile(r"\{\{([a-z_][a-z0-9_]*)\}\}")

TEMPLATE_PLACEHOLDERS: frozenset[str] = frozenset(
    {
        "archive",
        "cells",
        "family",
        "guidance",
        "history",
        "hours_left",
        "instruction_file",
        "node_id",
        "note",
        "parent",
        "parent_trial",
        "parents",
        "reward",
        "task_name",
    }
)


def _ignore_bytecode(directory: str, names: list[str]) -> set[str]:
    root = Path(directory)
    ignored: set[str] = set()
    for name in names:
        path = root / name
        if path.is_symlink():
            continue
        if (name == "__pycache__" and path.is_dir()) or (
            path.is_file() and path.suffix.lower() in BYTECODE_SUFFIXES
        ):
            ignored.add(name)
    return ignored


def render_template(template: str, values: dict[str, str]) -> str:
    """Substitute ``{{name}}`` placeholders strictly; reject any unknown placeholder name."""
    unknown: list[str] = []

    def replace(match: re.Match[str]) -> str:
        name = match.group(1)
        if name not in values:
            unknown.append(name)
            return match.group(0)
        return values[name]

    rendered = _PLACEHOLDER_RE.sub(replace, template)
    if unknown:
        names = ", ".join(sorted(set(unknown)))
        raise ValueError(f"Unknown template placeholder(s): {names}")
    return rendered


def validate_improve_template(
    path: Path, *, allowed_placeholders: frozenset[str] = TEMPLATE_PLACEHOLDERS
) -> str | None:
    """Check that ``improve.md`` exists, is non-empty UTF-8 text, and renders cleanly."""
    path = Path(path)
    if path.is_symlink():
        return "improve.md may not be a symlink"
    if not path.is_file():
        return "missing improve.md"
    if path.stat().st_size > MAX_IMPROVE_BYTES:
        return f"improve.md exceeds {MAX_IMPROVE_BYTES} bytes"
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return "improve.md is not valid UTF-8 text"
    if not text.strip():
        return "improve.md is empty"
    try:
        render_template(text, {key: "" for key in allowed_placeholders})
    except ValueError as error:
        return str(error)
    return None


def _file_hashes(root: Path) -> dict[str, str]:
    root = Path(root)
    if not root.is_dir():
        return {}
    hashes: dict[str, str] = {}
    for path in sorted(root.rglob("*"), key=lambda item: item.relative_to(root).as_posix()):
        if path.is_symlink():
            raise ValueError(f"Genome may not contain symlinks: {path.relative_to(root)}")
        if path.is_file():
            rel = path.relative_to(root).as_posix()
            hashes[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def genome_digest(root: Path) -> str:
    """Return a deterministic SHA-256 digest of a node's genome directory."""
    return tree_digest(Path(root))


def diff_genomes(base: Path, head: Path) -> list[str]:
    """Return sorted relative file paths that were added, modified, or deleted between genomes."""
    before = _file_hashes(base)
    after = _file_hashes(head)
    all_keys = sorted(set(before) | set(after))
    return [key for key in all_keys if before.get(key) != after.get(key)]


def outside_genome_scope(genome: Path, *, allow_improve_md: bool) -> list[str]:
    """Return sorted relative paths in ``genome`` that lie outside its allowed layout."""
    genome = Path(genome)
    outside: list[str] = []
    for path in sorted(genome.rglob("*"), key=lambda item: item.relative_to(genome).as_posix()):
        rel = path.relative_to(genome)
        if not path.is_file() and not path.is_symlink():
            continue
        posix = rel.as_posix()
        if rel.parts[0] == EXPERIENCE_DIR:
            continue
        if allow_improve_md and posix == IMPROVE_FILE:
            continue
        outside.append(posix)
    return outside


def has_experience_files(genome: Path) -> bool:
    """Return True when ``genome/experience`` holds at least one regular file or symlink."""
    exp = Path(genome) / EXPERIENCE_DIR
    if not exp.is_dir():
        return False
    return any(path.is_file() or path.is_symlink() for path in exp.rglob("*"))


def validate_genome(
    genome: Path,
    *,
    instruction_file: str,
    allow_improve_md: bool,
    require_improve_md: bool,
    require_experience: bool = False,
) -> str | None:
    """Validate genome boundaries, experience package contract, and optional improve.md."""
    genome = Path(genome)
    if genome.is_symlink() or not genome.is_dir():
        return "genome directory is missing"

    for path in sorted(genome.rglob("*"), key=lambda item: item.relative_to(genome).as_posix()):
        if path.is_symlink():
            return f"genome contains symlink: {path.relative_to(genome).as_posix()}"

    outside = outside_genome_scope(genome, allow_improve_md=allow_improve_md)
    if outside:
        return (
            f"changes {len(outside)} path(s) outside allowed genome scope: {', '.join(outside[:5])}"
        )

    files = [path for path in genome.rglob("*") if path.is_file()]
    if len(files) > MAX_GENOME_FILES:
        return f"genome exceeds {MAX_GENOME_FILES} files"
    total_bytes = sum(path.stat().st_size for path in files)
    if total_bytes > MAX_EVIDENCE:
        return "genome exceeds the 32 MiB package size limit"

    for path in files:
        try:
            path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            return (
                f"genome contains binary or non-UTF-8 file: {path.relative_to(genome).as_posix()}"
            )

    if require_improve_md:
        improve_error = validate_improve_template(genome / IMPROVE_FILE)
        if improve_error is not None:
            return f"invalid improve.md: {improve_error}"
    elif allow_improve_md and (genome / IMPROVE_FILE).exists():
        improve_error = validate_improve_template(genome / IMPROVE_FILE)
        if improve_error is not None:
            return f"invalid improve.md: {improve_error}"

    exp_dir = genome / EXPERIENCE_DIR
    if has_experience_files(genome):
        exp_files = sorted(
            path.relative_to(exp_dir).as_posix() for path in exp_dir.rglob("*") if path.is_file()
        )
        expected_root = instruction_file
        other_root = "AGENTS.md" if expected_root == "CLAUDE.md" else "CLAUDE.md"
        if other_root in exp_files:
            return f"experience contains {other_root}, expected {expected_root}"
        if expected_root not in exp_files:
            return f"experience is missing required root instruction file {expected_root}"
        invalid_paths = [
            name for name in exp_files if name != expected_root and not name.startswith("skills/")
        ]
        if invalid_paths:
            return f"experience may only hold {expected_root} and skills/: {invalid_paths[:5]}"
    elif require_experience:
        return f"experience directory is empty; expected {instruction_file}"

    return None


def init_root_genome(
    destination: Path,
    *,
    initial_experience: Path | None = None,
    improve_template: str | None = None,
) -> Path:
    """Create the root node's genome directory (empty baseline or seeded experience/improve.md)."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    exp_dest = destination / EXPERIENCE_DIR
    if initial_experience is not None:
        source = Path(initial_experience)
        if source.is_symlink() or not source.is_dir():
            raise ValueError(f"Initial experience directory not found: {source}")
        shutil.copytree(source, exp_dest, symlinks=True, ignore=_ignore_bytecode)
        _make_writable(exp_dest)
    else:
        exp_dest.mkdir()
    if improve_template is not None:
        (destination / IMPROVE_FILE).write_text(improve_template, encoding="utf-8")
    return destination


def fork_genome(parent_genome: Path, destination: Path) -> Path:
    """Copy a parent's genome tree into a fresh writable draft directory."""
    parent_genome, destination = Path(parent_genome), Path(destination)
    if parent_genome.is_symlink() or not parent_genome.is_dir():
        raise ValueError(f"Parent genome is missing: {parent_genome}")
    shutil.copytree(parent_genome, destination, symlinks=True, ignore=_ignore_bytecode)
    _make_writable(destination)
    (destination / EXPERIENCE_DIR).mkdir(exist_ok=True)
    return destination


def prune_genome_bytecode(genome: Path) -> None:
    """Remove Python bytecode caches inside ``genome`` without following symlinks."""
    genome = Path(genome)
    if genome.is_symlink() or not genome.is_dir():
        return
    # Walk depth-first and never touch symlinks so link checks still reject symlinked __pycache__.
    for cache_dir in sorted(genome.rglob("__pycache__"), reverse=True):
        if cache_dir.is_symlink() or not cache_dir.is_dir():
            continue
        if any(
            parent.is_symlink() for parent in cache_dir.parents if parent.is_relative_to(genome)
        ):
            continue
        shutil.rmtree(cache_dir)
    for path in sorted(genome.rglob("*")):
        if path.is_symlink() or not path.is_file():
            continue
        if any(parent.is_symlink() for parent in path.parents if parent.is_relative_to(genome)):
            continue
        if path.suffix.lower() in BYTECODE_SUFFIXES:
            path.unlink()


def freeze_genome_readonly(genome: Path) -> str:
    """Make a submitted genome directory read-only and return its tree SHA-256."""
    genome = Path(genome)
    prune_genome_bytecode(genome)
    digest = genome_digest(genome)
    for path in genome.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"Genome may not contain symlinks: {path.relative_to(genome)}")
        path.chmod(0o555 if path.is_dir() or path.stat().st_mode & 0o111 else 0o444)
    genome.chmod(0o555)
    return digest


def freeze_node_experience(genome: Path, destination: Path) -> dict[str, str] | None:
    """Freeze ``genome/experience`` into a verified read-only ExperienceSpec descriptor.

    Returns ``None`` when ``genome/experience`` contains no files (e.g. an unmodified baseline root
    or a hyperagent mutation that only edited ``improve.md``).
    """
    genome, destination = Path(genome), Path(destination)
    if not has_experience_files(genome):
        return None
    descriptor = freeze_experience(genome / EXPERIENCE_DIR, destination)
    ExperienceSpec(**descriptor).verify()
    return descriptor


def _make_writable(root: Path) -> None:
    root.chmod(0o755)
    for path in root.rglob("*"):
        if path.is_symlink():
            continue
        if path.is_dir():
            path.chmod(0o755)
        else:
            mode = path.stat().st_mode
            path.chmod(0o755 if mode & 0o111 else 0o644)
