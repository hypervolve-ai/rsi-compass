"""Enforce public open-source sanitization and Markdown link integrity across the repository."""

from __future__ import annotations

from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
SELF_REL = "tests/test_public_sanitization.py"


# Generic public-repository hygiene rules (no personal paths, leaked credentials,
# cloud VPC registry endpoints, or legacy project naming).
FORBIDDEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("personal_host_path", re.compile(r"(?:/hypervolve/user/|/Users/[A-Za-z0-9._-]+/)")),
    ("cloud_vpc_registry", re.compile(r"\bregistry-vpc\.[a-z0-9.-]+", re.IGNORECASE)),
    (
        "hardcoded_secret_token",
        re.compile(
            r"(?:"
            r"\bsk-[A-Za-z0-9_-]{24,}"
            r"|\bhf_[A-Za-z0-9]{20,}"
            r"|\bghp_[A-Za-z0-9]{20,}"
            r"|\bgithub_pat_[A-Za-z0-9_]{20,}"
            r"|\bAKIA[0-9A-Z]{16}"
            r"|-----BEGIN [A-Z ]*PRIVATE KEY-----"
            r")"
        ),
    ),
    ("legacy_brand_name", re.compile(r"\bHyperVolve Bench\b")),
    ("internal_gpu_sku", re.compile(r"\bL20Z\b")),
)

FENCED_CODE_RE = re.compile(r"^```.*?^```[ \t]*$", re.MULTILINE | re.DOTALL)
INLINE_CODE_RE = re.compile(r"`[^`]*`")
MD_LINK_RE = re.compile(r"(?<!!)\[[^\]]+\]\(([^)\s]+)(?:\s+[\"'][^\"']*[\"'])?\)")
HEADING_RE = re.compile(r"^#{1,6}\s+(.+?)\s*$", re.MULTILINE)


def _repo_files() -> list[str]:
    tracked = subprocess.check_output(["git", "ls-files"], cwd=ROOT, text=True).splitlines()
    untracked = subprocess.check_output(
        ["git", "ls-files", "--others", "--exclude-standard"], cwd=ROOT, text=True
    ).splitlines()
    return sorted({f for f in (*tracked, *untracked) if f})


def _github_slug(heading: str) -> str:
    text = re.sub(r"`([^`]*)`", r"\1", heading)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"[*_~]", "", text)
    text = text.strip().lower()
    text = re.sub(r"[^\w\s-]", "", text)
    text = re.sub(r"\s+", "-", text)
    return text


def _heading_slugs(md_path: Path) -> set[str]:
    raw = FENCED_CODE_RE.sub("", md_path.read_text(encoding="utf-8"))
    counts: dict[str, int] = {}
    slugs: set[str] = set()
    for match in HEADING_RE.finditer(raw):
        base = _github_slug(match.group(1))
        idx = counts.get(base, 0)
        counts[base] = idx + 1
        slugs.add(base if idx == 0 else f"{base}-{idx}")
    return slugs


def test_public_repository_contains_no_internal_references():
    offenders: list[str] = []
    for rel in _repo_files():
        if rel == SELF_REL:
            continue
        path = ROOT / rel
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            for label, pattern in FORBIDDEN_PATTERNS:
                if pattern.search(line):
                    offenders.append(f"{rel}:{lineno} [{label}]: {line.strip()[:100]}")
                    break
    assert not offenders, "Internal references found in public repository files:\n" + "\n".join(
        offenders[:30]
    )


def test_repository_markdown_links_resolve():
    slug_cache: dict[Path, set[str]] = {}
    broken: list[str] = []
    for rel in _repo_files():
        if not rel.endswith(".md"):
            continue
        # Skip task prompt templates/instructions whose runtime paths live inside containers.
        if rel.startswith("tasks/") and Path(rel).name in {
            "instruction.md",
            "instruction.template.md",
        }:
            continue
        md_path = ROOT / rel
        if not md_path.is_file():
            continue
        cleaned = FENCED_CODE_RE.sub("", md_path.read_text(encoding="utf-8"))
        cleaned = INLINE_CODE_RE.sub("", cleaned)
        for match in MD_LINK_RE.finditer(cleaned):
            raw_target = match.group(1).strip()
            if raw_target.startswith(("http://", "https://", "mailto:")):
                continue
            target_file, _, anchor = raw_target.partition("#")
            resolved = md_path if not target_file else (md_path.parent / target_file).resolve()
            if not resolved.exists():
                broken.append(f"{rel} -> {raw_target} (missing target)")
                continue
            if anchor and resolved.is_file() and resolved.suffix == ".md":
                slugs = slug_cache.setdefault(resolved, _heading_slugs(resolved))
                if anchor not in slugs:
                    broken.append(f"{rel} -> {raw_target} (missing anchor #{anchor})")
    assert not broken, "Broken relative Markdown links found:\n" + "\n".join(broken)
