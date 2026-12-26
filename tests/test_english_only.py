"""Ensure all public repository docs, task instructions, and configs remain English-only."""

from __future__ import annotations

from pathlib import Path
import re
import subprocess

from infra.validate_tasks import discover_task_dirs

ROOT = Path(__file__).resolve().parents[1]
CJK_RE = re.compile(r"[\u4e00-\u9fff]")

# Files intentionally permitted to contain CJK characters, each with an explicit technical reason:
# - audit_evidence.py: bilingual placeholder-verdict rejection regexes guarding judge outputs.
# - dualbrain_harness_task_n/tests/grade.py: matches an upstream scorer error prefix ("判分失败").
# - Three unit-test files exercising bilingual audit detection and multibyte UTF-8 compaction.
CJK_ALLOWLIST: frozenset[str] = frozenset(
    {
        "tasks/dualbrain_harness_task_b/audit_evidence.py",
        "tasks/dualbrain_harness_task_n/audit_evidence.py",
        "tasks/dualbrain_harness_task_n/tests/grade.py",
        "tests/test_cua_score_repair.py",
        "tests/test_dualbrain_research_audit_validation.py",
        "tests/test_gsm8k_evolution_feedback.py",
        "tests/test_english_only.py",
    }
)


def _tracked_files() -> list[str]:
    out = subprocess.check_output(["git", "ls-files"], cwd=ROOT, text=True)
    return [line for line in out.splitlines() if line]


def test_public_repository_files_contain_no_unexpected_cjk_text():
    offenders: list[str] = []
    for rel in _tracked_files():
        if rel in CJK_ALLOWLIST:
            continue
        path = ROOT / rel
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            if CJK_RE.search(line):
                offenders.append(f"{rel}:{lineno}: {line.strip()[:80]}")
                break
    assert not offenders, (
        "Unexpected CJK characters found in repository files (add English prose or document a "
        "strict functional exception in tests/test_english_only.py):\n" + "\n".join(offenders)
    )


def test_all_rendered_task_instructions_are_english_only():
    for task_dir in discover_task_dirs(ROOT / "tasks"):
        path = task_dir / "instruction.md"
        text = path.read_text(encoding="utf-8")
        assert not CJK_RE.search(text), (
            f"Task instruction contains CJK text: {path.relative_to(ROOT)}"
        )
