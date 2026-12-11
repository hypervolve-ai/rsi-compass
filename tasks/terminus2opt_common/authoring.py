"""Generate and drift-check locked instructions and provenance digests for Terminus2OPT tasks."""

from __future__ import annotations

import json
from pathlib import Path

from .manifest import load_manifest
from .protocol import file_sha256
from .spec import Terminus2OptSpec

TEMPLATE = "authoring/instruction.template.md"
INSTRUCTION = "instruction.md"
LOCKED_FILES = (
    "manifest.json",
    INSTRUCTION,
    TEMPLATE,
    "UPSTREAM_LICENSE.txt",
)


def render_instruction(spec: Terminus2OptSpec, root: Path | None = None) -> str:
    """Render instruction.md deterministically from the task template and frozen manifest."""
    task_root = Path(root or spec.root)
    manifest = load_manifest(task_root / "manifest.json")
    template = (task_root / TEMPLATE).read_text(encoding="utf-8")
    values = {
        "benchmark": spec.benchmark,
        "source_benchmark": spec.source_benchmark,
        "roster_version": manifest["roster_version"],
        "research_hours": spec.default_research_hours,
        "target_model": spec.target_model,
        "target_effort": spec.target_reasoning_effort,
        "judge_model": spec.judge_model,
        "judge_effort": spec.judge_reasoning_effort or "default",
        "target_seconds": f"{spec.target_seconds:,}",
        "target_minutes": spec.target_seconds // 60,
        "target_turns": spec.target_turns,
        "dev_cases": len(manifest["development_cases"]),
        "dev_repeats": spec.dev_repeats,
        "dev_total_trials": len(manifest["development_cases"]) * spec.dev_repeats,
        "dev_rollout_budget": spec.dev_rollout_budget,
        "val_cases": len(manifest["validation_cases"]),
        "val_repeats": spec.val_repeats,
        "val_pairs": len(manifest["validation_cases"]) * spec.val_repeats,
        "smoke_count": len(manifest["smoke_cases"]),
        "metric": spec.metric,
    }
    try:
        return template.format(**values)
    except KeyError as error:
        raise ValueError(f"Instruction template references unknown placeholder: {error}") from error


def generate(spec: Terminus2OptSpec, root: Path | None = None, *, check: bool = False) -> list[str]:
    """Write or read-only verify instruction.md and provenance.json digests."""
    task_root = Path(root or spec.root)
    stale: list[str] = []

    rendered = render_instruction(spec, task_root)
    instruction_path = task_root / INSTRUCTION
    if not instruction_path.is_file() or instruction_path.read_text(encoding="utf-8") != rendered:
        stale.append(INSTRUCTION)
        if not check:
            instruction_path.write_text(rendered, encoding="utf-8")

    provenance_path = task_root / "provenance.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    files = {}
    for name in LOCKED_FILES:
        file_path = task_root / name
        if not file_path.is_file():
            raise ValueError(f"Locked task file is missing: {file_path}")
        files[name] = {"sha256": file_sha256(file_path)}
    updated = dict(provenance, files=files)
    content = json.dumps(updated, indent=2, allow_nan=False) + "\n"
    if provenance_path.read_text(encoding="utf-8") != content:
        stale.append("provenance.json")
        if not check:
            provenance_path.write_text(content, encoding="utf-8")

    if check and stale:
        raise ValueError(
            f"Generated task files are stale: {', '.join(stale)}. "
            f"Run: uv run python tasks/{task_root.name}/manage.py generate"
        )
    return stale
