"""Shared Skills Evolve accepts task-owned evidence and guidance without Posttrain assets."""

import ast
import hashlib
import json
from pathlib import Path

from harbor.models.task.task import Task
import pytest

from evolution.skills_evolve.evidence import EvidenceSnapshot
from evolution.skills_evolve.runtime import build_evolution_task, freeze_experience


IMAGE = "example.test/runtime@sha256:" + "a" * 64


def test_non_posttrain_evidence_is_selected_by_caller_and_frozen_readonly(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "measurements.csv").write_text("assay,fitness\na,0.8\n")
    (source / "notes.txt").write_text("source-only secret-123")
    other = tmp_path / "target.txt"
    other.write_text("target results must stay outside")
    snapshot = EvidenceSnapshot(source, tmp_path / "evidence", secrets=["secret-123"])
    snapshot.copy(source / "measurements.csv", "science/measurements.csv", required=True)
    snapshot.copy(source / "notes.txt", "notes.txt")
    snapshot.copy(other, "excluded.txt")
    snapshot.add_text("summary.json", json.dumps({"metric": "correlation"}), required=True)
    record = snapshot.freeze(feedback={"source": "science"})
    assert set(record["files"]) == {"science/measurements.csv", "notes.txt", "summary.json"}
    assert record["omitted"] == ["excluded.txt"]
    assert (tmp_path / "evidence/notes.txt").read_text() == "source-only [REDACTED]"
    for name, digest in record["files"].items():
        path = tmp_path / "evidence" / name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
        assert path.stat().st_mode & 0o222 == 0
    with pytest.raises(ValueError, match="already frozen"):
        snapshot.add_text("later.txt", "cannot change frozen evidence")


@pytest.mark.parametrize(
    "target", ["../escape.txt", "/absolute.txt", "evidence.json", "evidence.json/child"]
)
def test_evidence_rejects_escaping_or_reserved_output_paths(tmp_path, target):
    snapshot = EvidenceSnapshot(tmp_path, tmp_path / "evidence")
    with pytest.raises(ValueError):
        snapshot.add_text(target, "unexpected overwrite", required=True)


def test_evidence_rejects_duplicate_paths_and_required_external_sources(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    outside = tmp_path / "other.txt"
    outside.write_text("other run")
    (source / "link.txt").symlink_to(outside)
    snapshot = EvidenceSnapshot(source, tmp_path / "evidence")
    with pytest.raises(ValueError, match="missing or unsafe"):
        snapshot.copy(source / "link.txt", "link.txt", required=True)
    snapshot.add_text("notes.txt", "first")
    with pytest.raises(ValueError, match="Duplicate"):
        snapshot.add_text("notes.txt", "second")


@pytest.mark.parametrize("instruction_file", ["CLAUDE.md", "AGENTS.md"])
def test_generic_task_and_package_support_both_harness_instructions(tmp_path, instruction_file):
    task_dir = tmp_path / "task"
    build_evolution_task(
        task_dir,
        IMAGE,
        60,
        guidance="Compare assay measurements in /evidence/science.",
        instruction_file=instruction_file,
    )
    task = Task(task_dir, disable_verification=True)
    assert "Compare assay measurements" in task.instruction
    assert f"/app/output/experience/{instruction_file}" in task.instruction
    assert "GSM8K" not in task.instruction and "samples.jsonl" not in task.instruction
    assert "audit" not in task.instruction.lower()
    collector = (task_dir / "environment/finish_research.py").read_text()
    assert "final_model" not in collector and "gsm8k" not in collector.lower()
    source = tmp_path / "package"
    source.mkdir()
    (source / instruction_file).write_text("Check measurement coverage before drawing conclusions.")
    record = freeze_experience(source, tmp_path / "frozen")
    assert record["tree_sha256"]
    assert (tmp_path / "frozen" / instruction_file).is_file()


def test_evolution_method_does_not_import_campaigns_or_task_policies():
    root = Path(__file__).resolve().parents[1] / "evolution/skills_evolve"
    assert root.is_dir()
    for path in root.glob("*.py"):
        text = path.read_text()
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            assert not any(name.split(".")[0] in {"campaigns", "tasks"} for name in names), path
        assert "tasks/gsm8k" not in text
