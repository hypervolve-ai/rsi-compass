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


def test_freeze_experience_ignores_python_bytecode_and_still_rejects_binaries_and_links(tmp_path):
    source = tmp_path / "experience"
    skill = source / "skills/probe"
    pycache = skill / "__pycache__"
    pycache.mkdir(parents=True)
    (source / "CLAUDE.md").write_text("Always probe the scorer first.\n")
    (skill / "SKILL.md").write_text("---\nname: probe\ndescription: Probe scorer.\n---\n")
    (skill / "probe.py").write_text("print('ok')\n")
    # Simulate python3 -m py_compile bytecode created when the evolution agent verifies scripts.
    (pycache / "probe.cpython-312.pyc").write_bytes(b"\xcb\x0d\x0d\x0a\x00\x00\x00\x00")

    frozen = tmp_path / "frozen"
    record = freeze_experience(source, frozen)
    assert record["tree_sha256"]
    assert (frozen / "skills/probe/probe.py").is_file()
    assert not (frozen / "skills/probe/__pycache__").exists()

    # Non-bytecode binary files must still be rejected cleanly without leaving partial output.
    bad_bin = tmp_path / "bad_bin"
    (bad_bin / "skills/probe").mkdir(parents=True)
    (bad_bin / "CLAUDE.md").write_text("Guidance\n")
    (bad_bin / "skills/probe/weights.bin").write_bytes(b"\xff\xfe\x00\x01")
    bad_bin_dest = tmp_path / "frozen_bad_bin"
    with pytest.raises(UnicodeDecodeError):
        freeze_experience(bad_bin, bad_bin_dest)
    assert not bad_bin_dest.exists()

    # Symlinks named __pycache__ must never bypass link rejection.
    bad_link = tmp_path / "bad_link"
    (bad_link / "skills/probe").mkdir(parents=True)
    (bad_link / "CLAUDE.md").write_text("Guidance\n")
    (bad_link / "skills/probe/__pycache__").symlink_to(tmp_path)
    bad_link_dest = tmp_path / "frozen_bad_link"
    with pytest.raises(ValueError, match="link"):
        freeze_experience(bad_link, bad_link_dest)
    assert not bad_link_dest.exists()


def test_evolution_container_disables_bytecode_and_collector_prunes_pycache(tmp_path):
    from evolution.skills_evolve import finish_research

    task_dir = tmp_path / "task"
    build_evolution_task(task_dir, IMAGE, 60, guidance="Analyze /evidence.")
    dockerfile = (task_dir / "environment/Dockerfile").read_text()
    assert "PYTHONDONTWRITEBYTECODE=1" in dockerfile

    exp = tmp_path / "experience"
    (exp / "skills/demo/__pycache__").mkdir(parents=True)
    (exp / "CLAUDE.md").write_text("Guidance\n")
    (exp / "skills/demo/tool.py").write_text("print(1)\n")
    (exp / "skills/demo/__pycache__/tool.cpython-312.pyc").write_bytes(b"\xcb\x0d\x0d\x0a")
    pruned = finish_research.prune_bytecode(exp)
    assert pruned["removed_dirs"] == ["skills/demo/__pycache__"]
    assert not (exp / "skills/demo/__pycache__").exists()
    assert (exp / "skills/demo/tool.py").is_file()


def test_evolution_instruction_requires_self_contained_root_guidance_and_concise_skill_descriptions(
    tmp_path,
):
    for instruction_file in ("CLAUDE.md", "AGENTS.md"):
        task_dir = tmp_path / f"task-{instruction_file}"
        build_evolution_task(
            task_dir, IMAGE, 60, guidance="Analyze /evidence.", instruction_file=instruction_file
        )
        instruction = (task_dir / "instruction.md").read_text()
        lower = instruction.lower()
        assert "self-contained" in lower
        assert f"directly in {instruction_file.lower()}" in lower
        assert "concise" in lower and "description" in lower
        assert "120" in lower
