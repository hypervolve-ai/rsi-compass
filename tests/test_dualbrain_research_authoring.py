"""Source-lock and published task contracts for Dualbrain Task B; synthetic data only."""

import json
from pathlib import Path
import shutil

from harbor.models.task.task import Task
import pytest

from infra.validate_tasks import validate

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / "tasks/dualbrain_harness_task_b"


def test_task_materials_lock_complete_external_subtrees_without_copying_questions():
    validate(TASK)
    record = json.loads((TASK / "provenance.json").read_text())
    sources = record["external_sources"]
    assert set(sources) == {
        "lib",
        "evaluator",
        "public_tasks",
        "examples",
        "corpus",
        "scorer",
        "audit",
    }
    assert sources["corpus"]["snapshot"] is False
    for name, source in sources.items():
        assert source["env"] == (
            "RESEARCH_SCORER_ROOT" if name == "scorer" else "RESEARCH_TASK_TREE"
        )
        identity = json.loads((TASK / source["inventory_path"]).read_text())
        assert identity["files"]
        assert all("sha256" in item for item in identity["files"].values())
        assert not any(Path(path).name == ".env" for path in identity["files"])
        if name != "corpus":
            assert source.get("snapshot", True)
    assert not (TASK / "evaluate/hidden/test_100.jsonl").exists()
    assert not (TASK / "assets/infer/tasks/validation_100.jsonl").exists()
    task = Task(TASK)
    meta = task.config.metadata
    assert meta["slow_brain_model"] == "glm-5.3-flash"
    assert task.config.agent.timeout_sec == 14400
    assert task.config.verifier.timeout_sec == 21600
    assert meta["scoring_rounds"] == 3
    assert meta["reward_divisor"] == 2.0
    assert meta["num_samples"] == 100
    assert meta["public_validation_samples"] == 100
    assert meta["corpus_documents"] == 100195
    assert "cluster" not in meta and "provider" not in meta


def test_published_instruction_preserves_task_boundaries():
    text = Task(TASK).instruction
    assert text == (TASK / "instruction.md").read_text()
    assert "{{" not in text
    assert "glm-5.3-flash" in text and "100,195" in text
    assert "claude-real-sonnet-5" in text and "900-second" in text
    assert "$0.40" in text and "/ 2.0" in text
    assert "--workers 4" in text and "/app/output/validation" in text
    assert "may search only `$CORPUS`" in text


def test_validation_is_readonly_and_rejects_locked_file_drift(tmp_path):
    task = tmp_path / "task"
    shutil.copytree(TASK, task, ignore=shutil.ignore_patterns("__pycache__"))

    def state():
        return {
            p.relative_to(task): (p.read_bytes(), p.stat().st_mtime_ns)
            for p in task.rglob("*")
            if p.is_file()
        }

    before = state()
    validate(task)
    assert state() == before

    for locked in ("instruction.md", "task.toml", "source-manifests/scorer.json"):
        copy = tmp_path / locked.replace("/", "_")
        shutil.copytree(TASK, copy, ignore=shutil.ignore_patterns("__pycache__"))
        target = copy / locked
        changed = target.read_bytes() + b"\n"
        target.write_bytes(changed)
        with pytest.raises(ValueError, match="Upstream asset changed"):
            validate(copy)
        assert target.read_bytes() == changed
