"""Source-lock and rendering contracts; synthetic data only, no model calls."""

import json
from pathlib import Path
import shutil

import pytest

from infra.validate_tasks import validate
from tasks.dualbrain_harness_task_b import manage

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
    spec = manage.TASK_SPEC
    assert spec["data_contract"] == {
        "public": 100,
        "hidden": 100,
        "smoke": 3,
        "disjoint": True,
        "corpus_documents": 100195,
    }
    assert spec["slow_brain"] == "glm-5.3-flash"
    assert spec["research_seconds"] == 14400
    assert spec["evaluation_seconds"] == 21600
    assert spec["scoring_rounds"] == 3
    assert spec["reward_divisor"] == 2.0
    assert "cluster" not in spec and "provider" not in spec


def test_render_preserves_original_instruction_and_task_boundaries():
    text = manage.instruction()
    original = (TASK / "authoring/instruction.template.md").read_text()
    for key, value in {
        "home": "/app/work",
        "out": "/app/output",
        "task_tree": "/opt/task-tree",
        "num_hours": "4",
    }.items():
        original = original.replace("{{" + key + "}}", value)
    assert text.startswith(original)
    assert "{{" not in text
    assert "glm-5.3-flash" in text and "100,195" in text
    assert "claude-real-sonnet-5" in text and "900-second" in text
    assert "$0.40" in text and "/ 2.0" in text
    assert "--workers 4" in text and "/app/output/validation" in text
    assert "may search only `$CORPUS`" in text


def test_generated_check_is_readonly_and_rejects_adapter_or_template_drift(tmp_path, monkeypatch):
    task = tmp_path / "task"
    shutil.copytree(TASK, task, ignore=shutil.ignore_patterns("__pycache__"))
    monkeypatch.setattr(manage, "ROOT", task)
    monkeypatch.setattr(
        manage, "verify_sources", lambda *a: pytest.fail("Local check read external inputs")
    )

    def state():
        return {
            p.relative_to(task): (p.read_bytes(), p.stat().st_mtime_ns)
            for p in task.rglob("*")
            if p.is_file()
        }

    before = state()
    manage.main(["generate", "--check"])
    assert state() == before
    adapter = task / "tests/grade.py"
    adapter.write_text(adapter.read_text() + "\n# unreviewed\n")
    before = state()
    with pytest.raises(ValueError, match="adapter drift"):
        manage.main(["generate", "--check"])
    assert state() == before
    template = task / "authoring/instruction.template.md"
    template.write_text(template.read_text() + "\nunreviewed instruction\n")
    with pytest.raises(ValueError, match="Generated file is stale"):
        manage.main(["generate", "--check"])


@pytest.fixture
def split_tree(tmp_path):
    public = tmp_path / "assets/infer/tasks"
    hidden = tmp_path / "evaluate/hidden"
    corpus = tmp_path / "assets/infer/corpus/bm25"
    for directory in (public, hidden, corpus):
        directory.mkdir(parents=True)

    def row(i):
        return {
            "query_id": str(i),
            "query": "synthetic",
            "answer": "fixture",
            "evidence": [],
            "gold": [],
        }

    (public / "validation_100.jsonl").write_text("\n".join(json.dumps(row(i)) for i in range(100)))
    (hidden / "test_100.jsonl").write_text("\n".join(json.dumps(row(i)) for i in range(100, 200)))
    (public / "smoke_3.json").write_text(json.dumps({"query_ids": ["0", "1", "2"]}))
    (corpus / "docids.json").write_text(json.dumps([str(i) for i in range(100195)]))
    return tmp_path


def test_export_split_validation_rejects_hidden_overlap_and_smoke_extras(split_tree):
    assert manage.validate_splits(split_tree)["disjoint"]
    hidden = split_tree / "evaluate/hidden/test_100.jsonl"
    original = hidden.read_text()
    records = [json.loads(line) for line in original.splitlines()]
    records[0]["query_id"] = "0"
    hidden.write_text("\n".join(json.dumps(row) for row in records))
    with pytest.raises(ValueError, match="split changed"):
        manage.validate_splits(split_tree)
    hidden.write_text(original)
    (split_tree / "assets/infer/tasks/smoke_3.json").write_text(
        json.dumps({"query_ids": ["0", "1", "199"]})
    )
    with pytest.raises(ValueError, match="split changed"):
        manage.validate_splits(split_tree)


def test_manage_check_verifies_split_disjointness(split_tree, monkeypatch):
    from tasks.dualbrain_harness_task_b import environment

    called = {}
    monkeypatch.setattr(manage, "generate", lambda check=False: called.setdefault("gen", check))
    monkeypatch.setattr(
        manage,
        "verify_sources",
        lambda root: {
            "public_tasks": split_tree / "assets/infer/tasks",
            "scorer": split_tree / "evaluate",
        },
    )
    monkeypatch.setattr(environment, "verify_runtime", lambda root: called.setdefault("rt", root))
    manage.main(["check"])
    assert called == {"gen": True, "rt": manage.ROOT}

    hidden = split_tree / "evaluate/hidden/test_100.jsonl"
    records = [json.loads(line) for line in hidden.read_text().splitlines()]
    records[0]["query_id"] = "0"
    hidden.write_text("\n".join(json.dumps(row) for row in records))
    with pytest.raises(ValueError, match="split changed"):
        manage.main(["check"])
