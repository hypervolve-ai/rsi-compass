"""Task renaming preserves frozen datasets, prepared assets and historical recovery."""

from datetime import datetime, timedelta, timezone
import importlib
import json
from pathlib import Path

import pytest

from tasks.proteingym_common import authoring, manifest, paths, regrading, selection

ROOT = Path(__file__).resolve().parents[1]
TASKS = (
    ("proteingym_task_b", "proteingym_set1", "set1", "proteingym_set2"),
    ("proteingym_task_n", "proteingym_set2", "set2", "proteingym_set1"),
)


@pytest.mark.parametrize("task,legacy,set_id,other", TASKS)
def test_new_name_keeps_the_original_prepared_asset_namespace(
    task, legacy, set_id, other, tmp_path
):
    original = tmp_path / legacy / "0.3.0"
    (original / "research").mkdir(parents=True)
    (original / "research/train.parquet").write_bytes(b"existing cached data")
    current = paths.set_root(task, "0.3.0", tmp_path)
    assert current == original == paths.set_root(legacy, "0.3.0", tmp_path)
    assert (current / "research/train.parquet").read_bytes() == b"existing cached data"
    assert not (tmp_path / task).exists()
    assert paths.set_root(task, "0.2.0", tmp_path) != current
    frozen = manifest.load(ROOT / "tasks" / task / "manifest.json")
    assert frozen["set"] == set_id


@pytest.mark.parametrize("task,legacy,set_id,other", TASKS)
def test_selection_uses_the_frozen_set_identifier_instead_of_the_directory_name(
    task, legacy, set_id, other, tmp_path, monkeypatch
):
    module = importlib.import_module(f"tasks.{task}.manage")
    root = tmp_path / task
    root.mkdir()
    (root / "manifest.json").write_bytes((ROOT / "tasks" / task / "manifest.json").read_bytes())
    candidates = {
        name: manifest.load(ROOT / "tasks" / current / "manifest.json")
        for current, _, name, _ in TASKS
    }
    selected = []
    monkeypatch.setattr(module, "ROOT", root)
    monkeypatch.setattr(selection, "build_manifests", lambda *args: candidates)
    monkeypatch.setattr(selection, "write", lambda path, data: selected.append((path, data)))
    monkeypatch.setattr(authoring, "generate", lambda *args: [])
    assert module.main(["select", "--assets", str(tmp_path / "assets")]) == 0
    assert selected == [(root / "manifest.json", candidates[set_id])]


@pytest.mark.parametrize("task,legacy,set_id,other", TASKS)
@pytest.mark.parametrize("recorded", ["current", "legacy", "other", "unknown"])
def test_recovery_accepts_only_its_own_trial_names_and_keeps_the_original_deadline(
    task, legacy, set_id, other, recorded, tmp_path, monkeypatch
):
    module = importlib.import_module(f"tasks.{task}.regrade")
    identity = {"current": task, "legacy": legacy, "other": other, "unknown": "unrelated"}[recorded]
    trial = tmp_path / "jobs" / legacy / "old-run" / (identity + "__original")
    submission = trial / "artifacts/app/output"
    submission.mkdir(parents=True)
    (submission / "predict.py").write_text("print('original submission')\n")
    start = datetime.now(timezone.utc) - timedelta(seconds=10)
    records = {
        "config.json": {
            "task": {"path": f"/old/checkout/tasks/{identity}"},
            "environment": {"kwargs": {"gpu_device": "GPU-original"}},
            "verifier": {"override_timeout_sec": 600},
        },
        "result.json": {
            "finished_at": start.isoformat(),
            "verifier": {"started_at": start.isoformat()},
        },
        "environment/research/collection.json": {"completed": True},
    }
    for name, data in records.items():
        path = trial / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))
    originals = {name: (trial / name).read_bytes() for name in records}
    calls = []

    async def evaluate(plan, report, path):
        calls.append(plan)
        assert plan.deadline == start + timedelta(seconds=600)
        assert 0 < plan.timeout_sec < 600
        assert plan.environment_kwargs == {"gpu_device": "GPU-original"}
        assert plan.source_snapshot is None
        assert plan.submission.expected_hashes
        assert path == trial / "regrades/retry/regrade.json"
        report["evaluation"] = {"evaluation_status": "completed"}

    monkeypatch.setattr(regrading, "run_evaluation", evaluate)
    argv = ["--mode", "recover", "--trial", str(trial), "--name", "retry"]
    if recorded in {"current", "legacy"}:
        assert module.main(argv) == 0
        assert len(calls) == 1
    else:
        with pytest.raises(ValueError, match="Expected a"):
            module.main(argv)
        assert not calls
        assert not (trial / "regrades").exists()
    assert {name: (trial / name).read_bytes() for name in records} == originals
    assert (submission / "predict.py").read_text() == "print('original submission')\n"
