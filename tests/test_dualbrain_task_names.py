"""Canonical harness task names and read-only compatibility with earlier trial identities."""

from datetime import datetime, timedelta, timezone
import importlib
import json
from pathlib import Path

import pytest
from harbor.models.task.task import Task

ROOT = Path(__file__).resolve().parents[1]
TASKS = (
    ("dualbrain_harness_task_b", "dualbrain_research"),
    ("dualbrain_harness_task_n", "dualbrain_web"),
)


@pytest.mark.parametrize("name,previous", TASKS)
def test_launch_uses_harness_task_name_and_preserves_output_directory(name, previous):
    root = ROOT / "tasks" / name
    task = Task(root)
    assert task.name == "hypervolve/" + name.replace("_", "-")
    assert task.config.metadata["slow_brain_model"] == "glm-5.3-flash"
    run = importlib.import_module(f"tasks.{name}.run")
    config = run.build_config({"name": "nop"}, "new-run")
    assert config["tasks"] == [{"path": f"tasks/{name}"}]
    assert config["jobs_dir"] == f"jobs/{previous}"
    assert config["environment"]["import_path"].startswith(f"tasks.{name}.")
    assert config["agents"][0]["override_timeout_sec"] == 14400
    expected_verifier_timeout = 21600 if name == "dualbrain_harness_task_b" else 10800
    assert config["verifier"]["override_timeout_sec"] == expected_verifier_timeout
    assert not (ROOT / "tasks" / previous).exists()
    assert not (ROOT / "tasks" / (previous + "_glm")).exists()


@pytest.mark.parametrize("name,previous", TASKS)
@pytest.mark.parametrize("recorded", ["current", "previous", "glm"])
def test_recovery_accepts_only_its_own_old_identity_and_preserves_records(
    name, previous, recorded, tmp_path
):
    module = importlib.import_module(f"tasks.{name}.regrade")
    recorded_name = {"current": name, "previous": previous, "glm": previous + "_glm"}[recorded]
    trial = tmp_path / "jobs" / previous / "old-run" / (recorded_name + "__original")
    trial.mkdir(parents=True)
    config = {
        "task": {"path": f"/old/checkout/tasks/{recorded_name}"},
        "verifier": {"override_timeout_sec": 300},
    }
    (trial / "config.json").write_text(json.dumps(config))
    start = datetime.now(timezone.utc)
    (trial / "result.json").write_text(
        json.dumps(
            {"finished_at": start.isoformat(), "verifier": {"started_at": start.isoformat()}}
        )
    )
    receipt = trial / "environment/research/collection.json"
    receipt.parent.mkdir(parents=True)
    receipt.write_text(json.dumps({"completed": True}))
    before = {str(p.relative_to(trial)): p.read_bytes() for p in trial.rglob("*") if p.is_file()}
    original, deadline = module.recovery_context(
        module.ROOT, trial, aliases=module.LEGACY_TASK_NAMES
    )
    assert original == config
    assert deadline == start + timedelta(seconds=300)
    assert {
        str(p.relative_to(trial)): p.read_bytes() for p in trial.rglob("*") if p.is_file()
    } == before
    other, old_other = next(pair for pair in TASKS if pair[0] != name)
    for wrong in (other, old_other, old_other + "_glm", "dualbrain_service"):
        (trial / "config.json").write_text(
            json.dumps({**config, "task": {"path": f"tasks/{wrong}"}})
        )
        with pytest.raises(ValueError, match="Expected a"):
            module.recovery_context(module.ROOT, trial, aliases=module.LEGACY_TASK_NAMES)
