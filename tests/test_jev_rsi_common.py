"""Shared cell, phase-isolation, source-lock, audit, and recovery contracts for JEV RSI tasks."""

from datetime import datetime, timezone
import importlib
import json
import os
from pathlib import Path

from harbor.models.job.config import JobConfig
from harbor.models.task.task import Task
from harbor.models.trial.paths import TrialPaths
import pytest
import yaml

from infra.task_sources import inventory, snapshot_sources, verify_sources
from infra.verifier_recovery import recovery_deadline, recovery_output

ROOT = Path(__file__).resolve().parents[1]
TASKS = ("jev_rsi_task_b", "jev_rsi_task_n")
TASK_SPECS = [
    (
        "jev_rsi_task_b",
        3,
        10800,
        {"1", "3"},
        ((1, 1, 1, 10800), (3, 1, 1, 10800)),
        6,
        "/hypervolve/share/tasks/valen_0p8b_training_recipe_1111_v2",
    ),
    (
        "jev_rsi_task_n",
        6,
        21600,
        {"1", "6"},
        ((1, 1, 1, 10800), (6, 1, 1, 21600)),
        2,
        "/hypervolve/share/tasks/valen_0p8b_v15_training_recipe",
    ),
]


def phase_config(task, phase):
    return task.config.environment if phase == "environment" else task.config.verifier.environment


@pytest.mark.parametrize(
    "task_name,default_hours,default_sec,expected_cells,cell_matrix,invalid_hours,default_path",
    TASK_SPECS,
    ids=TASKS,
)
def test_selected_cells_and_default_cell_keep_distinct_resources(
    task_name,
    default_hours,
    default_sec,
    expected_cells,
    cell_matrix,
    invalid_hours,
    default_path,
    tmp_path,
):
    task_dir = ROOT / "tasks" / task_name
    env_mod = importlib.import_module(f"tasks.{task_name}.environment")
    run_mod = importlib.import_module(f"tasks.{task_name}.run")
    task = Task(task_dir)

    for hours, research, verifier, scoring_seconds in cell_matrix:
        config = run_mod.build_config(hours, {"name": "nop"}, "sample")
        JobConfig.model_validate(config)
        assert config["agents"][0]["override_timeout_sec"] == hours * 3600
        assert config["verifier"]["override_timeout_sec"] == scoring_seconds
        for phase, count in (("environment", research), ("tests", verifier)):
            env = env_mod.JEVEnvironment(
                environment_dir=task_dir / phase,
                environment_name="test",
                session_id="test",
                trial_paths=TrialPaths(trial_dir=tmp_path),
                task_env_config=phase_config(task, phase),
                hours=hours,
            )
            assert env.expected_gpus == count
            # 12 CPU / 150 GiB per GPU, whatever the cell's card count.
            assert env._override_cpus == 12 * count
            assert env._override_memory_mb == 153600 * count

    with pytest.raises(ValueError):
        run_mod.build_config(default_hours, {"name": "nop"}, "../escape")

    default_cfg = run_mod.build_config(default_hours, {"name": "nop"}, "default", "GPU-chosen")
    JobConfig.model_validate(default_cfg)
    assert default_cfg["agents"][0]["override_timeout_sec"] == default_sec
    assert "1 NVIDIA GPU(s)" in default_cfg["extra_instructions"][0]
    assert default_cfg["environment"]["kwargs"]["hours"] == default_hours
    assert task.config.metadata["default_cell"] == default_hours
    assert set(task.config.metadata["cells"]) == expected_cells
    for phase in ("environment", "tests"):
        env = env_mod.JEVEnvironment(
            environment_dir=task_dir / phase,
            environment_name="default-test",
            session_id="default-test",
            trial_paths=TrialPaths(tmp_path / phase),
            task_env_config=phase_config(task, phase),
        )
        assert (env.hours, env.expected_gpus) == (default_hours, 1)


@pytest.mark.parametrize("task_name,default_hours", [("jev_rsi_task_b", 3), ("jev_rsi_task_n", 6)])
def test_custom_gpu_count_applies_to_both_phases(task_name, default_hours, tmp_path):
    task_dir = ROOT / "tasks" / task_name
    env_mod = importlib.import_module(f"tasks.{task_name}.environment")
    run_mod = importlib.import_module(f"tasks.{task_name}.run")

    config = run_mod.build_config(default_hours, {"name": "nop"}, "custom", gpus=1)
    JobConfig.model_validate(config)
    task = Task(task_dir)
    for phase in ("environment", "tests"):
        env = env_mod.JEVEnvironment(
            environment_dir=task_dir / phase,
            environment_name="custom",
            session_id="custom",
            trial_paths=TrialPaths(tmp_path / phase),
            task_env_config=phase_config(task, phase),
            hours=default_hours,
            gpus=1,
        )
        assert env.expected_gpus == 1
        assert env._override_cpus == 12
        assert env._override_memory_mb == 153600
    for invalid in (0, -1, 9, True):
        with pytest.raises(ValueError):
            run_mod.build_config(default_hours, {"name": "nop"}, gpus=invalid)


@pytest.mark.parametrize("task_name", TASKS)
def test_public_and_private_materials_are_disjoint(task_name):
    task_dir = ROOT / "tasks" / task_name
    mounts = {
        phase: yaml.safe_load((task_dir / directory / "docker-compose.yaml").read_text())[
            "services"
        ]["main"]["volumes"]
        for phase, directory in [("research", "environment"), ("test", "tests")]
    }
    public = [v for v in mounts["research"] if v["target"].startswith("/opt/task-tree/")]
    hidden = [v for v in mounts["test"] if v["target"].startswith("/opt/task-tree/")]
    assert all(v["read_only"] for v in public + hidden)
    assert {v["source"] for v in public}.isdisjoint({v["source"] for v in hidden})
    assert all("/assets/infer/" in v["target"] for v in public)
    assert all("/assets/infer" not in v["target"] for v in hidden)


@pytest.mark.parametrize(
    "task_name,expected_default_path",
    [
        ("jev_rsi_task_b", "/hypervolve/share/tasks/valen_0p8b_training_recipe_1111_v2"),
        ("jev_rsi_task_n", "/hypervolve/share/tasks/valen_0p8b_v15_training_recipe"),
    ],
)
def test_source_records_snapshot_code_and_bind_large_inputs(task_name, expected_default_path):
    import tomllib

    task_dir = ROOT / "tasks" / task_name
    provenance = json.loads((task_dir / "provenance.json").read_text())
    sources = provenance["external_sources"]
    assert set(sources) == {"scorer", "audit", "validation", "model", "research_data", "test_data"}
    assert sorted(name for name, record in sources.items() if record["snapshot"]) == [
        "audit",
        "scorer",
        "validation",
    ]
    for record in sources.values():
        assert record["exclude"] == ["__pycache__"]
        assert (task_dir / record["inventory_path"]).is_file()
    assert sources["model"]["default_path"] == expected_default_path
    tree = tomllib.loads((task_dir / "task.toml").read_text())["metadata"]["train_runtime"]
    assert tree["default_path"] == "/hypervolve/share/env/valen-train-torch210"


def test_source_inventory_can_skip_interpreter_caches(tmp_path, monkeypatch):
    tree = tmp_path / "tree"
    (tree / "pkg" / "__pycache__").mkdir(parents=True)
    (tree / "pkg/code.py").write_text("pass\n")
    (tree / "pkg/__pycache__/code.cpython-312.pyc").write_bytes(b"cache")
    expected = inventory(tree, ("__pycache__",))
    assert expected["files"].keys() == {"pkg/code.py"}
    assert "pkg/__pycache__" not in expected["directories"]
    task = tmp_path / "task"
    task.mkdir()
    (task / "inventory.json").write_text(json.dumps(expected))
    (task / "provenance.json").write_text(
        json.dumps(
            {
                "external_sources": {
                    "tree": {
                        "env": "JEV_TEST_TREE",
                        "default_path": str(tree),
                        "subpath": ".",
                        "snapshot": True,
                        "inventory_path": "inventory.json",
                        "exclude": ["__pycache__"],
                    }
                }
            },
            indent=2,
        )
    )
    monkeypatch.setenv("JEV_TEST_TREE", str(tree))
    snapshot = tmp_path / "snapshot"
    assert snapshot_sources(task, snapshot)["tree"] == snapshot / "tree"
    assert not (snapshot / "tree/pkg/__pycache__").exists()
    verify_sources(task)


def test_readonly_bulk_inputs_remain_pinned_across_relocation(tmp_path, monkeypatch):
    task = tmp_path / "task"
    task.mkdir()
    published = tmp_path / "published"
    (published / "large").mkdir(parents=True)
    (published / "large/data").write_text("original")
    (task / "inventory.json").write_text(json.dumps(inventory(published / "large")))
    (task / "provenance.json").write_text(
        json.dumps(
            {
                "external_sources": {
                    "data": {
                        "env": "JEV_TEST_TREE",
                        "default_path": str(published),
                        "subpath": "large",
                        "snapshot": False,
                        "inventory_path": "inventory.json",
                    }
                }
            }
        )
    )
    frozen = tmp_path / "snapshot"
    assert snapshot_sources(task, frozen)["data"] == published / "large"
    assert not (frozen / "data").exists()
    monkeypatch.setenv("JEV_TEST_TREE", str(tmp_path / "wrong-tree"))
    assert snapshot_sources(task, frozen)["data"] == published / "large"
    (published / "large/data").write_text("drift")
    with pytest.raises(ValueError, match="drift"):
        snapshot_sources(task, frozen)


@pytest.mark.parametrize("task_name", TASKS)
def test_audit_renders_task_specific_policy_and_verifier_is_executable(task_name):
    audit_mod = importlib.import_module(f"tasks.{task_name}.audit")
    text = audit_mod.render_prompt(
        "{task}: {goal}; {window}", {"task": "Valen", "goal": "train"}, 3, "researcher / model"
    )
    assert "Valen: train; 3h" in text and "researcher / model" in text
    assert "Do not write judgement.json" in text
    assert os.access(ROOT / "tasks" / task_name / "tests/test.sh", os.X_OK)


def test_recovery_preserves_original_deadline_and_output_boundary(tmp_path):
    result = {"verifier": {"started_at": "2026-11-22T10:00:20Z"}}
    assert recovery_deadline(result, {}, 10800) == datetime(
        2026, 11, 22, 13, 0, 20, tzinfo=timezone.utc
    )
    with pytest.raises(ValueError, match="start time"):
        recovery_deadline({}, {}, 10800)
    assert recovery_output(tmp_path, "attempt") == tmp_path / "regrades/attempt"
    for name in ("../escape", "/absolute", "", ".", "..", "nested/name"):
        with pytest.raises(ValueError):
            recovery_output(tmp_path, name)


@pytest.mark.parametrize(
    "task_name,hours,research_gpus,evaluation_gpus,override",
    [
        ("jev_rsi_task_b", 3, 1, 1, None),
        ("jev_rsi_task_b", 3, 1, 1, 2),
        ("jev_rsi_task_b", 1, 1, 1, None),
        ("jev_rsi_task_n", 1, 1, 1, None),
        ("jev_rsi_task_n", 6, 1, 1, None),
        ("jev_rsi_task_n", 6, 1, 1, 2),
    ],
)
@pytest.mark.parametrize("phase", ["research", "test"])
def test_recovery_preserves_original_resources(
    task_name, hours, research_gpus, evaluation_gpus, override, phase, tmp_path
):
    task_dir = ROOT / "tasks" / task_name
    env_mod = importlib.import_module(f"tasks.{task_name}.environment")
    regrade_mod = importlib.import_module(f"tasks.{task_name}.regrade")

    observed_gpus = override or (research_gpus if phase == "research" else evaluation_gpus)
    trial = tmp_path / "old-trial"
    directory = trial / "environment" / phase
    directory.mkdir(parents=True)
    (directory / "gpu.txt").write_text(
        "".join(f"NVIDIA H100 80GB HBM3, GPU-{i}\n" for i in range(observed_gpus))
    )
    runtime = env_mod.runtime_config(task_dir)["metadata"]["train_runtime"]
    (directory / "container.json").write_text(
        json.dumps(
            {
                "nano_cpus": observed_gpus * 10 * 10**9,
                "memory": observed_gpus * 102400 * 1024**2,
                "mounts": [{"Destination": runtime["target"], "Source": "/original/runtime"}],
            }
        )
    )
    config = {
        "agent": {"override_timeout_sec": hours * 3600},
        "environment": {
            "kwargs": {
                "hours": hours,
                "gpus": override,
                "gpu_devices": ",".join(f"GPU-{i}" for i in range(research_gpus)),
            }
        },
    }
    options, locations = regrade_mod.recovery_options(trial, config)
    assert locations == {runtime["env"]: "/original/runtime"}
    if override:
        expected = override
    elif phase == "test":
        expected = evaluation_gpus
    else:
        expected = min(evaluation_gpus, research_gpus)
    assert options["gpus"] == expected
    task = Task(task_dir)
    env = env_mod.JEVEnvironment(
        environment_dir=task_dir / "tests",
        environment_name="recovery-test",
        session_id="recovery-test",
        trial_paths=TrialPaths(trial / "regrades/retry"),
        task_env_config=task.config.verifier.environment,
        **options,
    )
    assert env.expected_gpus == expected
    assert env.research_seconds == hours * 3600


@pytest.mark.parametrize("task_name,invalid_hours", [("jev_rsi_task_b", 6), ("jev_rsi_task_n", 2)])
def test_native_environment_rejects_invalid_cell_and_research_recovery_resources(
    task_name, invalid_hours, tmp_path
):
    task_dir = ROOT / "tasks" / task_name
    env_mod = importlib.import_module(f"tasks.{task_name}.environment")
    task = Task(task_dir)
    kwargs = {
        "environment_dir": task_dir / "environment",
        "environment_name": "invalid-research",
        "session_id": "invalid-research",
        "trial_paths": TrialPaths(tmp_path),
        "task_env_config": task.config.environment,
        "hours": invalid_hours,
    }
    with pytest.raises(ValueError, match="Unsupported research hours"):
        env_mod.JEVEnvironment(**kwargs)
    with pytest.raises(ValueError, match="only for the verifier"):
        env_mod.JEVEnvironment(
            **kwargs,
            recovery_resources={
                "research_seconds": 3600,
                "gpus": 1,
                "cpus": 12,
                "memory_mb": 153600,
            },
        )
