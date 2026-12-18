"""PTB execution consumes generated materials without authoring inputs."""

import asyncio
import importlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
import toml
import yaml
from harbor.models.task.config import NetworkMode, NetworkPolicy
from harbor.models.task.task import Task
from harbor.models.trial.paths import TrialPaths

from infra.task_sources import inventory

ROOT = Path(__file__).resolve().parents[1]
TASKS = ("post_training_task_b", "post_training_task_n")


@pytest.mark.parametrize("task", TASKS)
def test_declared_shared_inputs_match_both_phase_mounts(task):
    root = ROOT / "tasks" / task
    inputs = Task(root).config.metadata["shared_inputs"]
    assert set(inputs) == {"models", "datasets"}
    for phase in ("environment", "tests"):
        volumes = yaml.safe_load((root / phase / "docker-compose.yaml").read_text())["services"][
            "main"
        ]["volumes"]
        for name, record in inputs.items():
            volume = next(
                v
                for v in volumes
                if v["source"].startswith("${HB_TASK_SOURCE_" + name.upper() + ":")
            )
            assert volume["target"] == record["target"]
            assert record["env"] == "PTB_SHARED_" + name.upper()


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize(
    "compose_file", ["environment/docker-compose.yaml", "tests/docker-compose.yaml"]
)
def test_ptb_validation_detects_compose_drift(task, compose_file, tmp_path):
    from infra.validate_tasks import validate

    target = tmp_path / task
    shutil.copytree(ROOT / "tasks" / task, target, ignore=shutil.ignore_patterns("__pycache__"))
    validate(target)
    path = target / compose_file
    changed = path.read_bytes() + b"\n"
    path.write_bytes(changed)
    with pytest.raises(ValueError, match="Upstream asset changed"):
        validate(target)
    assert path.read_bytes() == changed


@pytest.fixture(params=TASKS)
def runtime_task(request, tmp_path, monkeypatch):
    name = request.param
    root = tmp_path / "runtime/tasks" / name
    shutil.copytree(
        ROOT / "tasks" / name,
        root,
        ignore=shutil.ignore_patterns("authoring", "__pycache__"),
    )
    config = toml.loads((root / "task.toml").read_text())
    inputs = {}
    for key in ("models", "datasets"):
        path = tmp_path / key
        path.mkdir()
        inputs[key] = {
            "env": "PTB_FIXTURE_" + key.upper(),
            "default_path": str(path),
            "target": "/declared/" + key,
        }
        monkeypatch.delenv(inputs[key]["env"], raising=False)
    config["metadata"]["shared_inputs"] = inputs
    (root / "task.toml").write_text(toml.dumps(config))
    for phase in ("environment", "tests"):
        path = root / phase / "docker-compose.yaml"
        compose = yaml.safe_load(path.read_text())
        for volume in compose["services"]["main"]["volumes"]:
            for key, record in inputs.items():
                if volume["source"].startswith("${HB_TASK_SOURCE_" + key.upper() + ":"):
                    volume["target"] = record["target"]
        path.write_text(yaml.safe_dump(compose))
    provenance = json.loads((root / "provenance.json").read_text())
    sources = {}
    for key in ("tree", "eval_tools"):
        path = tmp_path / "published" / key
        path.mkdir(parents=True)
        (path / ".identity").write_text(name + "/" + key)
        if key == "tree":
            for sub in ("assets/infer", "assets/eval", "eval_scripts"):
                (path / sub).mkdir(parents=True)
        variable = "PTB_FIXTURE_" + key.upper()
        monkeypatch.delenv(variable, raising=False)
        sources[key] = {"env": variable, "default_path": str(path), "inventory": inventory(path)}
    provenance["external_sources"] = sources
    (root / "provenance.json").write_text(json.dumps(provenance))
    return name, root, inputs


@pytest.mark.parametrize("task", TASKS)
def test_runtime_imports_do_not_load_authoring_modules(task):
    code = """
import importlib, sys
task = sys.argv[1]
for name in ('run', 'environment', 'regrade', 'audit'):
    importlib.import_module(f'tasks.{task}.{name}')
for name in ('configuration', 'instructions', 'manage'):
    assert f'tasks.{task}.{name}' not in sys.modules, name
assert 'tasks.post_training_common.authoring' not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", code, task], cwd=ROOT, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("research_seconds,evaluation_seconds", [(18000, 7200), (5400, 600)])
def test_launch_and_new_regrade_read_generated_budgets_without_export(
    runtime_task, monkeypatch, tmp_path, research_seconds, evaluation_seconds
):
    name, root, _ = runtime_task
    config = toml.loads((root / "task.toml").read_text())
    config["agent"]["timeout_sec"] = research_seconds
    config["verifier"]["timeout_sec"] = evaluation_seconds
    (root / "task.toml").write_text(toml.dumps(config))
    run = importlib.import_module(f"tasks.{name}.run")
    regrade = importlib.import_module(f"tasks.{name}.regrade")
    monkeypatch.setattr(run, "ROOT", root)
    monkeypatch.setattr(regrade, "ROOT", root)
    job = run.build_config({}, {"name": "nop"})
    assert job["agents"][0]["override_timeout_sec"] == research_seconds
    assert job["verifier"]["override_timeout_sec"] == evaluation_seconds
    assert job["verifier"]["env"]["POSTTRAINBENCH_EVAL_TIMEOUT_SECONDS"] == str(evaluation_seconds)
    assert str(research_seconds) in job["extra_instructions"][0]
    captured = {}

    async def evaluate(plan, report, path):
        captured["plan"] = plan
        report["evaluation"] = {"evaluation_status": "completed"}

    monkeypatch.setattr(regrade, "run_evaluation", evaluate)
    asyncio.run(regrade.regrade(tmp_path / "checkpoint", "generated-materials"))
    assert captured["plan"].timeout_sec == evaluation_seconds
    assert captured["plan"].verifier_env(evaluation_seconds) == {
        "POSTTRAINBENCH_EVAL_TIMEOUT_SECONDS": str(evaluation_seconds)
    }


@pytest.mark.parametrize("phase", ["environment", "tests"])
@pytest.mark.parametrize("override", [False, True])
def test_phase_mounts_use_generated_paths_without_export(
    runtime_task, tmp_path, monkeypatch, phase, override
):
    name, root, inputs = runtime_task
    expected = {}
    for key, record in inputs.items():
        path = Path(record["default_path"])
        if override:
            path = tmp_path / (key + "-override")
            path.mkdir()
            monkeypatch.setenv(record["env"], str(path))
        expected[key] = str(path)
    task = Task(root)
    cls = importlib.import_module(f"tasks.{name}.environment").PTBEnvironment
    env = cls(
        environment_dir=root / phase,
        environment_name="generated-materials",
        session_id="generated-materials",
        trial_paths=TrialPaths(tmp_path / "trial"),
        task_env_config=task.config.environment
        if phase == "environment"
        else task.config.verifier.environment,
        network_policy=NetworkPolicy(
            network_mode=NetworkMode.PUBLIC if phase == "environment" else NetworkMode.NO_NETWORK
        ),
    )
    env._prepare_compose_sources()
    for key, path in expected.items():
        assert env._compose_sources["HB_TASK_SOURCE_" + key.upper()] == path
    for key in ("tree", "eval_tools"):
        assert "/task-sources/" in env._compose_sources["HB_TASK_SOURCE_" + key.upper()]


def test_recovery_uses_generated_mount_targets_and_original_sources_without_export(
    runtime_task, tmp_path, monkeypatch
):
    name, root, inputs = runtime_task
    regrade = importlib.import_module(f"tasks.{name}.regrade")
    monkeypatch.setattr(regrade, "ROOT", root)
    phase = tmp_path / "trial/environment/test"
    phase.mkdir(parents=True)
    (phase / "gpu.txt").write_text("NVIDIA H100 80GB HBM3, GPU-original\n")
    mounts = []
    for key, record in inputs.items():
        monkeypatch.setenv(record["env"], "/wrong/current/path")
        mounts.append({"Destination": record["target"], "Source": "/original/" + key})
    (phase / "container.json").write_text(json.dumps({"mounts": mounts}))
    options, locations = regrade.recovery_options(tmp_path / "trial", {"environment": {}})
    assert options == {"gpu_device": "GPU-original"}
    assert locations == {record["env"]: "/original/" + key for key, record in inputs.items()}


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize(
    "destinations",
    [
        {"models": "/opt/models", "datasets": "/opt/datasets"},
        {
            "models": "/hypervolve/share/data-refactor/models",
            "datasets": "/hypervolve/share/data-refactor/hf/datasets",
        },
    ],
    ids=["current-opt", "legacy-share"],
)
@pytest.mark.parametrize("daemon_prefix", ["", "/daemon-root"])
def test_recovery_accepts_current_and_legacy_mount_targets(
    task, destinations, daemon_prefix, tmp_path, monkeypatch
):
    regrade = importlib.import_module(f"tasks.{task}.regrade")
    trial = tmp_path / "trial"
    phase = trial / "environment/test"
    phase.mkdir(parents=True)
    (phase / "gpu.txt").write_text("NVIDIA H100 80GB HBM3, GPU-original\n")
    (phase / "container.json").write_text(
        json.dumps(
            {
                "mounts": [
                    {
                        "Destination": destinations["models"],
                        "Source": daemon_prefix + "/original/models",
                    },
                    {
                        "Destination": destinations["datasets"],
                        "Source": daemon_prefix + "/original/datasets",
                    },
                    {
                        "Destination": "/app/output",
                        "Source": daemon_prefix + str(trial.resolve() / "verifier-inputs/output"),
                    },
                    {
                        "Destination": "/app/work",
                        "Source": daemon_prefix + str(trial.resolve() / "verifier-inputs/work"),
                    },
                ]
            }
        )
    )
    monkeypatch.setenv("PTB_SHARED_MODELS", "/wrong/models")
    monkeypatch.setenv("PTB_SHARED_DATASETS", "/wrong/datasets")
    options, locations = regrade.recovery_options(trial, {"environment": {}})
    assert options == {"gpu_device": "GPU-original"}
    assert locations == {
        "PTB_SHARED_MODELS": "/original/models",
        "PTB_SHARED_DATASETS": "/original/datasets",
    }
