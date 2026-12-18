"""Static visibility declarations and per-trial, protected host interpolation."""

import json
import importlib
from pathlib import Path
import re
from unittest.mock import patch

import pytest
import toml
import yaml
from harbor.environments.docker.docker import DockerEnvironment
from harbor.models.task.config import NetworkMode, NetworkPolicy
from harbor.models.task.task import Task
from harbor.models.trial.paths import TrialPaths

from infra.task_environment import TaskDockerEnvironment
from infra.task_sources import inventory
from tasks.jev_rsi_task_b.environment import JEVEnvironment

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(params=["post_training_task_b", "post_training_task_n", "jev_rsi_task_b"])
def prepared_task(request, tmp_path, monkeypatch):
    name = request.param
    original = ROOT / "tasks" / name
    task = tmp_path / name
    for phase in ("environment", "tests"):
        (task / phase).mkdir(parents=True)
        (task / phase / "docker-compose.yaml").write_bytes(
            (original / phase / "docker-compose.yaml").read_bytes()
        )
    if name == "jev_rsi_task_b":
        (task / "task.toml").write_bytes((original / "task.toml").read_bytes())
    else:
        config = toml.loads((original / "task.toml").read_text())
        for key in ("models", "datasets"):
            path = tmp_path / key
            path.mkdir()
            config["metadata"]["shared_inputs"][key]["default_path"] = str(path)
        (task / "task.toml").write_text(toml.dumps(config))
    records = {}
    for key in json.loads((original / "provenance.json").read_text())["external_sources"]:
        path = tmp_path / "published" / key
        path.mkdir(parents=True)
        (path / ".identity").write_text(key)
        if key == "tree":
            for sub in ("assets/infer", "assets/eval", "eval_scripts"):
                (path / sub).mkdir(parents=True)
        records[key] = {
            "env": "FIXTURE_" + key.upper(),
            "default_path": str(path),
            "inventory": inventory(path),
            "snapshot": key not in ("model", "research_data", "test_data"),
        }
    (task / "provenance.json").write_text(json.dumps({"external_sources": records}))
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    monkeypatch.setenv("JEV_TRAIN_ENV", str(runtime))
    for var in ("PTB_SHARED_MODELS", "PTB_SHARED_DATASETS"):
        monkeypatch.delenv(var, raising=False)
    return name, task


def make_env(name, task, phase, trial):
    original = Task(ROOT / "tasks" / name)
    cls = (
        JEVEnvironment
        if name == "jev_rsi_task_b"
        else importlib.import_module(f"tasks.{name}.environment").PTBEnvironment
    )
    return cls(
        environment_dir=task / ("environment" if phase == "research" else "tests"),
        environment_name="compose-test",
        session_id="compose-test",
        trial_paths=TrialPaths(trial),
        task_env_config=original.config.environment
        if phase == "research"
        else original.config.verifier.environment,
        network_policy=NetworkPolicy(
            network_mode=NetworkMode.PUBLIC if phase == "research" else NetworkMode.NO_NETWORK
        ),
    )


@pytest.mark.parametrize("phase", ["research", "test"])
def test_declared_mounts_resolve_to_verified_trial_paths(prepared_task, phase, tmp_path):
    name, task = prepared_task
    env = make_env(name, task, phase, tmp_path / "trial")
    env._prepare_compose_sources()
    assert "volumes" not in env._runtime_overlay()["services"]["main"]
    values = env._compose_env_vars()
    declarations = yaml.safe_load((env.environment_dir / "docker-compose.yaml").read_text())[
        "services"
    ]["main"]["volumes"]
    resolved = {}
    for volume in declarations:
        source = re.sub(r"\$\{([A-Z_]+)(?::\?[^}]+)?\}", lambda m: values[m[1]], volume["source"])
        resolved[volume["target"]] = source
        assert Path(source).is_absolute()
        assert Path(source).is_dir()
        assert volume["bind"]["create_host_path"] is False
        assert volume["read_only"] is (phase == "test" or not volume["target"].startswith("/app/"))
    storage = "live-storage" if phase == "research" else "verifier-inputs"
    for target in ("/app/work", "/app/output"):
        assert storage in resolved[target]
        if phase == "test":
            assert env._artifact_inputs[target] == Path(resolved[target])
    assert ("/tests" in resolved) is (phase == "test")
    if name == "jev_rsi_task_b":
        assert resolved["/opt/env/valen-train-torch210"] == values["HB_TASK_TRAIN_ENV"]
        if phase == "research":
            assert (
                "/task-sources/validation"
                in resolved["/opt/task-tree/assets/infer/validation_evaluator"]
            )
            assert "/published/model" in resolved["/opt/task-tree/assets/infer/model_init"]
            assert "/opt/task-tree/evaluate" not in resolved
            assert "/opt/task-tree/assets/eval" not in resolved
        else:
            assert "/task-sources/scorer" in resolved["/opt/task-tree/evaluate"]
            assert "/published/test_data" in resolved["/opt/task-tree/assets/eval"]
            assert not any("/assets/infer" in target for target in resolved)
    else:
        assert resolved["/opt/models"] == values["HB_TASK_SOURCE_MODELS"]
        assert resolved["/opt/datasets"] == values["HB_TASK_SOURCE_DATASETS"]
        assert "/task-sources/tree/assets/infer" in resolved["/opt/task-tree/assets/infer"]
        assert ("/opt/task-tree/assets/eval" in resolved) is (phase == "test")
        assert ("/opt/eval-tools" in resolved) is (phase == "test")


def test_source_variables_are_isolated_and_cannot_be_overridden(prepared_task, tmp_path):
    name, task = prepared_task
    first = make_env(name, task, "research", tmp_path / "first")
    second = make_env(name, task, "test", tmp_path / "second")
    first._prepare_compose_sources()
    second._prepare_compose_sources()
    contaminated = {key: "/unverified" for key in first._compose_sources}
    contaminated.update(HB_TASK_INJECTED="/unverified", HTTP_PROXY="fixture")
    with patch.object(DockerEnvironment, "_compose_env_vars", return_value=contaminated):
        for instance in (first, second):
            env = instance._compose_env_vars()
            assert env["HB_TASK_WORK_DIR"] == instance._compose_sources["HB_TASK_WORK_DIR"]
            assert env["HTTP_PROXY"] == "fixture"
            assert "HB_TASK_INJECTED" not in env
        assert (
            first._compose_env_vars()["HB_TASK_WORK_DIR"]
            != second._compose_env_vars()["HB_TASK_WORK_DIR"]
        )


def test_unprepared_environment_does_not_accept_host_source_variables():
    instance = object.__new__(TaskDockerEnvironment)
    instance._compose_sources = {}
    with patch.object(
        DockerEnvironment, "_compose_env_vars", return_value={"HB_TASK_OUTPUT_DIR": "/unverified"}
    ):
        assert instance._compose_env_vars() == {}
