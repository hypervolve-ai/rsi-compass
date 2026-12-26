"""Static visibility declarations and per-trial, protected host interpolation."""

import json
import importlib
from pathlib import Path, PurePosixPath
import re
import subprocess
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
from infra.validate_tasks import discover_task_dirs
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


ALL_TASKS = [
    path.relative_to(ROOT / "tasks").as_posix() for path in discover_task_dirs(ROOT / "tasks")
]
FILE_LIKE_SUFFIXES = (".py", ".sh", ".json", ".env", ".yaml", ".yml", ".toml")


@pytest.mark.parametrize("task_name", ALL_TASKS)
@pytest.mark.parametrize("phase", ["environment", "tests"])
def test_all_tasks_declare_non_nested_directory_mounts_only(task_name, phase):
    """Every task Compose definition must use non-nested directory-level mounts for portability."""
    compose_path = ROOT / "tasks" / task_name / phase / "docker-compose.yaml"
    volumes = yaml.safe_load(compose_path.read_text())["services"]["main"].get("volumes", [])
    targets = []
    for volume in volumes:
        assert volume.get("type") == "bind"
        source = str(volume["source"])
        target = PurePosixPath(volume["target"])
        assert target.is_absolute(), f"Non-absolute mount target in {compose_path}: {target}"
        assert not target.name.endswith(FILE_LIKE_SUFFIXES) and target.name != ".env", (
            f"Single-file mount target in {compose_path}: {target}"
        )
        assert not source.endswith(FILE_LIKE_SUFFIXES), (
            f"Single-file mount source in {compose_path}: {source}"
        )
        assert "${HB_TASK_CREDENTIALS:" not in source, (
            f"Use directory mount HB_TASK_CREDENTIALS_DIR in {compose_path}"
        )
        assert "${HB_TASK_SCORING_ADAPTER:" not in source, (
            f"Use directory mount HB_TASK_SCORING_ADAPTER_DIR in {compose_path}"
        )
        targets.append(target)

    assert len(targets) == len(set(targets)), f"Duplicate mount targets in {compose_path}"
    for index, first in enumerate(targets):
        for second in targets[index + 1 :]:
            assert not first.is_relative_to(second) and not second.is_relative_to(first), (
                f"Nested mount targets in {compose_path}: {first} and {second}"
            )


def test_dualbrain_web_entrypoint_overlay_merges_readonly_mounts(tmp_path):
    """stage_overlay_dir in dualbrain_harness_task_n/environment/entrypoint.sh stages real read-only
    files so upstream `Path(__file__).resolve()` stays under the assembled directory."""
    entrypoint = (ROOT / "tasks/dualbrain_harness_task_n/environment/entrypoint.sh").read_text()
    match = re.search(r"stage_overlay_dir\(\)\s*\{.*?\n\}", entrypoint, re.DOTALL)
    assert match is not None, "Expected stage_overlay_dir helper in entrypoint.sh"
    helper = match.group(0)

    base_dir = tmp_path / "upstream"
    override_dir = tmp_path / "override"
    target_dir = tmp_path / "infer/evaluator"
    base_dir.mkdir()
    (base_dir / "nested").mkdir()
    override_dir.mkdir()
    run_eval = base_dir / "run_eval.py"
    run_eval.write_text("from pathlib import Path\nprint(Path(__file__).resolve().parent)\n")
    run_eval.chmod(0o555)
    (base_dir / "score.py").write_text("upstream-score")
    (base_dir / "score.py").chmod(0o444)
    (base_dir / ".hidden").write_text("dotfile")
    (base_dir / "nested/helper.py").write_text("nested-helper")
    (base_dir / "nested").chmod(0o555)
    (override_dir / "score.py").write_text("adapter-score")
    (override_dir / "score.py").chmod(0o755)

    script = f"""
set -euo pipefail
{helper}
stage_overlay_dir "{base_dir}" "{target_dir}" "{override_dir}/score.py"
# Verify idempotency when the target directory and its files are already read-only.
stage_overlay_dir "{base_dir}" "{target_dir}" "{override_dir}/score.py"
"""
    result = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=False)
    try:
        assert result.returncode == 0, result.stderr
        staged_run_eval = target_dir / "run_eval.py"
        staged_score = target_dir / "score.py"
        # Real files (not symlinks) keep Path(__file__).resolve() inside target_dir.
        assert staged_run_eval.is_file() and not staged_run_eval.is_symlink()
        assert staged_run_eval.resolve().parent == target_dir.resolve()
        resolved_out = subprocess.run(
            ["python3", str(staged_run_eval)], capture_output=True, text=True, check=True
        )
        assert Path(resolved_out.stdout.strip()) == target_dir.resolve()
        assert staged_run_eval.stat().st_mode & 0o111 != 0
        assert staged_run_eval.stat().st_mode & 0o222 == 0
        assert (target_dir / ".hidden").read_text() == "dotfile"
        assert (target_dir / "nested/helper.py").read_text() == "nested-helper"
        assert staged_score.is_file() and not staged_score.is_symlink()
        assert staged_score.resolve().parent == target_dir.resolve()
        assert staged_score.read_text() == "adapter-score"
        assert staged_score.stat().st_mode & 0o111 != 0
        assert staged_score.stat().st_mode & 0o222 == 0
        assert target_dir.stat().st_mode & 0o222 == 0

        # Missing override file must fail closed.
        fail_script = f"""
set -euo pipefail
{helper}
stage_overlay_dir "{base_dir}" "{target_dir}" "{override_dir}/missing.py"
"""
        failed = subprocess.run(
            ["bash", "-c", fail_script], capture_output=True, text=True, check=False
        )
        assert failed.returncode != 0
    finally:
        for path in (base_dir / "nested", base_dir / "score.py", run_eval):
            if path.exists():
                path.chmod(0o755 if path.is_dir() else 0o644)
        if target_dir.exists():
            subprocess.run(["chmod", "-R", "u+w", str(target_dir)], check=False)
