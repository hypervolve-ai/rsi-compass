"""PTB host modules and runtime factories use each task's own implementation."""

import asyncio
import importlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from harbor.agents.factory import AgentFactory
from harbor.environments.factory import EnvironmentFactory
from harbor.models.task.config import NetworkMode, NetworkPolicy
from harbor.models.task.task import Task
from harbor.models.trial.config import AgentConfig
from harbor.models.trial.paths import TrialPaths

from infra.task_environment import TaskDockerEnvironment, TaskEnvironmentMixin
from infra.claude_agent import PreparedClaude


ROOT = Path(__file__).resolve().parents[1]
TASKS = ("post_training_task_b", "post_training_task_n")


@pytest.mark.parametrize(
    "task,environment",
    [
        ("post_training_task_b", "PTBEnvironment"),
        ("post_training_task_n", "PTBEnvironment"),
        ("jev_rsi_task_b", "JEVEnvironment"),
        ("jev_rsi_task_n", "JEVEnvironment"),
        ("dualbrain_harness_task_n", "CUAEnvironment"),
        ("dualbrain_harness_task_b", "ResearchEnvironment"),
    ],
)
def test_single_gpu_option_is_only_declared_by_ptb_tasks(task, environment):
    cls = getattr(importlib.import_module(f"tasks.{task}.environment"), environment)
    assert ("gpu_device" in cls.options_model.model_fields) == (task in TASKS)
    assert "gpu_device" not in TaskDockerEnvironment.options_model.model_fields


@pytest.mark.parametrize("task", TASKS)
def test_host_modules_import_without_the_other_task(task):
    code = """
import importlib
import sys
task = sys.argv[1]
for name in ('audit', 'environment', 'regrade', 'run'):
    importlib.import_module(f'tasks.{task}.{name}')
other = 'post_training_task_n' if task == 'post_training_task_b' else 'post_training_task_b'
assert not any(name == f'tasks.{other}' or name.startswith(f'tasks.{other}.') for name in sys.modules)
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", code, task],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("phase", ["environment", "tests"])
def test_task_environment_loads_its_own_sources_and_phase(task, phase, tmp_path, monkeypatch):
    root = ROOT / "tasks" / task
    package = Task(root)
    config = importlib.import_module(f"tasks.{task}.run").build_config({}, {"name": "nop"})
    current_path = config["environment"]["import_path"]
    assert current_path == f"tasks.{task}.environment:PTBEnvironment"
    frozen = {
        "HB_TASK_SOURCE_" + name.upper(): str(tmp_path / name) for name in ("tree", "eval_tools")
    }
    monkeypatch.setattr(
        TaskEnvironmentMixin,
        "_prepare_base_sources",
        lambda self: dict(frozen),
    )
    for key in (
        "PTB_TASK_B_TREE",
        "PTB_TASK_N_TREE",
        "PTB_EVAL_TOOLS",
        "PTB_SHARED_MODELS",
        "PTB_SHARED_DATASETS",
        "HYPERVOLVE_ASSETS",
    ):
        monkeypatch.delenv(key, raising=False)
    # Isolate default shared-path resolution from any operator-fetched local asset cache.
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "empty-cache"))
    env = EnvironmentFactory.create_environment_from_import_path(
        current_path,
        environment_dir=root / phase,
        environment_name="task-ownership-test",
        session_id="task-ownership-test",
        trial_paths=TrialPaths(tmp_path),
        task_env_config=package.config.environment
        if phase == "environment"
        else package.config.verifier.environment,
        network_policy=NetworkPolicy(
            network_mode=NetworkMode.PUBLIC if phase == "environment" else NetworkMode.NO_NETWORK
        ),
        gpu_device="GPU-selected",
    )
    env._prepare_compose_sources()
    assert env.__class__.__module__ == f"tasks.{task}.environment"
    assert env.phase == ("research" if phase == "environment" else "test")
    sources = package.config.metadata["shared_inputs"]
    assert env._compose_sources == {
        **frozen,
        **{
            "HB_TASK_SOURCE_" + name.upper(): str(Path(record["default_path"]).resolve())
            for name, record in sources.items()
        },
    }
    main = env._runtime_overlay()["services"]["main"]
    assert main["deploy"]["resources"]["reservations"]["devices"][0]["device_ids"] == [
        "GPU-selected"
    ]
    assert ("environment" in main) == (phase == "environment")


@pytest.mark.parametrize("task", TASKS)
def test_ptb_preset_uses_common_agent_without_researcher_injection(task, tmp_path, monkeypatch):
    selected = json.loads((ROOT / "configs/agents/claude-code-glm-5.3-flash-max.json").read_text())
    assert not (ROOT / "tasks" / task / "authoring/agents").exists()
    assert selected["import_path"] == "infra.claude_agent:PreparedClaude"
    assert "material_dir" not in selected["kwargs"]
    assert "CLAUDE_CODE_ADDITIONAL_DIRECTORIES_CLAUDE_MD" not in selected["env"]
    monkeypatch.chdir(tmp_path)
    current = AgentFactory.create_agent_from_config(AgentConfig.model_validate(selected), tmp_path)
    assert type(current) is PreparedClaude
    flags = current.build_cli_flags()
    assert "--plugin-dir" not in flags and "--add-dir" not in flags
    assert "--setting-sources" not in flags and "/opt/researcher" not in flags
    env = SimpleNamespace(upload_dir=AsyncMock())
    asyncio.run(current.configure(env))
    env.upload_dir.assert_not_awaited()


@pytest.mark.parametrize(
    "task,expected_env",
    [
        ("post_training_task_b", "PTB_TASK_B_TREE"),
        ("post_training_task_n", "PTB_TASK_N_TREE"),
    ],
)
def test_ptb_provenance_uses_task_specific_tree_env_and_excludes_pycache(task, expected_env):
    provenance = json.loads((ROOT / "tasks" / task / "provenance.json").read_text())
    sources = provenance["external_sources"]
    assert sources["tree"]["env"] == expected_env
    assert "env_aliases" not in sources["tree"]
    for name in ("tree", "eval_tools"):
        record = sources[name]
        assert "__pycache__" in record.get("exclude", [])
        inventory = record["inventory"]
        assert not any(
            "__pycache__" in path.split("/") or path.endswith(".pyc") for path in inventory["files"]
        )
        assert not any("__pycache__" in path.split("/") for path in inventory["directories"])
