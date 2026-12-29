"""Single-task entry points and experience loading work without orchestration packages."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tomllib

import pytest

from infra.validate_tasks import discover_task_dirs


ROOT = Path(__file__).resolve().parents[1]
PTB_BENCHMARKS = {"post_training_task_b": "gsm8k", "post_training_task_n": "math500"}
DUALBRAIN_JOB_NAMES = {
    "dualbrain_harness_task_b": "dualbrain_research",
    "dualbrain_harness_task_n": "dualbrain_web",
}
TASKS = [path.relative_to(ROOT / "tasks").as_posix() for path in discover_task_dirs(ROOT / "tasks")]


def expected_jobs_dir(task: str) -> str:
    if task in PTB_BENCHMARKS:
        return "jobs/" + PTB_BENCHMARKS[task]
    if task in DUALBRAIN_JOB_NAMES:
        return "jobs/" + DUALBRAIN_JOB_NAMES[task]
    if task.startswith("scale_rsi_bench/"):
        return "jobs/scale_rsi_bench_" + task.split("/", 1)[1]
    return "jobs/" + task


@pytest.fixture(scope="module")
def standalone_repo(tmp_path_factory):
    repo = tmp_path_factory.mktemp("standalone-runtime")
    for name in ("tasks", "infra", "configs/agents"):
        shutil.copytree(ROOT / name, repo / name, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copyfile(ROOT / "pyproject.toml", repo / "pyproject.toml")
    (repo / "empty.env").write_text("")
    (repo / "bin").mkdir()
    harbor = repo / "bin/harbor"
    harbor.write_text(
        f"#!{sys.executable}\n"
        """import importlib
import json
from pathlib import Path
import sys

from harbor.models.job.config import JobConfig

assert '--dry-run' in sys.argv, 'Standalone checks must not launch research'
config = json.loads(Path(sys.argv[sys.argv.index('-c') + 1]).read_text())
JobConfig.model_validate(config)
for component in [*config['agents'], config['environment']]:
    if component.get('import_path'):
        module, name = component['import_path'].split(':')
        assert getattr(importlib.import_module(module), name)
for task in config['tasks']:
    root = Path(task['path'])
    for entry in ('run', 'environment', 'regrade', 'audit'):
        if (root / (entry + '.py')).is_file():
            importlib.import_module('.'.join((*root.parts, entry)))
assert not any(name.split('.')[0] in {'campaigns', 'evolution', 'experiments'} for name in sys.modules)
print(json.dumps(config))
"""
    )
    harbor.chmod(0o755)
    assert not any((repo / name).exists() for name in ("campaigns", "evolution", "experiments"))
    return repo


def isolated_env(repo, services=None):
    env = {key: os.environ[key] for key in ("PATH", "LANG", "LC_ALL") if key in os.environ}
    env.update(
        PATH=os.pathsep.join([str(repo / "bin"), env.get("PATH", "")]),
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHON_DOTENV_DISABLED="1",
        HVB_ENV_FILE=str(repo / "empty.env"),
        **(services or {}),
    )
    return env


@pytest.mark.parametrize("task", TASKS)
def test_single_task_cli_builds_native_job_without_campaign_or_evolution(
    standalone_repo, tmp_path, fixed_services, task
):
    repo = standalone_repo
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            str(repo / "tasks" / task / "run.py"),
            "--agent-config",
            str(repo / "configs/agents/claude-code-glm-5.3-flash-max.json"),
            "--job-name",
            "standalone-check",
            "--dry-run",
        ],
        cwd=tmp_path,
        env=isolated_env(repo, fixed_services),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    config = json.loads(result.stdout)
    declared = tomllib.loads((repo / "tasks" / task / "task.toml").read_text())
    assert config["agents"][0]["override_timeout_sec"] == declared["agent"]["timeout_sec"]
    assert config["verifier"]["override_timeout_sec"] == declared["verifier"]["timeout_sec"]
    assert config["jobs_dir"] == expected_jobs_dir(task)
    assert config["job_name"] == "standalone-check"
    assert not (repo / "jobs").exists()


def test_existing_experience_loads_in_both_harnesses_without_evolution(standalone_repo):
    repo = standalone_repo
    tests = repo / "tests"
    tests.mkdir()
    for name in ("conftest.py", "test_agent_experience.py"):
        shutil.copyfile(ROOT / "tests" / name, tests / name)
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "pytest",
            "-q",
            str(tests / "test_agent_experience.py"),
        ],
        cwd=repo,
        env=isolated_env(repo),
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
