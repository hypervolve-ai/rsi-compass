"""Launcher regressions across tasks, without containers or model requests."""

import importlib
import json
import os
import shutil
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest

from infra import job_audit, task_launcher


ROOT = Path(__file__).resolve().parents[1]
PTB_BENCHMARKS = {"post_training_task_b": "gsm8k", "post_training_task_n": "math500"}
DUALBRAIN_JOB_NAMES = {
    "dualbrain_harness_task_b": "dualbrain_research",
    "dualbrain_harness_task_n": "dualbrain_web",
}
DUALBRAIN_TASKS = ["dualbrain_harness_task_n", "dualbrain_harness_task_b"]
TASKS = [
    "post_training_task_b",
    "post_training_task_n",
    "jev_rsi_task_b",
    "jev_rsi_task_n",
    *DUALBRAIN_TASKS,
]


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("dry_run", [False, True])
def test_launch_preserves_task_config_environment_and_dry_run(
    task, dry_run, tmp_path, monkeypatch, capsys, fixed_services
):
    module = importlib.import_module(f"tasks.{task}.run")
    native = tomllib.loads((ROOT / "tasks" / task / "task.toml").read_text())
    agent = {"name": "nop", "model_name": "original", "kwargs": {"custom": True}}
    agent_file = tmp_path / "agent.json"
    agent_file.write_text(json.dumps(agent))
    monkeypatch.setenv("HTTPS_PROXY", "http://fixture-user:fixture-secret@proxy.invalid")
    monkeypatch.setenv("HF_ENDPOINT", "https://mirror.invalid")
    monkeypatch.setenv("PYTHONPATH", "/caller/imports")
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "0")
    monkeypatch.setattr(shutil, "which", lambda name: "/bin/harbor")
    monkeypatch.chdir(tmp_path)
    original_env = dict(os.environ)
    calls = []

    def execute(command, *, cwd, env):
        path = Path(command[3])
        calls.append((command, path, json.loads(path.read_text())))
        assert cwd == ROOT
        assert env["PYTHONPATH"] == str(ROOT) + os.pathsep + "/caller/imports"
        assert env["PYTHONDONTWRITEBYTECODE"] == "1"
        assert env["HTTPS_PROXY"] == original_env["HTTPS_PROXY"]
        return SimpleNamespace(returncode=7)

    monkeypatch.setattr(task_launcher.subprocess, "run", execute)
    argv = ["--agent-config", str(agent_file), "--model", "selected", "--job-name", "example"]
    if dry_run:
        argv.append("--dry-run")
    status = module.main(argv)
    if dry_run and task in DUALBRAIN_TASKS:
        assert status == 0 and not calls
        config = json.loads(capsys.readouterr().out)
    else:
        assert status == 7 and len(calls) == 1
        command, path, config = calls[0]
        assert command[0] == ("/bin/harbor" if task in PTB_BENCHMARKS else "harbor")
        assert ("--dry-run" in command) == dry_run
        assert not path.parent.exists()
    assert config["jobs_dir"] == "jobs/" + PTB_BENCHMARKS.get(
        task, DUALBRAIN_JOB_NAMES.get(task, task)
    )
    assert config["job_name"] == "example"
    assert config["tasks"] == [{"path": "tasks/" + task}]
    assert config["agents"] == [
        {
            **agent,
            "model_name": "selected",
            "override_timeout_sec": native["agent"]["timeout_sec"],
        }
    ]
    assert config["verifier"]["override_timeout_sec"] == native["verifier"]["timeout_sec"]
    forwarded = config["environment"]["env"]
    assert forwarded["HTTPS_PROXY"] == "${HTTPS_PROXY}"
    assert ("HF_ENDPOINT" in forwarded) == (task in PTB_BENCHMARKS)
    assert "fixture-secret" not in json.dumps(config)
    assert json.loads(agent_file.read_text()) == agent
    assert dict(os.environ) == original_env


@pytest.mark.parametrize(
    "job_name", ["", ".", "..", "../outside", "/outside", "nested/job", r"nested\job"]
)
def test_output_directory_rejects_path_names(tmp_path, job_name):
    task = tmp_path / "tasks/example"
    with pytest.raises(ValueError, match="job_name"):
        task_launcher.validate_output_path(task, {"jobs_dir": "jobs/example", "job_name": job_name})


def test_output_directory_handles_absolute_paths_and_rejects_escaping_symlinks(
    tmp_path, monkeypatch
):
    task = tmp_path / "repo/tasks/example_ptb"
    jobs = task.parents[1] / "jobs/example_ptb"
    jobs.mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    task_launcher.validate_output_path(task, {"jobs_dir": str(jobs), "job_name": "run"})
    with pytest.raises(ValueError, match="jobs_dir"):
        task_launcher.validate_output_path(task, {"jobs_dir": "jobs/example"})
    (jobs / "escape").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="job_name"):
        task_launcher.validate_output_path(task, {"jobs_dir": str(jobs), "job_name": "escape"})


def test_launch_removes_temporary_config_when_process_cannot_start(tmp_path, monkeypatch):
    paths = []

    def fail(command, **kwargs):
        paths.append(Path(command[3]))
        assert paths[-1].is_file()
        raise OSError("fixture launch failure")

    monkeypatch.setattr(task_launcher.subprocess, "run", fail)
    with pytest.raises(OSError, match="fixture launch failure"):
        task_launcher.run_harbor(tmp_path / "tasks/example", {}, {})
    assert not paths[0].parent.exists()


@pytest.mark.parametrize("task", DUALBRAIN_TASKS)
@pytest.mark.parametrize("research_status,audit_status", [(0, 0), (0, 9), (7, 0), (7, 9)])
def test_post_run_audit_keeps_task_arguments_and_failure_status(
    task, research_status, audit_status, tmp_path, monkeypatch, fixed_services
):
    module = importlib.import_module(f"tasks.{task}.run")
    root = tmp_path / "tasks" / task
    shutil.copytree(
        ROOT / "tasks" / task, root, ignore=shutil.ignore_patterns("authoring", "__pycache__")
    )
    monkeypatch.setattr(module, "ROOT", root)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fixture-auth")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://judge.invalid")
    monkeypatch.setattr(shutil, "which", lambda name: "/fixture/claude")
    job = tmp_path / "jobs" / DUALBRAIN_JOB_NAMES.get(task, task) / "example"
    trial = job / "trial"
    trial.mkdir(parents=True)
    (trial / "config.json").write_text("{}")
    (trial / "result.json").write_text("{}")
    reward = trial / "verifier/reward.json"
    reward.parent.mkdir()
    reward.write_text('{"cost_adjusted_success": 0.5}\n')
    calls = []

    def execute(command, *, cwd, env):
        calls.append(command)
        assert cwd == tmp_path
        return SimpleNamespace(
            returncode=research_status if command[0] == "harbor" else audit_status
        )

    monkeypatch.setattr(task_launcher.subprocess, "run", execute)
    args = [
        "--agent",
        "custom.module:Agent",
        "--model",
        "research-model",
        "--job-name",
        "example",
        "--audit-model",
        "judge-model",
    ]
    assert module.main(args) == (research_status or audit_status)
    assert len(calls) == 2
    command = calls[-1]
    assert command[1] == str(root / "audit.py")
    assert command[command.index("--trial") + 1] == str(trial)
    assert command[command.index("--agent-identity") + 1] == "custom.module:Agent / research-model"
    assert "--claude" not in command and "--env-file" not in command
    report = json.loads((job / "diagnostics/audit-launch.json").read_text())
    assert report == {
        "judge_model": "judge-model",
        "judge_harness": "claude-code",
        "trials": {"trial": {"returncode": audit_status}},
        "completed": audit_status == 0,
    }
    assert reward.read_text() == '{"cost_adjusted_success": 0.5}\n'
    assert "fixture-auth" not in json.dumps(report)


@pytest.mark.parametrize("unfinished_trial", [False, True])
def test_audit_without_finished_trials_cannot_succeed(tmp_path, monkeypatch, unfinished_trial):
    if unfinished_trial:
        trial = tmp_path / "trial"
        trial.mkdir()
        (trial / "config.json").write_text("{}")
    monkeypatch.setattr(
        job_audit.subprocess, "run", lambda *a, **kw: pytest.fail("Unexpected audit")
    )
    assert (
        job_audit.audit_job(ROOT / "tasks/example", tmp_path, "judge", "claude-code", {}, {}) == 1
    )
    report = json.loads((tmp_path / "diagnostics/audit-launch.json").read_text())
    assert report["completed"] is False
    if unfinished_trial:
        assert report["trials"]["trial"] == {"error": "Harbor trial has not finished"}
    else:
        assert report["trials"] == {}
        assert report["error"] == "No completed Harbor trial was available for auditing"


ALL_TASKS = sorted(path.parent.name for path in (ROOT / "tasks").glob("*/task.toml"))


@pytest.mark.parametrize("task", ALL_TASKS)
def test_env_import_path_override_works_across_all_task_launchers(
    task, tmp_path, monkeypatch, capsys, fixed_services
):
    from harbor.models.job.config import JobConfig

    module = importlib.import_module(f"tasks.{task}.run")
    monkeypatch.setattr(shutil, "which", lambda name: "/bin/harbor")
    calls = []

    def execute(command, *, cwd, env):
        config = json.loads(Path(command[3]).read_text())
        calls.append(config)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(task_launcher.subprocess, "run", execute)
    custom_backend = "custom_sandbox.backend:RemoteTaskEnvironment"
    status = module.main(
        [
            "--agent",
            "nop",
            "--job-name",
            "backend-override",
            "--env-import-path",
            custom_backend,
            "--dry-run",
        ]
    )
    assert status == 0
    if task in DUALBRAIN_TASKS:
        config = json.loads(capsys.readouterr().out)
    else:
        assert len(calls) == 1
        config = calls[0]
    JobConfig.model_validate(config)
    assert config["environment"]["import_path"] == custom_backend


@pytest.mark.parametrize(
    "invalid_path",
    [
        "",
        "no_colon",
        ":MissingModule",
        "missing_class:",
        "bad-module:Env",
        "pkg.mod:bad-class",
        "a:b:c",
        "123.mod:Env",
    ],
)
def test_validate_environment_import_path_rejects_malformed_values(invalid_path):
    with pytest.raises(ValueError, match="module.path:ClassName"):
        task_launcher.validate_environment_import_path(invalid_path)


def test_env_import_path_cli_validation_and_mutual_exclusion(monkeypatch):
    ptb = importlib.import_module("tasks.post_training_task_b.run")
    with pytest.raises(SystemExit) as exc:
        ptb.main(["--agent", "nop", "--env-import-path", "bad-spec", "--dry-run"])
    assert exc.value.code == 2

    pg = importlib.import_module("tasks.proteingym_task_b.run")
    with pytest.raises(SystemExit) as exc:
        pg.main(
            [
                "--agent",
                "nop",
                "--environment",
                "cpu-probe",
                "--env-import-path",
                "custom.mod:Env",
                "--dry-run",
            ]
        )
    assert exc.value.code == 2

    t2opt = importlib.import_module("tasks.terminus2opt_task_b.run")
    with pytest.raises(SystemExit) as exc:
        t2opt.main(["--check-inputs", "--env-import-path", "custom.mod:Env"])
    assert exc.value.code == 2
