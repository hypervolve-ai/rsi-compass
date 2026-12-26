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
from infra.validate_tasks import discover_task_dirs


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


ALL_TASKS = [
    path.relative_to(ROOT / "tasks").as_posix() for path in discover_task_dirs(ROOT / "tasks")
]


def test_repo_root_and_task_discovery_support_nested_task_suites(tmp_path):
    from infra.validate_tasks import discover_task_tomls

    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'fixture'\n", encoding="utf-8")
    flat_task = tmp_path / "tasks/flat_task"
    nested_task = tmp_path / "tasks/suite_a/nested_task"
    hidden_helper = tmp_path / "tasks/suite_a/_helper"
    for directory in (flat_task, nested_task, hidden_helper):
        directory.mkdir(parents=True)
        (directory / "task.toml").write_text("schema_version = '1.4'\n", encoding="utf-8")

    discovered = discover_task_tomls(tmp_path / "tasks")
    assert discovered == [flat_task / "task.toml", nested_task / "task.toml"]
    assert task_launcher.repo_root_for_task(flat_task) == tmp_path
    assert task_launcher.repo_root_for_task(nested_task) == tmp_path
    # Synthetic paths without pyproject.toml still resolve above tasks/.
    synthetic_nested = tmp_path / "other/tasks/suite_b/example"
    assert task_launcher.repo_root_for_task(synthetic_nested) == tmp_path / "other"


@pytest.mark.parametrize("task", ALL_TASKS)
def test_env_import_path_override_works_across_all_task_launchers(
    task, tmp_path, monkeypatch, capsys, fixed_services
):
    from harbor.models.job.config import JobConfig

    module = importlib.import_module(f"tasks.{task.replace('/', '.')}.run")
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


@pytest.mark.parametrize("task", ALL_TASKS)
def test_env_backend_and_env_kwarg_work_across_all_task_launchers(
    task, tmp_path, monkeypatch, capsys, fixed_services
):
    from harbor.models.job.config import JobConfig
    from infra.task_environment import COMPOSED_ENVIRONMENT_IMPORT_PATH, import_environment_symbol

    module = importlib.import_module(f"tasks.{task.replace('/', '.')}.run")
    monkeypatch.setattr(shutil, "which", lambda name: "/bin/harbor")
    calls = []

    def execute(command, *, cwd, env):
        config = json.loads(Path(command[3]).read_text())
        calls.append(config)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(task_launcher.subprocess, "run", execute)
    backend_base = "custom_sandbox.backend:TaskModalEnvironment"
    argv = [
        "--agent",
        "nop",
        "--job-name",
        "backend-composed",
        "--env-backend",
        backend_base,
        "--env-kwarg",
        "modal_app=rsi-compass",
        "--env-kwarg",
        "retries=3",
        "--env-kwarg",
        "spot=true",
        "--dry-run",
    ]
    if task == "dualbrain_harness_task_n":
        argv.extend(["--disk-reserve-gib", "8"])
    status = module.main(argv)
    assert status == 0
    if task in DUALBRAIN_TASKS:
        config = json.loads(capsys.readouterr().out)
    else:
        assert len(calls) == 1
        config = calls[0]
    JobConfig.model_validate(config)
    assert config["environment"]["import_path"] == COMPOSED_ENVIRONMENT_IMPORT_PATH
    kwargs = config["environment"]["kwargs"]
    assert kwargs["backend_base"] == backend_base
    assert isinstance(import_environment_symbol(kwargs["task_mixin"]), type)
    assert kwargs["modal_app"] == "rsi-compass"
    assert kwargs["retries"] == 3
    assert kwargs["spot"] is True
    if task == "dualbrain_harness_task_n":
        assert kwargs["disk_reserve_gib"] == 8.0


def test_env_backend_and_kwarg_validation_rules(monkeypatch):
    ptb = importlib.import_module("tasks.post_training_task_b.run")
    for bad_argv in (
        [
            "--agent",
            "nop",
            "--env-import-path",
            "a.b:Env",
            "--env-backend",
            "c.d:Backend",
            "--dry-run",
        ],
        ["--agent", "nop", "--env-backend", "bad-backend", "--dry-run"],
        ["--agent", "nop", "--env-kwarg", "no_equals", "--dry-run"],
        ["--agent", "nop", "--env-kwarg", "task_mixin=a.b:C", "--dry-run"],
        ["--agent", "nop", "--env-kwarg", "backend_base=a.b:C", "--dry-run"],
    ):
        with pytest.raises(SystemExit) as exc:
            ptb.main(bad_argv)
        assert exc.value.code == 2

    # ProteinGym allows --env-backend alongside --environment cpu-probe, selecting the CPU mixin.
    pg = importlib.import_module("tasks.proteingym_task_b.run")
    monkeypatch.setattr(shutil, "which", lambda name: "/bin/harbor")
    captured = []

    def execute(command, *, cwd, env):
        captured.append(json.loads(Path(command[3]).read_text()))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(task_launcher.subprocess, "run", execute)
    assert (
        pg.main(
            [
                "--agent",
                "nop",
                "--environment",
                "cpu-probe",
                "--env-backend",
                "custom.mod:Backend",
                "--dry-run",
            ]
        )
        == 0
    )
    assert captured[0]["environment"]["kwargs"]["task_mixin"].endswith(":ProteinGymCPUTaskMixin")

    t2opt = importlib.import_module("tasks.terminus2opt_task_b.run")
    for bad_argv in (
        ["--check-inputs", "--env-backend", "custom.mod:Backend"],
        ["--check-inputs", "--env-kwarg", "foo=bar"],
    ):
        with pytest.raises(SystemExit) as exc:
            t2opt.main(bad_argv)
        assert exc.value.code == 2


def test_regrade_and_evolution_support_env_backend_and_kwargs(tmp_path, monkeypatch):
    from evolution.search.evaluator import FamilySearchSpec, HarborTaskEvaluator
    from evolution.search.mutator import _mutation_job_config
    from evolution.search.runner import build_search_cli_parser, run_search
    from evolution.skills_evolve.runner import build_cli_parser as build_skills_cli_parser
    from evolution.skills_evolve.runtime import evolution_job_config
    from harbor.environments.base import BaseEnvironment
    from infra.task_environment import COMPOSED_ENVIRONMENT_IMPORT_PATH, TaskDockerEnvironment
    from tasks.post_training_task_b import regrade as ptb_regrade
    from tasks.post_training_task_b.environment import PTBTaskMixin

    # Direct Python resolution for standalone regrade.
    resolved = task_launcher.resolve_environment_class(
        ptb_regrade.PTBEnvironment,
        task_mixin=PTBTaskMixin,
        env_backend="infra.task_environment:TaskDockerEnvironment",
    )
    assert issubclass(resolved, PTBTaskMixin)
    assert issubclass(resolved, TaskDockerEnvironment)
    assert issubclass(resolved, BaseEnvironment)

    # PTB regrade CLI forwards resolved composed class and --env-kwarg to regrade_fn.
    seen = {}

    async def fake_regrade(
        model, job_name, gpu_devices=None, *, environment_class=None, env_kwargs=None
    ):
        seen.update(
            model=model,
            job_name=job_name,
            gpu_devices=gpu_devices,
            environment_class=environment_class,
            env_kwargs=env_kwargs,
        )

    monkeypatch.setattr(ptb_regrade, "regrade", fake_regrade)
    model_dir = tmp_path / "ckpt"
    model_dir.mkdir()
    assert (
        ptb_regrade.main(
            [
                "--mode",
                "new",
                "--model",
                str(model_dir),
                "--job-name",
                "regrade-composed",
                "--env-backend",
                "infra.task_environment:TaskDockerEnvironment",
                "--env-kwarg",
                "keep_containers=true",
            ]
        )
        == 0
    )
    assert issubclass(seen["environment_class"], PTBTaskMixin)
    assert issubclass(seen["environment_class"], TaskDockerEnvironment)
    assert seen["env_kwargs"] == [("keep_containers", True)]

    # Recovery refuses to let --env-kwarg overwrite locked original-trial fields.
    from infra import verifier_recovery

    with pytest.raises(ValueError, match="locked recovery fields"):
        import asyncio

        monkeypatch.setattr(
            verifier_recovery,
            "recovery_context",
            lambda root, trial, aliases=(): (
                {"environment": {"kwargs": {"gpu_device": "GPU-0"}}},
                __import__("datetime").datetime.now(__import__("datetime").timezone.utc)
                + __import__("datetime").timedelta(hours=1),
            ),
        )
        asyncio.run(
            verifier_recovery.recover(
                ROOT / "tasks/post_training_task_b",
                tmp_path / "trial",
                "retry-1",
                ptb_regrade.PTBEnvironment,
                "final_model",
                lambda trial, cfg: ({"gpu_device": "GPU-0"}, {}),
                extra_environment_kwargs={"gpu_device": "GPU-1"},
            )
        )

    # Skills Evolve and Search mutator configs accept --env-backend and --env-kwarg.
    evo_task = tmp_path / "evo-task"
    (evo_task / "environment").mkdir(parents=True)
    evidence_dir = tmp_path / "evidence"
    evidence_dir.mkdir()
    skills_cfg = evolution_job_config(
        evo_task,
        evidence_dir,
        {"name": "nop"},
        "evo-job",
        tmp_path,
        600,
        env_backend="infra.task_environment:TaskDockerEnvironment",
        env_kwargs={"keep_containers": True},
    )
    assert skills_cfg["environment"]["import_path"] == COMPOSED_ENVIRONMENT_IMPORT_PATH
    assert skills_cfg["environment"]["kwargs"] == {
        "task_mixin": "evolution.skills_evolve.environment:EvolutionTaskMixin",
        "backend_base": "infra.task_environment:TaskDockerEnvironment",
        "keep_containers": True,
    }
    skills_parser = build_skills_cli_parser(description="test")
    parsed_skills = skills_parser.parse_args(
        [
            "--source-trial",
            str(tmp_path),
            "--agent-config",
            str(tmp_path / "agent.json"),
            "--job-name",
            "evo-1",
            "--output-dir",
            str(tmp_path / "out"),
            "--env-backend",
            "custom.mod:Backend",
            "--env-kwarg",
            "region=us-east",
        ]
    )
    assert parsed_skills.env_backend == "custom.mod:Backend"
    assert parsed_skills.env_kwarg == [("region", "us-east")]

    mut_cfg = _mutation_job_config(
        evo_task,
        evidence_dir,
        {"name": "nop"},
        "mut-job",
        tmp_path / "jobs",
        600,
        env_backend="infra.task_environment:TaskDockerEnvironment",
        env_kwargs={"keep_containers": True},
    )
    assert mut_cfg["environment"]["import_path"] == COMPOSED_ENVIRONMENT_IMPORT_PATH
    assert mut_cfg["environment"]["kwargs"]["task_mixin"] == (
        "evolution.search.mutator:SearchEvolutionTaskMixin"
    )

    # HarborTaskEvaluator forwards --env-backend and lossless --env-kwarg to task run.py.
    spec = FamilySearchSpec(
        family_name="ptb",
        task_name="post_training_task_b",
        task_run_script=ROOT / "tasks/post_training_task_b/run.py",
        jobs_dir=ROOT / "jobs/gsm8k",
        metric_key="accuracy",
        evidence_snapshot_fn=lambda *a, **kw: {},
        guidance="guide",
        gpus_per_trial=1,
        default_turn_seconds=600,
        parse_trial_outcome_fn=lambda *a, **kw: None,
    )
    evaluator = HarborTaskEvaluator(
        spec=spec,
        evolution_job_name="search-1",
        base_agent_config_path=ROOT / "configs/agents/claude-code-glm-5.3-flash-max.json",
        agent_import_path="infra.claude_agent:PreparedClaude",
        env_backend="custom.mod:TaskModalEnvironment",
        env_kwargs={"modal_app": "rsi", "retries": 3, "tag": "123"},
    )
    cmd = evaluator.build_command(
        agent_config_path=tmp_path / "agent.json",
        job_name="node-1",
        gpu_slot="GPU-0",
    )
    assert "--env-backend" in cmd and "custom.mod:TaskModalEnvironment" in cmd
    kw_pairs = [cmd[i + 1] for i, token in enumerate(cmd) if token == "--env-kwarg"]
    assert [task_launcher.parse_env_kwarg(pair) for pair in kw_pairs] == [
        ("modal_app", "rsi"),
        ("retries", 3),
        ("tag", "123"),
    ]

    # Search CLI parser & dry-run plan accept both task and mutator backend overrides.
    from evolution.hill_climb import build_config as hill_climb_builder

    search_parser = build_search_cli_parser(
        spec=spec, methods={"hill_climb": hill_climb_builder}, description="test"
    )
    search_args = search_parser.parse_args(
        [
            "--method",
            "hill_climb",
            "--agent-config",
            str(ROOT / "configs/agents/claude-code-glm-5.3-flash-max.json"),
            "--job-name",
            "search-dry",
            "--env-backend",
            "custom.mod:TaskBackend",
            "--env-kwarg",
            "app=rsi",
            "--mutator-env-backend",
            "custom.mod:CpuBackend",
            "--mutator-env-kwarg",
            "cpu_pool=small",
            "--dry-run",
        ]
    )
    plan = run_search(
        spec=spec,
        method_name="hill_climb",
        method_builder=hill_climb_builder,
        agent_config_path=search_args.agent_config,
        job_name=search_args.job_name,
        env_backend=search_args.env_backend,
        env_kwargs=search_args.env_kwarg,
        mutator_env_backend=search_args.mutator_env_backend,
        mutator_env_kwargs=search_args.mutator_env_kwarg,
        dry_run=True,
        root=tmp_path,
    )
    assert plan["env_backend"] == "custom.mod:TaskBackend"
    assert plan["env_kwargs"] == {"app": "rsi"}
    assert plan["mutator_env_backend"] == "custom.mod:CpuBackend"
    assert plan["mutator_env_kwargs"] == {"cpu_pool": "small"}


def test_recovery_ignores_composed_backend_kwargs_for_proteingym_and_dualbrain_n(tmp_path):
    from tasks.dualbrain_harness_task_n import regrade as cua_regrade
    from tasks.proteingym_common import regrading as pg_regrade
    from tasks.proteingym_common.environment import ProteinGymOptions

    pg_trial = tmp_path / "pg-trial"
    pg_trial.mkdir()
    pg_options, pg_locations = pg_regrade.recovery_options(
        pg_trial,
        {
            "environment": {
                "kwargs": {
                    "task_mixin": "tasks.proteingym_common.environment:ProteinGymTaskMixin",
                    "backend_base": "custom.mod:TaskModalEnvironment",
                    "gpu_device": "GPU-pg-0",
                    "modal_app": "rsi-compass",
                }
            }
        },
    )
    assert pg_locations == {}
    assert "task_mixin" not in pg_options
    assert "backend_base" not in pg_options
    assert "modal_app" not in pg_options
    assert pg_options == {"gpu_device": "GPU-pg-0"}
    assert ProteinGymOptions.model_validate(pg_options).gpu_device == "GPU-pg-0"

    cua_trial = tmp_path / "cua-trial"
    (cua_trial / "environment/research").mkdir(parents=True)
    (cua_trial / "runtime-inputs.json").write_text(
        json.dumps(
            {
                "site_backend": "docker",
                "runtime": "/original/runtime",
                "images": "/original/images",
                "credentials": "/original/services.env",
            }
        )
    )
    (cua_trial / "environment/research/runtime-environment.json").write_text(
        json.dumps(
            {
                "schema_version": "rsi-compass.runtime-environment.v1",
                "backend": "custom",
                "phase": "research",
                "cpus": 8.0,
                "memory_mb": 32768.0,
                "mounts": [],
            }
        )
    )
    _, settings = cua_regrade.recovery_settings(
        cua_trial,
        {
            "environment": {
                "env": {},
                "kwargs": {
                    "task_mixin": "tasks.dualbrain_harness_task_n.environment:CUATaskMixin",
                    "backend_base": "custom.mod:TaskModalEnvironment",
                    "modal_app": "rsi-compass",
                    "disk_reserve_gib": 8.0,
                    "instances": [30, 32],
                },
            }
        },
    )
    assert settings["instances"] == (30, 32)
    assert settings["disk_reserve_gib"] == 8.0
    assert "task_mixin" not in settings
    assert "backend_base" not in settings
    assert "modal_app" not in settings


def test_proteingym_cli_rejects_env_import_path_with_environment_when_argv_is_none(
    monkeypatch, tmp_path
):
    """Direct CLI invocations pass argv=None so conflict detection must inspect sys.argv."""
    import sys
    from tasks.proteingym_common import launcher as pg_launcher
    from tasks.proteingym_common import regrading as pg_regrade

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "regrade.py",
            "--mode",
            "new",
            "--model",
            str(tmp_path),
            "--job-name",
            "check",
            "--environment",
            "cpu-probe",
            "--env-import-path",
            "custom.mod:Env",
        ],
    )
    with pytest.raises(SystemExit) as exc:
        pg_regrade.parse_args(None, "test")
    assert exc.value.code == 2

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run.py",
            "--agent-config",
            str(ROOT / "configs/agents/claude-code-glm-5.3-flash-max.json"),
            "--environment",
            "cpu-probe",
            "--env-import-path",
            "custom.mod:Env",
            "--dry-run",
        ],
    )
    with pytest.raises(SystemExit) as exc:
        pg_launcher.research(ROOT / "tasks/proteingym_task_b", None)
    assert exc.value.code == 2


def test_search_mutator_validates_environment_overrides_eagerly():
    from evolution.search.mutator import IsolatedContainerMutator

    common = {
        "base_agent": {"name": "claude-code"},
        "env": {},
        "evidence_snapshot_fn": lambda *_a, **_kw: {},
    }
    with pytest.raises(ValueError, match="Cannot combine --env-import-path with --env-backend"):
        IsolatedContainerMutator(
            **common,
            env_import_path="a.b:Env",
            env_backend="c.d:Backend",
        )
    with pytest.raises(ValueError, match="valid Python"):
        IsolatedContainerMutator(
            **common,
            env_backend="not-a-valid-path",
        )
    with pytest.raises(ValueError, match="reserved key"):
        IsolatedContainerMutator(
            **common,
            env_kwargs={"backend_base": "a.b:Backend"},
        )


def test_apply_environment_override_auto_sizes_cluster_ttl_across_launchers():
    """Cluster sandbox backends automatically size ttl_seconds above the longest phase timeout."""
    # Direct apply_environment_override checks (long budget, short budget, explicit override, non-cluster).
    long_cfg = {
        "agents": [{"name": "nop", "override_timeout_sec": 21600}],
        "verifier": {"override_timeout_sec": 14400},
        "environment": {"import_path": "tasks.jev_rsi_task_n.environment:JEVEnvironment"},
    }
    task_launcher.apply_environment_override(
        long_cfg,
        env_backend="infra.cluster_environment:ClusterSandboxEnvironment",
        task_mixin="tasks.jev_rsi_task_n.environment:JEVTaskMixin",
    )
    assert long_cfg["environment"]["kwargs"]["ttl_seconds"] == 25200

    short_cfg = {
        "agents": [{"name": "nop", "override_timeout_sec": 7200}],
        "verifier": {"override_timeout_sec": 2700},
        "environment": {"import_path": "tasks.proteingym_common.environment:ProteinGymEnvironment"},
    }
    task_launcher.apply_environment_override(
        short_cfg,
        env_import_path="infra.cluster_environment:GpuProxyEnvironment",
    )
    assert short_cfg["environment"]["kwargs"]["ttl_seconds"] == 14400

    explicit_cfg = {
        "agents": [{"name": "nop", "override_timeout_sec": 28800}],
        "verifier": {"override_timeout_sec": 14400},
        "environment": {},
    }
    task_launcher.apply_environment_override(
        explicit_cfg,
        env_backend="infra.cluster_environment:ClusterSandboxEnvironment",
        task_mixin="tasks.terminus2opt_task_n.environment:Terminus2OptTaskMixin",
        env_kwargs={"ttl_seconds": 9000},
    )
    assert explicit_cfg["environment"]["kwargs"]["ttl_seconds"] == 9000

    non_cluster_cfg = {
        "agents": [{"name": "nop", "override_timeout_sec": 28800}],
        "verifier": {"override_timeout_sec": 14400},
        "environment": {},
    }
    task_launcher.apply_environment_override(
        non_cluster_cfg,
        env_backend="custom.backend:RemoteEnv",
        task_mixin="tasks.jev_rsi_task_n.environment:JEVTaskMixin",
    )
    assert "ttl_seconds" not in non_cluster_cfg["environment"]["kwargs"]

    # End-to-end check on JEV Task N (6h) and PTB Task B (5h) launchers.
    jev_n = importlib.import_module("tasks.jev_rsi_task_n.run")
    jev_cfg = jev_n.build_config(
        6,
        {"name": "nop"},
        env_backend="infra.cluster_environment:ClusterSandboxEnvironment",
    )
    assert jev_cfg["environment"]["kwargs"]["ttl_seconds"] == 25200

    ptb_b = importlib.import_module("tasks.post_training_task_b.run")
    ptb_cfg = ptb_b.build_config(
        {},
        {"name": "nop"},
        env_backend="infra.cluster_environment:ClusterSandboxEnvironment",
    )
    assert ptb_cfg["environment"]["kwargs"]["ttl_seconds"] == 21600
