"""Behavioral contracts for the default GSM8K research settings and input caches."""

import importlib.util
import json
import os
import tomllib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from infra import task_launcher
from harbor.models.job.config import JobConfig
from harbor.environments.docker.docker import DockerEnvironment
from tasks.post_training_task_b import environment, run as launcher

TASK = Path(__file__).resolve().parents[1] / "tasks/post_training_task_b"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prepare = load("gsm8k_default_prepare", TASK / "environment/prepare.py")


def test_default_task_does_not_select_an_agent_or_install_claude():
    job = launcher.build_config({}, {"name": "nop"})
    JobConfig.model_validate(job)
    assert job["tasks"] == [{"path": "tasks/post_training_task_b"}]
    assert job["agents"] == [{"name": "nop", "override_timeout_sec": 18000}]
    assert (
        job["environment"]["import_path"] == "tasks.post_training_task_b.environment:PTBEnvironment"
    )
    assert "ANTHROPIC" not in json.dumps(job)
    for file in ("Dockerfile",):
        assert "claude-agent-sdk" not in (TASK / "environment" / file).read_text()
    config = tomllib.loads((TASK / "task.toml").read_text())
    assert config["agent"]["timeout_sec"] == 18000
    assert "gpu_types" not in config["environment"]
    assert "gpu_types" not in config["verifier"]["environment"]
    assert config["verifier"]["timeout_sec"] == 7200
    assert config["verifier"]["collect"][0]["command"] == "python3 /opt/finish_research.py"
    assert set(config["artifacts"]) == {"/app/work", "/app/output"}
    assert not (TASK / "authoring/reproduction").exists()


def test_historical_claude_settings_are_an_explicit_optional_agent_config():
    config = json.loads(
        (TASK.parents[1] / "configs/agents/claude-code-glm-5.3-flash-max.json").read_text()
    )
    assert config["model_name"] == "glm-5.3-flash"
    options = config["kwargs"]
    assert options["version"] == "2.1.292"
    assert options["reasoning_effort"] == "max"
    assert options["max_thinking_tokens"] is None


def test_shared_input_drift_and_missing_files_fail(tmp_path):
    import hashlib

    file = tmp_path / "generation_config.json"
    file.write_text('{"do_sample": true}')
    expected = {file.name: hashlib.sha256(file.read_bytes()).hexdigest()}
    assert prepare.verify_files(tmp_path, expected) == expected
    file.write_text('{"do_sample": false}')
    with pytest.raises(ValueError, match="differs from the aligned run"):
        prepare.verify_files(tmp_path, expected)
    file.unlink()
    with pytest.raises(FileNotFoundError, match="Required shared input"):
        prepare.verify_files(tmp_path, expected)


def test_generated_mounts_match_exported_phase_visibility():
    import yaml
    from tasks.post_training_task_b.configuration import compose

    for phase, directory in (("research", "environment"), ("test", "tests")):
        actual = yaml.safe_load((TASK / directory / "docker-compose.yaml").read_text())
        assert actual == compose(TASK, phase)
        volumes = actual["services"]["main"]["volumes"]
        assert all(not v["bind"]["create_host_path"] for v in volumes)
        assert all(
            v["read_only"] == (phase == "test" or not v["target"].startswith("/app/"))
            for v in volumes
        )
        targets = {v["target"] for v in volumes}
        assert "/opt/task-tree/assets/infer" in targets
        assert ("/opt/task-tree/assets/eval" in targets) == (phase == "test")
        assert ("/tests" in targets) == (phase == "test")


def test_launcher_leaves_credentials_to_the_selected_agent(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "test-only-key")
    monkeypatch.setenv("MAX_THINKING_TOKENS", "123")
    monkeypatch.delenv("MISSING_SELECTED_KEY", raising=False)
    captured = []

    def run(command, **kwargs):
        captured.append(json.loads(Path(command[3]).read_text()))
        assert kwargs["env"]["OPENAI_API_KEY"] == "test-only-key"
        assert "ANTHROPIC_AUTH_TOKEN" not in kwargs["env"]
        if captured[-1]["agents"][0].get("model_api_key_name") == "MISSING_SELECTED_KEY":
            assert kwargs["env"]["MISSING_SELECTED_KEY"] == "dry-run-placeholder"
        return SimpleNamespace(returncode=0)

    with (
        patch.object(launcher.shutil, "which", return_value="/bin/harbor"),
        patch.object(task_launcher.subprocess, "run", side_effect=run) as process,
    ):
        assert (
            launcher.main(
                [
                    "--agent",
                    "codex",
                    "--model",
                    "test-model",
                    "--api-key-name",
                    "OPENAI_API_KEY",
                    "--agent-kwarg",
                    "reasoning_effort=high",
                    "--job-name",
                    "gsm8k-named-experiment",
                    "--dry-run",
                ],
            )
            == 0
        )
        assert process.call_args.args[0][-1] == "--dry-run"
        assert launcher.main(["--agent", "nop"]) == 0
        assert (
            launcher.main(
                [
                    "--agent",
                    "codex",
                    "--model",
                    "test-model",
                    "--api-key-name",
                    "MISSING_SELECTED_KEY",
                    "--dry-run",
                ],
            )
            == 0
        )
    assert captured[0]["agents"][0]["model_api_key_name"] == "OPENAI_API_KEY"
    assert captured[0]["agents"][0]["kwargs"] == {"reasoning_effort": "high"}
    assert captured[0]["jobs_dir"] == "jobs/gsm8k"
    assert captured[0]["job_name"] == "gsm8k-named-experiment"
    assert captured[1]["agents"][0] == {"name": "nop", "override_timeout_sec": 18000}
    assert "MISSING_SELECTED_KEY" not in os.environ
    with pytest.raises(SystemExit):
        launcher.main([])


@pytest.mark.parametrize("name", ["codex", "claude-code", "terminus-2", "custom.module:Agent"])
def test_all_agents_use_five_hour_research_and_two_hour_scoring(name):
    from harbor.models.task.task import Task

    selected = {"name": name, "model_name": "test-model", "kwargs": {"version": "custom"}}
    config = launcher.build_config({"HTTPS_PROXY": "http://proxy.invalid:8080"}, selected)
    JobConfig.model_validate(config)
    assert config["tasks"] == [{"path": "tasks/post_training_task_b"}]
    assert config["agents"][0]["name"] == name
    assert config["agents"][0]["override_timeout_sec"] == 18000
    assert config["agents"][0]["kwargs"] == {"version": "custom"}
    assert "override_timeout_sec" not in selected
    assert config["verifier"]["override_timeout_sec"] == 7200
    assert config["verifier"]["env"]["POSTTRAINBENCH_EVAL_TIMEOUT_SECONDS"] == "7200"
    assert config["environment"]["env"]["HTTPS_PROXY"] == "${HTTPS_PROXY}"
    prompt = Task(TASK, extra_instructions=config["extra_instructions"]).instruction
    assert "**5 hours (18000 seconds)**" in prompt
    assert "1 hour (3,600 seconds)" not in prompt
    assert "maximum of 1 hours" not in prompt
    assert "{{" not in prompt
    assert "/opt/task-tree/assets/infer/files/evaluate.py" in prompt and "--limit option" in prompt


def test_collection_cleanup_preserves_ancestors(tmp_path):
    finish = load("gsm8k_finish", TASK / "environment/finish_research.py")
    for pid, parent in ((30, 20), (20, 10), (10, 1)):
        (tmp_path / str(pid)).mkdir()
        (tmp_path / str(pid) / "stat").write_text(f"{pid} (command with spaces) S {parent} 0")
    assert finish.ancestor_pids(30, tmp_path) == {1, 10, 20, 30}


def test_runtime_resolves_environment_references_before_exec(monkeypatch):
    monkeypatch.setenv("PTB_TEST_PROXY", "http://proxy.invalid:8080")
    configured = {"HTTPS_PROXY": "${PTB_TEST_PROXY}"}
    with (
        patch.object(DockerEnvironment, "__init__", side_effect=lambda *a, **kw: None) as native,
        patch.object(environment.PTBEnvironment, "_user_compose_paths", return_value=[]),
        patch.object(
            environment.PTBEnvironment, "environment_dir", TASK / "environment", create=True
        ),
    ):
        environment.PTBEnvironment(environment_dir=TASK / "environment", persistent_env=configured)
    assert native.call_args.kwargs["persistent_env"] == {"HTTPS_PROXY": "http://proxy.invalid:8080"}
    assert configured == {"HTTPS_PROXY": "${PTB_TEST_PROXY}"}


@pytest.mark.parametrize(
    "override",
    [
        {"jobs_dir": ".runs/experiment/jobs"},
        {"jobs_dir": "jobs/../.runs/experiment/jobs"},
        {"job_name": "../outside"},
        {"job_name": "/tmp/outside"},
        {"job_name": "..\\outside"},
        {"job_name": ""},
    ],
)
def test_launcher_rejects_redirected_output_before_starting_harbor(override):
    config = launcher.build_config({}, {"name": "nop"})
    config.update(override)
    with (
        patch.object(launcher, "build_config", return_value=config),
        patch.object(launcher.shutil, "which", return_value="/bin/harbor"),
        patch.object(task_launcher.subprocess, "run") as process,
    ):
        with pytest.raises(ValueError, match="jobs_dir|job_name"):
            launcher.main(["--agent", "nop"])
        process.assert_not_called()
