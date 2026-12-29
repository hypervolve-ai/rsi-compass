"""Shared research-agent resolution, provenance and credential-safe receipts."""

import argparse
from copy import deepcopy
import importlib
import json
from pathlib import Path
import tomllib
from types import SimpleNamespace

import pytest

from infra.agent_config import add_agent_arguments, resolve_agent, resolution_report
from infra import task_launcher
from infra.env_config import Environment, environment_scope
from infra.validate_tasks import discover_task_dirs


ROOT = Path(__file__).resolve().parents[1]
PTB_BENCHMARKS = {"post_training_task_b": "gsm8k", "post_training_task_n": "math500"}
DUALBRAIN_JOB_NAMES = {
    "dualbrain_harness_task_b": "dualbrain_research",
    "dualbrain_harness_task_n": "dualbrain_web",
}
TASKS = [p.relative_to(ROOT / "tasks").as_posix() for p in discover_task_dirs(ROOT / "tasks")]


def expected_jobs_dir(task: str) -> str:
    if task in PTB_BENCHMARKS:
        return "jobs/" + PTB_BENCHMARKS[task]
    if task in DUALBRAIN_JOB_NAMES:
        return "jobs/" + DUALBRAIN_JOB_NAMES[task]
    if task.startswith("scale_rsi_bench/"):
        return "jobs/scale_rsi_bench_" + task.split("/", 1)[1]
    return "jobs/" + task


def declared_budgets(task):
    """Each task owns its research and evaluation budgets; read them instead of assuming a shape."""
    config = tomllib.loads((ROOT / "tasks" / task / "task.toml").read_text())
    return config["agent"]["timeout_sec"], config["verifier"]["timeout_sec"]


def resolve(argv):
    parser = argparse.ArgumentParser()
    add_agent_arguments(parser)
    return resolve_agent(parser.parse_args(argv))


def test_file_cli_and_task_precedence_and_secret_free_receipt(tmp_path):
    file = tmp_path / "agent.json"
    config = {
        "name": "claude-code",
        "model_name": "original",
        "override_timeout_sec": 99,
        "model_api_key_name": "CUSTOM_SECRET",
        "base_url": "https://user:secret@example.test/private-token/v1?key=secret",
        "env": {
            "CUSTOM_SECRET": "fixture-secret",
            "TOKEN_REF": "${TOKEN_REF}",
            "MIXED": "${A}fixture-secret${B}",
        },
        "kwargs": {
            "version": "2.1.292",
            "reasoning_effort": "low",
            "config": {"custom_secret": "fixture-secret"},
        },
    }
    file.write_text(json.dumps(config))
    result = resolve(
        [
            "--agent-config",
            str(file),
            "--model",
            "selected",
            "--agent-kwarg",
            "reasoning_effort=high",
        ]
    )
    assert result.config["import_path"] == "infra.claude_agent:PreparedClaude"
    assert "name" not in result.config
    assert result.config["kwargs"]["reasoning_effort"] == "high"
    assert result.config["env"]["CUSTOM_SECRET"] == "fixture-secret"
    effective = deepcopy(result.config)
    effective["override_timeout_sec"] = 3600
    report = resolution_report(result, effective)
    assert report["sources"]["model_name"] == "cli:--model"
    assert report["sources"]["kwargs.version"].startswith("file:")
    assert report["sources"]["override_timeout_sec"] == "task"
    assert report["sources"]["skip_model_parsing"] == "harbor-default"
    assert report["sources"]["env.CUSTOM_SECRET"].startswith("file:")
    assert report["agent"]["base_url"] == "https://example.test"
    assert report["agent"]["env"]["TOKEN_REF"] == "${TOKEN_REF}"
    assert "fixture-secret" not in json.dumps(report)
    assert "private-token" not in json.dumps(report)
    assert json.loads(file.read_text()) == config


@pytest.mark.parametrize(
    "selection,field",
    [("custom.module:Agent", "import_path"), ("nop", "name"), ("acp:claude", "name")],
)
def test_names_and_custom_imports_have_a_single_identity(selection, field):
    assert resolve(["--agent", selection]).config == {field: selection}


def test_unified_key_preserves_presets_bearer_authentication(tmp_path, monkeypatch):
    from harbor.agents.factory import AgentFactory
    from harbor.models.trial.config import AgentConfig

    monkeypatch.setenv("AGENT_API_KEY", "fixture-research-key")
    result = resolve(
        ["--agent-config", str(ROOT / "configs/agents/claude-code-glm-5.3-flash-max.json")]
    )
    obj = AgentFactory.create_agent_from_config(
        AgentConfig.model_validate(result.config), logs_dir=tmp_path / "agent"
    )
    auth = obj._resolve_auth_env()
    assert auth.get("ANTHROPIC_AUTH_TOKEN") == "fixture-research-key"
    assert not auth.get("ANTHROPIC_API_KEY")
    assert "fixture-research-key" not in json.dumps(result.config)


@pytest.mark.parametrize("harness", ["claude-code", "codex"])
@pytest.mark.parametrize("source", ["config", "file", "shell", "cli"])
@pytest.mark.parametrize("suffix", ["", "/v1/"])
def test_research_url_normalized_for_harness_after_precedence(tmp_path, harness, source, suffix):
    from infra.env_config import load_environment

    file = tmp_path / "agent.json"
    file.write_text(
        json.dumps({"name": harness, "base_url": "https://config.invalid/team" + suffix})
    )
    env_file = tmp_path / ".env"
    env_file.write_text(
        "" if source == "config" else "AGENT_BASE_URL=https://file.invalid/team" + suffix + "\n"
    )
    shell = (
        {"AGENT_BASE_URL": "https://shell.invalid/team" + suffix}
        if source in ("shell", "cli")
        else {}
    )
    argv = ["--agent-config", str(file)]
    if source == "cli":
        argv += ["--base-url", "https://cli.invalid/team" + suffix]
    with environment_scope(load_environment(env_file, environ=shell)):
        result = resolve(argv)
    expected = f"https://{source}.invalid/team" + ("/v1" if harness == "codex" else "")
    assert result.config["base_url"] == expected


@pytest.mark.parametrize(
    "harness,expected",
    [
        ("infra.claude_agent:PreparedClaude", "https://api.invalid/prefix"),
        ("harbor.agents.installed.claude_code:ClaudeCode", "https://api.invalid/prefix"),
        ("harbor.agents.installed.codex:Codex", "https://api.invalid/prefix/v1"),
        ("custom.module:Agent", "https://api.invalid/prefix/v1/"),
        ("acp:claude", "https://api.invalid/prefix/v1/"),
    ],
)
def test_url_normalization_recognizes_builtin_imports_and_preserves_other_agents(harness, expected):
    with environment_scope(Environment({}, None, {})):
        result = resolve(["--agent", harness, "--base-url", "https://api.invalid/prefix/v1/"])
    assert result.config["base_url"] == expected


@pytest.mark.parametrize(
    "config", [{}, {"name": "nop", "import_path": "a:B"}, {"name": "nop", "unknown": 3}]
)
def test_invalid_or_ambiguous_agent_config_is_rejected(tmp_path, config):
    file = tmp_path / "bad.json"
    file.write_text(json.dumps(config))
    with pytest.raises(ValueError):
        resolve(["--agent-config", str(file)])


def test_runtime_locations_are_relative_to_their_input_source(tmp_path, monkeypatch):
    configs = tmp_path / "configs"
    configs.mkdir()
    file = configs / "agent.json"
    runtime = {"cache_dir": "cache"}
    file.write_text(json.dumps({"name": "claude-code", "kwargs": {"runtime": runtime}}))
    monkeypatch.chdir(tmp_path)
    result = resolve(["--agent-config", str(file)])
    assert result.config["kwargs"]["runtime"]["cache_dir"] == str(configs / "cache")
    result = resolve(
        ["--agent-config", str(file), "--agent-kwarg", "runtime=" + json.dumps(runtime)]
    )
    assert result.config["kwargs"]["runtime"]["cache_dir"] == str(tmp_path / "cache")


@pytest.mark.parametrize("task", TASKS)
def test_all_launchers_apply_the_same_agent_overrides(task, tmp_path, monkeypatch, fixed_services):
    module = importlib.import_module(f"tasks.{task.replace('/', '.')}.run")
    captured = []

    def launch(root, config, env, **kwargs):
        captured.append((config, kwargs["agent_resolution"]))
        return 0

    monkeypatch.setattr(module, "run_harbor", launch)
    file = tmp_path / "agent.json"
    file.write_text(json.dumps({"name": "nop", "model_name": "old", "override_timeout_sec": 1}))
    assert (
        module.main(
            [
                "--agent-config",
                str(file),
                "--model",
                "new",
                "--base-url",
                "https://model.test",
                "--api-key-name",
                "MODEL_KEY",
                "--agent-kwarg",
                "reasoning_effort=high",
            ]
        )
        == 0
    )
    config, resolution = captured[0]
    agent = config["agents"][0]
    assert agent["model_name"] == "new"
    assert agent["base_url"] == "https://model.test"
    assert agent["model_api_key_name"] == "MODEL_KEY"
    assert agent["kwargs"]["reasoning_effort"] == "high"
    assert agent["override_timeout_sec"] == declared_budgets(task)[0]
    assert resolution_report(resolution, agent)["sources"]["override_timeout_sec"] == "task"


def test_receipt_uses_harbor_job_name_and_preserves_existing_records(tmp_path, monkeypatch):
    root = tmp_path / "tasks/example"
    resolution = resolve(["--agent", "nop"])
    config = {"jobs_dir": "jobs/example", "agents": [{"name": "nop", "override_timeout_sec": 3600}]}
    observed = []

    def launch(command, cwd, env):
        value = json.loads(Path(command[3]).read_text())
        job = tmp_path / value["jobs_dir"] / value["job_name"]
        job.mkdir(parents=True, exist_ok=True)
        (job / "config.json").write_text(json.dumps(value))
        observed.append(job)
        return SimpleNamespace(returncode=4)

    monkeypatch.setattr(task_launcher.subprocess, "run", launch)
    assert task_launcher.run_harbor(root, config, {}, agent_resolution=resolution) == 4
    receipt = observed[0] / "agent-config.json"
    before = receipt.read_bytes()
    config["job_name"] = observed[0].name
    config["agents"][0]["override_timeout_sec"] = 7200
    task_launcher.run_harbor(root, config, {}, agent_resolution=resolution)
    assert receipt.read_bytes() == before
    assert len(list(observed[0].glob("agent-config*.json"))) == 2
    assert "job_name" not in resolution.config


def test_invalid_config_errors_do_not_echo_credential_values(tmp_path):
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps({"name": "nop", "env": {"API_KEY": {"secret": "fixture-secret"}}}))
    with pytest.raises(ValueError) as error:
        resolve(["--agent-config", str(path)])
    assert "env.API_KEY" in str(error.value)
    assert "fixture-secret" not in str(error.value)


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize(
    "preset_name,selector,value",
    [
        ("claude-code-glm-5.3-flash-max.json", "import_path", "infra.claude_agent:PreparedClaude"),
        ("claude-code-opus-5-max.json", "import_path", "infra.claude_agent:PreparedClaude"),
        ("codex-gpt-6.1-sol-max.json", "import_path", "infra.codex_agent:PreparedCodex"),
    ],
)
def test_common_preset_runs_through_each_task_without_overriding_task_conditions(
    task, preset_name, selector, value, monkeypatch, fixed_services
):
    module = importlib.import_module(f"tasks.{task.replace('/', '.')}.run")
    preset = ROOT / "configs/agents" / preset_name
    selected = json.loads(preset.read_text())
    observed = []

    def launch(root, config, env, **kwargs):
        observed.append(config)
        assert kwargs["agent_resolution"].sources["model_name"] == "file:" + str(preset)
        return 0

    monkeypatch.setattr(module, "run_harbor", launch)
    assert module.main(["--agent-config", str(preset), "--job-name", "preset-check"]) == 0
    config = observed[0]
    research_seconds, evaluation_seconds = declared_budgets(task)
    assert config["agents"] == [{**selected, "override_timeout_sec": research_seconds}]
    assert config["tasks"] == [{"path": "tasks/" + task}]
    assert config["jobs_dir"] == expected_jobs_dir(task)
    assert config["verifier"]["override_timeout_sec"] == evaluation_seconds
    assert selected[selector] == value
    assert "material_dir" not in selected["kwargs"]
    assert json.loads(preset.read_text()) == selected


@pytest.mark.parametrize("model", ["gpt-6.1-sol", "gpt-6.2-sol"])
def test_codex_preset_passes_max_and_responses_with_reference_only_credentials(
    tmp_path, monkeypatch, model
):
    from harbor.agents.factory import AgentFactory
    from infra.codex_agent import PreparedCodex
    from harbor.models.model_api_format import ModelApiFormat
    from harbor.models.trial.config import AgentConfig

    monkeypatch.setenv("AGENT_API_KEY", "fixture-codex-secret")
    monkeypatch.setenv("AGENT_BASE_URL", "https://research.invalid")
    result = resolve(["--agent-config", str(ROOT / f"configs/agents/codex-{model}-max.json")])
    agent = AgentFactory.create_agent_from_config(
        AgentConfig.model_validate(result.config), logs_dir=tmp_path / "agent"
    )
    assert type(agent) is PreparedCodex
    assert agent.model_connection.model_api_format == ModelApiFormat.OPENAI_RESPONSES
    assert agent.model_connection.api_key == "fixture-codex-secret"
    assert "model_reasoning_effort=max" in agent.build_cli_flags()
    assert result.config["base_url"] == "https://research.invalid/v1"
    assert result.config["env"]["OPENAI_API_KEY"] == "${AGENT_API_KEY}"
    assert "fixture-codex-secret" not in json.dumps(result.config)
    if model == "gpt-6.2-sol":
        effective = agent._build_effective_config(result.config["base_url"])
        provider = effective["model_providers"][effective["model_provider"]]
        assert provider["base_url"] == "https://research.invalid/v1"
        assert provider["supports_websockets"] is False
        assert provider["wire_api"] == "responses"
        assert provider["env_key"] == "OPENAI_API_KEY"
        assert "fixture-codex-secret" not in json.dumps(effective)


def test_claude_preset_uses_anthropic_api_key_for_official_anthropic_auth(tmp_path, monkeypatch):
    from harbor.agents.factory import AgentFactory
    from harbor.models.trial.config import AgentConfig

    preset = str(ROOT / "configs/agents/claude-code-opus-5-max.json")

    # 1. Official Anthropic sk-ant-api key via AGENT_API_KEY switches preset to ANTHROPIC_API_KEY.
    monkeypatch.setenv("AGENT_API_KEY", "sk-ant-api03-fixture-key")
    monkeypatch.delenv("AGENT_BASE_URL", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    res1 = resolve(["--agent-config", preset])
    agent1 = AgentFactory.create_agent_from_config(
        AgentConfig.model_validate(res1.config), logs_dir=tmp_path / "a1"
    )
    auth1 = agent1._resolve_auth_env()
    assert auth1.get("ANTHROPIC_API_KEY") == "sk-ant-api03-fixture-key"
    assert not auth1.get("ANTHROPIC_AUTH_TOKEN")

    # 2. Explicit official Anthropic base URL also selects ANTHROPIC_API_KEY.
    monkeypatch.setenv("AGENT_API_KEY", "fixture-official-key")
    res2 = resolve(["--agent-config", preset, "--base-url", "https://api.anthropic.com"])
    assert res2.config["model_api_key_name"] == "ANTHROPIC_API_KEY"
    assert res2.config["env"]["ANTHROPIC_API_KEY"] == "${AGENT_API_KEY}"
    assert "ANTHROPIC_AUTH_TOKEN" not in res2.config["env"]

    # 3. Native ANTHROPIC_API_KEY without AGENT_API_KEY works directly with presets.
    monkeypatch.delenv("AGENT_API_KEY", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api03-native")
    res3 = resolve(["--agent-config", preset])
    assert res3.config["model_api_key_name"] == "ANTHROPIC_API_KEY"
