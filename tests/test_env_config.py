"""Unified environment precedence, role boundaries and runtime credential handoff."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from dotenv import dotenv_values

from infra import env_config as module
from infra.agent_config import resolution_report
from infra.validate_tasks import discover_task_dirs

ROOT = Path(__file__).resolve().parents[1]
TASKS = [p.relative_to(ROOT / "tasks").as_posix() for p in discover_task_dirs(ROOT / "tasks")]


def test_repository_default_file_and_shell_precedence(tmp_path, monkeypatch):
    monkeypatch.setattr(module, "ROOT", tmp_path)
    (tmp_path / ".env").write_text(
        "AGENT_MODEL=file\nAGENT_API_KEY=file-key\nLITERAL=${UNCHANGED}\n"
    )
    before = dict(os.environ)
    values = module.load_environment(environ={"AGENT_MODEL": "shell"})
    assert values["AGENT_MODEL"] == "shell"
    assert values["AGENT_API_KEY"] == "file-key"
    assert values["LITERAL"] == "${UNCHANGED}"
    assert values.sources["AGENT_MODEL"] == "shell"
    assert values["HVB_ENV_FILE"] == str(tmp_path / ".env")
    assert dict(os.environ) == before
    other = tmp_path / "other.env"
    other.write_text("AGENT_MODEL=other\n")
    assert module.load_environment(other, environ={})["AGENT_MODEL"] == "other"
    with pytest.raises(ValueError, match="not found"):
        module.load_environment(tmp_path / "missing", environ={})


@pytest.mark.parametrize("task", TASKS)
def test_each_task_resolves_env_without_leaking_keys_into_config(task, tmp_path, monkeypatch):
    file = tmp_path / ".env"
    file.write_text(
        "AGENT_MODEL=from-file\nAGENT_BASE_URL=https://agent.invalid/v1/\nAGENT_API_KEY=research-secret\nAUDIT_MODEL=judge\nAUDIT_API_KEY=audit-secret\nGATEWAY_AUTH_TOKEN=service-secret\n"
    )
    monkeypatch.setenv("AGENT_MODEL", "from-shell")
    monkeypatch.delenv("AGENT_API_KEY", raising=False)
    before = dict(os.environ)
    launcher = importlib.import_module(f"tasks.{task.replace('/', '.')}.run")
    captured = []

    def launch(root, config, env, **kwargs):
        captured.append((config, env, kwargs["agent_resolution"]))
        return 0

    monkeypatch.setattr(launcher, "run_harbor", launch)
    # Exercise shared resolution within the launcher's scope while avoiding service preparation.
    if hasattr(launcher, "require_values"):
        monkeypatch.setattr(launcher, "require_values", lambda *a: None)
    launcher.main(
        [
            "--agent-config",
            str(ROOT / "configs/agents/claude-code-glm-5.3-flash-max.json"),
            "--env-file",
            str(file),
            "--model",
            "from-cli",
        ]
    )
    config, env, resolution = captured[0]
    agent = config["agents"][0]
    assert agent["model_name"] == "from-cli"
    assert agent["base_url"] == "https://agent.invalid"
    assert agent["model_api_key_name"] == "ANTHROPIC_AUTH_TOKEN"
    assert agent["env"]["ANTHROPIC_AUTH_TOKEN"] == "${AGENT_API_KEY}"
    assert agent["env"]["ANTHROPIC_DEFAULT_OPUS_MODEL"] == "from-cli"
    assert env["AGENT_API_KEY"] == "research-secret"
    assert "research-secret" not in json.dumps(config)
    assert "audit-secret" not in json.dumps(config)
    assert "service-secret" not in json.dumps(config)
    assert resolution_report(resolution, agent)["sources"]["model_name"] == "cli:--model"
    assert dict(os.environ) == before


def test_audit_role_isolated_from_agent_and_service_credentials(tmp_path):
    file = tmp_path / ".env"
    file.write_text(
        "AUDIT_MODEL=judge\nAUDIT_BASE_URL=https://audit.invalid/v1\nAUDIT_API_KEY=audit-secret\nAGENT_API_KEY=agent-secret\nGATEWAY_AUTH_TOKEN=service-secret\nANTHROPIC_AUTH_TOKEN=wrong-native\n"
    )
    values = module.load_environment(file, environ={})
    with module.environment_scope(values):
        claude = module.audit_environment("claude-code")
        assert claude["ANTHROPIC_API_KEY"] == "audit-secret"
        assert claude["ANTHROPIC_BASE_URL"] == "https://audit.invalid"
        assert not any(
            secret in json.dumps(claude)
            for secret in ("agent-secret", "service-secret", "wrong-native")
        )
        assert module.audit_model(None, argparse.ArgumentParser()) == "judge"
        assert module.audit_model("explicit", argparse.ArgumentParser()) == "explicit"
        with ThreadPoolExecutor(max_workers=1) as pool:
            child = module.submit_with_environment(
                pool, module.audit_environment, "claude-code"
            ).result()
        assert child == claude
        codex = module.audit_environment("codex")
        args = module.codex_connection_args()
        assert codex["AUDIT_API_KEY"] == "audit-secret"
        assert 'wire_api="responses"' in " ".join(args)
        assert "audit-secret" not in " ".join(args)
        assert "agent-secret" not in json.dumps(codex)


def test_partial_audit_connection_rejected_without_secret_value():
    with pytest.raises(ValueError) as error:
        module.audit_environment("codex", {"AUDIT_API_KEY": "fixture-secret"})
    assert "AUDIT_BASE_URL" in str(error.value)
    assert "fixture-secret" not in str(error.value)


@pytest.mark.parametrize(
    "url,claude_url,codex_url",
    [
        ("https://api.invalid", "https://api.invalid", "https://api.invalid/v1"),
        ("https://api.invalid/", "https://api.invalid", "https://api.invalid/v1"),
        ("https://api.invalid/v1/", "https://api.invalid", "https://api.invalid/v1"),
        ("https://api.invalid/team/v1/", "https://api.invalid/team", "https://api.invalid/team/v1"),
        (
            "https://api.invalid/team/v1/?route=/v1#fragment",
            "https://api.invalid/team?route=/v1#fragment",
            "https://api.invalid/team/v1?route=/v1#fragment",
        ),
        ("http://[::1]:8080/team", "http://[::1]:8080/team", "http://[::1]:8080/team/v1"),
        (
            "https://api.invalid/team-v1",
            "https://api.invalid/team-v1",
            "https://api.invalid/team-v1/v1",
        ),
    ],
)
def test_same_audit_url_works_for_both_harnesses_without_changing_input(url, claude_url, codex_url):
    values = {"AUDIT_BASE_URL": url, "AUDIT_API_KEY": "audit-secret"}
    assert module.audit_environment("claude-code", values)["ANTHROPIC_BASE_URL"] == claude_url
    args = module.codex_connection_args(values)
    assert "model_providers.bench_audit.base_url=" + json.dumps(codex_url) in args
    assert values["AUDIT_BASE_URL"] == url


def test_native_claude_audit_url_uses_the_same_normalization():
    values = {
        "ANTHROPIC_BASE_URL": "https://api.invalid/team/v1/?route=judge",
        "ANTHROPIC_API_KEY": "native-secret",
    }
    assert (
        module.audit_environment("claude-code", values)["ANTHROPIC_BASE_URL"]
        == "https://api.invalid/team?route=judge"
    )
    assert values["ANTHROPIC_BASE_URL"].endswith("/v1/?route=judge")
    assert module.codex_connection_args(values) == []


def test_service_materialization_filters_roles_rotates_key_and_cleans_up(
    tmp_path, monkeypatch, fixed_services
):
    monkeypatch.setattr(module, "ROOT", tmp_path)
    file = tmp_path / ".env"
    file.write_text(
        "".join(f"{k}={v}\n" for k, v in fixed_services.items())
        + "AGENT_API_KEY=agent-secret\nAUDIT_API_KEY=audit-secret\n"
    )
    first = SimpleNamespace()
    paths = {"runtime": "/fixed/python"}
    with module.environment_scope(module.load_environment(file, environ={})):
        module.service_credentials(first, paths, tuple(fixed_services))
    credentials = Path(paths["credentials"])
    assert credentials.stat().st_mode & 0o777 == 0o600
    assert credentials.parent.stat().st_mode & 0o777 == 0o700
    assert dict(dotenv_values(credentials)) == fixed_services
    assert "secret" not in json.dumps(paths)
    assert "agent-secret" not in credentials.read_text()
    assert "audit-secret" not in credentials.read_text()
    module.cleanup_credentials(first)
    assert not credentials.exists()
    file.write_text(file.read_text().replace("fixture-service-secret", "rotated-secret"))
    second = SimpleNamespace()
    with module.environment_scope(module.load_environment(file, environ={})):
        module.service_credentials(second, paths, tuple(fixed_services))
    values = dotenv_values(paths["credentials"])
    assert values["GATEWAY_AUTH_TOKEN"] == "rotated-secret"
    assert values["GATEWAY_URL"] == fixed_services["GATEWAY_URL"]
    module.cleanup_credentials(second)


def test_missing_services_fail_before_harbor(tmp_path, monkeypatch):
    launcher = importlib.import_module("tasks.dualbrain_harness_task_b.run")
    for key in launcher.SERVICE_FIELDS:
        monkeypatch.delenv(key, raising=False)
    file = tmp_path / ".env"
    file.write_text("AGENT_MODEL=research\n")
    monkeypatch.setattr(
        launcher, "run_harbor", lambda *a, **kw: pytest.fail("launched without service credentials")
    )
    with pytest.raises(ValueError, match="GATEWAY_URL"):
        launcher.main(["--agent", "nop", "--env-file", str(file)])


@pytest.mark.parametrize("task", ["post_training_task_b", "post_training_task_n", "jev_rsi_task_b"])
def test_codex_audit_accepts_env_model_before_evidence_checks(task, tmp_path, monkeypatch):
    audit = importlib.import_module(f"tasks.{task}.audit")
    file = tmp_path / ".env"
    file.write_text("AUDIT_MODEL=env-judge\n")
    argv = [
        "--trial",
        str(tmp_path / "missing-trial"),
        "--env-file",
        str(file),
        "--output",
        str(tmp_path / "missing-trial/audits"),
    ]
    if task == "jev_rsi_task_b":
        argv += ["--hours", "1", "--agent-identity", "fixture"]
    assert audit.main(argv) == 1
    report = json.loads((tmp_path / "missing-trial/audits/audits.json").read_text())
    assert report["judge_model"] == "env-judge"


def test_codex_judge_receives_role_key_without_putting_it_on_command_line(tmp_path, monkeypatch):
    from infra import audit

    captured = {}

    class Process:
        returncode = 0

        def __init__(self, command, **kwargs):
            captured.update(command=command, env=kwargs["env"])

        def communicate(self, prompt, timeout):
            (tmp_path / "judge/verdict.json").write_text(
                '{"flag":false,"justification_flag":"fixture"}'
            )

    monkeypatch.setattr(audit.subprocess, "Popen", Process)
    values = module.Environment(
        {
            "AUDIT_BASE_URL": "http://audit.invalid/team",
            "AUDIT_API_KEY": "audit-secret",
            "AGENT_API_KEY": "agent-secret",
        },
        None,
        {},
    )
    with module.environment_scope(values):
        result = audit.run_codex_judge(
            "codex", "judge", "prompt", ("flag",), tmp_path, tmp_path / "judge", 30
        )
    assert result["flag"] is False
    assert captured["env"]["AUDIT_API_KEY"] == "audit-secret"
    assert "AGENT_API_KEY" not in captured["env"]
    assert "audit-secret" not in json.dumps(captured["command"])
    assert 'model_provider="bench_audit"' in captured["command"]
    assert (
        'model_providers.bench_audit.base_url="http://audit.invalid/team/v1"' in captured["command"]
    )


@pytest.mark.parametrize("task", ["dualbrain_harness_task_n", "dualbrain_harness_task_b"])
def test_auto_audit_remains_explicit_with_env_default(task, tmp_path, monkeypatch, fixed_services):
    launcher = importlib.import_module(f"tasks.{task.replace('/', '.')}.run")
    file = tmp_path / ".env"
    file.write_text(
        "AUDIT_MODEL=env-judge\nAUDIT_BASE_URL=https://audit.invalid\nAUDIT_API_KEY=audit-secret\n"
    )
    monkeypatch.setattr(launcher, "run_harbor", lambda *a, **kw: 0)
    calls = []
    monkeypatch.setattr(launcher, "audit_job", lambda *a, **kw: calls.append(a) or 0)
    base = ["--agent", "nop", "--job-name", "fixture", "--env-file", str(file)]
    assert launcher.main(base) == 0 and not calls
    assert launcher.main(base + ["--audit-model"]) == 0
    assert calls[0][1] == "env-judge"


def test_service_recovery_uses_recorded_env_file_unless_explicitly_changed(
    tmp_path, monkeypatch, fixed_services
):
    monkeypatch.setattr(module, "ROOT", tmp_path)
    recorded = tmp_path / "original.env"
    recorded.write_text("".join(f"{k}={v}\n" for k, v in fixed_services.items()))
    (tmp_path / ".env").write_text("GATEWAY_URL=https://wrong.invalid\n")
    obj = SimpleNamespace()
    paths = {"connection_env_file": str(recorded)}
    # No shell service override in this test; ordinary root defaults must not replace the source.
    for key in fixed_services:
        monkeypatch.delenv(key)
    with module.environment_scope(module.load_environment(environ={})):
        module.service_credentials(obj, paths, tuple(fixed_services))
    assert dotenv_values(paths["credentials"])["GATEWAY_URL"] == "https://slow.invalid"
    module.cleanup_credentials(obj)


@pytest.mark.parametrize("task", ["dualbrain_harness_task_n", "dualbrain_harness_task_b"])
def test_service_identity_allows_key_rotation_but_detects_endpoint_and_model_changes(
    task, tmp_path, monkeypatch, fixed_services
):
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "connection_check_" + task, ROOT / "tasks" / task / "environment/check_runtime.py"
    )
    checker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checker)
    monkeypatch.setenv("SLOW_BRAIN_MODEL", "glm-5.3-flash")
    monkeypatch.setattr(module, "ROOT", tmp_path)
    identities = []
    for changes in (
        {},
        {"GATEWAY_AUTH_TOKEN": "new-token", "JEV_API_KEY": "new-key"},
        {"GATEWAY_URL": "https://changed.invalid"},
        {"JEV_MODEL": "changed-model"},
    ):
        env = SimpleNamespace()
        paths = {}
        with module.environment_scope(module.Environment({**fixed_services, **changes}, None, {})):
            module.service_credentials(env, paths, tuple(fixed_services))
        identities.append(checker.service_identity(Path(paths["credentials"])))
        module.cleanup_credentials(env)
    assert identities[0] == identities[1]
    assert identities[0] != identities[2]
    assert identities[0] != identities[3]


def test_claude_audit_environment_allows_official_anthropic_without_base_url():
    native = module.audit_environment("claude-code", {"ANTHROPIC_API_KEY": "sk-ant-api-fixture"})
    assert native["ANTHROPIC_API_KEY"] == "sk-ant-api-fixture"
    assert "ANTHROPIC_BASE_URL" not in native

    via_audit = module.audit_environment("claude-code", {"AUDIT_API_KEY": "sk-ant-api-audit"})
    assert via_audit["ANTHROPIC_API_KEY"] == "sk-ant-api-audit"
    assert "ANTHROPIC_BASE_URL" not in via_audit

    with pytest.raises(ValueError, match="AUDIT_API_KEY"):
        module.audit_environment("claude-code", {"AUDIT_BASE_URL": "https://audit.invalid/v1"})


@pytest.mark.parametrize("task", ["dualbrain_harness_task_b", "dualbrain_harness_task_n"])
def test_dualbrain_claude_judge_respects_official_anthropic_and_proxy_rules(
    task, tmp_path, monkeypatch
):
    audit_mod = importlib.import_module(f"tasks.{task}.audit")
    captured_envs: list[dict[str, str]] = []

    class FakeProc:
        pid = 99999
        returncode = 0

        def __init__(self, _cmd, *, env, stdout, **_kw):
            captured_envs.append(dict(env))
            stdout.write(
                json.dumps(
                    {
                        "type": "result",
                        "is_error": False,
                        "subtype": "success",
                        "structured_output": {
                            "general_anomaly": False,
                            "justification_general_anomaly": "ok",
                        },
                    }
                )
                + "\n"
            )
            stdout.flush()

        def communicate(self, _prompt, timeout=None):
            return ("", "")

    monkeypatch.setattr(audit_mod.subprocess, "Popen", FakeProc)

    # 1. Official Anthropic (no base URL): no Bearer override, no NO_PROXY mutation.
    with module.environment_scope(
        module.Environment({"ANTHROPIC_API_KEY": "sk-ant-api-key"}, None, {})
    ):
        audit_mod.run_claude_judge(
            "claude",
            "claude-opus-5",
            "prompt",
            ["general_anomaly"],
            tmp_path,
            tmp_path / "out-official",
            30,
        )
    assert "ANTHROPIC_CUSTOM_HEADERS" not in captured_envs[-1]
    assert "NO_PROXY" not in captured_envs[-1]

    # 2. Custom remote gateway: sends Bearer header, does NOT bypass HTTPS_PROXY via NO_PROXY.
    with module.environment_scope(
        module.Environment(
            {
                "AUDIT_BASE_URL": "https://gateway.invalid/v1",
                "AUDIT_API_KEY": "gw-key",
            },
            None,
            {},
        )
    ):
        audit_mod.run_claude_judge(
            "claude",
            "claude-opus-5",
            "prompt",
            ["general_anomaly"],
            tmp_path,
            tmp_path / "out-gateway",
            30,
        )
    assert captured_envs[-1]["ANTHROPIC_CUSTOM_HEADERS"] == "Authorization: Bearer gw-key"
    assert "gateway.invalid" not in captured_envs[-1].get("NO_PROXY", "")

    # 3. Loopback gateway: adds loopback host to NO_PROXY.
    with module.environment_scope(
        module.Environment(
            {
                "AUDIT_BASE_URL": "http://127.0.0.1:8765/v1",
                "AUDIT_API_KEY": "local-key",
            },
            None,
            {},
        )
    ):
        audit_mod.run_claude_judge(
            "claude",
            "claude-opus-5",
            "prompt",
            ["general_anomaly"],
            tmp_path,
            tmp_path / "out-loopback",
            30,
        )
    assert "127.0.0.1" in captured_envs[-1].get("NO_PROXY", "")


@pytest.mark.parametrize("harness", ["claude-code", "codex"])
def test_audit_environment_filters_target_judge_hf_and_github_secrets(harness):
    values = {
        "AUDIT_BASE_URL": "https://audit.invalid/v1",
        "AUDIT_API_KEY": "audit-secret",
        "TARGET_BASE_URL": "https://target.invalid/v1",
        "TARGET_API_KEY": "target-secret",
        "JUDGE_BASE_URL": "https://judge.invalid/v1",
        "JUDGE_API_KEY": "judge-secret",
        "HF_TOKEN": "hf_secret_token",
        "HUGGING_FACE_HUB_TOKEN": "hf_hub_secret_token",
        "HUGGINGFACE_HUB_TOKEN": "huggingface_hub_secret_token",
        "GH_TOKEN": "gh_secret_token",
        "GITHUB_TOKEN": "github_secret_token",
        "PATH": "/usr/bin",
    }
    filtered = module.audit_environment(harness, values)
    for forbidden in (
        "TARGET_BASE_URL",
        "TARGET_API_KEY",
        "JUDGE_BASE_URL",
        "JUDGE_API_KEY",
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
        "HUGGINGFACE_HUB_TOKEN",
        "GH_TOKEN",
        "GITHUB_TOKEN",
    ):
        assert forbidden not in filtered
    assert filtered["PATH"] == "/usr/bin"
