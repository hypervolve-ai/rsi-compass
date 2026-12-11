"""Model selection is independent of the researcher and frozen across task phases."""

import importlib
import json
from pathlib import Path
import runpy
import subprocess
from types import SimpleNamespace

from dotenv import dotenv_values
import pytest

from infra import env_config

ROOT = Path(__file__).resolve().parents[1]
TASKS = ("dualbrain_harness_task_n", "dualbrain_harness_task_b")
DEFAULTS = {"SLOW_BRAIN_MODEL": "glm-5.3-flash", "JEV_MODEL": None}


def test_model_selection_survives_env_edits_and_key_rotation(tmp_path, fixed_services):
    file = tmp_path / ".env"
    initial = {
        **fixed_services,
        "SLOW_BRAIN_MODEL": "test-slow",
        "JEV_MODEL": "test-fast",
        "AGENT_MODEL": "research-only",
    }
    file.write_text("".join(f"{k}={v}\n" for k, v in initial.items()))
    paths = {}
    first = SimpleNamespace(trial_paths=SimpleNamespace(trial_dir=tmp_path))
    with env_config.environment_scope(env_config.load_environment(file, environ={})):
        env_config.service_credentials(first, paths, tuple(fixed_services), model_defaults=DEFAULTS)
    assert paths["service_models"] == {"SLOW_BRAIN_MODEL": "test-slow", "JEV_MODEL": "test-fast"}
    assert first._service_models == paths["service_models"]
    env_config.cleanup_credentials(first)
    file.write_text(
        file.read_text()
        .replace("test-slow", "different-slow")
        .replace("test-fast", "different-fast")
        .replace("fixture-service-secret", "rotated-key")
    )
    second = SimpleNamespace(trial_paths=SimpleNamespace(trial_dir=tmp_path))
    with env_config.environment_scope(env_config.load_environment(file, environ={})):
        env_config.service_credentials(
            second, paths, tuple(fixed_services), model_defaults=DEFAULTS
        )
    assert second._service_models == {"SLOW_BRAIN_MODEL": "test-slow", "JEV_MODEL": "test-fast"}
    credentials = dotenv_values(paths["credentials"])
    assert credentials["JEV_MODEL"] == "test-fast"
    assert credentials["GATEWAY_AUTH_TOKEN"] == "rotated-key"
    assert "AGENT_MODEL" not in credentials
    assert "rotated-key" not in json.dumps(paths)
    env_config.cleanup_credentials(second)


@pytest.mark.parametrize("phase", ["research", "test"])
def test_legacy_model_selection_uses_recorded_identity(tmp_path, fixed_services, phase):
    directory = tmp_path / "environment" / phase
    directory.mkdir(parents=True)
    (directory / "runtime.json").write_text(
        json.dumps({"services": {"slow_model": "legacy-slow", "fast_model": "legacy-fast"}})
    )
    obj = SimpleNamespace(trial_paths=SimpleNamespace(trial_dir=tmp_path))
    paths = {}
    with env_config.environment_scope(
        env_config.Environment({**fixed_services, "SLOW_BRAIN_MODEL": "wrong-current"}, None, {})
    ):
        env_config.service_credentials(obj, paths, tuple(fixed_services), model_defaults=DEFAULTS)
    assert obj._service_models == {"SLOW_BRAIN_MODEL": "legacy-slow", "JEV_MODEL": "legacy-fast"}
    env_config.cleanup_credentials(obj)


@pytest.mark.parametrize("task", TASKS)
def test_runtime_identity_accepts_selected_slow_model(task, tmp_path, monkeypatch, fixed_services):
    checker = runpy.run_path(str(ROOT / "tasks" / task / "environment/check_runtime.py"))[
        "service_identity"
    ]
    credentials = tmp_path / "services.env"
    credentials.write_text("".join(f"{k}={v}\n" for k, v in fixed_services.items()))
    monkeypatch.setenv("SLOW_BRAIN_MODEL", "configured-slow-model")
    identity = checker(credentials)
    assert identity["slow_model"] == "configured-slow-model"
    assert identity["fast_model"] == fixed_services["JEV_MODEL"]
    monkeypatch.delenv("SLOW_BRAIN_MODEL")
    with pytest.raises(ValueError, match="SLOW_BRAIN_MODEL"):
        checker(credentials)


@pytest.mark.parametrize("task", TASKS)
def test_audit_prompt_uses_run_model_instead_of_research_model(task):
    audit = importlib.import_module(f"tasks.{task}.audit")
    text = audit.render_prompt(
        "Call glm-5.3-flash or Claude Opus 5.5 via the meter.",
        {"slow_brain_model": "selected-slow", "fast_brain_model": "selected-jev"},
        "researcher-model",
    )
    assert "metered selected-slow" in text
    assert "selected-jev" in text
    assert "glm-5.3-flash" not in text
    assert "researcher-model" in text


def test_unset_slow_model_keeps_task_default_not_researcher(tmp_path, fixed_services):
    obj = SimpleNamespace(trial_paths=SimpleNamespace(trial_dir=tmp_path))
    paths = {}
    with env_config.environment_scope(
        env_config.Environment({**fixed_services, "AGENT_MODEL": "unrelated-researcher"}, None, {})
    ):
        env_config.service_credentials(obj, paths, tuple(fixed_services), model_defaults=DEFAULTS)
    assert obj._service_models["SLOW_BRAIN_MODEL"] == "glm-5.3-flash"
    env_config.cleanup_credentials(obj)


@pytest.mark.parametrize("bad_model", [" ", "bad\nmodel", 'bad"model'])
def test_invalid_model_identifier_fails_before_creating_credentials(
    tmp_path, fixed_services, bad_model
):
    obj = SimpleNamespace(trial_paths=SimpleNamespace(trial_dir=tmp_path))
    with env_config.environment_scope(
        env_config.Environment({**fixed_services, "SLOW_BRAIN_MODEL": bad_model}, None, {})
    ):
        with pytest.raises(ValueError, match="Service models"):
            env_config.service_credentials(obj, {}, tuple(fixed_services), model_defaults=DEFAULTS)
    assert not getattr(obj, "_connection_credentials", None)


def _entrypoint_env_guard(task: str) -> str:
    script = (ROOT / "tasks" / task / "environment/entrypoint.sh").read_text(encoding="utf-8")
    guard_lines: list[str] = []
    for line in script.splitlines():
        if line.startswith("task_infer="):
            break
        guard_lines.append(line)
    assert guard_lines, f"Missing environment guard preamble in {task} entrypoint.sh"
    return "\n".join(guard_lines) + "\n"


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("slow_model", ["glm-5.3-flash", "selected-slow", "vendor/custom-slow:v1"])
def test_entrypoint_accepts_operator_selected_slow_model(task, slow_model):
    guard = _entrypoint_env_guard(task)
    env = {"PATH": "/usr/bin:/bin", "SLOW_BRAIN_MODEL": slow_model, "WA_SITES_MODE": "docker"}
    result = subprocess.run(["bash", "-c", guard], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("bad_model", [None, "", "   "])
def test_entrypoint_rejects_missing_or_blank_slow_model(task, bad_model):
    guard = _entrypoint_env_guard(task)
    env = {"PATH": "/usr/bin:/bin", "WA_SITES_MODE": "docker"}
    if bad_model is not None:
        env["SLOW_BRAIN_MODEL"] = bad_model
    result = subprocess.run(["bash", "-c", guard], env=env, capture_output=True, text=True)
    assert result.returncode != 0
