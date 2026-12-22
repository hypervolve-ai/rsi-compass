"""Retrieval-task visibility and runtime identity; no model APIs or Docker required."""

import importlib.util
import json
from pathlib import Path

import pytest
import yaml
from harbor.models.task.config import NetworkMode, NetworkPolicy
from harbor.models.task.task import Task
from harbor.models.trial.paths import TrialPaths

from infra.task_sources import inventory
from tasks.dualbrain_harness_task_b import environment as module

ROOT = Path(__file__).resolve().parents[1] / "tasks/dualbrain_harness_task_b"


@pytest.fixture
def prepared(tmp_path, monkeypatch, fixed_services):
    task = tmp_path / "task"
    for phase in ("environment", "tests"):
        (task / phase).mkdir(parents=True)
        (task / phase / "docker-compose.yaml").write_bytes(
            (ROOT / phase / "docker-compose.yaml").read_bytes()
        )
    (task / "task.toml").write_bytes((ROOT / "task.toml").read_bytes())
    records = {}
    for key in ("lib", "evaluator", "public_tasks", "examples", "corpus", "scorer", "audit"):
        source = tmp_path / "published" / key
        source.mkdir(parents=True)
        (source / ".identity").write_text(key)
        records[key] = {
            "env": "PROBE_" + key.upper(),
            "default_path": str(source),
            "inventory": inventory(source),
            "snapshot": key != "corpus",
        }
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    credentials = tmp_path / "credentials"
    credentials.write_text("private fixture")
    (task / "provenance.json").write_text(
        json.dumps({"external_sources": records, "runtime": {"default_path": str(runtime)}})
    )
    monkeypatch.setenv("RESEARCH_CREDENTIALS_FILE", str(credentials))
    monkeypatch.delenv("RESEARCH_TASK_TREE", raising=False)
    monkeypatch.delenv("RESEARCH_RUNTIME", raising=False)
    monkeypatch.setattr(module, "verify_runtime", lambda *a: {})
    return task, tmp_path / "trial", credentials


def make_env(task, trial, phase, network=NetworkMode.PUBLIC):
    original = Task(ROOT)
    return module.ResearchEnvironment(
        environment_dir=task / phase,
        environment_name="research-probe",
        session_id="research-probe",
        trial_paths=TrialPaths(trial),
        task_env_config=original.config.environment
        if phase == "environment"
        else original.config.verifier.environment,
        network_policy=NetworkPolicy(network_mode=network),
    )


@pytest.mark.parametrize("slow_model", ["glm-5.3-flash", "selected-slow"])
def test_phase_mounts_freeze_sources_but_not_credentials(prepared, monkeypatch, slow_model):
    monkeypatch.setenv("SLOW_BRAIN_MODEL", slow_model)
    task, trial, credentials = prepared
    env = make_env(task, trial, "environment")
    env._prepare_compose_sources()
    assert (
        env._runtime_overlay()["services"]["main"]["environment"]["SLOW_BRAIN_MODEL"] == slow_model
    )
    monkeypatch.setenv("SLOW_BRAIN_MODEL", "changed-after-start")
    values = env._compose_env_vars()
    assert all(
        Path(value).is_absolute() for key, value in values.items() if key.startswith("HB_TASK_")
    )
    credentials_dir = Path(values["HB_TASK_CREDENTIALS_DIR"])
    assert credentials_dir.is_dir()
    rendered = credentials_dir / "services.env"
    assert rendered.is_file() and rendered != credentials
    assert "GATEWAY_AUTH_TOKEN=fixture-service-secret" in rendered.read_text()
    assert "task-sources" in values["HB_TASK_SOURCE_SCORER"]
    assert "published/corpus" in values["HB_TASK_SOURCE_CORPUS"]
    assert not any(p.name == "credentials" for p in (trial / "task-sources").rglob("*"))
    monkeypatch.setenv("RESEARCH_CREDENTIALS_FILE", "/changed-after-research")
    verifier = make_env(task, trial, "tests")
    verifier._prepare_compose_sources()
    assert (
        verifier._runtime_overlay()["services"]["main"]["environment"]["SLOW_BRAIN_MODEL"]
        == slow_model
    )
    verifier_credentials = (
        Path(verifier._compose_sources["HB_TASK_CREDENTIALS_DIR"]) / "services.env"
    )
    assert verifier_credentials.read_bytes() == rendered.read_bytes()
    for phase in ("environment", "tests"):
        mounts = yaml.safe_load((task / phase / "docker-compose.yaml").read_text())["services"][
            "main"
        ]["volumes"]
        mapping = {item["target"]: item for item in mounts}
        assert ("/opt/task-tree/evaluate" in mapping) is (phase == "tests")
        assert ("/app/work" in mapping) is (phase == "environment")
        assert "/run/hb-credentials" in mapping
        assert "/opt/task-tree/assets/infer/.env" not in mapping
        for target, item in mapping.items():
            assert item["read_only"] is (phase == "tests" or not target.startswith("/app/"))
            assert item["bind"]["create_host_path"] is False
        assert "/var/run/docker.sock" not in mapping
        assert "/opt/task-tree/eval_scripts" not in mapping


def test_fixed_model_and_public_network(prepared):
    env = make_env(*prepared[:2], "environment")
    overlay = env._runtime_overlay()["services"]["main"]["environment"]
    assert overlay["SLOW_BRAIN_MODEL"] == "glm-5.3-flash"
    env = make_env(*prepared[:2], "environment", network=NetworkMode.NO_NETWORK)
    with pytest.raises(ValueError, match="model services"):
        env._runtime_overlay()


def test_service_identity_contains_no_secrets(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "research_runtime_probe", ROOT / "environment/check_runtime.py"
    )
    check = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(check)
    path = tmp_path / ".env"
    path.write_text(
        "GATEWAY_URL=http://slow\nGATEWAY_AUTH_TOKEN=secret-slow\n"
        "JEV_API_URL=http://fast\nJEV_API_KEY=secret-fast\nJEV_MODEL=fixture-model\n"
        "JEV_HTTPS_PROXY=http://egress\n"
    )
    monkeypatch.setenv("SLOW_BRAIN_MODEL", "glm-5.3-flash")
    result = check.service_identity(path)
    assert result["slow_model"] == "glm-5.3-flash"
    assert result["grader_model"] == "claude-real-sonnet-5"
    assert "secret" not in json.dumps(result)
    assert "http://" not in json.dumps(result)
    monkeypatch.setenv("SLOW_BRAIN_MODEL", "different-model")
    assert check.service_identity(path)["slow_model"] == "different-model"
    monkeypatch.delenv("SLOW_BRAIN_MODEL")
    with pytest.raises(ValueError, match="SLOW_BRAIN_MODEL"):
        check.service_identity(path)


def test_runtime_receipt_rejects_relative_paths(prepared):
    task, trial, _ = prepared
    trial.mkdir()
    (trial / "runtime-inputs.json").write_text(
        json.dumps({"runtime": "relative", "credentials": "/fixture"})
    )
    env = make_env(task, trial, "tests")
    with pytest.raises(ValueError, match="absolute"):
        env._prepare_compose_sources()
