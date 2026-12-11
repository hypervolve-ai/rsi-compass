"""Codex experience packages preserve native execution and reject changed inputs."""

import argparse
import asyncio
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from harbor.agents.factory import AgentFactory
from harbor.agents.installed.codex import Codex
from harbor.models.trial.config import AgentConfig

from infra.agent_config import add_agent_arguments, resolve_agent
from infra.agent_runtime import ExperienceSpec, tree_digest


def package(root, entry="CLAUDE.md"):
    root.mkdir(parents=True)
    (root / entry).write_text("Use the supplied validation set before selecting a checkpoint.\n")
    skill = root / "skills/check-output"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text(
        "---\nname: check-output\ndescription: Check a research submission.\n---\nVerify the output.\n"
    )
    (skill / "check.sh").write_text("#!/bin/sh\nexit 0\n")
    (skill / "check.sh").chmod(0o755)
    return {"path": str(root), "tree_sha256": tree_digest(root)}


@pytest.mark.parametrize("entry", ["CLAUDE.md", "AGENTS.md"])
def test_codex_launcher_accepts_the_same_experience_argument(entry, tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_API_KEY", "fixture-codex-key")
    spec = package(tmp_path / "experience", entry)
    parser = argparse.ArgumentParser()
    add_agent_arguments(parser)
    resolution = resolve_agent(
        parser.parse_args(
            [
                "--agent",
                "codex",
                "--model",
                "gpt-6.1-sol",
                "--agent-kwarg",
                "experience=" + json.dumps(spec),
            ]
        )
    )
    agent = AgentFactory.create_agent_from_config(
        AgentConfig.model_validate(resolution.config), logs_dir=tmp_path / "logs"
    )
    assert isinstance(agent, Codex)
    assert agent.options.experience.verify() == sorted(
        [
            entry,
            "skills/check-output/SKILL.md",
            "skills/check-output/check.sh",
        ]
    )
    assert "fixture-codex-key" not in json.dumps(resolution.config)


class LocalEnvironment:
    def __init__(self, root):
        self.home = root / "home"
        self.home.mkdir()
        self.uploads = []

    async def upload_dir(self, source, target):
        self.uploads.append((source, target))
        shutil.copytree(source, target)

    async def exec(self, command, env=None, **kwargs):
        result = subprocess.run(
            ["bash", "-c", command],
            env={**os.environ, "HOME": str(self.home), **(env or {})},
            capture_output=True,
            text=True,
            timeout=10,
        )
        return SimpleNamespace(
            return_code=result.returncode, stdout=result.stdout, stderr=result.stderr
        )


def prepared(tmp_path, spec=None):
    from infra.codex_agent import PreparedCodex

    agent = PreparedCodex(
        logs_dir=tmp_path / "logs",
        model_name="gpt-6.1-sol",
        version="0.166.0",
        experience=spec,
    )
    agent._REMOTE_CODEX_HOME = PurePosixPath(str(tmp_path / "codex-home"))
    return agent


@pytest.mark.parametrize("entry", ["CLAUDE.md", "AGENTS.md"])
@pytest.mark.parametrize("failure", [None, "runtime", "cancel"])
def test_codex_loads_memory_and_skills_then_cleans_only_its_files(
    entry, failure, tmp_path, monkeypatch
):
    spec = package(tmp_path / "experience", entry)
    original = tree_digest(Path(spec["path"]))
    env = LocalEnvironment(tmp_path)
    unrelated = env.home / ".agents/skills/existing/SKILL.md"
    unrelated.parent.mkdir(parents=True)
    unrelated.write_text("Keep this existing skill.\n")
    agent = prepared(tmp_path, spec)

    async def native_run(self, instruction, environment, context):
        assert instruction == "Original task instructions"
        receipt = json.loads((self.logs_dir / "setup/runtime-identity.json").read_text())
        assert receipt["experience"]["status"] == "installed"
        assert (Path(self._REMOTE_CODEX_HOME) / "AGENTS.md").read_text() == (
            Path(spec["path"]) / entry
        ).read_text()
        skills = list((env.home / ".agents/skills").glob("hvb-experience-*/check-output/SKILL.md"))
        assert len(skills) == 1
        assert (
            skills[0].read_text()
            == (Path(spec["path"]) / "skills/check-output/SKILL.md").read_text()
        )
        assert os.access(skills[0].with_name("check.sh"), os.X_OK)
        if failure == "runtime":
            raise RuntimeError("Native run failed")
        if failure == "cancel":
            raise asyncio.CancelledError()

    monkeypatch.setattr(Codex, "run", native_run)
    run = agent.run("Original task instructions", env, SimpleNamespace())
    if failure:
        with pytest.raises(RuntimeError if failure == "runtime" else asyncio.CancelledError):
            asyncio.run(run)
    else:
        asyncio.run(run)
    assert unrelated.read_text() == "Keep this existing skill.\n"
    assert not list((env.home / ".agents/skills").glob("hvb-experience-*"))
    assert not (Path(agent._REMOTE_CODEX_HOME) / "AGENTS.md").exists()
    assert all(not Path(target).exists() for _, target in env.uploads)
    assert tree_digest(Path(spec["path"])) == original
    receipt = json.loads((agent.logs_dir / "setup/runtime-identity.json").read_text())
    assert receipt["experience"]["status"] == "installed"
    assert receipt["experience"]["tree_sha256"] == original


def test_codex_rejects_changed_package_before_upload_or_model_run(tmp_path, monkeypatch):
    spec = package(tmp_path / "experience")
    (Path(spec["path"]) / "CLAUDE.md").write_text("Changed after freezing")
    agent = prepared(tmp_path, spec)
    env = SimpleNamespace(upload_dir=AsyncMock(), exec=AsyncMock())
    native = AsyncMock()
    monkeypatch.setattr(Codex, "run", native)
    with pytest.raises(ValueError, match="changed after it was frozen"):
        asyncio.run(agent.run("Task", env, SimpleNamespace()))
    env.upload_dir.assert_not_awaited()
    env.exec.assert_not_awaited()
    native.assert_not_awaited()
    receipt = json.loads((agent.logs_dir / "setup/runtime-identity.json").read_text())
    assert receipt["experience"]["status"] == "error"


def test_codex_without_experience_uses_native_run_without_file_changes(tmp_path, monkeypatch):
    agent = prepared(tmp_path)
    native = AsyncMock(return_value="native result")
    monkeypatch.setattr(Codex, "run", native)
    env = SimpleNamespace(exec=AsyncMock(), upload_dir=AsyncMock())
    context = SimpleNamespace()
    assert asyncio.run(agent.run("Task", env, context)) == "native result"
    native.assert_awaited_once_with("Task", env, context)
    env.exec.assert_not_awaited()
    env.upload_dir.assert_not_awaited()
    assert not (agent.logs_dir / "setup/runtime-identity.json").exists()


def test_experience_rejects_two_root_instruction_files(tmp_path):
    spec = package(tmp_path / "experience")
    (Path(spec["path"]) / "AGENTS.md").write_text("Conflicting instructions")
    spec["tree_sha256"] = tree_digest(Path(spec["path"]))
    with pytest.raises(ValueError, match="exactly one"):
        ExperienceSpec(**spec).verify()


@pytest.mark.parametrize("entry", ["AGENTS.md", "AGENTS.override.md"])
def test_codex_refuses_existing_guidance_without_overwriting_it(entry, tmp_path, monkeypatch):
    agent = prepared(tmp_path, package(tmp_path / "experience"))
    env = LocalEnvironment(tmp_path)
    original = Path(agent._REMOTE_CODEX_HOME) / entry
    original.parent.mkdir()
    original.write_text("Keep native guidance")
    native = AsyncMock()
    monkeypatch.setattr(Codex, "run", native)
    with pytest.raises(RuntimeError, match="Existing Codex guidance conflicts"):
        asyncio.run(agent.run("Task", env, SimpleNamespace()))
    assert original.read_text() == "Keep native guidance"
    native.assert_not_awaited()
    assert all(not Path(target).exists() for _, target in env.uploads)


def test_codex_rejects_acp_experience_before_native_install(tmp_path, monkeypatch):
    agent = prepared(tmp_path, package(tmp_path / "experience"))
    native = AsyncMock()
    monkeypatch.setattr(Codex, "acp_install", native)
    with pytest.raises(ValueError, match="native Codex runner"):
        asyncio.run(agent.acp_install(SimpleNamespace()))
    native.assert_not_awaited()


def test_codex_cleanup_uses_the_uploaded_identity_if_host_package_disappears(tmp_path, monkeypatch):
    spec = package(tmp_path / "experience")
    agent = prepared(tmp_path, spec)
    env = LocalEnvironment(tmp_path)

    async def native_run(*args):
        shutil.rmtree(spec["path"])

    monkeypatch.setattr(Codex, "run", native_run)
    asyncio.run(agent.run("Task", env, SimpleNamespace()))
    assert not (Path(agent._REMOTE_CODEX_HOME) / "AGENTS.md").exists()
    assert all(not Path(target).exists() for _, target in env.uploads)


def test_codex_supports_an_instruction_only_package(tmp_path, monkeypatch):
    spec = package(tmp_path / "experience")
    shutil.rmtree(Path(spec["path"]) / "skills")
    spec["tree_sha256"] = tree_digest(Path(spec["path"]))
    agent = prepared(tmp_path, spec)
    env = LocalEnvironment(tmp_path)

    async def native_run(*args):
        assert (Path(agent._REMOTE_CODEX_HOME) / "AGENTS.md").is_file()
        assert not (env.home / ".agents/skills").exists()

    monkeypatch.setattr(Codex, "run", native_run)
    asyncio.run(agent.run("Task", env, SimpleNamespace()))
    assert all(not Path(target).exists() for _, target in env.uploads)


@pytest.mark.parametrize("invalid", ["missing", "symlink", "extra"])
def test_codex_refuses_invalid_experience_before_environment_access(invalid, tmp_path, monkeypatch):
    spec = package(tmp_path / "experience")
    root = Path(spec["path"])
    if invalid == "missing":
        (root / "CLAUDE.md").unlink()
    elif invalid == "symlink":
        (root / "skills/linked.md").symlink_to(root / "CLAUDE.md")
    else:
        (root / "unexpected.py").write_text("pass")
    agent = prepared(tmp_path, spec)
    env = SimpleNamespace(upload_dir=AsyncMock(), exec=AsyncMock())
    native = AsyncMock()
    monkeypatch.setattr(Codex, "run", native)
    with pytest.raises(ValueError):
        asyncio.run(agent.run("Task", env, SimpleNamespace()))
    env.upload_dir.assert_not_awaited()
    env.exec.assert_not_awaited()
    native.assert_not_awaited()


@pytest.mark.parametrize("harness", ["claude-code", "codex"])
@pytest.mark.parametrize("source", ["file", "cli"])
def test_experience_relative_path_uses_its_configuration_origin(
    harness, source, tmp_path, monkeypatch
):
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    path = config_dir / "agent.json"
    path.write_text(
        json.dumps(
            {
                "name": harness,
                "kwargs": {"experience": {"path": "package", "tree_sha256": "a" * 64}},
            }
        )
    )
    monkeypatch.chdir(tmp_path)
    parser = argparse.ArgumentParser()
    add_agent_arguments(parser)
    args = ["--agent-config", str(path)]
    if source == "cli":
        args += ["--agent-kwarg", 'experience={"path":"package","tree_sha256":"' + "a" * 64 + '"}']
    config = resolve_agent(parser.parse_args(args)).config
    parent = config_dir if source == "file" else tmp_path
    assert config["kwargs"]["experience"]["path"] == str(parent / "package")
