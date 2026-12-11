"""Shared experience lifecycle contracts, exercising real shell file operations."""

import asyncio
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from harbor.agents.installed.claude_code import ClaudeCode
from harbor.agents.installed.codex import Codex

from infra.agent_runtime import tree_digest
from infra.claude_agent import PreparedClaude
from infra.codex_agent import PreparedCodex


class Environment:
    def __init__(self, root):
        self.home = root / "home"
        self.home.mkdir()
        self.uploads = []

    async def upload_dir(self, source, target):
        self.uploads.append(Path(target))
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


@pytest.fixture(params=["claude", "codex"])
def case(request, tmp_path):
    package = tmp_path / "package"
    skill = package / "skills/check-output"
    skill.mkdir(parents=True)
    (package / "CLAUDE.md").write_text("Frozen research guidance\n")
    (skill / "SKILL.md").write_text("---\nname: check-output\ndescription: Check output\n---\n")
    spec = {"path": str(package), "tree_sha256": tree_digest(package)}
    is_claude = request.param == "claude"
    cls, native = (PreparedClaude, ClaudeCode) if is_claude else (PreparedCodex, Codex)
    agent = cls(logs_dir=tmp_path / "logs", model_name="fixture-model", experience=spec)
    agent.environment_logs_dir = PurePosixPath(str(tmp_path / "remote-logs"))
    agent._REMOTE_CODEX_HOME = PurePosixPath(str(tmp_path / "codex-home"))
    agent._runtime_report = {"status": "completed", "observed": {"fixture": "keep"}}
    environment = Environment(tmp_path)
    config = (
        Path(agent.environment_logs_dir) / "sessions"
        if is_claude
        else Path(agent._REMOTE_CODEX_HOME)
    )
    instruction = config / ("CLAUDE.md" if is_claude else "AGENTS.md")
    skills = config / "skills" if is_claude else environment.home / ".agents/skills"
    return SimpleNamespace(
        agent=agent,
        native=native,
        env=environment,
        package=package,
        instruction=instruction,
        skills=skills,
        is_claude=is_claude,
    )


def receipt(case):
    return json.loads((case.agent.logs_dir / "setup/runtime-identity.json").read_text())


@pytest.mark.parametrize("failure", [None, RuntimeError, asyncio.CancelledError])
@pytest.mark.parametrize("entry", ["CLAUDE.md", "AGENTS.md"])
def test_experience_cleanup_preserves_existing_skills_and_session_logs(
    case, monkeypatch, failure, entry
):
    if entry != "CLAUDE.md":
        (case.package / "CLAUDE.md").rename(case.package / entry)
        case.agent.options.experience.tree_sha256 = tree_digest(case.package)
    existing = case.skills / "unrelated/SKILL.md"
    existing.parent.mkdir(parents=True)
    existing.write_text("Existing user skill")
    session = Path(case.agent.environment_logs_dir) / "sessions/history.jsonl"
    session.parent.mkdir(parents=True, exist_ok=True)
    session.write_text("Preserve session history")

    async def native_run(*args):
        assert case.instruction.read_text() == "Frozen research guidance\n"
        if case.is_claude:
            assert (case.skills / "check-output/SKILL.md").is_file()
        else:
            assert any(
                p.is_symlink() and (p / "check-output/SKILL.md").is_file()
                for p in case.skills.iterdir()
            )
        assert receipt(case)["experience"]["status"] == "installed"
        if failure:
            raise failure("native execution failed")

    monkeypatch.setattr(case.native, "run", native_run)
    run = case.agent.run("Original instructions", case.env, SimpleNamespace())
    if failure:
        with pytest.raises(failure, match="native execution failed"):
            asyncio.run(run)
    else:
        asyncio.run(run)
    assert not case.instruction.exists() and not case.instruction.is_symlink()
    assert list(case.skills.iterdir()) == [existing.parent]
    assert existing.read_text() == "Existing user skill"
    assert session.read_text() == "Preserve session history"
    assert all(not p.exists() for p in case.env.uploads)
    assert receipt(case)["experience"]["cleanup_status"] == "completed"
    if case.is_claude:
        assert receipt(case)["observed"] == {"fixture": "keep"}

    case.agent.options.experience = None
    native = AsyncMock()
    monkeypatch.setattr(case.native, "run", native)
    asyncio.run(case.agent.run("Next run without experience", case.env, SimpleNamespace()))
    native.assert_awaited_once()
    assert not case.instruction.exists()


@pytest.mark.parametrize("kind", ["file", "directory", "broken-link"])
def test_existing_instruction_is_refused_without_overwriting(case, monkeypatch, kind):
    case.instruction.parent.mkdir(parents=True)
    if kind == "file":
        case.instruction.write_text("Existing instructions")
    elif kind == "directory":
        case.instruction.mkdir()
    else:
        case.instruction.symlink_to("missing-original")
    native = AsyncMock()
    monkeypatch.setattr(case.native, "run", native)
    with pytest.raises(RuntimeError, match="conflict"):
        asyncio.run(case.agent.run("Task", case.env, SimpleNamespace()))
    native.assert_not_awaited()
    if kind == "file":
        assert case.instruction.read_text() == "Existing instructions"
    elif kind == "directory":
        assert case.instruction.is_dir()
    else:
        assert case.instruction.readlink() == Path("missing-original")
    assert all(not p.exists() for p in case.env.uploads)


@pytest.mark.parametrize("location", ["session", "home", "configured"])
@pytest.mark.parametrize("case", ["claude"], indirect=True)
def test_claude_refuses_collisions_with_native_skill_sources(case, monkeypatch, location, tmp_path):
    root = case.skills
    if location == "home":
        root = case.env.home / ".claude/skills"
    elif location == "configured":
        root = tmp_path / "configured-skills"
        case.agent.skills_dir = str(root)
    existing = root / "check-output/SKILL.md"
    existing.parent.mkdir(parents=True)
    existing.write_text("Existing skill must survive")
    native = AsyncMock()
    monkeypatch.setattr(case.native, "run", native)
    with pytest.raises(RuntimeError, match="conflict"):
        asyncio.run(case.agent.run("Task", case.env, SimpleNamespace()))
    native.assert_not_awaited()
    assert existing.read_text() == "Existing skill must survive"
    assert not case.instruction.exists()
    assert all(not p.exists() for p in case.env.uploads)


def test_acp_rejects_experience_but_delegates_without_it(case, monkeypatch):
    native = AsyncMock()
    monkeypatch.setattr(case.native, "acp_install", native)
    with pytest.raises(ValueError, match="not ACP"):
        asyncio.run(case.agent.acp_install(case.env))
    native.assert_not_awaited()
    case.agent.options.experience = None
    asyncio.run(case.agent.acp_install(case.env))
    native.assert_awaited_once_with(case.env)


def test_native_resume_keeps_resume_flag_and_cleans_experience(case, monkeypatch):
    async def native_run(*args):
        assert case.agent._resume is True
        assert case.instruction.is_file()

    monkeypatch.setattr(case.native, "run", native_run)
    asyncio.run(case.agent.resume("Continue", case.env, SimpleNamespace()))
    assert case.agent._resume is False
    assert not case.instruction.exists()


def test_partial_upload_failure_is_cleaned_before_returning(case, monkeypatch):
    upload = case.env.upload_dir

    async def fail_upload(source, target):
        await upload(source, target)
        raise RuntimeError("Upload interrupted")

    monkeypatch.setattr(case.env, "upload_dir", fail_upload)
    with pytest.raises(RuntimeError, match="Upload interrupted"):
        asyncio.run(case.agent.run("Task", case.env, SimpleNamespace()))
    assert all(not p.exists() for p in case.env.uploads)
    assert receipt(case)["experience"]["status"] == "error"
    assert receipt(case)["experience"]["cleanup_status"] == "completed"


@pytest.mark.parametrize("failure", [None, ValueError, asyncio.CancelledError])
def test_cleanup_error_is_recorded_without_hiding_the_original_failure(case, monkeypatch, failure):
    cleanup = case.agent._cleanup_experience

    async def fail_cleanup(*args):
        await cleanup(*args)
        raise RuntimeError("cleanup failed")

    async def native_run(*args):
        if failure:
            raise failure("original failure")

    monkeypatch.setattr(case.agent, "_cleanup_experience", fail_cleanup)
    monkeypatch.setattr(case.native, "run", native_run)
    with pytest.raises(
        failure or RuntimeError, match="original failure" if failure else "cleanup failed"
    ):
        asyncio.run(case.agent.run("Task", case.env, SimpleNamespace()))
    assert receipt(case)["experience"]["cleanup_status"] == "error"
    assert receipt(case)["experience"]["cleanup_error_type"] == "RuntimeError"
    assert all(not p.exists() for p in case.env.uploads)


def test_cleanup_preserves_replacements_and_does_not_reread_the_host_package(case, monkeypatch):
    async def native_run(*args):
        case.instruction.unlink()
        case.instruction.write_text("Replacement instructions")
        shutil.rmtree(case.package)

    monkeypatch.setattr(case.native, "run", native_run)
    asyncio.run(case.agent.run("Task", case.env, SimpleNamespace()))
    assert case.instruction.read_text() == "Replacement instructions"
    assert all(not p.exists() for p in case.env.uploads)


def test_failure_after_link_creation_rolls_back_its_own_links(case, monkeypatch):
    install = case.agent._install_experience

    async def fail_install(*args):
        await install(*args)
        raise RuntimeError("Install interrupted")

    native = AsyncMock()
    monkeypatch.setattr(case.native, "run", native)
    monkeypatch.setattr(case.agent, "_install_experience", fail_install)
    with pytest.raises(RuntimeError, match="Install interrupted"):
        asyncio.run(case.agent.run("Task", case.env, SimpleNamespace()))
    native.assert_not_awaited()
    assert not case.instruction.exists()
    assert not list(case.skills.iterdir())
    assert all(not p.exists() for p in case.env.uploads)
