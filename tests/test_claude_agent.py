"""Automatic cached preparation, CLI identity and Harbor setup integration."""

import asyncio
import hashlib
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from harbor.agents.installed.claude_code import ClaudeCode

from infra.claude_agent import PreparedClaude


DATA = b"verified Claude executable"
SHA = hashlib.sha256(DATA).hexdigest()
PLATFORM = {"system": "Linux", "machine": "x86_64", "libc": ["glibc", "2.36"]}


def observation(version="2.1.292", digest=SHA):
    return {
        "platform": PLATFORM,
        "uid": 1000,
        "executable": {
            "path": "/home/agent/.local/bin/claude",
            "resolved_path": "/home/agent/.local/bin/claude",
            "sha256": digest,
            "version": version,
        }
        if version is not None
        else None,
    }


def agent(tmp_path, **extra):
    runtime = {"cache_dir": str(tmp_path / "cache"), "sha256": SHA, **extra}
    return PreparedClaude(
        logs_dir=tmp_path / "logs",
        model_name="configured-model",
        version="2.1.292",
        runtime=runtime,
    )


def report(obj):
    return json.loads((obj.logs_dir / "setup/runtime-identity.json").read_text())


def _package(root, text="Verify the submission on a synthetic batch before finishing.\n"):
    root.mkdir(parents=True)
    (root / "CLAUDE.md").write_text(text)
    (root / "skills/check").mkdir(parents=True)
    (root / "skills/check/SKILL.md").write_text("---\nname: check\n---\nRun the checks.\n")
    from infra.agent_runtime import tree_digest

    return tree_digest(root)


@pytest.mark.parametrize("entry", ["CLAUDE.md", "AGENTS.md"])
def test_experience_package_is_installed_into_the_session_config_before_research(
    tmp_path, entry, monkeypatch
):
    package = tmp_path / "r1"
    digest = _package(package)
    if entry == "AGENTS.md":
        from infra.agent_runtime import tree_digest

        (package / "CLAUDE.md").rename(package / entry)
        digest = tree_digest(package)
    obj = PreparedClaude(
        logs_dir=tmp_path / "logs",
        model_name="configured-model",
        version="2.1.292",
        runtime={"cache_dir": str(tmp_path / "cache")},
        experience={"path": str(package), "tree_sha256": digest},
    )
    obj._runtime_report = {"schema_version": 1}
    environment = SimpleNamespace(upload_dir=AsyncMock())
    commands = []

    async def as_root(env, command, **kwargs):
        commands.append(("root", command))

    async def as_agent(env, command, **kwargs):
        commands.append(("agent", command))

    obj.exec_as_root = as_root
    obj.exec_as_agent = as_agent

    async def native_run(*args):
        assert report(obj)["experience"]["status"] == "installed"

    monkeypatch.setattr(ClaudeCode, "run", native_run)
    asyncio.run(obj.run("Task", environment, SimpleNamespace()))

    environment.upload_dir.assert_awaited_once()
    install = next(command for user, command in commands if user == "agent")
    sessions = (obj.environment_logs_dir / "sessions").as_posix()
    assert f"{sessions}/CLAUDE.md" in install and f"{sessions}/skills/" in install
    assert f"/{entry} " in install
    assert commands[-1][0] == "root" and commands[-1][1].startswith("rm -rf /tmp/hvb-experience-")
    record = report(obj)["experience"]
    assert record == {
        "tree_sha256": digest,
        "status": "installed",
        "files": [entry, "skills/check/SKILL.md"],
        "source_instruction": entry,
        "cleanup_status": "completed",
    }


def test_an_experience_package_edited_after_freezing_is_refused(tmp_path):
    package = tmp_path / "r1"
    digest = _package(package)
    (package / "CLAUDE.md").write_text("changed after freezing\n")
    obj = PreparedClaude(
        logs_dir=tmp_path / "logs",
        model_name="configured-model",
        version="2.1.292",
        runtime={"cache_dir": str(tmp_path / "cache")},
        experience={"path": str(package), "tree_sha256": digest},
    )
    obj._runtime_report = {"schema_version": 1}
    environment = SimpleNamespace(upload_dir=AsyncMock())
    with pytest.raises(ValueError, match="changed after it was frozen"):
        asyncio.run(obj.run("Task", environment, SimpleNamespace()))
    environment.upload_dir.assert_not_awaited()
    assert report(obj)["experience"]["status"] == "error"


def test_an_experience_package_may_only_hold_memory_and_skills(tmp_path):
    from infra.agent_runtime import ExperienceSpec, tree_digest

    package = tmp_path / "r1"
    _package(package)
    (package / "predictions.parquet").write_bytes(b"not guidance")
    spec = ExperienceSpec(path=package, tree_sha256=tree_digest(package))
    with pytest.raises(ValueError, match="only hold CLAUDE.md or AGENTS.md and skills"):
        spec.verify()


def test_the_base_system_runs_without_an_experience_package(tmp_path):
    obj = agent(tmp_path)
    assert obj.options.experience is None
