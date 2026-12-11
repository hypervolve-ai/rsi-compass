"""Both research harnesses prepare verified npm runtimes, including auxiliary programs."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from agent_package_fixture import package_fixture
from infra.agent_runtime import CLI_ARTIFACTS
from infra.claude_agent import PreparedClaude
from infra.codex_agent import PreparedCodex


@pytest.mark.parametrize("cls", [PreparedClaude, PreparedCodex])
def test_both_harnesses_pin_npm_archive_and_cli_identity(cls, tmp_path):
    agent = cls(logs_dir=tmp_path / "logs")
    assert agent.options.runtime.archive_sha256
    assert agent.options.runtime.tree_sha256
    assert agent.options.runtime.sha256
    assert agent.options.version
    assert "sdk_version" not in type(agent.options.runtime).model_fields


@pytest.mark.parametrize("cls", [PreparedClaude, PreparedCodex])
def test_skip_install_cannot_bypass_cli_identity_checks(cls, tmp_path):
    with pytest.raises(ValueError, match="skip_install"):
        cls(logs_dir=tmp_path / "logs", skip_install=True)


@pytest.fixture(params=[PreparedClaude, PreparedCodex])
def case(request, tmp_path):
    cls = request.param
    harness = cls.cli_harness
    locked = CLI_ARTIFACTS[harness]
    fixture = package_fixture(tmp_path / "input", locked["binary"], locked["version"])
    runtime = {key: fixture.identity[key] for key in ("sha256", "archive_sha256", "tree_sha256")}
    runtime["cache_dir"] = str(tmp_path / "cache")

    def make(index=0):
        return cls(logs_dir=tmp_path / f"logs-{index}", model_name="fixture-model", runtime=runtime)

    def observation(version=locked["version"]):
        return {
            "platform": {"system": "Linux", "machine": "x86_64", "libc": ["glibc", "2.36"]},
            "uid": 1000,
            "executable": {
                "version": version,
                "sha256": runtime["sha256"],
                "tree_sha256": runtime["tree_sha256"],
            }
            if version is not None
            else None,
        }

    return SimpleNamespace(make=make, observation=observation, fixture=fixture, runtime=runtime)


def receipt(agent):
    return json.loads((agent.logs_dir / "setup/runtime-identity.json").read_text())


def test_npm_payload_downloaded_once_and_configured_after_identity_check(case, monkeypatch):
    import shutil

    downloads = []
    uploads = []

    async def download(environment, path):
        downloads.append(path)
        shutil.copyfile(case.fixture.archive, path)

    async def upload(environment, path):
        assert (path / Path(case.fixture.identity["binary"]).parent / "helper").is_file()
        uploads.append(path)

    for index in range(2):
        obj = case.make(index)
        monkeypatch.setattr(
            obj,
            "_inspect_runtime",
            AsyncMock(side_effect=[case.observation(None), case.observation(), case.observation()]),
        )
        monkeypatch.setattr(obj, "_prepare_npm", download)
        monkeypatch.setattr(obj, "_upload_package", upload)
        configure = AsyncMock()
        monkeypatch.setattr(obj, "configure", configure)
        asyncio.run(obj.setup(SimpleNamespace(exec=AsyncMock())))
        configure.assert_awaited_once()
        record = receipt(obj)
        assert record["status"] == "completed"
        assert record["cache_hit"] is bool(index)
        assert record["requested"]["source"] == "npm"
        assert record["requested"]["sha256"] == case.runtime["sha256"]
    assert len(downloads) == 1
    assert len(uploads) == 2


def test_verified_container_payload_is_reused_without_host_download(case, monkeypatch):
    obj = case.make()
    monkeypatch.setattr(obj, "_inspect_runtime", AsyncMock(return_value=case.observation()))
    download = AsyncMock(side_effect=AssertionError("unexpected download"))
    monkeypatch.setattr(obj, "_prepare_npm", download)
    asyncio.run(obj.install(SimpleNamespace()))
    assert receipt(obj)["reused_environment"] is True
    download.assert_not_awaited()
    assert not Path(case.runtime["cache_dir"]).exists()


@pytest.mark.parametrize("failure", [RuntimeError, asyncio.CancelledError])
def test_download_failure_blocks_configuration_and_cleans_cache(case, monkeypatch, failure):
    obj = case.make()
    monkeypatch.setattr(obj, "_inspect_runtime", AsyncMock(return_value=case.observation(None)))

    async def download(environment, path):
        path.write_bytes(b"partial")
        raise failure("download interrupted")

    monkeypatch.setattr(obj, "_prepare_npm", download)
    configure = AsyncMock()
    monkeypatch.setattr(obj, "configure", configure)
    with pytest.raises(failure, match="interrupted"):
        asyncio.run(obj.setup(SimpleNamespace(exec=AsyncMock())))
    configure.assert_not_awaited()
    assert not list(Path(case.runtime["cache_dir"]).glob("*/payload"))
    assert not list(Path(case.runtime["cache_dir"]).glob(".prepare-*"))
    assert receipt(obj)["status"] == "error"


def test_setup_rechecks_identity_after_native_configuration(case, monkeypatch):
    obj = case.make()
    monkeypatch.setattr(
        obj,
        "_inspect_runtime",
        AsyncMock(side_effect=[case.observation(), case.observation(), case.observation("wrong")]),
    )
    monkeypatch.setattr(obj, "configure", AsyncMock())
    with pytest.raises(RuntimeError, match="changed during setup"):
        asyncio.run(obj.setup(SimpleNamespace(exec=AsyncMock())))
    assert receipt(obj)["status"] == "error"


def test_experience_receipt_does_not_overwrite_cli_preparation_evidence(case):
    obj = case.make()
    obj._runtime_report.update(status="completed", observed=case.observation())
    obj._save_experience({"status": "installed", "tree_sha256": "a" * 64})
    assert receipt(obj)["observed"] == case.observation()
    assert receipt(obj)["experience"]["status"] == "installed"


@pytest.mark.parametrize("cls", [PreparedClaude, PreparedCodex])
def test_custom_version_requires_all_three_runtime_hashes(cls, tmp_path):
    with pytest.raises(ValueError, match="archive_sha256.*tree_sha256"):
        cls(logs_dir=tmp_path / "logs", version="9.9.9", runtime={"sha256": "a" * 64})
    with pytest.raises(ValueError, match="pinned"):
        cls(logs_dir=tmp_path / "logs", version="latest")


def test_runtime_probe_checks_helpers_before_executing_any_cli(case, monkeypatch, tmp_path):
    import os
    import subprocess

    obj = case.make()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    binary = case.fixture.payload / case.fixture.identity["binary"]
    (bin_dir / obj.cli_command).symlink_to(binary)
    monkeypatch.setattr(obj, "_probe_prefix", lambda: "")

    async def execute(command, **kwargs):
        process = subprocess.run(
            ["bash", "-c", command],
            env={**os.environ, "PATH": str(bin_dir) + ":" + os.environ["PATH"]},
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=30,
        )
        return SimpleNamespace(return_code=process.returncode, stdout=process.stdout, stderr=None)

    environment = SimpleNamespace(exec=execute)
    observed = asyncio.run(obj._inspect_runtime(environment))
    assert obj._matches(observed)
    (binary.parent / "helper").write_bytes(b"tampered helper")
    observed = asyncio.run(obj._inspect_runtime(environment))
    assert observed["executable"]["version"] is None
    assert not obj._matches(observed)


@pytest.mark.parametrize("corrupt_upload", [False, True])
def test_package_installation_preserves_helpers_and_replaces_only_verified_entrypoints(
    case, monkeypatch, tmp_path, corrupt_upload
):
    import os
    import shutil
    import subprocess

    obj = case.make()
    home = tmp_path / "agent-home"
    bin_dir = home / ".local/bin"
    bin_dir.mkdir(parents=True)
    entry = bin_dir / obj.cli_command
    entry.write_text("#!/bin/sh\nprintf 'old cli\\n'\n")
    entry.chmod(0o755)
    original = entry.read_bytes()
    old_npm = home / "old-npm/bin"
    old_npm.mkdir(parents=True)
    if obj.cli_harness == "codex":
        old_entry = old_npm / "codex"
        old_entry.write_bytes(original)
        old_entry.chmod(0o755)
        (home / ".nvm").mkdir()
        (home / ".nvm/nvm.sh").write_text(f'export PATH="{old_npm}:$PATH"\n')

    class ShellEnvironment:
        async def exec(self, command, **kwargs):
            result = subprocess.run(
                ["bash", "-c", command],
                env={
                    **os.environ,
                    "HOME": str(home),
                    "PATH": str(bin_dir) + ":" + os.environ["PATH"],
                },
                capture_output=True,
                text=True,
                timeout=30,
            )
            return SimpleNamespace(
                return_code=result.returncode, stdout=result.stdout, stderr=result.stderr
            )

        async def upload_dir(self, source, destination):
            shutil.copytree(source, destination)
            if corrupt_upload:
                helper = Path(destination) / Path(case.fixture.identity["binary"]).parent / "helper"
                helper.write_bytes(b"transfer corruption")

    env = ShellEnvironment()
    if corrupt_upload:
        with pytest.raises(RuntimeError, match="SHA-256"):
            asyncio.run(obj._upload_package(env, case.fixture.payload))
        assert entry.read_bytes() == original
        assert not list((home / ".local/share/hvb-agents").iterdir())
    else:
        asyncio.run(obj._upload_package(env, case.fixture.payload))
        assert entry.is_symlink()
        assert (entry.resolve().parent / "helper").read_bytes() == b"auxiliary program"
        assert obj._matches(asyncio.run(obj._inspect_runtime(env)))
        if obj.cli_harness == "codex":
            assert old_entry.resolve() == entry.resolve()
