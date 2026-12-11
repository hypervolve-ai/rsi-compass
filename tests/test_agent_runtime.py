"""Package integrity, cancellation and cross-process preparation locking."""

import asyncio
import hashlib
import io
import json
import shutil
import subprocess
import sys
import tarfile

import pytest

from agent_package_fixture import package_fixture
from infra.agent_runtime import RuntimeSpec, cached_package, unpack_package


@pytest.mark.parametrize(
    "spec",
    [
        {"source": "sdk"},
        {"path": "/binary"},
        {"sdk_version": "0.2.157"},
        {"sha256": None},
        {"sha256": "invalid"},
        {"archive_sha256": None},
        {"tree_sha256": "invalid"},
        {"cache_dir": "relative"},
    ],
)
def test_runtime_contract_rejects_removed_sources_and_unverified_artifacts(spec):
    with pytest.raises(ValueError):
        RuntimeSpec.model_validate(spec)


@pytest.mark.parametrize("corruption", ["archive", "helper", "mode", "link"])
def test_cache_reuses_complete_payload_and_rejects_corruption(tmp_path, corruption):
    fixture = package_fixture(tmp_path / "input")
    calls = []

    async def prepare(path):
        calls.append(path)
        shutil.copyfile(fixture.archive, path)

    async def run():
        cache = tmp_path / "cache"
        path, hit = await cached_package(cache, fixture.identity, prepare)
        assert not hit
        assert (path / "package/helper").read_bytes() == b"auxiliary program"
        assert await cached_package(cache, fixture.identity, prepare) == (path, True)
        assert len(calls) == 1
        if corruption == "archive":
            (path.parent / "package.tgz").write_bytes(b"tampered")
        elif corruption == "helper":
            (path / "package/helper").write_bytes(b"tampered")
        elif corruption == "mode":
            (path / "package/helper").chmod(0o644)
        else:
            (path / "package/helper").unlink()
            (path / "package/helper").symlink_to(fixture.payload / "package/helper")
        with pytest.raises(ValueError):
            await cached_package(cache, fixture.identity, prepare)
        assert len(calls) == 1

    asyncio.run(run())


def test_cancelled_preparation_never_publishes_partial_content(tmp_path):
    fixture = package_fixture(tmp_path / "input")
    cache = tmp_path / "cache"

    async def run():
        started = asyncio.Event()

        async def unfinished(path):
            path.write_bytes(b"partial")
            started.set()
            await asyncio.Future()

        task = asyncio.create_task(cached_package(cache, fixture.identity, unfinished))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not list(cache.glob("*/payload"))
        assert not list(cache.glob(".prepare-*"))

        async def complete(path):
            shutil.copyfile(fixture.archive, path)

        _, hit = await cached_package(cache, fixture.identity, complete)
        assert not hit

    asyncio.run(run())


def test_cache_is_locked_across_processes_and_separates_harnesses(tmp_path):
    fixture = package_fixture(tmp_path / "input")
    (tmp_path / "identity.json").write_text(json.dumps(fixture.identity))
    code = """import asyncio,json,shutil,sys
from pathlib import Path
from infra.agent_runtime import cached_package
root=Path(sys.argv[1])
identity=json.loads((root/'identity.json').read_text())
identity['harness']=sys.argv[2]
async def prepare(path):
    with (root/'preparations').open('a') as log: log.write(sys.argv[2]+'\\n')
    await asyncio.sleep(0.1)
    shutil.copyfile(root/'input/fixture.tgz',path)
asyncio.run(cached_package(root/'cache',identity,prepare))
"""
    processes = [
        subprocess.Popen(
            [sys.executable, "-c", code, str(tmp_path), "claude"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        for _ in range(3)
    ]
    for process in processes:
        _, err = process.communicate(timeout=20)
        assert process.returncode == 0, err.decode()
    subprocess.run([sys.executable, "-c", code, str(tmp_path), "codex"], check=True)
    assert (tmp_path / "preparations").read_text().splitlines() == ["claude", "codex"]
    assert len(list((tmp_path / "cache").glob("*/identity.json"))) == 2


@pytest.mark.parametrize("kind", ["traversal", "symlink", "hardlink"])
def test_package_members_cannot_escape_the_private_staging_directory(tmp_path, kind):
    archive = tmp_path / "unsafe.tgz"
    with tarfile.open(archive, "w:gz") as stream:
        member = tarfile.TarInfo("../escaped" if kind == "traversal" else "package/link")
        if kind == "traversal":
            member.size = 1
            stream.addfile(member, io.BytesIO(b"x"))
        else:
            member.type = tarfile.SYMTYPE if kind == "symlink" else tarfile.LNKTYPE
            member.linkname = "../../escaped"
            stream.addfile(member)
    identity = {"archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest()}
    with pytest.raises(ValueError, match="Unsafe"):
        unpack_package(archive, tmp_path / "payload", identity)
    assert not (tmp_path / "escaped").exists()


def test_cancellation_waits_for_unpack_thread_before_removing_staging(tmp_path, monkeypatch):
    import threading
    import infra.agent_runtime as runtime

    fixture = package_fixture(tmp_path / "input")
    started = threading.Event()
    finish = threading.Event()
    original = runtime.unpack_package

    def unpack(*args):
        started.set()
        assert finish.wait(timeout=10)
        original(*args)

    monkeypatch.setattr(runtime, "unpack_package", unpack)

    async def prepare(path):
        shutil.copyfile(fixture.archive, path)

    async def run():
        task = asyncio.create_task(cached_package(tmp_path / "cache", fixture.identity, prepare))
        assert await asyncio.to_thread(started.wait, 10)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
        finish.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not list((tmp_path / "cache").glob(".prepare-*"))
        assert not list((tmp_path / "cache").glob("*/payload"))

    asyncio.run(run())
