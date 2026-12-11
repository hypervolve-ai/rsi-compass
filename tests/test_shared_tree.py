"""Source drift, phase identity and Harbor's real artifact sanitization contract."""

import asyncio
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from harbor.models.task.config import NetworkMode
from harbor.models.task.task import Task
from harbor.models.task.verifier_mode import resolve_verifier_environment_definition
from harbor.trial.artifact_handler import ArtifactHandler

from infra.task_sources import snapshot_sources, source_paths, verify_sources
from tasks.post_training_task_b.environment import PTBEnvironment

TASK = Path(__file__).resolve().parents[1] / "tasks/post_training_task_b"


def test_snapshot_pins_content_and_keeps_hidden_subtrees(source_task, tmp_path):
    original = source_paths(source_task)["tree"]
    snapshot = tmp_path / "frozen"
    frozen = snapshot_sources(source_task, snapshot)["tree"]
    assert (frozen / "assets/infer/home/.codex/config.toml").read_text() == "fixture = true\n"
    (original / "assets/infer/home/.codex/config.toml").write_text("drift\n")
    with pytest.raises(ValueError, match="drift"):
        verify_sources(source_task)
    assert snapshot_sources(source_task, snapshot)["tree"] == frozen
    (frozen / "unexpected").write_text("drift")
    with pytest.raises(ValueError, match="drift"):
        snapshot_sources(source_task, snapshot)


@pytest.mark.parametrize("change", ["missing", "extra", "symlink"])
def test_source_changes_fail_closed(source_task, change, tmp_path):
    root = source_paths(source_task)["tree"]
    if change == "missing":
        (root / "assets/eval/test_data.json").unlink()
    elif change == "extra":
        (root / ".hidden").write_text("extra")
    else:
        (root / "escape").symlink_to(tmp_path)
    with pytest.raises(ValueError):
        verify_sources(source_task)


def test_harbor_selects_tests_definition():
    task = Task(TASK)
    definition = resolve_verifier_environment_definition(task.config, task.paths)
    assert definition.directory == TASK / "tests"
    assert definition.bundled_tests


@pytest.mark.parametrize("phase", ["research", "test"])
@pytest.mark.parametrize("mode", [NetworkMode.PUBLIC, NetworkMode.NO_NETWORK])
@pytest.mark.parametrize("gpu_device", [None, "GPU-selected"])
def test_phase_is_independent_of_network(
    phase, mode, gpu_device, source_task, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    obj = object.__new__(PTBEnvironment)
    obj.phase = phase
    obj.gpu_device = gpu_device
    obj.environment_dir = source_task / ("tests" if phase == "test" else "environment")
    obj.trial_paths = SimpleNamespace(trial_dir=Path("trial"))
    obj._artifact_inputs = {}
    policy = SimpleNamespace(network_mode=mode)
    with patch.object(PTBEnvironment, "network_policy", property(lambda _: policy)):
        obj._prepare_compose_sources()
        config = obj._runtime_overlay()["services"]["main"]
    assert "volumes" not in config
    assert all(Path(value).is_absolute() for value in obj._compose_sources.values())
    for name in ("work", "output"):
        source = obj._compose_sources["HB_TASK_" + name.upper() + "_DIR"]
        assert ("verifier-inputs" if phase == "test" else "live-storage") in source
        if phase == "test":
            assert obj._artifact_inputs["/app/" + name] == Path(source)
    assert ("network_mode" in config) == (mode == NetworkMode.NO_NETWORK)
    if gpu_device:
        devices = config["deploy"]["resources"]["reservations"]["devices"]
        assert len(devices) == 1 and devices[0]["device_ids"] == [gpu_device]
        assert "count" not in devices[0]
    else:
        assert "deploy" not in config


def test_native_harbor_sanitization_and_fixed_input_handoff(tmp_path):
    async def check():
        obj = object.__new__(PTBEnvironment)
        obj.trial_paths = SimpleNamespace(trial_dir=tmp_path, verifier_dir=tmp_path / "verifier")
        obj._uploaded = set()
        destination = tmp_path / "verifier-inputs/output"
        destination.mkdir(parents=True)
        obj._artifact_inputs = {"/app/output": destination}
        original = tmp_path / "artifacts/app/output"
        original.mkdir(parents=True)
        (original / "checkpoint").write_bytes(b"original-weights")
        (original / "checkpoint").chmod(0o4755)
        (original / "unsafe").symlink_to("/etc/passwd")
        (original / "safe").symlink_to("checkpoint")
        handler = ArtifactHandler(artifacts=["/app/output"], logger=logging.getLogger(__name__))
        await handler.upload_artifacts(
            obj,
            tmp_path / "artifacts",
            source_artifacts_dir="/logs/artifacts",
            target_artifacts_dir="/logs/artifacts",
        )
        assert (destination / "checkpoint").read_bytes() == b"original-weights"
        assert not (destination / "checkpoint").stat().st_mode & 0o4000
        assert not (destination / "unsafe").exists()
        assert (destination / "safe").read_bytes() == b"original-weights"
        (original / "checkpoint").write_bytes(b"changed-live-artifact")
        assert (destination / "checkpoint").read_bytes() == b"original-weights"
        with pytest.raises(ValueError, match="already fixed"):
            await obj.empty_dirs(["/app/output"])
        obj._uploaded.clear()
        with pytest.raises(ValueError, match="staging"):
            await obj.upload_dir(original, "/app/output")
        assert not list(tmp_path.glob(".verifier-artifacts-*"))

    asyncio.run(check())
