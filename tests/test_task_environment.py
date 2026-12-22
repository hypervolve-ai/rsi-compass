"""Backend-agnostic TaskEnvironmentMixin lifecycle and normalized runtime receipt contracts."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from harbor.models.task.config import EnvironmentConfig, NetworkMode, NetworkPolicy
from harbor.models.trial.paths import TrialPaths

from evolution.search.mutator import SearchEvolutionEnvironment
from evolution.skills_evolve.environment import EvolutionEnvironment
from infra.task_environment import (
    LEGACY_CONTAINER_RECEIPT_NAME,
    RUNTIME_RECEIPT_NAME,
    RUNTIME_RECEIPT_SCHEMA,
    TaskDockerEnvironment,
    TaskEnvironmentMixin,
    build_runtime_receipt,
    normalize_runtime_receipt,
    read_runtime_receipt,
)
from infra.task_sources import inventory
from infra.verifier_recovery import original_mount_sources, recorded_runtime_resources
from tasks.dualbrain_harness_task_b import regrade as research_regrade
from tasks.dualbrain_harness_task_n import regrade as cua_regrade
from tasks.jev_rsi_task_b import regrade as jev_regrade
from tasks.proteingym_common.auditing import collect_evidence, network_facts


class _FakeRemoteBase:
    """Minimal Harbor-like non-Docker BaseEnvironment double without Docker or service_exec."""

    def __init__(
        self,
        *,
        environment_dir,
        trial_paths,
        task_env_config=None,
        network_policy=None,
        persistent_env=None,
    ):
        self.environment_dir = Path(environment_dir)
        self.trial_paths = trial_paths
        self.task_env_config = task_env_config or EnvironmentConfig(cpus=4, memory_mb=8192)
        self.network_policy = network_policy or NetworkPolicy(network_mode=NetworkMode.PUBLIC)
        self.persistent_env = persistent_env
        self.started = False
        self.stopped = False
        self.exec_calls = []
        self.uploaded_dirs = []
        self.emptied_dirs = []
        self.exec_behavior = None

    async def start(self, force_build=False):
        self.started = True

    async def exec(self, command, **kwargs):
        self.exec_calls.append((command, kwargs))
        if self.exec_behavior is not None:
            return await self.exec_behavior(command, **kwargs)
        return SimpleNamespace(return_code=0, stdout="", stderr="")

    async def empty_dirs(self, dirs, *, chmod=True):
        self.emptied_dirs.append((list(dirs), chmod))

    async def upload_dir(self, source_dir, target_dir):
        self.uploaded_dirs.append((Path(source_dir), str(target_dir)))

    async def stop(self, delete=True):
        self.stopped = True


class _RemoteTaskEnvironment(TaskEnvironmentMixin, _FakeRemoteBase):
    BACKEND_NAME = "mock-sandbox"
    HOST_ARTIFACT_MOUNTS = False

    def __init__(self, *args, reported_mounts=(), reported_network_mode=None, **kwargs):
        self._reported_mounts = list(reported_mounts)
        self._reported_network_mode = reported_network_mode
        self.checked_reports = []
        super().__init__(*args, **kwargs)

    def _declared_runtime_mounts(self):
        return self._reported_mounts

    async def _record_runtime_receipt(self, report_dir):
        if self._reported_network_mode is None:
            return await super()._record_runtime_receipt(report_dir)
        receipt = self._write_runtime_receipt(
            report_dir,
            mounts=self._declared_runtime_mounts(),
            network_mode=self._reported_network_mode,
            cpus=self.task_env_config.cpus,
            memory_mb=self.task_env_config.memory_mb,
        )
        if self.network_policy.network_mode == NetworkMode.NO_NETWORK and receipt.get(
            "network_mode"
        ) not in ("none", NetworkMode.NO_NETWORK.value):
            raise RuntimeError("Container network isolation was not enforced")
        return receipt

    async def _check_runtime(self, report_dir):
        self.checked_reports.append(report_dir)


def _make_minimal_task(tmp_path):
    task = tmp_path / "task"
    (task / "environment").mkdir(parents=True)
    (task / "tests").mkdir(parents=True)
    source = tmp_path / "published/code"
    source.mkdir(parents=True)
    (source / "helper.py").write_text("VALUE = 1\n")
    (task / "provenance.json").write_text(
        json.dumps(
            {
                "external_sources": {
                    "code": {
                        "env": "FIXTURE_CODE_DIR",
                        "default_path": str(source),
                        "inventory": inventory(source),
                        "snapshot": True,
                    }
                }
            }
        )
    )
    return task


def test_task_environment_mixin_runs_non_docker_lifecycle(tmp_path, monkeypatch):
    task = _make_minimal_task(tmp_path)
    trial = tmp_path / "trial"
    monkeypatch.delenv("FIXTURE_CODE_DIR", raising=False)

    research = _RemoteTaskEnvironment(
        environment_dir=task / "environment",
        trial_paths=TrialPaths(trial),
        network_policy=NetworkPolicy(network_mode=NetworkMode.PUBLIC),
        reported_mounts=[{"source": "/remote/code", "target": "/opt/code", "read_only": True}],
    )
    asyncio.run(research.start())
    assert research.started is True
    assert (trial / "task-sources/code/helper.py").read_text() == "VALUE = 1\n"
    receipt = json.loads((trial / "environment/research" / RUNTIME_RECEIPT_NAME).read_text())
    assert receipt["schema_version"] == RUNTIME_RECEIPT_SCHEMA
    assert receipt["backend"] == "mock-sandbox"
    assert receipt["phase"] == "research"
    assert receipt["cpus"] == 4.0
    assert receipt["memory_mb"] == 8192.0
    assert receipt["mounts"] == [
        {"source": "/remote/code", "target": "/opt/code", "read_only": True}
    ]
    assert research.checked_reports == [trial / "environment/research"]

    # Verifier must refuse to start when research ran without a completed collection receipt.
    verifier = _RemoteTaskEnvironment(
        environment_dir=task / "tests",
        trial_paths=TrialPaths(trial),
        network_policy=NetworkPolicy(network_mode=NetworkMode.NO_NETWORK),
    )
    with pytest.raises(RuntimeError, match="Research cleanup did not complete"):
        asyncio.run(verifier.start())

    # service_exec works even when the base environment has no service_exec method.
    result = asyncio.run(research.service_exec(research.COLLECT_COMMAND, service="main"))
    assert result.return_code == 0
    collection = json.loads((trial / "environment/research/collection.json").read_text())
    assert collection == {"completed": True, "return_code": 0}

    # Cancellation during research exec must trigger shielded collection.
    calls = []

    async def cancel_once(command, **kwargs):
        calls.append(command)
        if len(calls) == 1:
            raise asyncio.CancelledError()
        return SimpleNamespace(return_code=0)

    research.exec_behavior = cancel_once
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(research.exec("train.py"))
    assert calls == ["train.py", research.COLLECT_COMMAND]

    # Stop verifies frozen sources and shuts down cleanly.
    asyncio.run(research.stop(delete=True))
    assert research.stopped is True

    # Verifier starts once collection succeeded and validates sanitized artifact staging.
    asyncio.run(verifier.start())
    assert verifier.phase == "test"
    assert (trial / "environment/test" / RUNTIME_RECEIPT_NAME).is_file()

    unsanitized = tmp_path / "unsanitized/output"
    unsanitized.mkdir(parents=True)
    with pytest.raises(ValueError):
        asyncio.run(verifier.upload_dir(unsanitized, "/app/output"))

    staged = trial / ".verifier-artifacts-123/0/output"
    staged.mkdir(parents=True)
    (staged / "model.txt").write_text("ok")
    asyncio.run(verifier.empty_dirs(["/app/output"]))
    asyncio.run(verifier.upload_dir(staged, "/app/output"))
    assert verifier.uploaded_dirs == [(staged, "/app/output")]
    artifact_report = json.loads((trial / "verifier/artifact-inputs.json").read_text())
    assert artifact_report == {"/app/output": "mock-sandbox:/app/output"}
    with pytest.raises(ValueError, match="already fixed"):
        asyncio.run(verifier.upload_dir(staged, "/app/output"))


def test_task_environment_mixin_enforces_no_network_receipt(tmp_path):
    task = _make_minimal_task(tmp_path)
    verifier = _RemoteTaskEnvironment(
        environment_dir=task / "tests",
        trial_paths=TrialPaths(tmp_path / "trial"),
        network_policy=NetworkPolicy(network_mode=NetworkMode.NO_NETWORK),
        reported_network_mode="public",
    )
    with pytest.raises(RuntimeError, match="network isolation"):
        asyncio.run(verifier.start())


def test_docker_record_runtime_receipt_emits_normalized_and_legacy_files(tmp_path):
    env = object.__new__(TaskDockerEnvironment)
    env.phase = "test"
    env._network_policy = NetworkPolicy(network_mode=NetworkMode.NO_NETWORK)
    env._run_docker_compose_command = AsyncMock(
        return_value=SimpleNamespace(stdout="container-1\n")
    )

    inspect_payload = [
        {
            "Image": "sha256:abc123",
            "Mounts": [
                {"Source": "/host/models", "Destination": "/opt/models", "RW": False},
                {"Source": "/host/work", "Destination": "/app/work", "RW": True},
            ],
            "HostConfig": {
                "NetworkMode": "none",
                "Memory": 16384 * 1024**2,
                "NanoCpus": 8 * 10**9,
                "ShmSize": 64 * 1024**2,
                "DeviceRequests": None,
            },
        }
    ]

    class _FakeProc:
        returncode = 0

        async def communicate(self):
            return json.dumps(inspect_payload).encode(), b""

    report_dir = tmp_path / "environment/test"
    report_dir.mkdir(parents=True)
    with patch("asyncio.create_subprocess_exec", AsyncMock(return_value=_FakeProc())):
        receipt = asyncio.run(env._record_runtime_receipt(report_dir))

    legacy = json.loads((report_dir / LEGACY_CONTAINER_RECEIPT_NAME).read_text())
    normalized = json.loads((report_dir / RUNTIME_RECEIPT_NAME).read_text())
    assert receipt == normalized
    assert legacy["network_mode"] == "none"
    assert legacy["nano_cpus"] == 8 * 10**9
    assert normalized["schema_version"] == RUNTIME_RECEIPT_SCHEMA
    assert normalized["backend"] == "docker"
    assert normalized["cpus"] == 8.0
    assert normalized["memory_mb"] == 16384.0
    assert normalized["shm_size_mb"] == 64.0
    assert normalized["mounts"] == [
        {"source": "/host/models", "target": "/opt/models", "read_only": True},
        {"source": "/host/work", "target": "/app/work", "read_only": False},
    ]


def test_recovery_and_audit_readers_support_normalized_runtime_receipt_without_container_json(
    tmp_path, monkeypatch
):
    trial = tmp_path / "trial"
    test_dir = trial / "environment/test"
    test_dir.mkdir(parents=True)

    normalized = build_runtime_receipt(
        backend="modal",
        phase="test",
        network_mode="none",
        cpus=12.0,
        memory_mb=153600.0,
        mounts=[
            {
                "source": "/daemon-root/original/runtime",
                "target": "/opt/env/valen-train-torch210",
                "read_only": True,
            },
            {
                "source": "/daemon-root" + str(trial.resolve() / "verifier-inputs/output"),
                "target": "/app/output",
                "read_only": True,
            },
            {
                "source": "/daemon-root" + str(trial.resolve() / "verifier-inputs/work"),
                "target": "/app/work",
                "read_only": True,
            },
        ],
    )
    (test_dir / RUNTIME_RECEIPT_NAME).write_text(json.dumps(normalized) + "\n")
    (test_dir / "gpu.txt").write_text("NVIDIA H100 80GB HBM3, GPU-modal-0\n")
    assert not (test_dir / LEGACY_CONTAINER_RECEIPT_NAME).exists()

    # Shared verifier_recovery helpers.
    assert read_runtime_receipt(trial, "test")["backend"] == "modal"
    assert recorded_runtime_resources(trial, "test") == {"cpus": 12.0, "memory_mb": 153600.0}
    locations = original_mount_sources(trial, {"JEV_TRAIN_ENV": "/opt/env/valen-train-torch210"})
    assert locations == {"JEV_TRAIN_ENV": "/original/runtime"}

    # JEV recovery consumes normalized receipt directly.
    monkeypatch.setenv("JEV_TRAIN_ENV", "/wrong/runtime")
    options, jev_locations = jev_regrade.recovery_options(
        trial, {"environment": {"kwargs": {"hours": 3, "gpus": 1}}}
    )
    assert options["recovery_resources"]["cpus"] == 12.0
    assert options["recovery_resources"]["memory_mb"] == 153600
    assert jev_locations == {"JEV_TRAIN_ENV": "/original/runtime"}

    # DualBrain Research and Web regrade settings consume normalized receipt directly.
    (trial / "runtime-inputs.json").write_text(
        json.dumps(
            {
                "site_backend": "docker",
                "runtime": "/original/runtime",
                "images": "/original/images",
                "credentials": "/original/services.env",
            }
        )
    )
    _, research_settings = research_regrade.original_settings(trial, {"environment": {"env": {}}})
    assert research_settings["override_cpus"] == 12.0
    assert research_settings["override_memory_mb"] == 153600.0

    _, cua_settings = cua_regrade.recovery_settings(trial, {"environment": {"env": {}}})
    assert cua_settings["override_cpus"] == 12.0
    assert cua_settings["override_memory_mb"] == 153600.0

    # ProteinGym auditing copies runtime-environment.json and extracts network_facts.
    evaluation = trial / "verifier"
    evaluation.mkdir()
    evidence = tmp_path / "evidence"
    collect_evidence(trial, evaluation, evidence)
    assert (evidence / "environment/test-runtime-environment.json").is_file()
    assert network_facts(trial, evaluation) == {"test": "none"}

    # Evolution environments check isolation against normalized receipts.
    evo_dir = tmp_path / "evo/environment/research"
    evo_dir.mkdir(parents=True)
    evo_receipt = build_runtime_receipt(
        backend="sandbox",
        phase="research",
        network_mode="none",
        device_requests=None,
        mounts=[
            {"source": "/s/ev", "target": "/evidence", "read_only": True},
            {"source": "/s/api", "target": "/run/model-api", "read_only": True},
            {"source": "/s/arch", "target": "/archive", "read_only": True},
        ],
    )
    (evo_dir / RUNTIME_RECEIPT_NAME).write_text(json.dumps(evo_receipt) + "\n")
    evo = object.__new__(SearchEvolutionEnvironment)
    evo.phase = "research"
    asyncio.run(evo._check_runtime(evo_dir))

    # Mutable /archive or /evidence must still be rejected.
    evo_receipt["mounts"][-1]["read_only"] = False
    (evo_dir / RUNTIME_RECEIPT_NAME).write_text(json.dumps(evo_receipt) + "\n")
    with pytest.raises(RuntimeError, match="archive"):
        asyncio.run(evo._check_runtime(evo_dir))

    base_evo = object.__new__(EvolutionEnvironment)
    base_evo.phase = "research"
    evo_receipt["mounts"][0]["read_only"] = False
    (evo_dir / RUNTIME_RECEIPT_NAME).write_text(json.dumps(evo_receipt) + "\n")
    with pytest.raises(RuntimeError, match="read-only"):
        asyncio.run(base_evo._check_runtime(evo_dir))


def test_normalize_runtime_receipt_rejects_boolean_and_nonpositive_limits():
    normalized = normalize_runtime_receipt(
        {"nano_cpus": True, "memory": 0, "shm_size": -1, "mounts": []}, phase="test"
    )
    assert normalized["cpus"] is None
    assert normalized["memory_mb"] is None
    assert normalized["shm_size_mb"] is None


def test_backend_name_unwraps_harbor_environment_type_enum(tmp_path):
    """Built-in Harbor backends return EnvironmentType(str, Enum) from type() and declare
    capabilities.mounted=False; receipts must record 'modal' and route verifier uploads remotely."""
    from harbor.environments.base import EnvironmentCapabilities
    from harbor.models.environment_type import EnvironmentType

    class EnumTypedBackend(_FakeRemoteBase):
        @staticmethod
        def type():
            return EnvironmentType.MODAL

        @property
        def capabilities(self):
            return EnvironmentCapabilities(gpus=True, disable_internet=True, mounted=False)

    class ComposedEnumBackend(TaskEnvironmentMixin, EnumTypedBackend):
        USES_EXTERNAL_TASK_SOURCES = False

        async def _check_runtime(self, report_dir):
            return None

    env_dir = tmp_path / "task/tests"
    env_dir.mkdir(parents=True)
    trial_dir = tmp_path / "trial"
    env = ComposedEnumBackend(
        environment_dir=env_dir,
        trial_paths=TrialPaths(trial_dir),
        task_env_config=EnvironmentConfig(),
        network_policy=NetworkPolicy(network_mode=NetworkMode.NO_NETWORK),
    )
    assert env._backend_name() == "modal"
    assert env._uses_host_artifact_mounts() is False

    asyncio.run(env.start())
    receipt = read_runtime_receipt(trial_dir, "test")
    assert receipt is not None
    assert receipt["backend"] == "modal"

    staged = trial_dir / ".verifier-artifacts-123/0/output"
    staged.mkdir(parents=True)
    (staged / "model.bin").write_text("ok")
    asyncio.run(env.upload_dir(staged, "/app/output"))
    assert env.uploaded_dirs == [(staged, "/app/output")]
    recorded = json.loads((trial_dir / "verifier/artifact-inputs.json").read_text())
    assert recorded["/app/output"] == "modal:/app/output"

    # Explicit HOST_ARTIFACT_MOUNTS=False on a backend base behind TaskEnvironmentMixin also wins.
    class ExplicitRemoteBackend(_FakeRemoteBase):
        HOST_ARTIFACT_MOUNTS = False

    class ComposedExplicitRemote(TaskEnvironmentMixin, ExplicitRemoteBackend):
        USES_EXTERNAL_TASK_SOURCES = False

    explicit = ComposedExplicitRemote(
        environment_dir=env_dir,
        trial_paths=TrialPaths(tmp_path / "trial-explicit"),
        task_env_config=EnvironmentConfig(),
        network_policy=NetworkPolicy(network_mode=NetworkMode.NO_NETWORK),
    )
    assert explicit._uses_host_artifact_mounts() is False
