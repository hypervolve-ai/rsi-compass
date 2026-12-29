"""Harbor task-environment lifecycle mixin, runtime receipts, and Docker adapter."""

import asyncio
from dataclasses import dataclass, field
from enum import Enum
from functools import lru_cache
import importlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import tempfile

import yaml
from harbor.environments.base import BaseEnvironment
from harbor.environments.docker.docker import DockerEnvironment, DockerOptions
from harbor.models.task.config import NetworkMode
from harbor.utils.env import resolve_env_vars
from pydantic import BaseModel

from infra.env_config import cleanup_credentials
from infra.task_sources import snapshot_paths, snapshot_sources, verify_sources

RUNTIME_RECEIPT_NAME = "runtime-environment.json"
LEGACY_CONTAINER_RECEIPT_NAME = "container.json"
RUNTIME_RECEIPT_SCHEMA = "rsi-compass.runtime-environment.v1"
COMPOSED_ENVIRONMENT_IMPORT_PATH = "infra.task_environment:ComposedTaskEnvironment"
COMPOSED_ENVIRONMENT_KWARGS = ("task_mixin", "backend_base")
_COMPOSE_VAR_RE = re.compile(r"\$\{([A-Z0-9_]+)(?::\?[^}]+)?\}")


@dataclass(frozen=True)
class RuntimeMount:
    """One resolved host-to-container directory mount for a task phase."""

    source: str
    target: str
    read_only: bool = True

    def to_receipt_entry(self) -> dict[str, object]:
        return {"source": self.source, "target": self.target, "read_only": self.read_only}


@dataclass(frozen=True)
class GpuSpec:
    """Backend-agnostic GPU allocation requirement for a task phase."""

    count: int | None = None
    device_ids: tuple[str, ...] = ()
    driver: str = "nvidia"

    def to_docker_device_request(self) -> dict[str, object]:
        request: dict[str, object] = {"driver": self.driver, "capabilities": ["gpu"]}
        if self.device_ids:
            request["device_ids"] = list(self.device_ids)
        elif self.count is not None:
            request["count"] = self.count
        return request


@dataclass(frozen=True)
class PhaseRuntimeSpec:
    """Backend-agnostic runtime specification for one task phase (`research` or `test`)."""

    phase: str
    source_vars: dict[str, str] = field(default_factory=dict)
    mounts: tuple[RuntimeMount, ...] = ()
    env: dict[str, str] = field(default_factory=dict)
    gpu: GpuSpec | None = None
    network_mode: NetworkMode | None = None
    force_no_network: bool = False
    build_args: dict[str, str] = field(default_factory=dict)


def resolve_phase_mounts(
    environment_dir: Path, source_vars: dict[str, str], *, strict: bool = False
) -> tuple[RuntimeMount, ...]:
    """Resolve declared phase mounts from `docker-compose.yaml` using prepared source variables."""
    if not source_vars and not strict:
        return ()
    compose_path = Path(environment_dir) / "docker-compose.yaml"
    if not compose_path.is_file():
        return ()
    data = yaml.safe_load(compose_path.read_text()) or {}
    volumes = data.get("services", {}).get("main", {}).get("volumes") or ()
    values = {"CONTEXT_DIR": str(Path(environment_dir).resolve()), **source_vars}
    resolved = []
    for entry in volumes:
        if isinstance(entry, dict):
            raw_source = entry.get("source")
            target = entry.get("target")
            read_only = bool(entry.get("read_only", False))
        elif isinstance(entry, str):
            parts = entry.split(":")
            if len(parts) < 2:
                continue
            raw_source, target = parts[0], parts[1]
            read_only = len(parts) >= 3 and "ro" in parts[2].split(",")
        else:
            continue
        if not isinstance(raw_source, str) or not isinstance(target, str):
            continue
        missing = None

        def _replace(match):
            nonlocal missing
            key = match.group(1)
            if key not in values:
                missing = key
                return match.group(0)
            return str(values[key])

        source = _COMPOSE_VAR_RE.sub(_replace, raw_source)
        if missing is not None:
            if strict:
                raise KeyError(missing)
            continue
        resolved.append(RuntimeMount(source=source, target=target, read_only=read_only))
    return tuple(resolved)


def render_compose_overlay(spec: PhaseRuntimeSpec) -> dict[str, object]:
    """Translate a backend-agnostic `PhaseRuntimeSpec` into a Docker Compose overlay."""
    main: dict[str, object] = {}
    if spec.force_no_network or spec.network_mode == NetworkMode.NO_NETWORK:
        main["network_mode"] = "none"
    if spec.gpu is not None:
        main["deploy"] = {
            "resources": {
                "reservations": {
                    "devices": [spec.gpu.to_docker_device_request()],
                }
            }
        }
    if spec.env:
        main["environment"] = dict(spec.env)
    if spec.build_args:
        main["build"] = {"args": dict(spec.build_args)}
    return {"services": {"main": main}}


def _positive_number(value, *, int_only=False):
    if int_only:
        return type(value) is int and value > 0
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0
    )


def _normalize_mount(entry):
    if not isinstance(entry, dict):
        return None
    source = entry.get("source") if "source" in entry else entry.get("Source")
    target = entry.get("target") if "target" in entry else entry.get("Destination")
    if not isinstance(source, str) or not isinstance(target, str):
        return None
    if "read_only" in entry:
        read_only = bool(entry["read_only"])
    elif "RW" in entry:
        read_only = not bool(entry["RW"])
    else:
        read_only = None
    normalized = {"source": source, "target": target}
    if read_only is not None:
        normalized["read_only"] = read_only
    return normalized


def build_runtime_receipt(
    *,
    backend,
    phase,
    mounts=(),
    network_mode=None,
    image_id=None,
    cpus=None,
    memory_mb=None,
    shm_size_mb=None,
    device_requests=None,
    metadata=None,
):
    """Build a backend-agnostic runtime receipt without serializing secrets."""
    normalized_mounts = [
        item for raw in (mounts or ()) if (item := _normalize_mount(raw)) is not None
    ]
    receipt = {
        "schema_version": RUNTIME_RECEIPT_SCHEMA,
        "backend": str(backend),
        "phase": str(phase),
        "image_id": image_id,
        "network_mode": network_mode,
        "cpus": float(cpus) if _positive_number(cpus) else None,
        "memory_mb": float(memory_mb) if _positive_number(memory_mb) else None,
        "shm_size_mb": float(shm_size_mb) if _positive_number(shm_size_mb) else None,
        "device_requests": device_requests,
        "mounts": normalized_mounts,
    }
    if metadata:
        receipt["metadata"] = dict(metadata)
    return receipt


def normalize_docker_inspect(info, *, phase):
    """Convert a `docker inspect` entry into the normalized runtime receipt schema."""
    host = info["HostConfig"]
    return build_runtime_receipt(
        backend="docker",
        phase=phase,
        image_id=info.get("Image"),
        network_mode=host.get("NetworkMode"),
        cpus=host["NanoCpus"] / 10**9
        if _positive_number(host.get("NanoCpus"), int_only=True)
        else None,
        memory_mb=(
            host["Memory"] / 1024**2
            if _positive_number(host.get("Memory"), int_only=True)
            else None
        ),
        shm_size_mb=(
            host["ShmSize"] / 1024**2
            if _positive_number(host.get("ShmSize"), int_only=True)
            else None
        ),
        device_requests=host.get("DeviceRequests"),
        mounts=info.get("Mounts") or (),
    )


def normalize_runtime_receipt(record, *, phase=None):
    """Normalize either `runtime-environment.json` or legacy Docker `container.json`."""
    if not isinstance(record, dict):
        raise ValueError("Runtime receipt must be a JSON object")
    if "schema_version" in record:
        return build_runtime_receipt(
            backend=record.get("backend") or "custom",
            phase=record.get("phase") or phase or "",
            image_id=record.get("image_id"),
            network_mode=record.get("network_mode"),
            cpus=record.get("cpus"),
            memory_mb=record.get("memory_mb"),
            shm_size_mb=record.get("shm_size_mb"),
            device_requests=record.get("device_requests"),
            mounts=record.get("mounts") or (),
            metadata=record.get("metadata"),
        )
    cpus = (
        record["nano_cpus"] / 10**9
        if _positive_number(record.get("nano_cpus"), int_only=True)
        else record.get("cpus")
    )
    memory_mb = (
        record["memory"] / 1024**2
        if _positive_number(record.get("memory"), int_only=True)
        else record.get("memory_mb")
    )
    shm_size_mb = (
        record["shm_size"] / 1024**2
        if _positive_number(record.get("shm_size"), int_only=True)
        else record.get("shm_size_mb")
    )
    return build_runtime_receipt(
        backend=record.get("backend") or "docker",
        phase=record.get("phase") or phase or "",
        image_id=record.get("image_id"),
        network_mode=record.get("network_mode"),
        cpus=cpus,
        memory_mb=memory_mb,
        shm_size_mb=shm_size_mb,
        device_requests=record.get("device_requests"),
        mounts=record.get("mounts") or (),
        metadata=record.get("metadata"),
    )


def runtime_receipt_path(trial, phase):
    """Return the preferred runtime receipt path for a trial phase, or None."""
    directory = Path(trial) / "environment" / phase
    for name in (RUNTIME_RECEIPT_NAME, LEGACY_CONTAINER_RECEIPT_NAME):
        candidate = directory / name
        if candidate.is_file():
            return candidate
    return None


def read_runtime_receipt_dir(report_dir, *, phase=None):
    """Read and normalize a phase receipt directly from an `environment/<phase>` directory."""
    directory = Path(report_dir)
    for name in (RUNTIME_RECEIPT_NAME, LEGACY_CONTAINER_RECEIPT_NAME):
        candidate = directory / name
        if candidate.is_file():
            return normalize_runtime_receipt(
                json.loads(candidate.read_text()), phase=phase or directory.name
            )
    return None


def read_runtime_receipt(trial, phase):
    """Read and normalize a trial phase receipt (`runtime-environment.json` or `container.json`)."""
    return read_runtime_receipt_dir(Path(trial) / "environment" / phase, phase=phase)


def has_phase_receipt(trial, phase):
    """Return True if either a normalized or legacy receipt exists for `phase`."""
    return runtime_receipt_path(trial, phase) is not None


class TaskEnvironmentMixin:
    """Backend-agnostic Harbor task lifecycle: sources, collection, artifact handoff, and cleanup.

    Combine this mixin ahead of any Harbor `BaseEnvironment` implementation (for example,
    `DockerEnvironment` or a remote sandbox backend) to enforce repository phase isolation,
    research cleanup receipts, sanitized artifact handoff, source verification, and normalized
    runtime receipts without depending on Docker CLI or Compose.
    """

    BACKEND_NAME = "custom"
    COLLECT_COMMAND = "python3 /opt/finish_research.py"
    PRUNE_COLLECTED_STORAGE = False
    HOST_ARTIFACT_MOUNTS = None
    USES_EXTERNAL_TASK_SOURCES = True
    FORCE_NO_NETWORK = False
    ARTIFACT_MOUNT_TARGETS: tuple[tuple[str, str], ...] = (
        ("work", "/app/work"),
        ("output", "/app/output"),
    )

    def __init__(self, *args, **kwargs):
        self._artifact_inputs = {}
        self._remote_artifact_targets = set()
        self._uploaded = set()
        self._task_sources = {}
        self._phase_source_vars = {}
        self._phase_spec = None
        if kwargs.get("persistent_env"):
            kwargs["persistent_env"] = resolve_env_vars(kwargs["persistent_env"])
        super().__init__(*args, **kwargs)
        # Harbor resolves tests/ independently of the chosen network policy.
        if self.environment_dir.name not in ("environment", "tests"):
            raise ValueError("Expected a Harbor environment/ or tests/ definition")
        self.phase = "test" if self.environment_dir.name == "tests" else "research"

    def _uses_host_artifact_mounts(self):
        """Return whether this backend mounts host artifact storage into the environment.

        Honors explicit `HOST_ARTIFACT_MOUNTS` overrides anywhere in the MRO (including backend
        bases behind `TaskEnvironmentMixin`), otherwise follows Harbor `capabilities.mounted`.
        """
        if (
            "HOST_ARTIFACT_MOUNTS" in self.__dict__
            and self.__dict__["HOST_ARTIFACT_MOUNTS"] is not None
        ):
            return bool(self.__dict__["HOST_ARTIFACT_MOUNTS"])
        for cls in type(self).__mro__:
            if (
                "HOST_ARTIFACT_MOUNTS" in cls.__dict__
                and cls.__dict__["HOST_ARTIFACT_MOUNTS"] is not None
            ):
                return bool(cls.__dict__["HOST_ARTIFACT_MOUNTS"])
        capabilities = getattr(self, "capabilities", None)
        if capabilities is not None and hasattr(capabilities, "mounted"):
            return bool(capabilities.mounted)
        return True

    def _prepare_trial_storage(self):
        """Create per-phase host artifact storage or register remote verifier handoff targets."""
        targets = tuple(self.ARTIFACT_MOUNT_TARGETS)
        if not self._uses_host_artifact_mounts():
            if self.phase == "test":
                self._remote_artifact_targets = {
                    container_target for _, container_target in targets
                }
            return {}
        storage = self.trial_paths.trial_dir.absolute() / (
            "verifier-inputs" if self.phase == "test" else "live-storage"
        )
        paths = {}
        for name, container_target in targets:
            source = storage / name
            if source.is_symlink():
                raise ValueError(f"Artifact storage cannot be a symlink: {source}")
            source.mkdir(parents=True, exist_ok=True)
            resolved = source.resolve()
            paths[name] = resolved
            if self.phase == "test":
                self._artifact_inputs[container_target] = resolved
        return paths

    def _prepare_task_sources(self):
        """Snapshot declared external task sources and prepare phase artifact storage."""
        task = self.environment_dir.parent
        sources = (
            snapshot_sources(task, self.trial_paths.trial_dir / "task-sources")
            if self.USES_EXTERNAL_TASK_SOURCES
            else {}
        )
        storage = self._prepare_trial_storage()
        self._task_sources = {"sources": sources, "storage": storage}
        return self._task_sources

    def _prepare_base_sources(self):
        """Convert prepared snapshots and artifact storage into phase source variables."""
        prepared = self._prepare_task_sources()
        values = {
            "HB_TASK_SOURCE_" + name.upper(): str(path)
            for name, path in prepared["sources"].items()
        }
        for name, resolved in prepared["storage"].items():
            values["HB_TASK_" + name.upper() + "_DIR"] = str(resolved)
        return values

    def _prepare_task_phase_sources(self, sources):
        """Task-specific hook to verify and append phase source paths."""
        return sources

    def _prepare_phase_sources(self):
        """Prepare base and task-specific source paths for the current phase."""
        sources = dict(self._prepare_base_sources())
        sources = dict(self._prepare_task_phase_sources(sources))
        self._phase_source_vars = sources
        return sources

    def _phase_env(self):
        """Return backend-agnostic container environment variables for the current phase."""
        return {}

    def _phase_gpu(self):
        """Return the backend-agnostic `GpuSpec` for the current phase, or None."""
        return None

    def _phase_network_mode(self):
        """Validate and return the phase network mode."""
        policy = getattr(self, "network_policy", None)
        return policy.network_mode if policy is not None else None

    def _phase_build_args(self):
        """Return image build arguments declared for the current phase."""
        return {}

    def _build_phase_spec(self, *, source_vars=None):
        """Build a backend-agnostic `PhaseRuntimeSpec` for the current phase."""
        resolved_vars = dict(
            source_vars if source_vars is not None else getattr(self, "_phase_source_vars", {})
        )
        network_mode = self._phase_network_mode()
        environment_dir = getattr(self, "environment_dir", None)
        mounts = (
            resolve_phase_mounts(environment_dir, resolved_vars)
            if environment_dir is not None
            else ()
        )
        return PhaseRuntimeSpec(
            phase=getattr(self, "phase", ""),
            source_vars=resolved_vars,
            mounts=mounts,
            env=dict(self._phase_env()),
            gpu=self._phase_gpu(),
            network_mode=network_mode,
            force_no_network=bool(self.FORCE_NO_NETWORK),
            build_args=dict(self._phase_build_args()),
        )

    def _prepare_phase_runtime(self):
        """Prepare phase sources and materialize the `PhaseRuntimeSpec`."""
        source_vars = self._prepare_phase_sources()
        spec = self._build_phase_spec(source_vars=source_vars)
        self._phase_spec = spec
        return spec

    async def _before_start(self):
        await asyncio.to_thread(self._prepare_phase_runtime)

    def _declared_runtime_mounts(self):
        """Return normalized mount dicts recorded by non-Docker backends."""
        spec = getattr(self, "_phase_spec", None)
        if spec is None:
            return []
        return [mount.to_receipt_entry() for mount in spec.mounts]

    def _backend_name(self):
        # Built-in Harbor environments return EnvironmentType(str, Enum) from type();
        # unwrap Enum.value so receipts store "modal" rather than "EnvironmentType.MODAL".
        if self.BACKEND_NAME and self.BACKEND_NAME != "custom":
            name = self.BACKEND_NAME
            return str(name.value if isinstance(name, Enum) else name)
        backend_type = getattr(self, "type", None)
        if callable(backend_type):
            value = backend_type()
            if value:
                return str(value.value if isinstance(value, Enum) else value)
        return str(self.BACKEND_NAME or "custom")

    def _write_runtime_receipt(self, report_dir, **kwargs):
        receipt = build_runtime_receipt(
            backend=kwargs.pop("backend", self._backend_name()),
            phase=self.phase,
            **kwargs,
        )
        (report_dir / RUNTIME_RECEIPT_NAME).write_text(json.dumps(receipt, indent=2) + "\n")
        return receipt

    def _runtime_receipt_overrides(self):
        """Optional backend-specific fields merged into `runtime-environment.json`."""
        parent = getattr(super(), "_runtime_receipt_overrides", None)
        return parent() if callable(parent) else {}

    async def _record_runtime_receipt(self, report_dir):
        policy = getattr(self, "network_policy", None)
        spec = getattr(self, "_phase_spec", None)
        if spec is not None and spec.force_no_network:
            network_mode = "none"
        else:
            network_mode = policy.network_mode.value if policy is not None else None
        device_requests = (
            [spec.gpu.to_docker_device_request()]
            if spec is not None and spec.gpu is not None
            else None
        )
        env_config = getattr(self, "task_env_config", None)
        receipt_kwargs = {
            "mounts": self._declared_runtime_mounts(),
            "network_mode": network_mode,
            "cpus": getattr(env_config, "cpus", None),
            "memory_mb": getattr(env_config, "memory_mb", None),
            "device_requests": device_requests,
        }
        overrides = self._runtime_receipt_overrides()
        if isinstance(overrides, dict):
            receipt_kwargs.update({k: v for k, v in overrides.items() if v is not None})
        receipt = self._write_runtime_receipt(report_dir, **receipt_kwargs)
        if (
            policy is not None
            and policy.network_mode == NetworkMode.NO_NETWORK
            and receipt.get("network_mode") not in ("none", NetworkMode.NO_NETWORK.value)
        ):
            raise RuntimeError("Container network isolation was not enforced")
        return receipt

    async def _check_runtime(self, report_dir):
        raise NotImplementedError

    async def start(self, force_build=False):
        self._require_research_collection()
        await self._before_start()
        await super().start(force_build=force_build)
        # Harbor clears /logs/verifier after start(), before artifact upload.
        report_dir = self.trial_paths.trial_dir / "environment" / self.phase
        report_dir.mkdir(parents=True, exist_ok=True)
        await self._record_runtime_receipt(report_dir)
        await self._check_runtime(report_dir)

    def _require_research_collection(self):
        # Fixed-checkpoint regrades have no research environment to collect.
        if self.phase != "test" or not has_phase_receipt(self.trial_paths.trial_dir, "research"):
            return
        receipt = self.trial_paths.trial_dir / "environment/research/collection.json"
        if not receipt.is_file() or json.loads(receipt.read_text()).get("completed") is not True:
            raise RuntimeError("Research cleanup did not complete; refusing to start verifier")

    async def _collect_research(self):
        receipt = self.trial_paths.trial_dir / "environment/research/collection.json"
        receipt.parent.mkdir(parents=True, exist_ok=True)
        report = {"completed": False}
        try:
            result = await super().exec(command=self.COLLECT_COMMAND, timeout_sec=200, user="root")
            report.update(completed=result.return_code == 0, return_code=result.return_code)
            return result
        finally:
            # Host-owned evidence: Harbor treats collect-hook failures as warnings.
            receipt.write_text(json.dumps(report, indent=2) + "\n")

    async def exec(self, command, **kwargs):
        try:
            return await super().exec(command, **kwargs)
        except asyncio.CancelledError:
            if self.phase == "research":
                # Cancelling exec does not always stop remote or container background processes.
                # Stop writers before Harbor downloads logs and collects artifacts.
                await asyncio.shield(self._collect_research())
            raise

    async def service_exec(self, command, *, service="main", **kwargs):
        if self.phase == "research" and service == "main" and command == self.COLLECT_COMMAND:
            return await self._collect_research()
        parent = getattr(super(), "service_exec", None)
        if parent is not None:
            return await parent(command, service=service, **kwargs)
        return await self.exec(command, **kwargs)

    def _validate_sanitized_artifact_source(self, source, target_name):
        relative = source.absolute().relative_to(self.trial_paths.trial_dir.absolute())
        # Only accept Harbor 0.26 ArtifactHandler's sanitized staging layout.
        if (
            len(relative.parts) != 3
            or not relative.parts[0].startswith(".verifier-artifacts-")
            or not relative.parts[1].isdigit()
            or relative.parts[2] != target_name
            or source.resolve() != source.absolute()
            or not source.is_dir()
        ):
            raise ValueError("Verifier inputs must come from Harbor sanitized artifact staging")
        for path in source.rglob("*"):
            if path.is_symlink():
                if Path(path.readlink()).is_absolute() or not path.resolve().is_relative_to(
                    source.resolve()
                ):
                    raise ValueError(f"Unsafe artifact link: {path}")
            elif not (path.is_file() or path.is_dir()):
                raise ValueError(f"Unsupported artifact: {path}")

    def _record_artifact_inputs(self):
        report = self.trial_paths.verifier_dir / "artifact-inputs.json"
        report.parent.mkdir(parents=True, exist_ok=True)
        mapping = {}
        for path in sorted(self._uploaded):
            if path in self._artifact_inputs:
                mapping[path] = str(self._artifact_inputs[path])
            else:
                mapping[path] = f"{self._backend_name()}:{path}"
        report.write_text(json.dumps(mapping, indent=2) + "\n")

    async def empty_dirs(self, dirs, *, chmod=True):
        others = []
        remote_targets = getattr(self, "_remote_artifact_targets", ())
        for target in dirs:
            key = str(target)
            if key in self._artifact_inputs:
                # Harbor calls this immediately before uploading its sanitized copy.
                if key in self._uploaded:
                    raise ValueError(f"Verifier input is already fixed: {key}")
                destination = self._artifact_inputs[key]
                if any(destination.iterdir()):
                    raise ValueError(f"Verifier input must start empty: {destination}")
                continue
            if key in remote_targets and key in self._uploaded:
                raise ValueError(f"Verifier input is already fixed: {key}")
            others.append(target)
        if others:
            return await super().empty_dirs(others, chmod=chmod)

    async def upload_dir(self, source_dir, target_dir):
        key = str(target_dir)
        remote_targets = getattr(self, "_remote_artifact_targets", ())
        if key not in self._artifact_inputs and key not in remote_targets:
            return await super().upload_dir(source_dir, target_dir)
        if key in self._uploaded:
            raise ValueError(f"Verifier input is already fixed: {key}")
        source = Path(source_dir)
        self._validate_sanitized_artifact_source(source, Path(key).name)
        if key in self._artifact_inputs:
            destination = self._artifact_inputs[key]
            if any(destination.iterdir()):
                raise ValueError(f"Verifier input must start empty: {destination}")
            # Rename the sanitized copy, never hardlink original/live artifacts. The
            # bind's directory inode stays in place. No extra full model copy to Docker.
            for child in source.iterdir():
                child.rename(destination / child.name)
        else:
            await super().upload_dir(source_dir, target_dir)
        self._uploaded.add(key)
        self._record_artifact_inputs()

    @staticmethod
    def _dir_has_entries(path):
        if not path.is_dir() or path.is_symlink():
            return False
        try:
            with os.scandir(path) as it:
                return any(True for _ in it)
        except OSError:
            return False

    def _collected_research_subdirs(self):
        trial = self.trial_paths.trial_dir
        receipt_path = trial / "environment/research/collection.json"
        manifest_path = trial / "artifacts/manifest.json"
        live_root = trial / "live-storage"
        if not (
            receipt_path.is_file()
            and manifest_path.is_file()
            and live_root.is_dir()
            and not live_root.is_symlink()
        ):
            return []
        try:
            receipt = json.loads(receipt_path.read_text())
            manifest = json.loads(manifest_path.read_text())
        except (OSError, ValueError):
            return []
        if not isinstance(receipt, dict) or receipt.get("completed") is not True:
            return []
        if not isinstance(manifest, list):
            return []
        ok_sources = {
            entry.get("source")
            for entry in manifest
            if isinstance(entry, dict) and entry.get("status") == "ok"
        }
        eligible = []
        for name in ("output", "work"):
            live = live_root / name
            collected = trial / "artifacts/app" / name
            if not (live.is_dir() and not live.is_symlink()):
                continue
            if f"/app/{name}" not in ok_sources:
                continue
            if not (collected.is_dir() and not collected.is_symlink()):
                continue
            if (
                name == "output"
                and self._dir_has_entries(live)
                and not self._dir_has_entries(collected)
            ):
                continue
            if (
                name == "work"
                and (live / "harbor-collection.json").is_file()
                and not (collected / "harbor-collection.json").is_file()
            ):
                continue
            eligible.append(name)
        return eligible

    def _removable_verifier_subdirs(self):
        trial = self.trial_paths.trial_dir
        status_path = trial / "verifier/status.json"
        inputs_root = trial / "verifier-inputs"
        if not (
            status_path.is_file()
            and inputs_root.is_dir()
            and not inputs_root.is_symlink()
            and any((trial / "verifier" / name).is_file() for name in ("reward.json", "reward.txt"))
        ):
            return []
        try:
            status = json.loads(status_path.read_text())
        except (OSError, ValueError):
            return []
        if not isinstance(status, dict) or status.get("evaluation_status") not in (
            "completed",
            "invalid_submission",
        ):
            return []
        eligible = []
        for name in ("output", "work"):
            staged = inputs_root / name
            collected = trial / "artifacts/app" / name
            if not (staged.is_dir() and not staged.is_symlink()):
                continue
            if not (collected.is_dir() and not collected.is_symlink()):
                continue
            if (
                name == "output"
                and self._dir_has_entries(staged)
                and not self._dir_has_entries(collected)
            ):
                continue
            eligible.append(name)
        return eligible

    async def _clear_container_storage(self, subdirs):
        """Empty collected /app/{work,output} inside the research container before stopping.

        Running as container root avoids leaving root-owned files in host live-storage/.
        """
        if not subdirs or any(name not in ("work", "output") for name in subdirs):
            return None
        script = (
            "import shutil, sys\n"
            "from pathlib import Path\n"
            "for name in sys.argv[1:]:\n"
            "    if name not in ('work', 'output'):\n"
            "        raise ValueError(name)\n"
            "    root = Path('/app') / name\n"
            "    if root.is_dir() and not root.is_symlink():\n"
            "        for child in list(root.iterdir()):\n"
            "            if child.is_symlink() or not child.is_dir():\n"
            "                child.unlink(missing_ok=True)\n"
            "            else:\n"
            "                shutil.rmtree(child)\n"
        )
        command = " ".join(
            ["python3", "-c", shlex.quote(script), *(shlex.quote(name) for name in subdirs)]
        )
        try:
            result = await super().exec(command=command, timeout_sec=120, user="root")
        except Exception as exc:
            return f"in-container cleanup failed: {type(exc).__name__}: {exc}"
        if result.return_code != 0:
            return f"in-container cleanup exited with code {result.return_code}"
        return None

    def _prune_host_storage(self, storage_name, subdirs, pre_error=None):
        trial = self.trial_paths.trial_dir
        storage_root = trial / storage_name
        pruned = []
        errors = []
        if storage_root.is_dir() and not storage_root.is_symlink():
            root_resolved = storage_root.resolve()
            for name in subdirs:
                target = storage_root / name
                if target.is_symlink() or not target.exists():
                    continue
                if not target.resolve().is_relative_to(root_resolved):
                    errors.append(f"refused path outside {storage_name}: {target}")
                    continue
                try:
                    shutil.rmtree(target)
                    pruned.append(name)
                except OSError as exc:
                    detail = f"{storage_name}/{name}: {exc}"
                    if pre_error:
                        detail += f" ({pre_error})"
                    errors.append(detail)
            if not self._dir_has_entries(storage_root):
                try:
                    storage_root.rmdir()
                except OSError as exc:
                    errors.append(f"{storage_name}: {exc}")
        report_dir = trial / "environment" / self.phase
        report_dir.mkdir(parents=True, exist_ok=True)
        (report_dir / "storage-cleanup.json").write_text(
            json.dumps(
                {
                    "phase": self.phase,
                    "storage": storage_name,
                    "pruned_subdirs": pruned,
                    "storage_removed": not storage_root.exists(),
                    "errors": errors,
                },
                indent=2,
            )
            + "\n"
        )

    def _cleanup_backend(self):
        """Optional backend-specific cleanup invoked in `stop()`'s finally block."""

    async def stop(self, delete=True):
        research_subdirs = []
        pre_error = None
        if delete and self.PRUNE_COLLECTED_STORAGE and self.phase == "research":
            research_subdirs = await asyncio.to_thread(self._collected_research_subdirs)
            if research_subdirs:
                pre_error = await self._clear_container_storage(research_subdirs)
        try:
            await super().stop(delete=delete)
            frozen = self.trial_paths.trial_dir / "task-sources"
            if frozen.exists():
                await asyncio.to_thread(
                    verify_sources,
                    self.environment_dir.parent,
                    snapshot_paths(self.environment_dir.parent, frozen),
                    use_cache=True,
                )
            if delete and self.PRUNE_COLLECTED_STORAGE:
                if self.phase == "research" and research_subdirs:
                    await asyncio.to_thread(
                        self._prune_host_storage, "live-storage", research_subdirs, pre_error
                    )
                elif self.phase == "test":
                    verifier_subdirs = await asyncio.to_thread(self._removable_verifier_subdirs)
                    if verifier_subdirs:
                        await asyncio.to_thread(
                            self._prune_host_storage, "verifier-inputs", verifier_subdirs
                        )
        finally:
            cleanup_credentials(self)
            self._cleanup_backend()


class TaskDockerEnvironment(TaskEnvironmentMixin, DockerEnvironment):
    """Harbor Docker Compose implementation of the shared task lifecycle."""

    BACKEND_NAME = "docker"
    HOST_ARTIFACT_MOUNTS = True
    options_model = DockerOptions

    def __init__(self, *args, **kwargs):
        self._overlay_temp = None
        self._overlay_path = None
        self._compose_sources = {}
        super().__init__(*args, **kwargs)
        for path in self._user_compose_paths():
            services = (yaml.safe_load(path.read_text()) or {}).get("services", {})
            if set(services) - {"main"}:
                raise ValueError("This adapter supports only a single main service")
            if any(
                k in services.get("main", {})
                for k in ("networks", "network_mode", "ports", "privileged", "cap_add")
            ):
                raise ValueError("Task-authored network or privilege overrides are unsupported")

    @staticmethod
    def _requires_egress_control(**kwargs):
        return False

    @property
    def capabilities(self):
        return super().capabilities.model_copy(update={"disable_internet": True})

    def validate_network_policy_support(self, network_policy=None):
        policy = network_policy or self.network_policy
        if policy.network_mode not in (NetworkMode.PUBLIC, NetworkMode.NO_NETWORK):
            raise ValueError("Only public and fully disconnected containers are supported")

    @property
    def _docker_compose_paths(self):
        return super()._docker_compose_paths + ([self._overlay_path] if self._overlay_path else [])

    def _compose_env_vars(self, include_os_env=True):
        values = super()._compose_env_vars(include_os_env=include_os_env)
        # These host-side interpolation variables must come from verified trial
        # paths, never the shell, task env or agent env. Do not modify os.environ.
        values = {key: value for key, value in values.items() if not key.startswith("HB_TASK_")}
        values.update(self._compose_sources)
        return values

    def _prepare_compose_sources(self):
        self._compose_sources = dict(self._prepare_phase_sources())

    def _runtime_overlay(self):
        source_vars = getattr(self, "_compose_sources", None)
        if source_vars is None:
            source_vars = getattr(self, "_phase_source_vars", {})
        spec = self._build_phase_spec(source_vars=source_vars)
        self._phase_spec = spec
        return render_compose_overlay(spec)

    async def _before_start(self):
        await asyncio.to_thread(self._prepare_compose_sources)
        overlay = self._runtime_overlay()
        self._overlay_temp = tempfile.TemporaryDirectory(prefix="task-compose-")
        self._overlay_path = Path(self._overlay_temp.name) / "compose.json"
        self._overlay_path.write_text(json.dumps(overlay))

    async def _record_runtime_receipt(self, report_dir):
        # Record resolved mounts and actual resources without serializing secrets.
        result = await self._run_docker_compose_command(["ps", "-q", "main"])
        process = await asyncio.create_subprocess_exec(
            "docker",
            "inspect",
            result.stdout.strip(),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await process.communicate()
        if process.returncode:
            raise RuntimeError("Cannot inspect the task container: " + stderr.decode())
        info = json.loads(stdout)[0]
        host = info["HostConfig"]
        if (
            self.network_policy.network_mode == NetworkMode.NO_NETWORK
            and host["NetworkMode"] != "none"
        ):
            raise RuntimeError("Container network isolation was not enforced")
        (report_dir / LEGACY_CONTAINER_RECEIPT_NAME).write_text(
            json.dumps(
                {
                    "phase": self.phase,
                    "image_id": info["Image"],
                    "mounts": info["Mounts"],
                    "network_mode": host["NetworkMode"],
                    "memory": host["Memory"],
                    "nano_cpus": host["NanoCpus"],
                    "shm_size": host["ShmSize"],
                    "device_requests": host["DeviceRequests"],
                },
                indent=2,
            )
            + "\n"
        )
        receipt = normalize_docker_inspect(info, phase=self.phase)
        (report_dir / RUNTIME_RECEIPT_NAME).write_text(json.dumps(receipt, indent=2) + "\n")
        return receipt

    def _cleanup_backend(self):
        if getattr(self, "_overlay_temp", None):
            self._overlay_temp.cleanup()
            self._overlay_temp = self._overlay_path = None


def import_environment_symbol(import_path: str, *, label: str = "environment symbol"):
    """Import a validated `module.path:ClassName` reference without executing arbitrary code."""
    if not isinstance(import_path, str):
        raise ValueError(f"{label} must be a 'module.path:ClassName' string")
    module_name, separator, attr_path = import_path.partition(":")
    if (
        not separator
        or ":" in attr_path
        or not module_name
        or not attr_path
        or not all(part.isidentifier() for part in module_name.split("."))
        or not all(part.isidentifier() for part in attr_path.split("."))
    ):
        raise ValueError(f"{label} must be a valid Python 'module.path:ClassName' reference")
    obj = importlib.import_module(module_name)
    for part in attr_path.split("."):
        obj = getattr(obj, part)
    return obj


@lru_cache(maxsize=64)
def _combine_options_models_cached(models: tuple[type[BaseModel], ...]):
    unique: list[type[BaseModel]] = []
    for model in models:
        if model not in unique:
            unique.append(model)
    # Drop any base already covered by a more specific model to keep Pydantic MRO linear.
    minimal = [
        model
        for model in unique
        if not any(other is not model and issubclass(other, model) for other in unique)
    ]
    if not minimal:
        return None
    if len(minimal) == 1:
        return minimal[0]
    name = "Combined" + "".join(model.__name__ for model in minimal)
    return type(name, tuple(minimal), {"__module__": __name__})


def combine_options_models(*models):
    """Merge non-None Pydantic options models while preserving validation rules and MRO."""
    filtered = []
    for model in models:
        if model is None:
            continue
        if not isinstance(model, type) or not issubclass(model, BaseModel):
            raise TypeError(f"Expected a Pydantic BaseModel options class, got {model!r}")
        filtered.append(model)
    if not filtered:
        return None
    return _combine_options_models_cached(tuple(filtered))


@lru_cache(maxsize=64)
def _compose_task_environment_cached(task_mixin: type, backend_base: type[BaseEnvironment]):
    if issubclass(backend_base, task_mixin):
        return backend_base
    bases = (
        (task_mixin, backend_base)
        if issubclass(backend_base, TaskEnvironmentMixin)
        else (task_mixin, TaskEnvironmentMixin, backend_base)
    )
    options_model = combine_options_models(
        getattr(task_mixin, "task_options_model", None),
        getattr(backend_base, "options_model", None),
    )
    name = f"{task_mixin.__name__}__{backend_base.__name__}"
    namespace = {
        "__module__": __name__,
        "options_model": options_model,
        "TASK_MIXIN": task_mixin,
        "BACKEND_BASE": backend_base,
    }
    if "BACKEND_NAME" in backend_base.__dict__:
        namespace["BACKEND_NAME"] = backend_base.BACKEND_NAME
    return type(name, bases, namespace)


def compose_task_environment(task_mixin, backend_base):
    """Compose a backend-agnostic `*TaskMixin` with any Harbor `BaseEnvironment` backend."""
    mixin_cls = (
        import_environment_symbol(task_mixin, label="task_mixin")
        if isinstance(task_mixin, str)
        else task_mixin
    )
    backend_cls = (
        import_environment_symbol(backend_base, label="backend_base")
        if isinstance(backend_base, str)
        else backend_base
    )
    if not isinstance(mixin_cls, type):
        raise TypeError(f"task_mixin must be a class or import path, got {task_mixin!r}")
    if not isinstance(backend_cls, type) or not issubclass(backend_cls, BaseEnvironment):
        raise TypeError(
            f"backend_base must be a Harbor BaseEnvironment subclass, got {backend_base!r}"
        )
    if backend_cls is ComposedTaskEnvironment:
        raise ValueError("backend_base cannot be ComposedTaskEnvironment")
    return _compose_task_environment_cached(mixin_cls, backend_cls)


class ComposedTaskEnvironment(BaseEnvironment):
    """Harbor `import_path` entry point composing a task mixin with a pluggable backend base.

    Harbor's `EnvironmentFactory` accepts a single concrete `BaseEnvironment` `import_path`.
    Passing `task_mixin` and `backend_base` in `environment.kwargs` lets any task launcher reuse
    its backend-agnostic `*TaskMixin` with an arbitrary `BaseEnvironment` backend without
    maintaining an M x N matrix of static wrapper classes.
    """

    @staticmethod
    def _extract_composition(kwargs):
        if not isinstance(kwargs, dict):
            raise ValueError(
                "ComposedTaskEnvironment requires 'task_mixin' and 'backend_base' kwargs"
            )
        task_mixin = kwargs.get("task_mixin")
        backend_base = kwargs.get("backend_base")
        if not task_mixin or not backend_base:
            raise ValueError(
                "ComposedTaskEnvironment requires both 'task_mixin' and 'backend_base' kwargs"
            )
        composed = compose_task_environment(task_mixin, backend_base)
        remaining = {
            key: value for key, value in kwargs.items() if key not in COMPOSED_ENVIRONMENT_KWARGS
        }
        return composed, remaining

    @classmethod
    def parse_options(cls, kwargs=None):
        composed, remaining = cls._extract_composition(kwargs)
        return composed.parse_options(remaining)

    @classmethod
    def preflight(cls, kwargs=None):
        composed, remaining = cls._extract_composition(kwargs)
        composed.preflight(kwargs=remaining)

    @classmethod
    def resource_capabilities(cls):
        return None

    def __new__(cls, *args, task_mixin=None, backend_base=None, **kwargs):
        if not task_mixin or not backend_base:
            raise ValueError(
                "ComposedTaskEnvironment requires both 'task_mixin' and 'backend_base' kwargs"
            )
        composed = compose_task_environment(task_mixin, backend_base)
        return composed(*args, **kwargs)

    @staticmethod
    def type() -> str:
        return "composed"

    def _validate_definition(self):
        raise NotImplementedError("ComposedTaskEnvironment delegates to its composed class")

    async def start(self, force_build: bool):
        raise NotImplementedError("ComposedTaskEnvironment delegates to its composed class")

    async def stop(self, delete: bool):
        raise NotImplementedError("ComposedTaskEnvironment delegates to its composed class")

    async def exec(self, command: str, cwd=None, env=None, timeout_sec=None, user=None):
        raise NotImplementedError("ComposedTaskEnvironment delegates to its composed class")

    async def upload_file(self, source_path, target_path: str):
        raise NotImplementedError("ComposedTaskEnvironment delegates to its composed class")

    async def upload_dir(self, source_dir, target_dir: str):
        raise NotImplementedError("ComposedTaskEnvironment delegates to its composed class")

    async def download_file(self, source_path: str, target_path):
        raise NotImplementedError("ComposedTaskEnvironment delegates to its composed class")

    async def download_dir(self, source_dir: str, target_dir):
        raise NotImplementedError("ComposedTaskEnvironment delegates to its composed class")

    async def is_dir(self, path: str) -> bool:
        raise NotImplementedError("ComposedTaskEnvironment delegates to its composed class")

    async def is_file(self, path: str) -> bool:
        raise NotImplementedError("ComposedTaskEnvironment delegates to its composed class")
