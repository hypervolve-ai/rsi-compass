"""Harbor task-environment lifecycle mixin, runtime receipts, and Docker adapter."""

import asyncio
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import tempfile

import yaml
from harbor.environments.docker.docker import DockerEnvironment, DockerOptions
from harbor.models.task.config import NetworkMode
from harbor.utils.env import resolve_env_vars

from infra.env_config import cleanup_credentials
from infra.task_sources import snapshot_paths, snapshot_sources, verify_sources

RUNTIME_RECEIPT_NAME = "runtime-environment.json"
LEGACY_CONTAINER_RECEIPT_NAME = "container.json"
RUNTIME_RECEIPT_SCHEMA = "rsi-compass.runtime-environment.v1"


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
    HOST_ARTIFACT_MOUNTS = True

    def __init__(self, *args, **kwargs):
        self._artifact_inputs = {}
        self._remote_artifact_targets = set()
        self._uploaded = set()
        self._task_sources = {}
        if kwargs.get("persistent_env"):
            kwargs["persistent_env"] = resolve_env_vars(kwargs["persistent_env"])
        super().__init__(*args, **kwargs)
        # Harbor resolves tests/ independently of the chosen network policy.
        if self.environment_dir.name not in ("environment", "tests"):
            raise ValueError("Expected a Harbor environment/ or tests/ definition")
        self.phase = "test" if self.environment_dir.name == "tests" else "research"

    def _prepare_trial_storage(self):
        """Create per-phase host artifact storage or register remote verifier handoff targets."""
        if not self.HOST_ARTIFACT_MOUNTS:
            if self.phase == "test":
                self._remote_artifact_targets = {"/app/work", "/app/output"}
            return {}
        storage = self.trial_paths.trial_dir / (
            "verifier-inputs" if self.phase == "test" else "live-storage"
        )
        paths = {}
        for name in ("work", "output"):
            source = storage / name
            if source.is_symlink():
                raise ValueError(f"Artifact storage cannot be a symlink: {source}")
            source.mkdir(parents=True, exist_ok=True)
            resolved = source.resolve()
            paths[name] = resolved
            if self.phase == "test":
                self._artifact_inputs["/app/" + name] = resolved
        return paths

    def _prepare_task_sources(self):
        """Snapshot declared external task sources and prepare phase artifact storage."""
        task = self.environment_dir.parent
        sources = snapshot_sources(task, self.trial_paths.trial_dir / "task-sources")
        storage = self._prepare_trial_storage()
        self._task_sources = {"sources": sources, "storage": storage}
        return self._task_sources

    async def _before_start(self):
        await asyncio.to_thread(self._prepare_task_sources)

    def _declared_runtime_mounts(self):
        """Return normalized mount dicts recorded by non-Docker backends."""
        return []

    def _write_runtime_receipt(self, report_dir, **kwargs):
        receipt = build_runtime_receipt(
            backend=kwargs.pop("backend", self.BACKEND_NAME),
            phase=self.phase,
            **kwargs,
        )
        (report_dir / RUNTIME_RECEIPT_NAME).write_text(json.dumps(receipt, indent=2) + "\n")
        return receipt

    async def _record_runtime_receipt(self, report_dir):
        policy = getattr(self, "network_policy", None)
        network_mode = policy.network_mode.value if policy is not None else None
        env_config = getattr(self, "task_env_config", None)
        receipt = self._write_runtime_receipt(
            report_dir,
            mounts=self._declared_runtime_mounts(),
            network_mode=network_mode,
            cpus=getattr(env_config, "cpus", None),
            memory_mb=getattr(env_config, "memory_mb", None),
        )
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
                mapping[path] = f"{self.BACKEND_NAME}:{path}"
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
        prepared = self._prepare_task_sources()
        self._compose_sources = {
            "HB_TASK_SOURCE_" + name.upper(): str(path)
            for name, path in prepared["sources"].items()
        }
        for name, resolved in prepared["storage"].items():
            self._compose_sources["HB_TASK_" + name.upper() + "_DIR"] = str(resolved)

    def _runtime_overlay(self):
        main = {}
        if self.network_policy.network_mode == NetworkMode.NO_NETWORK:
            main["network_mode"] = "none"
        return {"services": {"main": main}}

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
