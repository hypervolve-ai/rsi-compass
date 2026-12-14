"""Harbor Docker adapter: frozen task-tree sources and read-only verifier artifacts."""

import asyncio
import json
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


class TaskDockerEnvironment(DockerEnvironment):
    options_model = DockerOptions
    COLLECT_COMMAND = "python3 /opt/finish_research.py"
    PRUNE_COLLECTED_STORAGE = False

    def __init__(self, *args, **kwargs):
        self._overlay_temp = None
        self._overlay_path = None
        self._artifact_inputs = {}
        self._uploaded = set()
        self._compose_sources = {}
        if kwargs.get("persistent_env"):
            kwargs["persistent_env"] = resolve_env_vars(kwargs["persistent_env"])
        super().__init__(*args, **kwargs)
        # Harbor resolves tests/ independently of the chosen network policy.
        if self.environment_dir.name not in ("environment", "tests"):
            raise ValueError("Expected a Harbor environment/ or tests/ definition")
        self.phase = "test" if self.environment_dir.name == "tests" else "research"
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
        task = self.environment_dir.parent
        paths = snapshot_sources(task, self.trial_paths.trial_dir / "task-sources")
        self._compose_sources = {
            "HB_TASK_SOURCE_" + name.upper(): str(path) for name, path in paths.items()
        }
        storage = self.trial_paths.trial_dir / (
            "verifier-inputs" if self.phase == "test" else "live-storage"
        )
        for name in ("work", "output"):
            source = storage / name
            if source.is_symlink():
                raise ValueError(f"Artifact storage cannot be a symlink: {source}")
            source.mkdir(parents=True, exist_ok=True)
            self._compose_sources["HB_TASK_" + name.upper() + "_DIR"] = str(source.resolve())
            if self.phase == "test":
                self._artifact_inputs["/app/" + name] = source.resolve()

    def _runtime_overlay(self):
        main = {}
        if self.network_policy.network_mode == NetworkMode.NO_NETWORK:
            main["network_mode"] = "none"
        return {"services": {"main": main}}

    async def _check_runtime(self, report_dir):
        raise NotImplementedError

    async def start(self, force_build=False):
        self._require_research_collection()
        await asyncio.to_thread(self._prepare_compose_sources)
        overlay = self._runtime_overlay()
        self._overlay_temp = tempfile.TemporaryDirectory(prefix="task-compose-")
        self._overlay_path = Path(self._overlay_temp.name) / "compose.json"
        self._overlay_path.write_text(json.dumps(overlay))
        await super().start(force_build=force_build)
        # Harbor clears /logs/verifier after start(), before artifact upload.
        report_dir = self.trial_paths.trial_dir / "environment" / self.phase
        report_dir.mkdir(parents=True, exist_ok=True)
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
        (report_dir / "container.json").write_text(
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
        await self._check_runtime(report_dir)

    def _require_research_collection(self):
        research = self.trial_paths.trial_dir / "environment/research"
        # Fixed-checkpoint regrades have no research environment to collect.
        if self.phase != "test" or not (research / "container.json").exists():
            return
        receipt = research / "collection.json"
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
                # Cancelling docker exec does not stop its container processes.
                # Stop writers before Harbor downloads logs and collects artifacts.
                await asyncio.shield(self._collect_research())
            raise

    async def service_exec(self, command, *, service="main", **kwargs):
        if self.phase == "research" and service == "main" and command == self.COLLECT_COMMAND:
            return await self._collect_research()
        return await super().service_exec(command, service=service, **kwargs)

    async def empty_dirs(self, dirs, *, chmod=True):
        others = []
        for target in dirs:
            key = str(target)
            if key not in self._artifact_inputs:
                others.append(target)
                continue
            # Harbor calls this immediately before uploading its sanitized copy.
            if key in self._uploaded:
                raise ValueError(f"Verifier input is already fixed: {key}")
            destination = self._artifact_inputs[key]
            if any(destination.iterdir()):
                raise ValueError(f"Verifier input must start empty: {destination}")
        if others:
            return await super().empty_dirs(others, chmod=chmod)

    async def upload_dir(self, source_dir, target_dir):
        key = str(target_dir)
        if key not in self._artifact_inputs:
            return await super().upload_dir(source_dir, target_dir)
        if key in self._uploaded:
            raise ValueError(f"Verifier input is already fixed: {key}")
        source = Path(source_dir)
        relative = source.absolute().relative_to(self.trial_paths.trial_dir.absolute())
        # Only accept Harbor 0.26 ArtifactHandler's sanitized staging layout.
        if (
            len(relative.parts) != 3
            or not relative.parts[0].startswith(".verifier-artifacts-")
            or not relative.parts[1].isdigit()
            or relative.parts[2] != Path(key).name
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
        destination = self._artifact_inputs[key]
        if any(destination.iterdir()):
            raise ValueError(f"Verifier input must start empty: {destination}")
        # Rename the sanitized copy, never hardlink original/live artifacts. The
        # bind's directory inode stays in place. No extra full model copy to Docker.
        for child in source.iterdir():
            child.rename(destination / child.name)
        self._uploaded.add(key)
        report = self.trial_paths.verifier_dir / "artifact-inputs.json"
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(
            json.dumps(
                {path: str(self._artifact_inputs[path]) for path in sorted(self._uploaded)},
                indent=2,
            )
            + "\n"
        )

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
            if self._overlay_temp:
                self._overlay_temp.cleanup()
                self._overlay_temp = self._overlay_path = None
