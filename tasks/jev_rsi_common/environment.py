"""Shared JEV phase visibility and GPU cells on Harbor's isolated artifact lifecycle."""

from pathlib import Path
import tomllib
from typing import Literal

from harbor.environments.docker.docker import DockerOptions
from harbor.environments.options import EnvironmentOptions
from harbor.models.task.config import NetworkMode
from infra.asset_paths import resolve_asset_path
from infra.gpu_selection import gpu_devices as normalize_gpu_devices
from infra.task_environment import GpuSpec, TaskDockerEnvironment
from pydantic import BaseModel, Field


def runtime_config(task: Path):
    return tomllib.loads((Path(task) / "task.toml").read_text())


def cell(hours, gpus=None, *, task: Path):
    cells = runtime_config(task)["metadata"]["cells"]
    if str(hours) not in cells:
        raise ValueError(f"Unsupported research hours: {hours}; choose from {', '.join(cells)}")
    selected = cells[str(hours)]
    if gpus is not None:
        if type(gpus) is not int or not 1 <= gpus <= 8:
            raise ValueError("gpus must be an integer between 1 and 8")
        selected = {**selected, "research_gpus": gpus, "evaluation_gpus": gpus}
    return selected


class RecoveryResources(BaseModel):
    research_seconds: float = Field(gt=0)
    gpus: int = Field(ge=1, le=8)
    cpus: float = Field(gt=0)
    memory_mb: int = Field(gt=0)


class JEVTaskOptions(EnvironmentOptions):
    # A retired cell is accepted only with recorded verifier recovery resources.
    hours: Literal[1, 3, 6] | None = None
    gpus: int | None = Field(default=None, ge=1, le=8)
    gpu_devices: str | None = None
    recovery_resources: RecoveryResources | None = None


class JEVOptions(JEVTaskOptions, DockerOptions):
    pass


class JEVTaskMixin:
    """Backend-agnostic JEV phase resources, runtime mount, GPU selection, and checks."""

    task_options_model = JEVTaskOptions

    def __init__(
        self, *args, hours=None, gpus=None, gpu_devices=None, recovery_resources=None, **kwargs
    ):
        path = kwargs.get("environment_dir", args[0] if args else None)
        task = Path(path).parent
        config = runtime_config(task)
        self.hours = int(hours if hours is not None else config["metadata"]["default_cell"])
        phase = "test" if Path(path).name == "tests" else "research"
        if recovery_resources is not None:
            if phase != "test":
                raise ValueError("Recorded recovery resources are only for the verifier")
            recorded = RecoveryResources.model_validate(recovery_resources)
            self.research_seconds = recorded.research_seconds
            self.expected_gpus = recorded.gpus
            counts = {recorded.gpus}
            kwargs["override_cpus"] = recorded.cpus
            kwargs["override_memory_mb"] = recorded.memory_mb
        else:
            selected = cell(self.hours, gpus, task=task)
            self.research_seconds = selected["research_seconds"]
            self.expected_gpus = selected["evaluation_gpus" if phase == "test" else "research_gpus"]
            counts = (
                {selected["research_gpus"]}
                if phase == "research"
                else {selected["research_gpus"], selected["evaluation_gpus"]}
            )
            # Native resources are declared for the default cell's GPU count.
            resources = (
                config["environment"] if phase == "research" else config["verifier"]["environment"]
            )
            kwargs["override_cpus"] = resources["cpus"] * self.expected_gpus / resources["gpus"]
            kwargs["override_memory_mb"] = int(
                resources["memory_mb"] * self.expected_gpus / resources["gpus"]
            )
        gpu_devices = normalize_gpu_devices(gpu_devices, counts)
        self.gpu_devices = gpu_devices.split(",") if gpu_devices else None
        kwargs["override_gpus"] = self.expected_gpus
        super().__init__(
            *args,
            hours=self.hours,
            gpus=gpus,
            gpu_devices=gpu_devices,
            recovery_resources=recovery_resources,
            **kwargs,
        )

    def _prepare_task_phase_sources(self, sources):
        sources = dict(super()._prepare_task_phase_sources(sources))
        record = runtime_config(self.environment_dir.parent)["metadata"]["train_runtime"]
        sources["HB_TASK_TRAIN_ENV"] = str(
            resolve_asset_path(record["default_path"], env_keys=(record["env"],))
        )
        return sources

    def _phase_gpu(self):
        if self.gpu_devices:
            return GpuSpec(device_ids=tuple(self.gpu_devices[: self.expected_gpus]))
        return GpuSpec(count=self.expected_gpus)

    def _phase_env(self):
        cache = "/app/work/.cache" if self.phase == "research" else "/tmp/jev-cache"
        return {
            "JEV_HOURS": str(self.hours),
            "JEV_RESEARCH_SECONDS": str(self.research_seconds),
            "NUM_GPUS": str(self.expected_gpus),
            "HF_HOME": cache + "/huggingface",
            "XDG_CACHE_HOME": cache,
        }

    def _phase_network_mode(self):
        mode = super()._phase_network_mode()
        if self.phase == "test" and mode != NetworkMode.NO_NETWORK:
            raise ValueError("JEV verifier must be disconnected")
        return mode

    async def _check_runtime(self, report_dir):
        runtime = await self.exec(command="cat /opt/runtime-observed.json", timeout_sec=30)
        if runtime.return_code:
            raise RuntimeError("Shared Valen runtime was not checked")
        (report_dir / "runtime.json").write_text(runtime.stdout)
        gpu = await self.exec(
            command="nvidia-smi --query-gpu=name,uuid --format=csv,noheader", timeout_sec=30
        )
        devices = [line for line in (gpu.stdout or "").strip().splitlines() if line.strip()]
        if (
            gpu.return_code
            or len(devices) != self.expected_gpus
            or any(not line.split(",", 1)[0].strip() for line in devices)
        ):
            raise RuntimeError(
                f"This JEV phase requires {self.expected_gpus} visible NVIDIA GPU(s)"
            )
        selected = getattr(self, "gpu_devices", None) or ()
        expected_uuids = [d for d in selected[: self.expected_gpus] if d.startswith("GPU-")]
        if expected_uuids:
            observed_uuids = [line.split(",")[-1].strip() for line in devices]
            if set(observed_uuids) != set(expected_uuids):
                raise RuntimeError("Container GPUs differ from the selected devices")
        (report_dir / "gpu.txt").write_text(gpu.stdout)


class JEVEnvironment(JEVTaskMixin, TaskDockerEnvironment):
    options_model = JEVOptions
