"""Shared PTB mounts and runtime checks on the Harbor artifact lifecycle."""

import tomllib

from harbor.environments.docker.docker import DockerOptions
from infra.asset_paths import resolve_asset_path
from infra.task_environment import TaskDockerEnvironment


def shared_inputs(task):
    metadata = tomllib.loads((task / "task.toml").read_text())["metadata"]["shared_inputs"]
    return {name: metadata[name] for name in ("models", "datasets")}


class PTBOptions(DockerOptions):
    gpu_device: str | None = None


class PTBEnvironment(TaskDockerEnvironment):
    options_model = PTBOptions
    PRUNE_COLLECTED_STORAGE = True

    def __init__(self, *args, gpu_device=None, **kwargs):
        self.gpu_device = gpu_device
        super().__init__(*args, gpu_device=gpu_device, **kwargs)

    def _prepare_compose_sources(self):
        super()._prepare_compose_sources()
        # PTB model/data roots retain their existing shared-input validation;
        # frozen task/eval-tools paths must never fall back to published sources.
        for name, record in shared_inputs(self.environment_dir.parent).items():
            variable = "HB_TASK_SOURCE_" + name.upper()
            if variable not in self._compose_sources:
                self._compose_sources[variable] = str(
                    resolve_asset_path(record["default_path"], env_keys=(record["env"],))
                )

    def _runtime_overlay(self):
        overlay = super()._runtime_overlay()
        main = overlay["services"]["main"]
        if self.gpu_device:
            # Keep the same physical GPU in research and the separate verifier.
            main["deploy"] = {
                "resources": {
                    "reservations": {
                        "devices": [
                            {
                                "driver": "nvidia",
                                "device_ids": [self.gpu_device],
                                "capabilities": ["gpu"],
                            }
                        ]
                    }
                }
            }
        if self.phase == "research":
            main["environment"] = {
                "HF_HOME": "/app/work/.cache/huggingface",
                "HF_DATASETS_CACHE": "/app/work/.cache/huggingface/datasets",
            }
        return overlay

    async def _check_runtime(self, report_dir):
        inputs = await self.exec(command="cat /opt/shared-inputs.json", timeout_sec=30)
        if inputs.return_code:
            raise RuntimeError("Shared-input preparation did not complete")
        (report_dir / "shared-inputs.json").write_text(inputs.stdout)
        gpu = await self.exec(
            command="nvidia-smi --query-gpu=name,uuid --format=csv,noheader", timeout_sec=30
        )
        devices = [line for line in (gpu.stdout or "").strip().splitlines() if line.strip()]
        if gpu.return_code or len(devices) != 1 or not devices[0].split(",", 1)[0].strip():
            raise RuntimeError("This PTB task requires exactly one visible NVIDIA GPU")
        if (
            self.gpu_device
            and self.gpu_device.startswith("GPU-")
            and devices[0].split(",")[-1].strip() != self.gpu_device
        ):
            raise RuntimeError("Container GPU differs from the selected device")
        (report_dir / "gpu.txt").write_text(gpu.stdout)
