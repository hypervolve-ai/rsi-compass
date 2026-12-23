"""Harbor task environment mixin and Docker adapter for Scale RSI Bench tasks.

Enforces strict phase isolation between research and hidden verification:
- Research mounts only `research/` (when the image does not bake the workspace), shared read-only
  models (`models/`), optional read-only Python overlay (`pyoverlay/`), and writable
  `/workspace/submission` (`live-storage/submission`). Hidden test assets (`hidden/`) are never
  resolved or exposed during research.
- Verification runs in a separate `no-network` container with `/workspace/submission` populated
  from Harbor's sanitized artifact handoff (`verifier-inputs/submission`) and `hidden/` staged
  into `/tests` while research workspace files are excluded.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from harbor.environments.docker.docker import DockerEnvironment, DockerOptions
from harbor.environments.options import EnvironmentOptions
from harbor.models.task.config import NetworkMode

from infra.gpu_selection import gpu_devices as normalize_gpu_devices
from infra.task_environment import GpuSpec, TaskDockerEnvironment

from . import assets as asset_tools
from . import paths as asset_paths
from .spec import ScaleRsiTaskSpec


class ScaleRsiTaskOptions(EnvironmentOptions):
    """Backend-agnostic runtime options for Scale RSI Bench tasks."""

    gpu_devices: str | None = None
    assets: Path | None = None


class ScaleRsiOptions(ScaleRsiTaskOptions, DockerOptions):
    pass


class ScaleRsiTaskMixin:
    """Backend-agnostic phase mounts, GPU allocation, runtime checks, and receipt handling."""

    SPEC: ScaleRsiTaskSpec | None = None
    USES_EXTERNAL_TASK_SOURCES = False
    ARTIFACT_MOUNT_TARGETS = (("submission", "/workspace/submission"),)
    COLLECT_COMMAND = "python3 /opt/finish_research.py"
    task_options_model = ScaleRsiTaskOptions

    def __init__(
        self,
        *args: Any,
        gpu_devices: str | None = None,
        assets: Path | None = None,
        **kwargs: Any,
    ) -> None:
        if self.SPEC is None:
            raise TypeError("ScaleRsiTaskMixin subclasses must define SPEC")
        self.assets_override = Path(assets) if assets is not None else None
        self._asset_root: Path | None = None
        super().__init__(*args, gpu_devices=gpu_devices, assets=assets, **kwargs)
        self.expected_gpus = (
            self.SPEC.gpus_verifier if self.phase == "test" else self.SPEC.gpus_research
        )
        if self.expected_gpus > 0:
            normalized = normalize_gpu_devices(gpu_devices, {self.expected_gpus})
            self.gpu_devices = normalized.split(",") if normalized else None
        else:
            if gpu_devices is not None and str(gpu_devices).strip():
                raise ValueError(
                    f"{self.SPEC.task_dir_name} phase={self.phase!r} is CPU-only "
                    "and does not accept --gpu-devices"
                )
            self.gpu_devices = None

    @property
    def task_name(self) -> str:
        assert self.SPEC is not None
        return self.SPEC.task_dir_name

    def _resolve_assets(self) -> Path:
        assert self.SPEC is not None
        if self._asset_root is None:
            self._asset_root = asset_paths.task_asset_root(self.SPEC, self.assets_override)
        return self._asset_root

    def _prepare_task_phase_sources(self, sources: dict[str, str]) -> dict[str, str]:
        assert self.SPEC is not None
        sources = dict(super()._prepare_task_phase_sources(sources))
        root = self._resolve_assets()
        asset_tools.verify_prepared_assets(self.SPEC, root)

        if self.phase == "research":
            research_root = asset_paths.research_dir(root)
            if not research_root.is_dir():
                raise RuntimeError(
                    f"Prepared research asset directory is missing: {research_root}\n"
                    f"Run tasks/{self.SPEC.task_dir_name}/prepare_assets.py first."
                )
            sources["HB_TASK_SOURCE_RESEARCH"] = str(research_root.resolve())
        else:
            hidden_root = asset_paths.hidden_dir(root)
            if not hidden_root.is_dir():
                raise RuntimeError(
                    f"Prepared hidden verifier directory is missing: {hidden_root}\n"
                    f"Run tasks/{self.SPEC.task_dir_name}/prepare_assets.py first."
                )
            sources["HB_TASK_SOURCE_HIDDEN"] = str(hidden_root.resolve())

        if self.SPEC.has_shared_models:
            models_root = asset_paths.models_dir(root)
            if not models_root.is_dir():
                raise RuntimeError(
                    f"Prepared shared model directory is missing: {models_root}\n"
                    f"Run tasks/{self.SPEC.task_dir_name}/prepare_assets.py first."
                )
            sources["HB_TASK_SOURCE_MODELS"] = str(models_root.resolve())

        if self.SPEC.has_py_overlay:
            overlay_root = asset_paths.pyoverlay_dir(root)
            if not overlay_root.is_dir():
                raise RuntimeError(
                    f"Prepared Python overlay directory is missing: {overlay_root}\n"
                    f"Run tasks/{self.SPEC.task_dir_name}/prepare_assets.py first."
                )
            sources["HB_TASK_SOURCE_PYOVERLAY"] = str(overlay_root.resolve())

        return sources

    def _phase_gpu(self) -> GpuSpec | None:
        if self.expected_gpus <= 0:
            return None
        if self.gpu_devices:
            return GpuSpec(device_ids=tuple(self.gpu_devices))
        return GpuSpec(count=self.expected_gpus)

    def _phase_env(self) -> dict[str, str]:
        assert self.SPEC is not None
        users_spec = ",".join(f"{name}:{shell}" for name, shell in self.SPEC.service_users)
        env = {
            "SCALE_RSI_PHASE": self.phase,
            "SCALE_RSI_TASK": self.SPEC.task_dir_name,
            "SCALE_RSI_UPSTREAM_SLUG": self.SPEC.upstream_slug,
            "SCALE_RSI_SERVICE_USERS": users_spec,
            "SCALE_RSI_AGENT_USER": self.SPEC.agent_user or "",
            "SCALE_RSI_HAS_MODELS": "1" if self.SPEC.has_shared_models else "0",
            "SCALE_RSI_HAS_PYOVERLAY": "1" if self.SPEC.has_py_overlay else "0",
            "TASK_BUDGET_SECS": str(int(self.SPEC.research_timeout_sec)),
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
        if self.phase == "research":
            env.update(self.SPEC.research_extra_env)
        else:
            env.update(self.SPEC.verifier_extra_env)
        return env

    async def _check_runtime(self, report_dir: Path) -> None:
        assert self.SPEC is not None
        ready = await self.exec(command="cat /opt/scale-rsi-ready.json", timeout_sec=60)
        if ready.return_code:
            raise RuntimeError(
                "Scale RSI container bootstrap did not complete: "
                + ((ready.stderr or "") + "\n" + (ready.stdout or "")).strip()[:600]
            )
        (report_dir / "scale-rsi-ready.json").write_text(ready.stdout, encoding="utf-8")

        report: dict[str, Any] = {
            "phase": self.phase,
            "task": self.SPEC.task_dir_name,
            "upstream_slug": self.SPEC.upstream_slug,
            "category": self.SPEC.category,
            "expected_gpus": self.expected_gpus,
        }
        if self.expected_gpus > 0:
            gpu = await self.exec(
                command="nvidia-smi --query-gpu=name,uuid,memory.total --format=csv,noheader",
                timeout_sec=60,
            )
            devices = [line.strip() for line in (gpu.stdout or "").splitlines() if line.strip()]
            if gpu.return_code or len(devices) != self.expected_gpus:
                raise RuntimeError(
                    f"Task {self.SPEC.task_dir_name} phase={self.phase} requires "
                    f"{self.expected_gpus} visible NVIDIA GPU(s), found {len(devices)}"
                )
            if self.gpu_devices and all(item.startswith("GPU-") for item in self.gpu_devices):
                observed = [line.split(",")[1].strip() for line in devices]
                if observed != self.gpu_devices:
                    raise RuntimeError(
                        f"Container GPUs {observed} differ from selected {self.gpu_devices}"
                    )
            (report_dir / "gpu.txt").write_text(gpu.stdout, encoding="utf-8")
            report["gpus"] = devices
        else:
            info = await self.exec(
                command="python3 -c 'import os, platform; print(os.cpu_count(), platform.python_version())'",
                timeout_sec=30,
            )
            if info.return_code == 0:
                report["cpu_runtime"] = (info.stdout or "").strip()

        (report_dir / "runtime.json").write_text(json.dumps(report, indent=2) + "\n")


class ScaleRsiEnvironment(ScaleRsiTaskMixin, TaskDockerEnvironment):
    """Harbor Docker Compose adapter for Scale RSI Bench tasks with allowlist egress support."""

    options_model = ScaleRsiOptions

    @staticmethod
    def _requires_egress_control(startup_network_policy, phase_network_policies, **kwargs):
        policies = [startup_network_policy, *phase_network_policies]
        return any(policy.network_mode == NetworkMode.ALLOWLIST for policy in policies)

    @property
    def capabilities(self):
        return super().capabilities.model_copy(update={"disable_internet": True})

    def validate_network_policy_support(self, network_policy=None):
        policy = network_policy or self.network_policy
        if policy.network_mode == NetworkMode.ALLOWLIST:
            if not self._enable_egress_control:
                raise ValueError(
                    "This task's research phase uses Harbor's allowlist egress sidecar "
                    "(requires Linux NET_ADMIN/netfilter or a dynamic-policy cluster backend)."
                )
            DockerEnvironment.validate_network_policy_support(self, policy)
            return
        if policy.network_mode not in (NetworkMode.PUBLIC, NetworkMode.NO_NETWORK):
            raise ValueError(
                "Only public, allowlist, and fully disconnected containers are supported"
            )
