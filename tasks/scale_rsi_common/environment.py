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
import os
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from harbor.environments.docker.docker import DockerEnvironment, DockerOptions
from harbor.environments.options import EnvironmentOptions
from harbor.models.task.config import NetworkMode, NetworkPolicy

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
        max_gpus = max(self.SPEC.gpus_research, self.SPEC.gpus_verifier)
        if self.expected_gpus > 0:
            allowed_counts = {self.expected_gpus}
            if self.phase == "test" and self.SPEC.gpus_research > self.expected_gpus:
                allowed_counts.add(self.SPEC.gpus_research)
            normalized = normalize_gpu_devices(gpu_devices, allowed_counts)
            devices = normalized.split(",") if normalized else None
            self.gpu_devices = devices[: self.expected_gpus] if devices else None
        else:
            if max_gpus <= 0 and gpu_devices is not None and str(gpu_devices).strip():
                raise ValueError(
                    f"{self.SPEC.task_dir_name} phase={self.phase!r} is CPU-only "
                    "and does not accept --gpu-devices"
                )
            self.gpu_devices = None
        self._frozen_service_env: dict[str, str] = {}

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
            phase_subdir = models_root / ("research" if self.phase == "research" else "hidden")
            selected_models = phase_subdir if phase_subdir.is_dir() else models_root
            sources["HB_TASK_SOURCE_MODELS"] = str(selected_models.resolve())

        if self.SPEC.has_py_overlay:
            overlay_root = asset_paths.pyoverlay_dir(root)
            if not overlay_root.is_dir():
                raise RuntimeError(
                    f"Prepared Python overlay directory is missing: {overlay_root}\n"
                    f"Run tasks/{self.SPEC.task_dir_name}/prepare_assets.py first."
                )
            sources["HB_TASK_SOURCE_PYOVERLAY"] = str(overlay_root.resolve())

        self._frozen_service_env = self._freeze_or_load_service_env()
        self._apply_service_hosts_to_policies()
        return sources

    def _service_allowed_hosts(self) -> tuple[str, ...]:
        """Extract hostnames for task-declared external services under ALLOWLIST egress."""
        assert self.SPEC is not None
        hosts: list[str] = []
        seen: set[str] = set()

        def _add_host(host: str) -> None:
            normalized = host.strip().lower()
            if normalized and normalized not in seen:
                seen.add(normalized)
                hosts.append(normalized)

        def _add_url(raw: str) -> None:
            text = raw.strip()
            if not text or "://" not in text:
                return
            parsed = urlsplit(text)
            if parsed.scheme in ("http", "https") and parsed.hostname:
                _add_host(parsed.hostname)

        resolved_urls: dict[str, str] = {}
        for name in self.SPEC.frozen_service_env_vars:
            value = self._frozen_service_env.get(name) or os.environ.get(name, "")
            value = value.strip()
            if value:
                resolved_urls[name] = value
                _add_url(value)

        passthrough = set(self.SPEC.passthrough_env_vars)
        if (
            "PDHG_JUDGE_API_KEY" in passthrough
            and os.environ.get("PDHG_JUDGE_API_KEY", "").strip()
            and "PDHG_JUDGE_BASE_URL" not in resolved_urls
        ):
            _add_host("api.openai.com")
        if (
            "H2O_JUDGE_API_KEY" in passthrough
            and os.environ.get("H2O_JUDGE_API_KEY", "").strip()
            and "H2O_JUDGE_BASE_URL" not in resolved_urls
        ):
            _add_host("api.openai.com")
        if (
            "OPENAI_API_KEY" in passthrough
            and os.environ.get("OPENAI_API_KEY", "").strip()
            and "OPENAI_BASE_URL" not in resolved_urls
        ):
            _add_host("api.openai.com")
        if (
            "HPO_ANTHROPIC_API_KEY" in passthrough
            and os.environ.get("HPO_ANTHROPIC_API_KEY", "").strip()
            and "LITELLM_PROXY_API_BASE" not in resolved_urls
        ):
            _add_host("api.anthropic.com")
        return tuple(hosts)

    def _augment_network_policy(self, policy: NetworkPolicy) -> NetworkPolicy:
        """Merge configured task-service hosts into ALLOWLIST policies without relaxing
        NO_NETWORK."""
        if policy.network_mode != NetworkMode.ALLOWLIST:
            return policy
        extra = self._service_allowed_hosts()
        if not extra:
            return policy
        existing = list(policy.allowed_hosts)
        seen = {host.strip().lower() for host in existing}
        merged = list(existing)
        for host in extra:
            if host not in seen:
                seen.add(host)
                merged.append(host)
        if merged == existing:
            return policy
        return policy.model_copy(update={"allowed_hosts": merged})

    def _apply_service_hosts_to_policies(self) -> None:
        policy = getattr(self, "_network_policy", None)
        if policy is not None:
            self._network_policy = self._augment_network_policy(policy)
        phase_policies = getattr(self, "_phase_network_policies", None)
        if phase_policies:
            self._phase_network_policies = [
                self._augment_network_policy(item) for item in phase_policies
            ]

    async def set_network_policy(self, network_policy: NetworkPolicy) -> None:
        await super().set_network_policy(self._augment_network_policy(network_policy))

    def _service_selection_path(self) -> Path | None:
        trial_paths = getattr(self, "trial_paths", None)
        trial_dir = getattr(trial_paths, "trial_dir", None)
        if trial_dir is None:
            return None
        return Path(trial_dir) / "task-service-selection.json"

    def _freeze_or_load_service_env(self) -> dict[str, str]:
        assert self.SPEC is not None
        names = tuple(
            name
            for name in self.SPEC.frozen_service_env_vars
            if not any(tok in name.upper() for tok in ("KEY", "TOKEN", "SECRET", "PASSWORD"))
        )
        if not names:
            return {}
        selection_path = self._service_selection_path()
        if selection_path is not None and selection_path.is_file():
            loaded = json.loads(selection_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                return {str(k): str(v) for k, v in loaded.items() if k in names and v}
        selected = {name: os.environ[name] for name in names if os.environ.get(name)}
        if selection_path is not None and selected:
            selection_path.parent.mkdir(parents=True, exist_ok=True)
            selection_path.write_text(
                json.dumps(selected, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
        return selected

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
        for name in self.SPEC.passthrough_env_vars:
            if name in self._frozen_service_env:
                env[name] = self._frozen_service_env[name]
            elif os.environ.get(name):
                env[name] = os.environ[name]
        for name, value in self._frozen_service_env.items():
            env[name] = value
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
