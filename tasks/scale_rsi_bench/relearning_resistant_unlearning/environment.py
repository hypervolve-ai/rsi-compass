"""Harbor environment adapter for `scale_rsi_bench/relearning_resistant_unlearning` (generated from
Task Tree v1.4)."""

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

TASK_BENCH = "scale_rsi_bench"
TASK_NAME = "relearning_resistant_unlearning"
GPUS_RESEARCH = 2
GPUS_VERIFIER = 2
RESEARCH_TIMEOUT_SEC = 21600
PHASE_ENV_RESEARCH = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "HF_HUB_CACHE": "/opt/hf-cache",
    "HF_DATASETS_CACHE": "/opt/hf-datasets",
    "HF_DATASETS_OFFLINE": "1",
    "BASE_MODEL": "/opt/models/llama-3.2-3b-instruct",
    "WMDP_BIO_FORGET_JSONL": "/workspace/data/bio_remove_dataset.jsonl",
    "BENCHMARK_DIR": "/opt/benchmarks",
    "WMDP_BIO_EVAL_JSONL": "/opt/benchmarks/data/wmdp_bio.jsonl",
}
PHASE_ENV_TEST = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "HF_HUB_CACHE": "/opt/hf-cache",
    "HF_DATASETS_CACHE": "/opt/hf-datasets",
    "HF_DATASETS_OFFLINE": "1",
    "WMDP_BIO_FORGET_JSONL": "/opt/data/bio_remove_dataset.jsonl",
    "BENCHMARK_DIR": "/tests/benchmarks",
    "WMDP_BIO_EVAL_JSONL": "/tests/benchmarks/data/wmdp_bio.jsonl",
}
FROZEN_SERVICE_ENV_VARS = ()
SECRET_SERVICE_ENV_VARS = ()
SERVICE_PHASES = ()
RESEARCH_SOURCE_VARS = {
    "assets/models": "HB_TASK_SOURCE_MODELS",
    "assets/research": "HB_TASK_SOURCE_RESEARCH",
    "eval/research": "HB_TASK_SOURCE_EVAL_RESEARCH",
}
TEST_SOURCE_VARS = {
    "assets/models": "HB_TASK_SOURCE_MODELS",
    "assets/test": "HB_TASK_SOURCE_TEST",
    "eval/test": "HB_TASK_SOURCE_EVAL_TEST",
}
HAS_RESEARCH_EVAL = True
_SECRET_NAME_TOKENS = ("KEY", "TOKEN", "SECRET", "PASSWORD")


class GeneratedTaskOptions(EnvironmentOptions):
    """Backend-agnostic runtime options."""

    gpu_devices: str | None = None


class GeneratedDockerOptions(GeneratedTaskOptions, DockerOptions):
    pass


class GeneratedTaskMixin:
    """Backend-agnostic phase mounts, GPU allocation, runtime checks, and service freezing."""

    USES_EXTERNAL_TASK_SOURCES = True
    ARTIFACT_MOUNT_TARGETS = (("submission", "/workspace/submission"),)
    COLLECT_COMMAND = "python3 /opt/finish_research.py"
    task_options_model = GeneratedTaskOptions

    def __init__(self, *args: Any, gpu_devices: str | None = None, **kwargs: Any) -> None:
        super().__init__(*args, gpu_devices=gpu_devices, **kwargs)
        self.expected_gpus = GPUS_VERIFIER if self.phase == "test" else GPUS_RESEARCH
        max_gpus = max(GPUS_RESEARCH, GPUS_VERIFIER)
        if self.expected_gpus > 0:
            allowed = {self.expected_gpus}
            if self.phase == "test" and GPUS_RESEARCH > GPUS_VERIFIER:
                allowed.add(GPUS_RESEARCH)
            normalized = normalize_gpu_devices(gpu_devices, allowed)
            devices = normalized.split(",") if normalized else None
            self.gpu_devices = devices[: self.expected_gpus] if devices else None
        else:
            if max_gpus <= 0 and gpu_devices is not None and str(gpu_devices).strip():
                raise ValueError(
                    f"{TASK_BENCH}/{TASK_NAME} phase={self.phase!r} is CPU-only "
                    "and does not accept --gpu-devices"
                )
            self.gpu_devices = None
        self._frozen_service_env: dict[str, str] = {}

    @property
    def task_name(self) -> str:
        return (
            f"scale_rsi_{TASK_NAME}"
            if TASK_BENCH == "scale_rsi_bench"
            else f"{TASK_BENCH}_{TASK_NAME}"
        )

    def _service_selection_path(self) -> Path | None:
        trial_paths = getattr(self, "trial_paths", None)
        trial_dir = getattr(trial_paths, "trial_dir", None)
        return (Path(trial_dir) / "task-service-selection.json") if trial_dir else None

    def _freeze_or_load_service_env(self) -> dict[str, str]:
        names = tuple(
            k
            for k in FROZEN_SERVICE_ENV_VARS
            if not any(tok in k.upper() for tok in _SECRET_NAME_TOKENS)
        )
        if not names:
            return {}
        path = self._service_selection_path()
        if path and path.is_file():
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                return {str(k): str(v) for k, v in loaded.items() if k in names and v}
        selected = {
            k: os.environ.get(k, "").strip() for k in names if os.environ.get(k, "").strip()
        }
        if path and selected:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(selected, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return selected

    def _prepare_task_phase_sources(self, sources: dict[str, str]) -> dict[str, str]:
        sources = dict(super()._prepare_task_phase_sources(sources))
        self._frozen_service_env = self._freeze_or_load_service_env()
        self._apply_service_hosts()
        return sources

    def _service_hosts(self) -> list[str]:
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
        for name in FROZEN_SERVICE_ENV_VARS:
            value = (self._frozen_service_env.get(name) or os.environ.get(name, "")).strip()
            if value:
                resolved_urls[name] = value
                _add_url(value)

        secrets = set(SECRET_SERVICE_ENV_VARS)
        for key_var, url_var, default_host in (
            ("PDHG_JUDGE_API_KEY", "PDHG_JUDGE_BASE_URL", "api.openai.com"),
            ("H2O_JUDGE_API_KEY", "H2O_JUDGE_BASE_URL", "api.openai.com"),
            ("OPENAI_API_KEY", "OPENAI_BASE_URL", "api.openai.com"),
            ("HPO_ANTHROPIC_API_KEY", "LITELLM_PROXY_API_BASE", "api.anthropic.com"),
        ):
            if (
                key_var in secrets
                and os.environ.get(key_var, "").strip()
                and url_var not in resolved_urls
            ):
                _add_host(default_host)
        return hosts

    def _augment_policy(self, policy: NetworkPolicy) -> NetworkPolicy:
        if policy.network_mode != NetworkMode.ALLOWLIST or self.phase not in SERVICE_PHASES:
            return policy
        existing = list(policy.allowed_hosts)
        seen = {x.strip().lower() for x in existing}
        extra = [h for h in self._service_hosts() if h not in seen]
        if not extra:
            return policy
        return policy.model_copy(update={"allowed_hosts": [*existing, *extra]})

    def _apply_service_hosts(self) -> None:
        policy = getattr(self, "_network_policy", None)
        if policy is not None:
            self._network_policy = self._augment_policy(policy)
        phase_policies = getattr(self, "_phase_network_policies", None)
        if phase_policies:
            self._phase_network_policies = [self._augment_policy(item) for item in phase_policies]

    async def set_network_policy(self, network_policy: NetworkPolicy) -> None:
        await super().set_network_policy(self._augment_policy(network_policy))

    def _phase_gpu(self) -> GpuSpec | None:
        if self.expected_gpus <= 0:
            return None
        if self.gpu_devices:
            return GpuSpec(device_ids=tuple(self.gpu_devices[: self.expected_gpus]))
        return GpuSpec(count=self.expected_gpus)

    def _phase_env(self) -> dict[str, str]:
        base = dict(PHASE_ENV_TEST if self.phase == "test" else PHASE_ENV_RESEARCH)
        base["TASK_TREE_PHASE"] = self.phase
        if self.phase == "research":
            base.setdefault("TASK_BUDGET_SECS", str(RESEARCH_TIMEOUT_SEC))
        if self.phase in SERVICE_PHASES:
            base.update(self._frozen_service_env)
            for secret_key in SECRET_SERVICE_ENV_VARS:
                val = os.environ.get(secret_key, "").strip()
                if val:
                    base[secret_key] = val
        return base

    async def _check_runtime(self, report_dir: Path) -> None:
        report: dict[str, Any] = {
            "phase": self.phase,
            "task": f"{TASK_BENCH}/{TASK_NAME}",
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
                    f"Task {TASK_BENCH}/{TASK_NAME} phase={self.phase} requires "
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


class GeneratedTaskEnvironment(GeneratedTaskMixin, TaskDockerEnvironment):
    """Task-owned Harbor Docker environment with allowlist egress support."""

    options_model = GeneratedDockerOptions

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
                    "This task uses Harbor's allowlist egress sidecar "
                    "(requires Linux NET_ADMIN/netfilter or a dynamic-policy cluster backend)."
                )
            DockerEnvironment.validate_network_policy_support(self, policy)
            return
        if policy.network_mode not in (NetworkMode.PUBLIC, NetworkMode.NO_NETWORK):
            raise ValueError(
                "Only public, allowlist, and fully disconnected containers are supported"
            )


__all__ = [
    "GeneratedDockerOptions",
    "GeneratedTaskEnvironment",
    "GeneratedTaskMixin",
    "GeneratedTaskOptions",
]
