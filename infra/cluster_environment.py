"""Pluggable remote cluster `BaseEnvironment` for CPU gateways and GPU job proxies.

Bridges `TaskEnvironmentMixin`'s backend-agnostic `PhaseRuntimeSpec` to remote cluster containers
without a local Docker daemon or local GPUs:
- CPU phases (`gpus == 0`) provision short-lived sandboxes through a configurable HTTP sandbox
  gateway (`POST /envs`, `GET /envs/{id}`, `DELETE /envs/{id}`, `/health`, `/exec`).
- GPU phases (`gpus >= 1`) provision 1-8 GPU jobs through a configurable HTTP GPU job proxy
  (`POST /v1/jobs`, `POST /v1/jobs/{id}/drain`, `POST /v1/jobs/{id}/stop`).
- Both provisioners run the same pure-stdlib shared-filesystem mailbox RPC worker
  (`infra.remote_exec_worker`) over `/run/hb-rpc`, giving identical `exec`, cancellation, file
  transfer, Dockerfile bootstrap, and kernel `unshare -rn` network isolation (`none` / dynamic
  `allowlist`) with zero Ingress timeout fragility and zero secrets in remote job commands.

All cluster URLs, storage claims, image mappings, and credentials are supplied externally via
`ClusterSandboxOptions`, environment variables, or a local YAML profile (`RSI_CLUSTER_CONFIG`).
No private cluster endpoints, volume names, or credentials are embedded in this module.
"""

from __future__ import annotations

import asyncio
import atexit
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import shlex
import time
from typing import Any, Literal
import urllib.error
from urllib.parse import urlsplit
import urllib.request
from uuid import uuid4

from harbor.environments.base import BaseEnvironment, ExecResult
from harbor.environments.capabilities import EnvironmentCapabilities
from harbor.environments.options import EnvironmentOptions
from harbor.models.task.config import NetworkMode, NetworkPolicy
from pydantic import Field
import yaml

from infra.remote_exec_worker import HostEgressRelay, MailboxClient, stage_rpc_worker
from infra.remote_mounts import (
    ensure_writable_mount_permissions,
    normalize_remote_mounts,
    render_gateway_custom_mounts,
    render_volume_specs,
)
from infra.sandbox_bootstrap import (
    BootstrapSpec,
    parse_dockerfile_bootstrap,
    stage_bootstrap_bundle,
)
from infra.task_environment import PhaseRuntimeSpec, RuntimeMount

CLUSTER_CONFIG_ENV = "RSI_CLUSTER_CONFIG"
CONTAINER_RPC_DIR = "/run/hb-rpc"
CONTAINER_POLICY_DIR = "/run/hb-policy"
POLICY_FILE_NAME = "network-policy.json"
LEASE_FILE_NAME = "sandbox-lease.json"
DEFAULT_KEEPALIVE_SEC = 45.0
DEFAULT_LEASE_DELETE_TIMEOUT_SEC = 20.0
_PROXY_ENV_KEYS = ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy")
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_SHM_SIZE_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([kmgt]i?b?)?\s*$", re.IGNORECASE)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_size_mb(raw: Any) -> int | None:
    """Parse a Compose `shm_size` string or integer bytes into megabytes."""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)) and math.isfinite(raw) and raw > 0:
        return max(1, int(math.ceil(raw / (1024 * 1024))))
    if not isinstance(raw, str):
        return None
    match = _SHM_SIZE_RE.match(raw)
    if not match:
        return None
    amount = float(match.group(1))
    unit = (match.group(2) or "b").lower()
    if unit in ("b",):
        return max(1, int(math.ceil(amount / (1024 * 1024))))
    if unit in ("k", "kb", "ki", "kib"):
        return max(1, int(math.ceil(amount / 1024)))
    if unit in ("m", "mb", "mi", "mib"):
        return max(1, int(math.ceil(amount)))
    if unit in ("g", "gb", "gi", "gib"):
        return max(1, int(math.ceil(amount * 1024)))
    if unit in ("t", "tb", "ti", "tib"):
        return max(1, int(math.ceil(amount * 1024 * 1024)))
    return None


def _compose_shm_size_mb(environment_dir: Path) -> int | None:
    compose_path = Path(environment_dir) / "docker-compose.yaml"
    if not compose_path.is_file():
        return None
    try:
        data = yaml.safe_load(compose_path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return None
    raw = data.get("services", {}).get("main", {}).get("shm_size")
    return _parse_size_mb(raw)


def _is_loopback_proxy(value: str) -> bool:
    cleaned = value.strip()
    if not cleaned:
        return False
    parsed = urlsplit(cleaned if "://" in cleaned else f"http://{cleaned}")
    host = (parsed.hostname or "").strip().lower()
    return host in _LOOPBACK_HOSTS


def strip_loopback_proxies(env: Mapping[str, str] | None) -> dict[str, str]:
    """Drop host-loopback proxy variables that cannot be reached from a remote cluster pod."""
    if not env:
        return {}
    cleaned: dict[str, str] = {}
    for key, value in env.items():
        if value is None:
            continue
        text = str(value)
        if key in _PROXY_ENV_KEYS and _is_loopback_proxy(text):
            continue
        cleaned[str(key)] = text
    return cleaned


def _resolve_api_key(
    *,
    explicit_env: str | None = None,
    key_file: str | None = None,
    fallback_envs: Sequence[str] = (),
) -> str:
    """Resolve an API bearer key from environment variables or a `0600` YAML file (`key:`)."""
    candidates = [name for name in (explicit_env, *fallback_envs) if name]
    for env_name in candidates:
        value = (os.environ.get(env_name) or "").strip()
        if value:
            return value
    if key_file:
        path = Path(key_file).expanduser()
        if path.is_file():
            loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            if isinstance(loaded, dict):
                value = str(loaded.get("key") or "").strip()
                if value:
                    return value
    return ""


def _http_json(
    method: str,
    url: str,
    *,
    key: str = "",
    body: Mapping[str, Any] | None = None,
    timeout_sec: float = 60.0,
    use_proxy: bool = False,
) -> tuple[int, dict[str, Any]]:
    """Issue one JSON HTTP request using stdlib `urllib` (safe in threads and `atexit`)."""
    data = None if body is None else json.dumps(body).encode("utf-8")
    headers: dict[str, str] = {}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    if data is not None:
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=data, headers=headers, method=method.upper())
    opener = (
        urllib.request.build_opener()
        if use_proxy
        else urllib.request.build_opener(urllib.request.ProxyHandler({}))
    )
    try:
        with opener.open(request, timeout=timeout_sec) as response:
            raw = response.read().decode("utf-8", errors="replace").strip()
            parsed = json.loads(raw) if raw else {}
            if not isinstance(parsed, dict):
                parsed = {"data": parsed}
            return int(response.status), parsed
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace").strip()[:800]
        raise RuntimeError(f"HTTP {exc.code} {method.upper()} {url}: {detail}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(f"Request failed {method.upper()} {url}: {exc}") from exc


@dataclass(frozen=True)
class ImageRule:
    """Maps a task name or Dockerfile base-image substring to remote cluster image identifiers."""

    match: str
    gateway_tag: str | None = None
    gpu_image: str | None = None


@dataclass(frozen=True)
class GatewayConfig:
    """Configurable HTTP sandbox-gateway endpoint parameters."""

    url: str = ""
    cluster_name: str | None = None
    api_key: str = ""
    default_image_tag: str | None = None
    mount_type: str = "pvc"
    reserved_mounts: tuple[str, ...] = ("/app/results",)
    use_proxy: bool = False


@dataclass(frozen=True)
class GpuProxyConfig:
    """Configurable HTTP GPU-job-proxy endpoint parameters."""

    url: str = ""
    cluster: str | None = None
    partition: str | None = None
    api_key: str = ""
    default_image: str | None = None
    use_proxy: bool = False


@dataclass(frozen=True)
class ClusterProfile:
    """Resolved cluster runtime settings loaded from YAML, environment, and CLI kwargs."""

    storage_root: str | None = None
    storage_claim: str | None = None
    gateway: GatewayConfig = field(default_factory=GatewayConfig)
    gpu_proxy: GpuProxyConfig = field(default_factory=GpuProxyConfig)
    images: tuple[ImageRule, ...] = ()
    extra_env: dict[str, str] = field(default_factory=dict)
    egress_proxy_mode: Literal["auto", "pod", "host"] = "auto"

    @staticmethod
    def _rule_matches(rule: ImageRule, *, task_name: str, base_image: str | None) -> bool:
        needle = rule.match.lower()
        haystacks = [item.lower() for item in (task_name, base_image or "") if item]
        if any(needle in text for text in haystacks):
            return True
        if base_image and rule.gpu_image:
            base_lower = base_image.lower()
            gpu_lower = rule.gpu_image.lower()
            if gpu_lower == base_lower or gpu_lower.endswith("/" + base_lower):
                return True
        return False

    def resolve_gateway_tag(
        self,
        *,
        task_name: str,
        base_image: str | None,
        explicit_tag: str | None = None,
    ) -> str:
        if explicit_tag:
            return explicit_tag
        for rule in self.images:
            if rule.gateway_tag and self._rule_matches(
                rule, task_name=task_name, base_image=base_image
            ):
                return rule.gateway_tag
        if self.gateway.default_image_tag:
            return self.gateway.default_image_tag
        raise ValueError(
            f"No gateway image_tag configured for task={task_name!r} base_image={base_image!r}; "
            "pass gateway_image_tag or define an images mapping in cluster_config"
        )

    def resolve_gpu_image(
        self,
        *,
        task_name: str,
        base_image: str | None,
        explicit_image: str | None = None,
    ) -> str:
        if explicit_image:
            return explicit_image
        for rule in self.images:
            if rule.gpu_image and self._rule_matches(
                rule, task_name=task_name, base_image=base_image
            ):
                return rule.gpu_image
        if self.gpu_proxy.default_image:
            return self.gpu_proxy.default_image
        raise ValueError(
            f"No gpu_proxy image configured for task={task_name!r} base_image={base_image!r}; "
            "pass gpu_proxy_image or define an images mapping in cluster_config"
        )


def load_cluster_profile(options: ClusterSandboxOptions | None = None) -> ClusterProfile:
    """Load and merge cluster profile from YAML config, environment variables, and options."""
    opts = options or ClusterSandboxOptions()
    config_path_raw = opts.cluster_config or os.environ.get(CLUSTER_CONFIG_ENV) or ""
    raw: dict[str, Any] = {}
    if config_path_raw:
        config_path = Path(config_path_raw).expanduser()
        if not config_path.is_file():
            raise FileNotFoundError(f"Cluster config file not found: {config_path}")
        loaded = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        if not isinstance(loaded, dict):
            raise ValueError(f"Cluster config must be a YAML mapping: {config_path}")
        raw = loaded

    gw_raw = raw.get("gateway") if isinstance(raw.get("gateway"), dict) else {}
    gpu_raw = raw.get("gpu_proxy") if isinstance(raw.get("gpu_proxy"), dict) else {}

    storage_root = (
        opts.storage_root or os.environ.get("RSI_STORAGE_ROOT") or raw.get("storage_root") or None
    )
    storage_claim = (
        opts.storage_claim
        or os.environ.get("RSI_STORAGE_CLAIM")
        or raw.get("storage_claim")
        or None
    )

    gw_url = (
        opts.gateway_url or os.environ.get("ENV_GATEWAY_URL") or str(gw_raw.get("url") or "")
    ).strip()
    gw_key = _resolve_api_key(
        explicit_env=gw_raw.get("api_key_env"),
        key_file=gw_raw.get("api_key_file"),
        fallback_envs=("ENV_GATEWAY_KEY",),
    )
    reserved = gw_raw.get("reserved_mounts")
    reserved_tuple = (
        tuple(str(item) for item in reserved)
        if isinstance(reserved, (list, tuple))
        else ("/app/results",)
    )
    gateway = GatewayConfig(
        url=gw_url.rstrip("/"),
        cluster_name=(
            opts.gateway_cluster
            or os.environ.get("ENV_GATEWAY_CLUSTER")
            or gw_raw.get("cluster_name")
            or None
        ),
        api_key=gw_key,
        default_image_tag=(
            opts.gateway_image_tag
            or os.environ.get("ENV_GATEWAY_IMAGE_TAG")
            or gw_raw.get("default_image_tag")
            or None
        ),
        mount_type=str(gw_raw.get("mount_type") or "pvc"),
        reserved_mounts=reserved_tuple,
        use_proxy=bool(gw_raw.get("use_proxy", False)),
    )

    gpu_url = (
        opts.gpu_proxy_url or os.environ.get("GPU_PROXY_URL") or str(gpu_raw.get("url") or "")
    ).strip()
    gpu_key = _resolve_api_key(
        explicit_env=gpu_raw.get("api_key_env"),
        key_file=gpu_raw.get("api_key_file"),
        fallback_envs=("GPU_PROXY_KEY",),
    )
    gpu_proxy = GpuProxyConfig(
        url=gpu_url.rstrip("/"),
        cluster=(
            opts.gpu_proxy_cluster
            or os.environ.get("GPU_PROXY_CLUSTER")
            or gpu_raw.get("cluster")
            or None
        ),
        partition=(
            opts.gpu_proxy_partition
            or os.environ.get("GPU_PROXY_PARTITION")
            or gpu_raw.get("partition")
            or None
        ),
        api_key=gpu_key,
        default_image=(
            opts.gpu_proxy_image
            or os.environ.get("GPU_PROXY_IMAGE")
            or gpu_raw.get("default_image")
            or None
        ),
        use_proxy=bool(gpu_raw.get("use_proxy", False)),
    )

    rules: list[ImageRule] = []
    for entry in raw.get("images") or ():
        if isinstance(entry, dict) and entry.get("match"):
            rules.append(
                ImageRule(
                    match=str(entry["match"]),
                    gateway_tag=entry.get("gateway_tag"),
                    gpu_image=entry.get("gpu_image"),
                )
            )
    extra_env = (
        {str(k): str(v) for k, v in raw["extra_env"].items()}
        if isinstance(raw.get("extra_env"), dict)
        else {}
    )
    raw_egress = (
        opts.egress_proxy_mode
        if opts.egress_proxy_mode != "auto"
        else str(raw.get("egress_proxy_mode") or "auto")
    )
    egress_proxy_mode: Literal["auto", "pod", "host"] = (
        raw_egress if raw_egress in ("auto", "pod", "host") else "auto"
    )
    return ClusterProfile(
        storage_root=str(storage_root) if storage_root else None,
        storage_claim=str(storage_claim) if storage_claim else None,
        gateway=gateway,
        gpu_proxy=gpu_proxy,
        images=tuple(rules),
        extra_env=extra_env,
        egress_proxy_mode=egress_proxy_mode,
    )


class ClusterSandboxOptions(EnvironmentOptions):
    """Pydantic options model for `ClusterSandboxEnvironment` and driver subclasses."""

    auto_mounting: bool = True
    cluster_config: str | None = None
    driver: Literal["auto", "gateway", "gpu-proxy"] = "auto"
    egress_proxy_mode: Literal["auto", "pod", "host"] = "auto"
    storage_root: str | None = None
    storage_claim: str | None = None
    gateway_url: str | None = None
    gateway_cluster: str | None = None
    gateway_image_tag: str | None = None
    gpu_proxy_url: str | None = None
    gpu_proxy_cluster: str | None = None
    gpu_proxy_partition: str | None = None
    gpu_proxy_image: str | None = None
    ttl_seconds: int = 14400
    ready_timeout_sec: int = 900
    keepalive_interval_sec: float = DEFAULT_KEEPALIVE_SEC
    extra_bootstrap_commands: tuple[str, ...] = ()
    local_proxy_port: int | None = Field(default=None, ge=1, le=65535)


@dataclass(frozen=True)
class ProvisionedResource:
    """Handle to a live remote cluster container provisioned for one task phase."""

    driver: str
    resource_id: str
    image_id: str
    endpoint: str
    cluster: str | None = None
    pod_name: str | None = None
    node_name: str | None = None
    env_url: str | None = None


class EnvGatewayProvisioner:
    """Provisions and tears down CPU sandboxes through an HTTP sandbox gateway."""

    def __init__(self, config: GatewayConfig) -> None:
        self.config = config

    def create(
        self,
        *,
        image_tag: str,
        custom_mounts: list[dict[str, object]],
        custom_envs: Mapping[str, str],
        network_mode: str,
        allow_domains: Sequence[str],
        ttl_seconds: int,
        worker_command: str,
        ready_timeout_sec: int,
    ) -> ProvisionedResource:
        if not self.config.url:
            raise ValueError("Gateway URL is not configured")
        if not self.config.api_key:
            raise ValueError("Gateway API key is not configured")

        payload: dict[str, Any] = {
            "image_tag": image_tag,
            "ttl_seconds": max(60, min(86400, int(ttl_seconds))),
            "network_mode": network_mode,
            "custom_mounts": custom_mounts,
        }
        if self.config.cluster_name:
            payload["cluster_name"] = self.config.cluster_name
        if custom_envs:
            payload["custom_envs"] = dict(custom_envs)
        if network_mode == "allow_domains" and allow_domains:
            payload["allow_domains"] = list(allow_domains)

        _, created = _http_json(
            "POST",
            f"{self.config.url}/envs",
            key=self.config.api_key,
            body=payload,
            timeout_sec=120.0,
            use_proxy=self.config.use_proxy,
        )
        env_info = created.get("env") if isinstance(created.get("env"), dict) else created
        env_id = str(env_info.get("env_id") or "")
        if not env_id:
            raise RuntimeError(f"Sandbox gateway returned no env_id: {created}")

        try:
            env_url = str(env_info.get("url") or "").rstrip("/")
            image_id = str(env_info.get("image") or image_tag)
            pod_name = env_info.get("pod_name")
            node_name = env_info.get("node_name")
            deadline = time.monotonic() + float(ready_timeout_sec)

            while time.monotonic() < deadline:
                _, polled = _http_json(
                    "GET",
                    f"{self.config.url}/envs/{env_id}",
                    key=self.config.api_key,
                    timeout_sec=30.0,
                    use_proxy=self.config.use_proxy,
                )
                info = polled.get("env") if isinstance(polled.get("env"), dict) else polled
                status = str(info.get("status") or "")
                if info.get("url"):
                    env_url = str(info["url"]).rstrip("/")
                if info.get("image"):
                    image_id = str(info["image"])
                pod_name = info.get("pod_name") or pod_name
                node_name = info.get("node_name") or node_name
                if status == "ready":
                    break
                if status in ("error", "deleted", "deleting"):
                    raise RuntimeError(
                        f"Sandbox {env_id} failed during provisioning ({status}): "
                        f"{info.get('message')}"
                    )
                time.sleep(2.0)
            else:
                raise TimeoutError(
                    f"Sandbox {env_id} did not become ready within {ready_timeout_sec}s"
                )

            if not env_url:
                raise RuntimeError(f"Sandbox {env_id} became ready without an access URL")

            health_deadline = min(deadline, time.monotonic() + 180.0)
            while time.monotonic() < health_deadline:
                try:
                    _, health = _http_json(
                        "GET",
                        f"{env_url}/health",
                        key=self.config.api_key,
                        timeout_sec=10.0,
                        use_proxy=self.config.use_proxy,
                    )
                    if health.get("ok"):
                        break
                except RuntimeError:
                    pass
                time.sleep(2.0)
            else:
                raise TimeoutError(f"Sandbox {env_id} health check never succeeded")

            # Launch the shared-FS RPC worker detached so all subsequent commands are
            # immune to gateway/Ingress idle timeouts and support kernel netns isolation.
            _http_json(
                "POST",
                f"{env_url}/exec",
                key=self.config.api_key,
                body={
                    "command": worker_command,
                    "cwd": "/",
                    "detach": True,
                    "timeout_sec": max(300, int(ttl_seconds)),
                },
                timeout_sec=60.0,
                use_proxy=self.config.use_proxy,
            )
            return ProvisionedResource(
                driver="gateway",
                resource_id=env_id,
                image_id=image_id,
                endpoint=self.config.url,
                cluster=self.config.cluster_name,
                pod_name=str(pod_name) if pod_name else None,
                node_name=str(node_name) if node_name else None,
                env_url=env_url,
            )
        except BaseException:
            self.delete(env_id)
            raise

    def ping(self, env_url: str) -> bool:
        try:
            _, health = _http_json(
                "GET",
                f"{env_url.rstrip('/')}/health",
                key=self.config.api_key,
                timeout_sec=10.0,
                use_proxy=self.config.use_proxy,
            )
            return bool(health.get("ok"))
        except RuntimeError:
            return False

    def delete(self, env_id: str) -> None:
        if not env_id or not self.config.url:
            return
        try:
            _http_json(
                "DELETE",
                f"{self.config.url}/envs/{env_id}",
                key=self.config.api_key,
                timeout_sec=DEFAULT_LEASE_DELETE_TIMEOUT_SEC,
                use_proxy=self.config.use_proxy,
            )
        except RuntimeError:
            pass


class GpuProxyProvisioner:
    """Provisions and tears down 1-8 GPU cluster containers via an HTTP GPU job proxy."""

    def __init__(self, config: GpuProxyConfig) -> None:
        self.config = config

    def submit(
        self,
        *,
        image: str,
        volumes: list[str],
        gpus: int,
        cpus: int | None,
        memory_gb: int | None,
        shm_gb: int | None,
        ttl_seconds: int,
        job_name: str,
        worker_command: str,
    ) -> ProvisionedResource:
        if not self.config.url:
            raise ValueError("GPU proxy URL is not configured")
        if not self.config.api_key:
            raise ValueError("GPU proxy API key is not configured")
        if gpus < 1:
            raise ValueError(f"GPU proxy requires gpus >= 1, got {gpus}")

        payload: dict[str, Any] = {
            "cmd": worker_command,
            "job_name": job_name,
            "gpus_per_task": int(gpus),
            "num_nodes": 1,
            "image": image,
            "volumes": volumes,
            "no_env": True,
            "ttl_seconds": max(120, int(ttl_seconds)),
        }
        if self.config.cluster:
            payload["cluster"] = self.config.cluster
        if self.config.partition:
            payload["partition"] = self.config.partition
        if cpus and cpus >= 1:
            payload["cpus_per_task"] = int(cpus)
        if memory_gb and memory_gb >= 1:
            payload["memory_per_task"] = int(memory_gb)
        if shm_gb and shm_gb >= 1:
            payload["shared_memory"] = int(shm_gb)

        _, data = _http_json(
            "POST",
            f"{self.config.url}/v1/jobs",
            key=self.config.api_key,
            body=payload,
            timeout_sec=60.0,
            use_proxy=self.config.use_proxy,
        )
        job = data.get("job") if isinstance(data.get("job"), dict) else data
        job_id = str(job.get("gpu_proxy_job_id") or job.get("job_id") or "")
        if not job_id:
            raise RuntimeError(f"GPU proxy returned no job_id: {data}")
        return ProvisionedResource(
            driver="gpu-proxy",
            resource_id=job_id,
            image_id=image,
            endpoint=self.config.url,
            cluster=self.config.cluster,
        )

    def check_liveness(self, job_id: str) -> str | None:
        """Return a failure reason if the GPU job terminated unexpectedly, else None."""
        try:
            _, data = _http_json(
                "POST",
                f"{self.config.url}/v1/jobs/{job_id}/drain",
                key=self.config.api_key,
                timeout_sec=20.0,
                use_proxy=self.config.use_proxy,
            )
        except RuntimeError:
            return None
        job = data.get("job") if isinstance(data.get("job"), dict) else data
        status = str(job.get("status") or "")
        if status in ("Failed", "Stopped", "Succeeded"):
            tail = self.get_logs(job_id, lines=40)
            detail = job.get("error") or tail[-1000:] if tail else ""
            return f"GPU job {job_id} entered terminal state {status}: {detail}".strip()
        return None

    def get_logs(self, job_id: str, *, lines: int = 80) -> str:
        try:
            _, data = _http_json(
                "GET",
                f"{self.config.url}/v1/jobs/{job_id}/logs?lines={int(lines)}",
                key=self.config.api_key,
                timeout_sec=20.0,
                use_proxy=self.config.use_proxy,
            )
            return str(data.get("log") or "")
        except RuntimeError:
            return ""

    def stop(self, job_id: str) -> None:
        if not job_id or not self.config.url:
            return
        try:
            _http_json(
                "POST",
                f"{self.config.url}/v1/jobs/{job_id}/stop",
                key=self.config.api_key,
                timeout_sec=DEFAULT_LEASE_DELETE_TIMEOUT_SEC,
                use_proxy=self.config.use_proxy,
            )
        except RuntimeError:
            pass


class ClusterSandboxEnvironment(BaseEnvironment):
    """Harbor `BaseEnvironment` running task phases on remote cluster CPU/GPU pods."""

    BACKEND_NAME = "cluster"
    HOST_ARTIFACT_MOUNTS = True
    DEFAULT_DRIVER: Literal["auto", "gateway", "gpu-proxy"] = "auto"
    options_model = ClusterSandboxOptions

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._resource: ProvisionedResource | None = None
        self._mailbox: MailboxClient | None = None
        self._egress_relay: HostEgressRelay | None = None
        self._keepalive_task: asyncio.Task[None] | None = None
        self._atexit_registered = False
        self._active_driver: str | None = None
        self._active_mounts: tuple[RuntimeMount, ...] = ()
        self._worker_ready_info: dict[str, Any] = {}
        self._policy_host_path: Path | None = None
        self._default_cwd: str = "/app/work"
        self._profile: ClusterProfile | None = None
        self._gateway_provisioner: EnvGatewayProvisioner | None = None
        self._gpu_provisioner: GpuProxyProvisioner | None = None
        self._stopped_main = False
        # Preserve `ClusterSandboxOptions.auto_mounting = True` (matching `DockerEnvironment`)
        # before `BaseEnvironment.__init__`'s default `auto_mounting=False` parameter overrides it.
        kwargs.setdefault("auto_mounting", True)
        super().__init__(*args, **kwargs)

    @staticmethod
    def type() -> str:
        return "cluster"

    @property
    def capabilities(self) -> EnvironmentCapabilities:
        return EnvironmentCapabilities(
            gpus=True,
            mounted=True,
            disable_internet=True,
            network_allowlist=True,
            network_allowlist_hostnames=True,
            network_allowlist_wildcard_hostnames=True,
            network_allowlist_ipv4_addresses=True,
            network_allowlist_ipv4_cidrs=True,
            dynamic_network_policy=True,
            docker_compose=False,
        )

    def _validate_definition(self) -> None:
        if not self.environment_dir.is_dir():
            raise ValueError(f"Environment directory does not exist: {self.environment_dir}")

    def _cluster_options(self) -> ClusterSandboxOptions:
        if isinstance(self.options, ClusterSandboxOptions):
            return self.options
        return ClusterSandboxOptions.model_validate(
            self.options.model_dump() if self.options is not None else {}
        )

    def _get_profile(self) -> ClusterProfile:
        if self._profile is None:
            self._profile = load_cluster_profile(self._cluster_options())
        return self._profile

    def _select_driver(self, spec: PhaseRuntimeSpec) -> Literal["gateway", "gpu-proxy"]:
        opts = self._cluster_options()
        requested = opts.driver if opts.driver != "auto" else self.DEFAULT_DRIVER
        if requested in ("gateway", "gpu-proxy"):
            return requested
        needs_gpu = bool(spec.gpu is not None) or int(self._effective_gpus or 0) > 0
        return "gpu-proxy" if needs_gpu else "gateway"

    def _effective_gpu_count(self, spec: PhaseRuntimeSpec) -> int:
        if spec.gpu is not None:
            if spec.gpu.device_ids:
                return len(spec.gpu.device_ids)
            if spec.gpu.count is not None:
                return int(spec.gpu.count)
        return int(self._effective_gpus or 0)

    def _all_network_policies(self, spec: PhaseRuntimeSpec) -> list[NetworkPolicy]:
        policies: list[NetworkPolicy] = []
        if spec.force_no_network:
            policies.append(NetworkPolicy(network_mode=NetworkMode.NO_NETWORK))
        if self.network_policy is not None:
            policies.append(self.network_policy)
        policies.extend(self._phase_network_policies or ())
        return policies

    def _policy_requires_netns(self, spec: PhaseRuntimeSpec) -> tuple[bool, bool]:
        """Return `(use_netns, use_egress_proxy)` for the current phase's network policies."""
        policies = self._all_network_policies(spec)
        if spec.force_no_network:
            return True, False
        modes = {policy.network_mode for policy in policies}
        if not modes or modes == {NetworkMode.PUBLIC}:
            return False, False
        if modes == {NetworkMode.NO_NETWORK}:
            return True, False
        # Dynamic switching (e.g. setup=public -> run=allowlist) or static allowlist uses
        # kernel `unshare -rn` plus the trusted outer Unix-socket proxy reading `/run/hb-policy`.
        return True, True

    def _write_network_policy_file(self, policy: NetworkPolicy) -> None:
        if self._policy_host_path is None:
            return
        payload = {
            "network_mode": policy.network_mode.value,
            "allowed_hosts": list(policy.allowed_hosts),
        }
        tmp = self._policy_host_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.chmod(tmp, 0o644)
        os.replace(tmp, self._policy_host_path)

    async def set_network_policy(self, network_policy: NetworkPolicy) -> None:
        self.validate_network_policy_support(network_policy)
        self._network_policy = network_policy
        if self._egress_relay is not None:
            self._egress_relay.set_policy(
                network_policy.network_mode.value,
                network_policy.allowed_hosts,
            )
        if self._policy_host_path is not None:
            await asyncio.to_thread(self._write_network_policy_file, network_policy)

    def _phase_dir(self) -> Path:
        phase_name = getattr(self, "phase", None) or (
            "test" if self.environment_dir.name == "tests" else "research"
        )
        directory = self.trial_paths.trial_dir.resolve() / "environment" / phase_name
        directory.mkdir(parents=True, exist_ok=True)
        return directory

    def _write_lease(self, resource: ProvisionedResource, *, released: bool = False) -> None:
        lease_path = self._phase_dir() / LEASE_FILE_NAME
        record = {
            "driver": resource.driver,
            "resource_id": resource.resource_id,
            "image_id": resource.image_id,
            "endpoint": resource.endpoint,
            "cluster": resource.cluster,
            "pod_name": resource.pod_name,
            "node_name": resource.node_name,
            "updated_at": _utc_now(),
            "released": released,
        }
        lease_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")

    def _release_resource_sync(self) -> None:
        if self._egress_relay is not None:
            self._egress_relay.stop()
            self._egress_relay = None
        resource = self._resource
        if resource is None:
            return
        if self._mailbox is not None:
            self._mailbox.request_shutdown()
        if resource.driver == "gateway" and self._gateway_provisioner is not None:
            self._gateway_provisioner.delete(resource.resource_id)
        elif resource.driver == "gpu-proxy" and self._gpu_provisioner is not None:
            self._gpu_provisioner.stop(resource.resource_id)
        try:
            self._write_lease(resource, released=True)
        except OSError:
            pass
        self._resource = None

    def _register_atexit(self) -> None:
        if not self._atexit_registered:
            atexit.register(self._release_resource_sync)
            self._atexit_registered = True

    def _unregister_atexit(self) -> None:
        if self._atexit_registered:
            atexit.unregister(self._release_resource_sync)
            self._atexit_registered = False

    def _collect_all_mounts(
        self,
        spec: PhaseRuntimeSpec,
        host_rpc_dir: Path,
        host_policy_dir: Path,
    ) -> list[RuntimeMount]:
        mounts: list[RuntimeMount] = list(spec.mounts)
        for entry in self._host_mounts:
            source = entry.get("source")
            target = entry.get("target")
            if isinstance(source, str) and isinstance(target, str):
                mounts.append(
                    RuntimeMount(
                        source=source,
                        target=target,
                        read_only=bool(entry.get("read_only", False)),
                    )
                )
        mounts.append(
            RuntimeMount(source=str(host_rpc_dir), target=CONTAINER_RPC_DIR, read_only=False)
        )
        mounts.append(
            RuntimeMount(source=str(host_policy_dir), target=CONTAINER_POLICY_DIR, read_only=True)
        )
        return mounts

    def _build_bootstrap_spec(self, spec: PhaseRuntimeSpec) -> BootstrapSpec:
        hook = getattr(self, "_phase_bootstrap", None)
        base = (
            hook()
            if callable(hook)
            else parse_dockerfile_bootstrap(self.environment_dir, build_args=spec.build_args)
        )
        opts = self._cluster_options()
        extra_cmds = list(base.extra_commands) + list(opts.extra_bootstrap_commands)
        extra_hook = getattr(self, "_phase_bootstrap_extra_commands", None)
        if callable(extra_hook):
            extra_cmds.extend(extra_hook())
        if tuple(extra_cmds) != base.extra_commands:
            base = BootstrapSpec(
                base_image=base.base_image,
                env=dict(base.env),
                workdir=base.workdir,
                copies=base.copies,
                mkdirs=base.mkdirs,
                chmods=base.chmods,
                symlinks=base.symlinks,
                entrypoint=base.entrypoint,
                entrypoint_is_daemon=base.entrypoint_is_daemon,
                extra_commands=tuple(extra_cmds),
            )
        return base

    async def _keepalive_loop(self, provisioner: EnvGatewayProvisioner, env_url: str) -> None:
        interval = max(10.0, float(self._cluster_options().keepalive_interval_sec))
        while True:
            await asyncio.sleep(interval)
            await asyncio.to_thread(provisioner.ping, env_url)

    async def start(self, force_build: bool = False) -> None:
        del force_build
        opts = self._cluster_options()
        profile = self._get_profile()
        spec: PhaseRuntimeSpec = getattr(self, "_phase_spec", None) or PhaseRuntimeSpec(
            phase=getattr(self, "phase", "research"),
            network_mode=self.network_policy.network_mode if self.network_policy else None,
        )
        driver = self._select_driver(spec)
        self._active_driver = driver
        self._stopped_main = False

        bootstrap = self._build_bootstrap_spec(spec)
        self._default_cwd = bootstrap.workdir or "/app/work"

        phase_dir = self._phase_dir()
        host_rpc_dir = (phase_dir / "rpc").resolve()
        host_policy_dir = (phase_dir / "policy").resolve()
        host_staging_dir = (phase_dir / "staged-mounts").resolve()
        host_policy_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(host_policy_dir, 0o755)
        self._policy_host_path = host_policy_dir / POLICY_FILE_NAME

        initial_policy = (
            NetworkPolicy(network_mode=NetworkMode.NO_NETWORK)
            if spec.force_no_network
            else (self.network_policy or NetworkPolicy(network_mode=NetworkMode.PUBLIC))
        )
        self._write_network_policy_file(initial_policy)

        use_netns, use_egress_proxy = self._policy_requires_netns(spec)
        if spec.force_no_network or (use_netns and not use_egress_proxy):
            egress_mode = "none"
        elif profile.egress_proxy_mode == "host":
            egress_mode = "host"
        elif profile.egress_proxy_mode == "pod":
            egress_mode = "pod" if use_egress_proxy else "none"
        else:
            # GPU compute nodes often live on air-gapped VLANs without direct outbound internet;
            # routing allowed HTTP/CONNECT traffic through the host relay keeps model APIs and
            # dynamic allowlist policies working transparently without VPNs or extra privileges.
            egress_mode = (
                "host" if driver == "gpu-proxy" else ("pod" if use_egress_proxy else "none")
            )

        merged_env = {
            **profile.extra_env,
            **strip_loopback_proxies(self._persistent_env),
            **bootstrap.env,
            **strip_loopback_proxies(spec.env),
        }

        stage_rpc_worker(
            host_rpc_dir,
            base_env=merged_env,
            default_cwd=self._default_cwd,
            network_mode=initial_policy.network_mode.value,
            allowed_hosts=initial_policy.allowed_hosts,
            use_netns=use_netns,
            use_egress_proxy=(egress_mode == "pod"),
            egress_mode=egress_mode,
            policy_file=f"{CONTAINER_POLICY_DIR}/{POLICY_FILE_NAME}"
            if egress_mode == "pod"
            else None,
            local_proxy_port=None if spec.force_no_network else opts.local_proxy_port,
        )
        if egress_mode == "host":
            relay = HostEgressRelay(
                host_rpc_dir,
                network_mode=initial_policy.network_mode.value,
                allowed_hosts=initial_policy.allowed_hosts,
            )
            relay.start()
            self._egress_relay = relay
        bootstrap_dir = stage_bootstrap_bundle(
            bootstrap,
            host_rpc_dir / "bootstrap",
            runtime_env=merged_env,
        )
        del bootstrap_dir

        raw_mounts = self._collect_all_mounts(spec, host_rpc_dir, host_policy_dir)
        reserved = profile.gateway.reserved_mounts if driver == "gateway" else ()
        normalized_mounts = normalize_remote_mounts(
            raw_mounts,
            storage_root=profile.storage_root,
            staging_dir=host_staging_dir if profile.storage_root else None,
            reserved_targets=reserved,
            ensure_writable_dirs=True,
        )
        ensure_writable_mount_permissions(normalized_mounts, include_readonly_roots=use_netns)
        self._active_mounts = normalized_mounts

        task_name = getattr(self, "task_name", None) or self.environment_dir.parent.name
        worker_cmd = (
            f"python3 -u {CONTAINER_RPC_DIR}/worker.py "
            f"--rpc-dir {CONTAINER_RPC_DIR} "
            f"--config {CONTAINER_RPC_DIR}/worker-config.json"
        )

        liveness_check = None
        if driver == "gateway":
            if not profile.storage_claim or not profile.storage_root:
                raise ValueError(
                    "Gateway driver requires storage_claim and storage_root in cluster configuration"
                )
            image_tag = profile.resolve_gateway_tag(
                task_name=task_name,
                base_image=bootstrap.base_image,
                explicit_tag=opts.gateway_image_tag,
            )
            gw_net = "deny_all" if (use_netns and not use_egress_proxy) else "allow_all"
            custom_mounts = render_gateway_custom_mounts(
                normalized_mounts,
                claim_name=profile.storage_claim,
                storage_root=profile.storage_root,
                mount_type=profile.gateway.mount_type,
            )
            provisioner = EnvGatewayProvisioner(profile.gateway)
            self._gateway_provisioner = provisioner
            resource = await asyncio.to_thread(
                provisioner.create,
                image_tag=image_tag,
                custom_mounts=custom_mounts,
                custom_envs={},
                network_mode=gw_net,
                allow_domains=(),
                ttl_seconds=opts.ttl_seconds,
                worker_command=worker_cmd,
                ready_timeout_sec=opts.ready_timeout_sec,
            )
            self._resource = resource
            self._write_lease(resource, released=False)
            self._register_atexit()
            if resource.env_url:
                self._keepalive_task = asyncio.create_task(
                    self._keepalive_loop(provisioner, resource.env_url)
                )
        else:
            image = profile.resolve_gpu_image(
                task_name=task_name,
                base_image=bootstrap.base_image,
                explicit_image=opts.gpu_proxy_image,
            )
            gpu_count = max(1, self._effective_gpu_count(spec))
            cpus = int(math.ceil(float(self._effective_cpus))) if self._effective_cpus else None
            memory_gb = (
                int(math.ceil(float(self._effective_memory_mb) / 1024.0))
                if self._effective_memory_mb
                else None
            )
            shm_mb = _compose_shm_size_mb(self.environment_dir)
            shm_gb = int(math.ceil(shm_mb / 1024.0)) if shm_mb else None
            volumes = render_volume_specs(normalized_mounts)
            sanitized_name = re.sub(r"[^a-zA-Z0-9-]+", "-", f"rc-{task_name}-{uuid4().hex[:6]}")
            gpu_prov = GpuProxyProvisioner(profile.gpu_proxy)
            self._gpu_provisioner = gpu_prov
            resource = await asyncio.to_thread(
                gpu_prov.submit,
                image=image,
                volumes=volumes,
                gpus=gpu_count,
                cpus=cpus,
                memory_gb=memory_gb,
                shm_gb=shm_gb,
                ttl_seconds=opts.ttl_seconds,
                job_name=sanitized_name[:48].strip("-"),
                worker_command=worker_cmd,
            )
            self._resource = resource
            self._write_lease(resource, released=False)
            self._register_atexit()

            def _check_gpu_liveness(
                prov: GpuProxyProvisioner = gpu_prov, jid: str = resource.resource_id
            ) -> str | None:
                return prov.check_liveness(jid)

            liveness_check = _check_gpu_liveness

        self._mailbox = MailboxClient(
            host_rpc_dir,
            CONTAINER_RPC_DIR,
            liveness_check=liveness_check,
        )
        try:
            self._worker_ready_info = await self._mailbox.wait_ready(
                timeout_sec=float(opts.ready_timeout_sec)
            )
            boot_cmd = (
                f"python3 -B {CONTAINER_RPC_DIR}/bootstrap/apply_bootstrap.py "
                f"{shlex.quote(f'{CONTAINER_RPC_DIR}/bootstrap')}"
            )
            boot_res = await self._mailbox.exec(boot_cmd, cwd="/", timeout_sec=600)
            if boot_res.return_code != 0:
                detail = ((boot_res.stderr or "") + "\n" + (boot_res.stdout or "")).strip()[-1500:]
                raise RuntimeError(
                    f"Remote container bootstrap failed (exit {boot_res.return_code}): {detail}"
                )
        except BaseException:
            await self.stop(delete=True)
            raise

    def _runtime_receipt_overrides(self) -> dict[str, Any]:
        spec: PhaseRuntimeSpec | None = getattr(self, "_phase_spec", None)
        driver = self._active_driver or "cluster"
        interfaces = list(self._worker_ready_info.get("interfaces") or ())
        net_mode = self._worker_ready_info.get("network_mode")
        if (spec is not None and spec.force_no_network) or net_mode == NetworkMode.NO_NETWORK.value:
            recorded_net = "none" if interfaces == ["lo"] else str(net_mode or "unknown")
        elif net_mode == NetworkMode.ALLOWLIST.value:
            recorded_net = "allowlist"
        else:
            recorded_net = str(net_mode or "public")

        resource = self._resource
        shm_mb = _compose_shm_size_mb(self.environment_dir)
        visible_mounts = [
            mount.to_receipt_entry()
            for mount in self._active_mounts
            if mount.target not in (CONTAINER_RPC_DIR, CONTAINER_POLICY_DIR)
        ]
        return {
            "backend": f"cluster-{driver}",
            "image_id": resource.image_id if resource is not None else None,
            "network_mode": recorded_net,
            "shm_size_mb": shm_mb,
            "mounts": visible_mounts,
            "metadata": {
                "driver": driver,
                "resource_id": resource.resource_id if resource is not None else None,
                "cluster": resource.cluster if resource is not None else None,
                "pod_name": resource.pod_name if resource is not None else None,
                "node_name": resource.node_name if resource is not None else None,
                "interfaces": interfaces,
                "netns_isolated": interfaces == ["lo"],
            },
        }

    def _require_mailbox(self) -> MailboxClient:
        if self._mailbox is None:
            raise RuntimeError("Cluster sandbox environment is not started")
        return self._mailbox

    async def exec(
        self,
        command: str,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
        user: str | int | None = None,
    ) -> ExecResult:
        mailbox = self._require_mailbox()
        merged_env = strip_loopback_proxies(self._merge_env(env))
        resolved_user = self._resolve_user(user)
        result = await mailbox.exec(
            command,
            cwd=cwd or self._default_cwd,
            env=merged_env or None,
            timeout_sec=timeout_sec,
            user=resolved_user,
        )
        callback = self._output_callback()
        if callback is not None:
            if result.stdout:
                await callback(result.stdout, "stdout")
            if result.stderr:
                await callback(result.stderr, "stderr")
        return result

    async def service_exec(
        self,
        command: str,
        *,
        service: str | None = None,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
        user: str | int | None = None,
    ) -> ExecResult:
        if not self.is_main_service(service):
            raise ValueError(self._service_unsupported_message(str(service)))
        return await self.exec(command, cwd=cwd, env=env, timeout_sec=timeout_sec, user=user)

    async def service_is_dir(
        self,
        path: str,
        *,
        service: str | None = None,
        user: str | int | None = None,
    ) -> bool:
        if not self.is_main_service(service):
            raise ValueError(self._service_unsupported_message(str(service)))
        return await self.is_dir(path, user=user)

    async def stop_service(self, service: str) -> None:
        if not self.is_main_service(service):
            raise ValueError(self._service_unsupported_message(service))
        self._stopped_main = True
        await self.stop(delete=True)

    async def is_dir(self, path: str, user: str | int | None = None) -> bool:
        del user
        return await self._require_mailbox().is_dir(str(path))

    async def is_file(self, path: str, user: str | int | None = None) -> bool:
        del user
        return await self._require_mailbox().is_file(str(path))

    async def upload_file(self, source_path: Path | str, target_path: str) -> None:
        await self._require_mailbox().upload_file(source_path, str(target_path))

    async def upload_dir(self, source_dir: Path | str, target_dir: str) -> None:
        await self._require_mailbox().upload_dir(source_dir, str(target_dir))

    async def download_file(self, source_path: str, target_path: Path | str) -> None:
        await self._require_mailbox().download_file(str(source_path), target_path)

    async def download_dir(self, source_dir: str, target_dir: Path | str) -> None:
        await self._require_mailbox().download_dir(str(source_dir), target_dir)

    async def _download_dir_with_exclusions_impl(
        self,
        *,
        source_dir: str,
        target_dir: Path | str,
        exclude: list[str],
        service: str | None,
    ) -> None:
        if not self.is_main_service(service):
            raise ValueError(self._service_unsupported_message(str(service)))
        await self._require_mailbox().download_dir(str(source_dir), target_dir, exclude=exclude)

    async def stop(self, delete: bool = True) -> None:
        if self._keepalive_task is not None:
            self._keepalive_task.cancel()
            try:
                await self._keepalive_task
            except asyncio.CancelledError:
                pass
            finally:
                self._keepalive_task = None
        if delete:
            await asyncio.to_thread(self._release_resource_sync)
            self._unregister_atexit()
        else:
            if self._egress_relay is not None:
                await asyncio.to_thread(self._egress_relay.stop)
                self._egress_relay = None
            if self._mailbox is not None:
                self._mailbox.request_shutdown()
        self._mailbox = None


class EnvGatewayEnvironment(ClusterSandboxEnvironment):
    """Explicit CPU sandbox-gateway variant of `ClusterSandboxEnvironment`."""

    BACKEND_NAME = "cluster-gateway"
    DEFAULT_DRIVER = "gateway"


class GpuProxyEnvironment(ClusterSandboxEnvironment):
    """Explicit GPU job-proxy variant of `ClusterSandboxEnvironment`."""

    BACKEND_NAME = "cluster-gpu-proxy"
    DEFAULT_DRIVER = "gpu-proxy"
