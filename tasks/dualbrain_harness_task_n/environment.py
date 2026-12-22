"""CUA phase mounts on Harbor's frozen-source and read-only artifact lifecycle."""

import asyncio
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import tomllib
import tempfile
from typing import Literal

from harbor.models.task.config import NetworkMode
from pydantic import Field
from infra.asset_paths import effective_environ, resolve_asset_path
from infra.env_config import service_credentials
from infra.evaluation import write_report as write
from harbor.environments.docker.docker import DockerOptions
from harbor.environments.options import EnvironmentOptions
from infra.task_environment import PhaseRuntimeSpec, RuntimeMount, TaskDockerEnvironment

ROOT = Path(__file__).resolve().parent


SERVICE_FIELDS = (
    "GATEWAY_URL",
    "GATEWAY_AUTH_TOKEN",
    "JEV_API_URL",
    "JEV_API_KEY",
    "JEV_MODEL",
    "JEV_HTTPS_PROXY",
)


def runtime_path(task=ROOT):
    record = json.loads((task / "provenance.json").read_text())["runtime"]
    env = effective_environ()
    if env.get("CUA_RUNTIME"):
        return Path(env["CUA_RUNTIME"]).expanduser().resolve()
    if env.get("CUA_TASK_TREE"):
        return (Path(env["CUA_TASK_TREE"]).expanduser() / "assets/infer/envs").resolve()
    return resolve_asset_path(record["default_path"], env_keys=("CUA_RUNTIME",), environ=env)


def verify_runtime(task=ROOT, runtime=None):
    runtime = runtime if runtime is not None else runtime_path(task)
    result = subprocess.run(
        [
            str(runtime / "cua/bin/python"),
            "-I",
            "-B",
            str(task / "environment/check_runtime.py"),
            "--expected",
            str(task / "environment/runtime.json"),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(result.stdout)


def checked_instances(values):
    if (
        not values
        or any(type(value) is not int for value in values)
        or len(set(values)) != len(values)
        or not set(values) <= {30, 31, 32, 33}
    ):
        raise ValueError("Evaluation instances must be a unique nonempty subset of 30–33")
    return tuple(values)


class CUATaskOptions(EnvironmentOptions):
    service_models: dict[str, str] | None = None
    instances: tuple[int, ...] | None = None
    disk_reserve_gib: float = Field(default=12, ge=1.5, le=12, allow_inf_nan=False)
    site_storage_root: str | None = None
    preloaded_images_only: bool = False
    site_backend: Literal["auto", "docker", "gateway"] = "auto"
    site_tags: dict[str, str] | None = None


class CUAOptions(CUATaskOptions, DockerOptions):
    pass


async def guarded(env, awaitable, report_dir):
    """Abort this evaluation and clean only its sites if free space becomes critical."""
    if not hasattr(env, "_site_backend") or env._site_backend is None:
        return await awaitable
    operation = asyncio.create_task(awaitable)
    try:
        while not operation.done():
            await asyncio.wait({operation}, timeout=2)
            if operation.done():
                break
            available = await asyncio.to_thread(
                env._site_backend.available_bytes, env._site_manager.main
            )
            if available < 1024**3:
                write(
                    report_dir / "disk-abort.json",
                    {"available_bytes": available, "threshold_bytes": 1024**3},
                )
                env._site_manager.closing.set()
                await asyncio.to_thread(env._site_manager.cleanup, interrupt=True)
                # Collection then stops the browser/harness writers.
                await env.exec(command=env.COLLECT_COMMAND, timeout_sec=200, user="root")
                raise RuntimeError("Evaluation stopped because Docker disk fell below 1 GiB")
        return await operation
    finally:
        if not operation.done():
            operation.cancel()
        await asyncio.gather(operation, return_exceptions=True)


class CUATaskMixin:
    """Backend-agnostic CUA phase sources, adapter freezing, env, and runtime checks."""

    _site_manager = None
    task_options_model = CUATaskOptions

    def __init__(
        self,
        *args,
        instances=None,
        disk_reserve_gib=12,
        site_storage_root=None,
        preloaded_images_only=False,
        service_models=None,
        site_backend="auto",
        site_tags=None,
        **kwargs,
    ):
        self.evaluation_instances = checked_instances(
            instances if instances is not None else [30, 31, 32, 33]
        )
        if not math.isfinite(disk_reserve_gib) or not 1.5 <= disk_reserve_gib <= 12:
            raise ValueError("Disk reserve must be between 1.5 and 12 GiB")
        self.evaluation_disk_reserve = int(disk_reserve_gib * 1024**3)
        self.site_storage_root = Path(site_storage_root).resolve() if site_storage_root else None
        self.preloaded_images_only = preloaded_images_only
        self._requested_service_models = service_models
        self._requested_site_backend = site_backend
        self._requested_site_tags = dict(site_tags) if site_tags else None
        self._site_backend = None
        self._site_catalog = None
        super().__init__(
            *args,
            instances=instances,
            service_models=service_models,
            disk_reserve_gib=disk_reserve_gib,
            site_storage_root=str(self.site_storage_root) if self.site_storage_root else None,
            preloaded_images_only=preloaded_images_only,
            site_backend=site_backend,
            site_tags=site_tags,
            **kwargs,
        )

    def _resolved_site_backend(self) -> str:
        requested = getattr(self, "_requested_site_backend", "auto")
        if requested in ("docker", "gateway"):
            return requested
        if isinstance(self, TaskDockerEnvironment):
            return "docker"
        if hasattr(self, "_get_profile"):
            return "gateway"
        return "docker"

    def _prepare_task_phase_sources(self, sources):
        sources = dict(super()._prepare_task_phase_sources(sources))
        task = self.environment_dir.parent
        receipt = self.trial_paths.trial_dir / "runtime-inputs.json"
        expected_backend = self._resolved_site_backend()
        if receipt.exists():
            paths = json.loads(receipt.read_text())
        else:
            provenance = json.loads((task / "provenance.json").read_text())
            paths = {
                "site_backend": expected_backend,
                "runtime": str(runtime_path(task)),
            }
            if expected_backend == "docker":
                tree = resolve_asset_path(
                    provenance["external_sources"]["evaluator"]["default_path"],
                    env_keys=("CUA_TASK_TREE",),
                )
                paths["images"] = str(
                    resolve_asset_path(
                        tree / "assets/infer/webarena-verified/images",
                        env_keys=("CUA_DOCKER_IMAGES",),
                    )
                )
        if paths.get("site_backend") != expected_backend:
            raise ValueError("This trial used another website backend; start a new versioned trial")
        runtime = Path(paths["runtime"])
        verify_runtime(task, runtime)
        requested_models = (
            self.options.service_models
            if hasattr(self, "options")
            else getattr(self, "_requested_service_models", None)
        )
        if requested_models is not None:
            if paths.get("service_models", requested_models) != requested_models:
                raise ValueError("Requested service models differ from the frozen trial")
            paths["service_models"] = dict(requested_models)
        service_credentials(
            self,
            paths,
            SERVICE_FIELDS,
            model_defaults={
                "SLOW_BRAIN_MODEL": tomllib.loads((task / "task.toml").read_text())["metadata"][
                    "slow_brain_model"
                ],
                "JEV_MODEL": None,
            },
        )
        if not receipt.exists():
            receipt.write_text(json.dumps(paths, indent=2) + "\n")
        self._runtime_path = runtime
        self._image_path = Path(paths["images"]) if paths.get("images") else None
        # Pin the local scoring adaptation for both phases of this trial too.
        # Harbor jobs_dir may be relative; Compose resolves bind sources against
        # its environment directory, so every host adapter mount must be absolute.
        adapter_dir = (self.trial_paths.trial_dir / "scoring-adapter").resolve()
        adapter_dir.mkdir(exist_ok=True)
        adapter = adapter_dir / "score.py"
        identity = adapter_dir / "identity.json"
        if not adapter.exists():
            data = (task / "environment/score.py").read_bytes()
            adapter.write_bytes(data)
            identity.write_text(
                json.dumps(
                    {
                        "sha256": hashlib.sha256(data).hexdigest(),
                        "protocol": "cua-site-addresses-v3",
                    }
                )
                + "\n"
            )
        if (
            hashlib.sha256(adapter.read_bytes()).hexdigest()
            != json.loads(identity.read_text())["sha256"]
        ):
            raise ValueError("Frozen scoring adapter changed")
        site_adapter = (self.trial_paths.trial_dir / "site-adapter").resolve()
        site_adapter.mkdir(exist_ok=True)
        site_identity = site_adapter / "identity.json"
        site_files = [
            "docker_sites.py",
            *[
                "environment/" + name
                for name in (
                    "docker_sites_client.py",
                    "site-images.json",
                    "sites_up.sh",
                    "sites_down.sh",
                    "load_images.sh",
                )
            ],
        ]
        if not site_identity.exists():
            identities = {}
            for name in site_files:
                data = (task / name).read_bytes()
                (site_adapter / Path(name).name).write_bytes(data)
                identities[Path(name).name] = hashlib.sha256(data).hexdigest()
            site_identity.write_text(json.dumps(identities, indent=2) + "\n")
        for name, expected in json.loads(site_identity.read_text()).items():
            if hashlib.sha256((site_adapter / name).read_bytes()).hexdigest() != expected:
                raise ValueError("Frozen Docker site adapter changed")
        self._site_adapter = site_adapter
        sources.update(
            HB_TASK_RUNTIME=str(runtime),
            HB_TASK_CREDENTIALS_DIR=str(Path(paths["credentials"]).parent),
            HB_TASK_SCORING_ADAPTER_DIR=str(adapter_dir),
            HB_TASK_SITES_DIR=str(site_adapter),
        )
        if self._site_manager:
            if hasattr(self._site_manager, "control_path"):
                sources["HB_TASK_SITE_CONTROL"] = str(self._site_manager.control_path)
            else:
                sources["HB_TASK_SITE_CONTROL"] = self._site_manager.socket_dir.name
        return sources

    def _build_phase_spec(self, *, source_vars=None):
        spec = super()._build_phase_spec(source_vars=source_vars)
        if self._resolved_site_backend() == "gateway":
            # Gateway site control exchanges atomic JSON files inside /run/cua-sites.
            adjusted = tuple(
                RuntimeMount(
                    source=m.source,
                    target=m.target,
                    read_only=False if m.target == "/run/cua-sites" else m.read_only,
                )
                for m in spec.mounts
            )
            return PhaseRuntimeSpec(
                phase=spec.phase,
                source_vars=spec.source_vars,
                mounts=adjusted,
                env=spec.env,
                gpu=spec.gpu,
                network_mode=spec.network_mode,
                force_no_network=spec.force_no_network,
                build_args=spec.build_args,
            )
        return spec

    def _phase_bootstrap_extra_commands(self):
        if self._resolved_site_backend() != "gateway":
            return ()
        # Prebuilt generic images may omit Chromium's shared libraries installed in CUA's Dockerfile.
        # Check with ldd and install only missing libs idempotently before entrypoint runs.
        return (
            "CHROME=/opt/task-tree/assets/infer/envs/ms-playwright/chromium-1117/chrome-linux/chrome; "
            'if [ -x "$CHROME" ] && [ "$(ldd "$CHROME" 2>/dev/null | grep -c "not found")" -gt 0 ]; then '
            "rm -f /etc/apt/sources.list.d/*.list /etc/apt/sources.list.d/*.sources 2>/dev/null || true; "
            'MIRROR="${APT_MIRROR:-http://mirrors.tuna.tsinghua.edu.cn/ubuntu}"; '
            'printf "deb %s noble main universe\\ndeb %s noble-updates main universe\\n'
            'deb %s noble-security main universe\\n" "$MIRROR" "$MIRROR" "$MIRROR" > /etc/apt/sources.list; '
            "apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends "
            "libnss3 libnspr4 libatk1.0-0t64 libatk-bridge2.0-0t64 libcups2t64 libdrm2 libxkbcommon0 "
            "libatspi2.0-0t64 libxcomposite1 libxdamage1 libxfixes3 libxrandr2 libgbm1 libpango-1.0-0 "
            "libcairo2 libasound2t64 libx11-6 libxcb1 libxext6; fi",
        )

    async def prepare_evaluation_sites(self):
        for instance in self.evaluation_instances:
            await asyncio.to_thread(
                self._site_manager.reset, instance, list(self._site_catalog["sites"])
            )

    async def start(self, force_build=False):
        if self._resolved_site_backend() == "gateway" and not isinstance(
            self, TaskDockerEnvironment
        ):
            from tasks.dualbrain_harness_task_n.gateway_sites import GatewaySiteManager

            await asyncio.to_thread(self._prepare_phase_sources)
            catalog = json.loads((self._site_adapter / "site-images.json").read_text())
            self._site_catalog = catalog
            ttl = 18000
            if hasattr(self, "_cluster_options"):
                ttl = max(14400, int(self._cluster_options().ttl_seconds))
            self._site_manager = GatewaySiteManager(
                self.trial_paths.trial_dir,
                self.phase,
                catalog,
                profile=self._get_profile(),
                site_tags=self._requested_site_tags,
                ttl_seconds=ttl,
            )
            if self.phase == "test":
                self._site_manager.allowed = self.evaluation_instances
            try:
                await super().start(force_build=force_build)
            except BaseException:
                try:
                    await asyncio.shield(self.stop())
                except Exception:
                    pass
                raise
            return
        await super().start(force_build=force_build)

    async def stop(self, delete=True):
        if self._resolved_site_backend() == "gateway" and not isinstance(
            self, TaskDockerEnvironment
        ):
            cleanup_error = None
            try:
                if self._site_manager is not None and getattr(self, "_mailbox", None) is not None:
                    try:
                        result = await super().exec(
                            command=self.COLLECT_COMMAND, timeout_sec=200, user="root"
                        )
                        if result.return_code:
                            raise RuntimeError("CUA processes or websites did not clean up")
                    except Exception as exc:
                        cleanup_error = exc
                        report = (
                            self.trial_paths.trial_dir
                            / "environment"
                            / self.phase
                            / "cleanup-error.json"
                        )
                        report.parent.mkdir(parents=True, exist_ok=True)
                        report.write_text(
                            json.dumps({"error_type": type(exc).__name__, "completed": False})
                            + "\n"
                        )
            finally:
                if self._site_manager is not None:
                    try:
                        await asyncio.to_thread(self._site_manager.close)
                    except Exception as exc:
                        cleanup_error = exc
                        report = (
                            self.trial_paths.trial_dir
                            / "environment"
                            / self.phase
                            / "cleanup-error.json"
                        )
                        report.parent.mkdir(parents=True, exist_ok=True)
                        report.write_text(
                            json.dumps({"error_type": type(exc).__name__, "completed": False})
                            + "\n"
                        )
                    finally:
                        self._site_manager = None
                await super().stop(delete=delete)
                if hasattr(self, "_runtime_path"):
                    await asyncio.to_thread(
                        verify_runtime, self.environment_dir.parent, self._runtime_path
                    )
            if cleanup_error:
                raise RuntimeError(
                    "CUA cleanup failed; see environment cleanup-error.json"
                ) from cleanup_error
            return
        await super().stop(delete=delete)

    def _phase_network_mode(self):
        mode = super()._phase_network_mode()
        if mode != NetworkMode.PUBLIC:
            raise ValueError(
                "CUA research and verifier require public network access to the declared services"
            )
        return mode

    def _phase_env(self):
        return {
            "SLOW_BRAIN_MODEL": getattr(self, "_service_models", {}).get(
                "SLOW_BRAIN_MODEL", "glm-5.3-flash"
            ),
            "WA_SITES_MODE": "docker",
            "CUA_SITE_NAMESPACE": "cua-"
            + hashlib.sha256(str(self.trial_paths.trial_dir.resolve()).encode()).hexdigest()[:12]
            + "-"
            + self.phase,
            "HIDDEN_INSTANCES": " ".join(map(str, self.evaluation_instances)),
            "CUA_ALLOWED": "0 1 2 3"
            if self.phase == "research"
            else " ".join(map(str, self.evaluation_instances)),
            "CUA_PHASE": self.phase,
        }

    async def _check_runtime(self, report_dir):
        result = await self.exec(command="cat /opt/runtime-observed.json", timeout_sec=30)
        if result.return_code:
            raise RuntimeError("CUA runtime readiness check did not complete")
        actual = json.loads(result.stdout)
        previous = self.trial_paths.trial_dir / "environment/research/runtime.json"
        if self.phase == "test" and previous.is_file():
            if json.loads(previous.read_text()).get("services") != actual.get("services"):
                raise RuntimeError(
                    "CUA model aliases or endpoints changed between research and scoring"
                )
        (report_dir / "runtime.json").write_text(result.stdout)


class CUAEnvironment(CUATaskMixin, TaskDockerEnvironment):
    options_model = CUAOptions

    async def prepare_evaluation_sites(self):
        for instance in self.evaluation_instances:
            await asyncio.to_thread(
                self._site_manager.reset, instance, list(self._site_catalog["sites"])
            )

    async def start(self, force_build=False):
        await asyncio.to_thread(self._prepare_compose_sources)
        spec = importlib.util.spec_from_file_location(
            "frozen_cua_docker_sites", self._site_adapter / "docker_sites.py"
        )
        backend = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(backend)
        catalog = json.loads((self._site_adapter / "site-images.json").read_text())
        self._site_backend, self._site_catalog = backend, catalog
        self._site_manager = backend.SiteManager(self.trial_paths.trial_dir, self.phase, catalog)
        try:
            await super().start(force_build=force_build)
        except BaseException:
            try:
                await asyncio.shield(self.stop())
            except Exception:
                # stop() records cleanup failures; preserve the preparation error.
                pass
            raise

    async def _ensure_site_images(self):
        if self.preloaded_images_only:
            for item in self._site_catalog["sites"].values():
                result = await asyncio.to_thread(
                    self._site_backend.docker, "image", "inspect", item["image_id"]
                )
                if json.loads(result.stdout)[0]["Id"] != item["image_id"]:
                    raise ValueError("Website image identity mismatch")
            if (
                await asyncio.to_thread(self._site_backend.available_bytes, self._site_manager.main)
                < self.evaluation_disk_reserve
            ):
                raise RuntimeError("Docker disk has less than the recorded evaluation reserve")
            return
        await asyncio.to_thread(
            self._site_backend.ensure_images,
            self._image_path,
            self._site_catalog,
            self.trial_paths.trial_dir / "environment" / self.phase / "image-load.log",
            self._site_manager.main,
            reserve_bytes=self.evaluation_disk_reserve,
        )

    async def _check_runtime(self, report_dir):
        await super()._check_runtime(report_dir)
        if self._site_manager:
            if self.phase == "test":
                self._site_manager.allowed = self.evaluation_instances
            self._site_manager.minimum_free_bytes = self.evaluation_disk_reserve
            if self.site_storage_root:
                self._site_manager.storage_root = Path(
                    tempfile.mkdtemp(
                        prefix=self._site_manager.namespace + "-", dir=self.site_storage_root
                    )
                )
            container = await self._run_docker_compose_command(["ps", "-q", "main"])
            await asyncio.to_thread(self._site_manager.configure, container.stdout.strip())
            await self._ensure_site_images()

    async def stop(self, delete=True):
        cleanup_error = None
        try:
            if self._overlay_path:
                try:
                    # Stop writers before removing this phase's websites.
                    result = await super().exec(
                        command=self.COLLECT_COMMAND, timeout_sec=200, user="root"
                    )
                    if result.return_code:
                        raise RuntimeError("CUA processes or websites did not clean up")
                except Exception as exc:
                    cleanup_error = exc
                    report = (
                        self.trial_paths.trial_dir
                        / "environment"
                        / self.phase
                        / "cleanup-error.json"
                    )
                    report.parent.mkdir(parents=True, exist_ok=True)
                    report.write_text(
                        json.dumps({"error_type": type(exc).__name__, "completed": False}) + "\n"
                    )
        finally:
            if self._site_manager:
                try:
                    await asyncio.to_thread(self._site_manager.close)
                except Exception as exc:
                    cleanup_error = exc
                    report = (
                        self.trial_paths.trial_dir
                        / "environment"
                        / self.phase
                        / "cleanup-error.json"
                    )
                    report.parent.mkdir(parents=True, exist_ok=True)
                    report.write_text(
                        json.dumps({"error_type": type(exc).__name__, "completed": False}) + "\n"
                    )
                finally:
                    self._site_manager = None
            await super().stop(delete=delete)
            if hasattr(self, "_runtime_path"):
                await asyncio.to_thread(
                    verify_runtime, self.environment_dir.parent, self._runtime_path
                )
        if cleanup_error:
            raise RuntimeError(
                "CUA cleanup failed; see environment cleanup-error.json"
            ) from cleanup_error
