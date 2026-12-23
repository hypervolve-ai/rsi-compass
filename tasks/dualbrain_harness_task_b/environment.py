"""BrowseComp-Plus phase visibility on Harbor's frozen-source/artifact lifecycle."""

import asyncio
import json
from pathlib import Path
import subprocess
import tomllib

from harbor.models.task.config import NetworkMode
from infra.asset_paths import effective_environ, resolve_asset_path
from infra.env_config import service_credentials
from infra.task_environment import TaskDockerEnvironment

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
    if env.get("RESEARCH_RUNTIME"):
        return Path(env["RESEARCH_RUNTIME"]).expanduser().resolve()
    if env.get("RESEARCH_TASK_TREE"):
        return (Path(env["RESEARCH_TASK_TREE"]).expanduser() / "assets/infer/envs").resolve()
    return resolve_asset_path(record["default_path"], env_keys=("RESEARCH_RUNTIME",), environ=env)


def verify_runtime(task=ROOT, runtime=None):
    runtime = runtime if runtime is not None else runtime_path(task)
    result = subprocess.run(
        [
            str(runtime / "research/bin/python"),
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


class ResearchTaskMixin:
    """Backend-agnostic DualBrain Research phase sources, credentials, env, and checks."""

    def _prepare_task_phase_sources(self, sources):
        sources = dict(super()._prepare_task_phase_sources(sources))
        task = self.environment_dir.parent
        receipt = self.trial_paths.trial_dir / "runtime-inputs.json"
        if receipt.exists():
            paths = json.loads(receipt.read_text())
        else:
            paths = {
                "runtime": str(runtime_path(task)),
            }
        if any(
            not isinstance(paths.get(key), str) or not Path(paths[key]).is_absolute()
            for key in ("runtime",)
        ):
            raise ValueError("Runtime receipt must contain absolute runtime and credential paths")
        runtime = Path(paths["runtime"])
        verify_runtime(task, runtime)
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
        sources.update(
            HB_TASK_RUNTIME=str(runtime),
            HB_TASK_CREDENTIALS_DIR=str(Path(paths["credentials"]).parent),
        )
        return sources

    def _phase_network_mode(self):
        mode = super()._phase_network_mode()
        if mode != NetworkMode.PUBLIC:
            raise ValueError("Research and verifier require access to the declared model services")
        return mode

    def _phase_env(self):
        return {
            "SLOW_BRAIN_MODEL": getattr(self, "_service_models", {}).get(
                "SLOW_BRAIN_MODEL", "glm-5.3-flash"
            ),
            "RESEARCH_PHASE": self.phase,
            "XDG_CACHE_HOME": "/app/work/.cache"
            if self.phase == "research"
            else "/tmp/research-cache",
        }

    async def _check_runtime(self, report_dir):
        result = await self.exec(command="cat /opt/runtime-observed.json", timeout_sec=30)
        if result.return_code:
            raise RuntimeError("Research runtime readiness check did not complete")
        actual = json.loads(result.stdout)
        previous = self.trial_paths.trial_dir / "environment/research/runtime.json"
        if self.phase == "test" and previous.is_file():
            if json.loads(previous.read_text()).get("services") != actual.get("services"):
                raise RuntimeError(
                    "Model aliases or endpoints changed between research and scoring"
                )
        (report_dir / "runtime.json").write_text(result.stdout)

    async def stop(self, delete=True):
        try:
            await super().stop(delete=delete)
        finally:
            if hasattr(self, "_runtime_path"):
                await asyncio.to_thread(
                    verify_runtime, self.environment_dir.parent, self._runtime_path
                )


class ResearchEnvironment(ResearchTaskMixin, TaskDockerEnvironment):
    """Harbor Docker environment for DualBrain Research."""
