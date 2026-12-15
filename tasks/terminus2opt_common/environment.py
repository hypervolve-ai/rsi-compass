"""Harbor Docker environment adapter for Terminus2OPT tasks (isolated research + verifier)."""

from __future__ import annotations

import asyncio
from pathlib import Path
import shutil

from harbor.environments.base import ExecResult
from harbor.environments.docker.docker import DockerOptions

from infra.env_config import current_environment
from infra.task_environment import TaskDockerEnvironment

from . import exchange
from .assets import verify_prepared_assets
from .docker_runner import resolve_service_endpoints
from .evaluate import PhaseEvaluator
from .paths import asset_root, seed_dir
from .protocol import InvalidSubmission, candidate_digest, publish, snapshot_candidate
from .spec import OUTER_BASE_IMAGE, SEED_SHA256, Terminus2OptSpec


class Terminus2OptOptions(DockerOptions):
    assets: Path | None = None
    network: str | None = None
    dev_concurrency: int | None = None
    val_concurrency: int | None = None
    research_seconds: int | None = None
    final_seconds: int | None = None
    seed_dev_cache: Path | None = None
    seed_val_cache: Path | None = None


class Terminus2OptEnvironment(TaskDockerEnvironment):
    """Harbor adapter exposing only Dev via host exchange during research and Val in verifier."""

    SPEC: Terminus2OptSpec | None = None
    options_model = Terminus2OptOptions
    COLLECT_COMMAND = "true # collect Terminus2OPT harness"

    def __init__(
        self,
        *args,
        assets: Path | None = None,
        network: str | None = None,
        dev_concurrency: int | None = None,
        val_concurrency: int | None = None,
        research_seconds: int | float | None = None,
        final_seconds: int | float | None = None,
        seed_dev_cache: Path | None = None,
        seed_val_cache: Path | None = None,
        **kwargs,
    ) -> None:
        if self.SPEC is None:
            raise TypeError("Terminus2OptEnvironment subclasses must define SPEC")
        self.assets_override = Path(assets) if assets is not None else None
        self.network = network or self.SPEC.default_network
        self.dev_concurrency = dev_concurrency or self.SPEC.default_dev_concurrency
        self.val_concurrency = val_concurrency or self.SPEC.default_val_concurrency
        self.research_seconds = int(research_seconds or self.SPEC.research_seconds)
        self.final_seconds = int(final_seconds or self.SPEC.verifier_seconds)
        self.seed_dev_cache = Path(seed_dev_cache) if seed_dev_cache is not None else None
        self.seed_val_cache = Path(seed_val_cache) if seed_val_cache is not None else None
        self.server: asyncio.Task | None = None
        self.research_stopped = False
        self.assets_dir: Path | None = None
        self.exchange_dir: Path | None = None
        super().__init__(
            *args,
            assets=assets,
            network=network,
            dev_concurrency=dev_concurrency,
            val_concurrency=val_concurrency,
            research_seconds=research_seconds,
            final_seconds=final_seconds,
            seed_dev_cache=seed_dev_cache,
            seed_val_cache=seed_val_cache,
            **kwargs,
        )

    def _prepare_compose_sources(self) -> None:
        # Terminus2OPT tasks have no external task tree (`provenance.json` intentionally omits
        # `external_sources`); calling TaskDockerEnvironment._prepare_compose_sources() would invoke
        # snapshot_sources() and raise KeyError. Replicate only the phase artifact storage setup and
        # verify the task's own digest-checked asset directory.
        assert self.SPEC is not None
        self._compose_sources = {}
        trial = self.trial_paths.trial_dir.resolve()
        storage = trial / ("verifier-inputs" if self.phase == "test" else "live-storage")
        for name in ("work", "output"):
            source = storage / name
            if source.is_symlink():
                raise ValueError(f"Artifact storage cannot be a symlink: {source}")
            source.mkdir(parents=True, exist_ok=True)
            self._compose_sources["HB_TASK_" + name.upper() + "_DIR"] = str(source.resolve())
            if self.phase == "test":
                self._artifact_inputs["/app/" + name] = source.resolve()

        self.assets_dir = asset_root(self.SPEC, self.assets_override)
        verify_prepared_assets(self.SPEC, self.assets_dir)

        self.exchange_dir = trial / "t2opt-exchange" / self.phase
        exchange.create(self.exchange_dir)
        self._compose_sources.update(
            {
                "HB_TASK_T2OPT_IN": str(self.exchange_dir / "in"),
                "HB_TASK_T2OPT_OUT": str(self.exchange_dir / "out"),
                "HB_TASK_TESTS_DIR": str((self.SPEC.root / "tests").resolve()),
            }
        )
        if self.phase == "research":
            src_seed = seed_dir()
            actual_sha = candidate_digest(src_seed)
            if actual_sha != SEED_SHA256:
                raise ValueError(f"Seed SHA-256 mismatch: {actual_sha} != {SEED_SHA256}")
            harness = trial / "live-storage/work/harness"
            if not harness.exists():
                shutil.copytree(src_seed, harness)
            for path in (
                harness.parent,
                harness,
                *harness.rglob("*"),
                trial / "live-storage/output",
            ):
                path.chmod(path.stat().st_mode | 0o222)

    def _runtime_overlay(self) -> dict:
        overlay = super()._runtime_overlay()
        timeout = int(self.final_seconds if self.phase == "test" else self.research_seconds)
        main = overlay["services"]["main"]
        main["environment"] = {"HB_T2OPT_WAIT_SEC": str(timeout)}
        main["build"] = {"args": {"HB_T2OPT_BASE": OUTER_BASE_IMAGE}}
        return overlay

    async def _check_runtime(self, report_dir: Path) -> None:
        assert self.SPEC is not None
        assert self.assets_dir is not None
        assert self.exchange_dir is not None
        probe = await self.exec(
            "test -r /opt/exchange.py && test -w /run/hb-t2opt/in", timeout_sec=20
        )
        if probe.return_code:
            raise RuntimeError("Terminus2OPT evaluation exchange is not mounted")
        endpoints = resolve_service_endpoints(dict(current_environment()))
        evaluator = PhaseEvaluator(
            self.SPEC,
            self.trial_paths.trial_dir.resolve(),
            self.phase,
            self.exchange_dir,
            self.assets_dir,
            self.network,
            self.dev_concurrency,
            self.val_concurrency,
            endpoints,
            seed_dev_cache=self.seed_dev_cache,
            seed_val_cache=self.seed_val_cache,
        )
        self.server = asyncio.create_task(exchange.serve(self.exchange_dir, evaluator))

    async def _close_server(self) -> None:
        if self.server is not None:
            self.server.cancel()
            try:
                await self.server
            except asyncio.CancelledError:
                pass
            finally:
                self.server = None

    async def _collect_research(self) -> ExecResult:
        receipt = self.trial_paths.trial_dir / "environment/research/collection.json"
        try:
            await self._close_server()
            if not self.research_stopped:
                await self.stop_service("main")
                self.research_stopped = True
            return ExecResult(return_code=0)
        finally:
            receipt.parent.mkdir(parents=True, exist_ok=True)
            publish(receipt, {"completed": self.research_stopped})

    async def service_is_dir(self, path, *, service=None, user=None):
        if self.research_stopped and str(path) == "/app/output" and service in (None, "main"):
            return True
        return await super().service_is_dir(path, service=service, user=user)

    async def download_dir(self, source_dir, target_dir):
        if self.research_stopped and str(source_dir) == "/app/output":
            await asyncio.to_thread(self._download_submission, Path(target_dir))
            return
        await super().download_dir(source_dir, target_dir)

    def _download_submission(self, target: Path) -> None:
        target.mkdir(parents=True, exist_ok=True)
        trial = self.trial_paths.trial_dir.resolve()
        try:
            snapshot_candidate(trial / "live-storage/output", Path("harness"), target / "harness")
        except InvalidSubmission as error:
            publish(trial / "environment/research/invalid-output.json", {"error": str(error)})

    async def upload_dir(self, source_dir, target_dir):
        await super().upload_dir(source_dir, target_dir)
        if self.phase == "test" and str(target_dir) == "/app/output":
            trial = self.trial_paths.trial_dir.resolve()
            receipt = trial / "environment/test/collected-output.json"
            publish(receipt, {"output": str(self._artifact_inputs["/app/output"])})

    async def stop(self, delete: bool = True):
        try:
            await self._close_server()
        finally:
            await super().stop(delete=delete)
