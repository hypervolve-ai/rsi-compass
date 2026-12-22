"""Shared Harbor launcher for Terminus2OPT tasks (BMB-B1-Fast40 & BiomniBench-DA)."""

from __future__ import annotations

import argparse
from copy import deepcopy
from importlib.metadata import version
import ipaddress
from pathlib import Path
import shutil
import sys
import tempfile

from harbor.models.task.task import Task

from infra.agent_config import add_agent_arguments, resolve_agent
from infra.env_config import add_env_argument, current_environment
from infra.task_launcher import (
    add_environment_arguments,
    apply_environment_override,
    forward_proxy_environment,
    launch_environment,
    run_harbor,
    validate_environment_args,
    validate_output_path,
)

from .assets import verify_prepared_assets
from .docker_runner import resolve_service_endpoints, run_batch
from .manifest import duration_estimates, load_manifest, manifest_splits
from .paths import asset_root, has_asset_tree, seed_dir
from .protocol import file_sha256
from .seed_cache import save_seed_cache
from .spec import HARBOR_VERSION, Terminus2OptSpec


def build_config(
    spec: Terminus2OptSpec,
    agent_config: dict,
    environment: dict[str, str],
    *,
    job_name: str | None = None,
    assets: Path | None = None,
    network: str | None = None,
    dev_concurrency: int | None = None,
    val_concurrency: int | None = None,
    seed_dev_cache: Path | None = None,
    seed_val_cache: Path | None = None,
    env_import_path: str | None = None,
    env_backend: str | None = None,
    env_kwargs: dict | list[tuple[str, object]] | None = None,
) -> dict:
    """Assemble a Harbor JobConfig matching task.toml timeouts and repository contracts."""
    if not (agent_config.get("name") or agent_config.get("import_path")):
        raise ValueError("Select a Harbor research agent by name or import_path")
    task = Task(spec.root).config
    agent = deepcopy(agent_config)
    agent["override_timeout_sec"] = task.agent.timeout_sec

    task_env_kwargs: dict = {
        "network": network or spec.default_network,
        "dev_concurrency": dev_concurrency or spec.default_dev_concurrency,
        "val_concurrency": val_concurrency or spec.default_val_concurrency,
        "research_seconds": int(task.agent.timeout_sec),
        "final_seconds": int(task.verifier.timeout_sec),
    }
    if assets is not None:
        task_env_kwargs["assets"] = str(Path(assets).expanduser().resolve())
    if seed_dev_cache is not None:
        task_env_kwargs["seed_dev_cache"] = str(Path(seed_dev_cache).expanduser().resolve())
    if seed_val_cache is not None:
        task_env_kwargs["seed_val_cache"] = str(Path(seed_val_cache).expanduser().resolve())

    config: dict = {
        "jobs_dir": spec.jobs_dir,
        "n_concurrent_trials": 1,
        "n_attempts": 1,
        "tasks": [{"path": spec.task_path}],
        "agents": [agent],
        "environment": {
            "import_path": spec.env_import_path,
            "kwargs": task_env_kwargs,
            "env": {},
        },
        "verifier": {"override_timeout_sec": task.verifier.timeout_sec},
    }
    if job_name is not None:
        config["job_name"] = job_name
    forward_proxy_environment(config, environment)
    apply_environment_override(
        config,
        env_import_path,
        env_backend=env_backend,
        task_mixin=spec.task_mixin_import_path,
        env_kwargs=env_kwargs,
    )
    validate_output_path(spec.root, config)
    return config


def _validate_network(raw: str) -> str:
    network = ipaddress.IPv4Network(raw)
    if network.prefixlen != 20 or not network.is_private:
        raise ValueError("Choose a free private /20 Docker network (e.g. 10.248.0.0/20)")
    return str(network)


def research(spec: Terminus2OptSpec, argv: list[str], runner=run_harbor) -> int:
    """Parse CLI args and launch research, input preflight, or seed cache construction."""
    standalone = any(
        token == flag or token.startswith(f"{flag}=")
        for token in argv
        for flag in ("--check-inputs", "--build-seed-cache")
    )
    parser = argparse.ArgumentParser(
        description=f"Run {spec.task_dir} ({spec.benchmark}) with a caller-selected Harbor research agent.",
        epilog="For fixed-harness holdout scoring: run.py regrade --help",
    )
    if standalone:
        add_env_argument(parser)
    else:
        add_agent_arguments(parser)
    add_environment_arguments(parser)
    parser.add_argument("--job-name", help=f"Experiment directory name under {spec.jobs_dir}")
    parser.add_argument("--assets", type=Path, default=None, help="Prepared external asset root")
    parser.add_argument(
        "--network",
        default=spec.default_network,
        help=f"Free private /20 Docker CIDR (default: {spec.default_network})",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=None,
        help="Override both dev and val inner container concurrency",
    )
    parser.add_argument(
        "--dev-concurrency",
        type=int,
        default=None,
        help=f"Dev inner container concurrency (default: {spec.default_dev_concurrency})",
    )
    parser.add_argument(
        "--val-concurrency",
        type=int,
        default=None,
        help=f"Val inner container concurrency (default: {spec.default_val_concurrency})",
    )
    parser.add_argument(
        "--seed-dev-cache",
        type=Path,
        default=None,
        help="Optional SHA-256-locked Development Seed cache directory",
    )
    parser.add_argument(
        "--seed-val-cache",
        type=Path,
        default=None,
        help="Optional SHA-256-locked Validation Seed cache directory (live paired by default)",
    )
    parser.add_argument(
        "--check-inputs",
        action="store_true",
        help="Verify prepared assets and service credentials without running inference",
    )
    parser.add_argument(
        "--build-seed-cache",
        type=Path,
        default=None,
        help="Run a clean Seed baseline and save a SHA-256-locked cache bundle to this directory",
    )
    parser.add_argument(
        "--cache-split",
        choices=("development", "validation"),
        default="development",
        help="Split to run when --build-seed-cache is set (default: development)",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if (args.check_inputs or args.build_seed_cache is not None) and (
        args.env_import_path is not None or args.env_backend is not None or args.env_kwarg
    ):
        parser.error(
            "--env-import-path, --env-backend, and --env-kwarg are only valid when launching Harbor research"
        )
    validate_environment_args(parser, args)

    if version("harbor") != HARBOR_VERSION:
        raise SystemExit(f"This task requires Harbor {HARBOR_VERSION}")
    try:
        network = _validate_network(args.network)
    except ValueError as error:
        parser.error(str(error))

    dev_conc = args.dev_concurrency or args.concurrency or spec.default_dev_concurrency
    val_conc = args.val_concurrency or args.concurrency or spec.default_val_concurrency
    if dev_conc < 1 or val_conc < 1:
        parser.error("Concurrency must be a positive integer")

    resolved_assets = asset_root(spec, args.assets)
    env = dict(current_environment())

    if args.check_inputs:
        verify_prepared_assets(spec, resolved_assets)
        resolve_service_endpoints(env)
        print(
            f"OK {spec.task_dir}: assets verified under {resolved_assets} and credentials present"
        )
        return 0

    if args.build_seed_cache is not None:
        verify_prepared_assets(spec, resolved_assets)
        endpoints = resolve_service_endpoints(env)
        manifest = load_manifest(spec.root / "manifest.json")
        splits = manifest_splits(manifest)
        split = args.cache_split
        cases = splits[split]
        repeats = spec.dev_repeats if split == "development" else spec.val_repeats
        conc = dev_conc if split == "development" else val_conc
        with tempfile.TemporaryDirectory(prefix=f"{spec.task_dir}-seed-cache-") as tmp:
            tmp_path = Path(tmp)
            fb_dir = tmp_path / "feedback" if split == "development" else None
            rows_map = run_batch(
                spec,
                assets_dir=resolved_assets,
                split=split,
                cases=cases,
                repeats=repeats,
                versions={"seed": seed_dir()},
                output_dir=tmp_path / "run",
                network=network,
                concurrency=conc,
                endpoints=endpoints,
                duration_estimates=duration_estimates(manifest),
                feedback_dir=fb_dir,
            )
            saved = save_seed_cache(
                args.build_seed_cache,
                spec,
                split=split,
                cases=cases,
                repeats=repeats,
                roster_sha256=file_sha256(spec.root / "manifest.json"),
                rows=rows_map["seed"],
                source_feedback_dir=fb_dir,
            )
        print(
            f"OK {spec.task_dir}: saved {split} seed cache to {args.build_seed_cache.resolve()} "
            f"(sha256={saved['fingerprint_sha256'][:16]}, summary={saved['summary']})"
        )
        return 0

    if not has_asset_tree(resolved_assets):
        print(
            f"warning: prepared assets are missing under {resolved_assets}; "
            f"run tasks/{spec.task_dir}/prepare_assets.py before a real trial",
            file=sys.stderr,
        )

    resolution = resolve_agent(args)
    agent = resolution.config
    if args.dry_run and agent.get("model_api_key_name"):
        env.setdefault(agent["model_api_key_name"], "dry-run-placeholder")
    env = launch_environment(spec.root, env)
    harbor = shutil.which("harbor")
    if not harbor:
        raise SystemExit("Run with uv run python so Harbor is on PATH")

    config = build_config(
        spec,
        agent,
        env,
        job_name=args.job_name,
        assets=args.assets,
        network=network,
        dev_concurrency=dev_conc,
        val_concurrency=val_conc,
        seed_dev_cache=args.seed_dev_cache,
        seed_val_cache=args.seed_val_cache,
        env_import_path=args.env_import_path,
        env_backend=args.env_backend,
        env_kwargs=args.env_kwarg,
    )
    return runner(
        spec.root, config, env, harbor=harbor, dry_run=args.dry_run, agent_resolution=resolution
    )


def main(spec: Terminus2OptSpec, argv: list[str] | None = None, runner=run_harbor) -> int:
    effective = list(sys.argv[1:] if argv is None else argv)
    if effective and effective[0] == "regrade":
        from .regrading import main as regrade_main

        return regrade_main(spec, effective[1:])
    if effective and effective[0] == "research":
        effective = effective[1:]
    return research(spec, effective, runner=runner)
