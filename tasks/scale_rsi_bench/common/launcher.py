"""Shared Harbor launch entry point for Scale RSI Bench tasks."""

from __future__ import annotations

import argparse
from copy import deepcopy
from importlib.metadata import version
from pathlib import Path
import shutil
import sys

from harbor.models.task.task import Task

from infra.agent_config import add_agent_arguments, resolve_agent
from infra.env_config import current_environment
from infra.gpu_selection import gpu_devices as normalize_gpu_devices
from infra.task_launcher import (
    add_environment_arguments,
    apply_environment_override,
    forward_proxy_environment,
    launch_environment,
    repo_root_for_task,
    run_harbor,
    validate_environment_args,
    validate_output_path as validate_task_output_path,
)

from . import paths as asset_paths
from .spec import ScaleRsiTaskSpec

HARBOR_VERSION = "0.26.0"


def jobs_dir(spec: ScaleRsiTaskSpec) -> str:
    return f"jobs/{spec.task_dir_name}"


def validate_output_path(spec: ScaleRsiTaskSpec, config: dict) -> None:
    validate_task_output_path(spec.root, config, jobs_dir=jobs_dir(spec))


def build_config(
    spec: ScaleRsiTaskSpec,
    environment,
    agent_config: dict,
    *,
    environment_import_path: str,
    task_mixin_import_path: str,
    gpu_devices: str | None = None,
    assets: Path | None = None,
    env_import_path: str | None = None,
    env_backend: str | None = None,
    env_kwargs: dict | None = None,
) -> dict:
    """Build a Harbor JobConfig preserving the upstream task.toml budgets and resources."""
    if not (agent_config.get("name") or agent_config.get("import_path")):
        raise ValueError("Select a Harbor agent by name or import_path")
    root = spec.root
    task_config = Task(root).config
    config: dict = {
        "jobs_dir": jobs_dir(spec),
        "n_concurrent_trials": 1,
        "n_attempts": 1,
        "environment": {"import_path": environment_import_path},
        "tasks": [{"path": root.relative_to(repo_root_for_task(root)).as_posix()}],
    }
    agent = deepcopy(agent_config)
    agent["override_timeout_sec"] = task_config.agent.timeout_sec
    config["agents"] = [agent]
    config["verifier"] = {
        "override_timeout_sec": task_config.verifier.timeout_sec,
    }

    kwargs: dict = {}
    max_gpus = max(spec.gpus_research, spec.gpus_verifier)
    if gpu_devices is not None:
        if max_gpus <= 0:
            raise ValueError(f"{spec.task_dir_name} is CPU-only and does not accept --gpu-devices")
        allowed_counts = {count for count in (spec.gpus_research, spec.gpus_verifier) if count > 0}
        device = normalize_gpu_devices(gpu_devices, allowed_counts)
        if device:
            kwargs["gpu_devices"] = device
    if assets is not None:
        kwargs["assets"] = str(Path(assets).expanduser().resolve())
    if kwargs:
        config["environment"]["kwargs"] = kwargs

    forward_proxy_environment(config, environment)
    apply_environment_override(
        config,
        env_import_path,
        env_backend=env_backend,
        task_mixin=task_mixin_import_path,
        env_kwargs=env_kwargs,
    )
    validate_output_path(spec, config)
    return config


def main(
    spec: ScaleRsiTaskSpec,
    argv=None,
    *,
    environment_import_path: str,
    task_mixin_import_path: str,
    runner=run_harbor,
) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "research":
        argv = argv[1:]

    parser = argparse.ArgumentParser(
        description=(
            f"Run Scale RSI Bench task {spec.task_dir_name} "
            f"({spec.category}: {spec.upstream_slug}) with a caller-selected Harbor agent."
        )
    )
    add_agent_arguments(parser)
    add_environment_arguments(parser)
    parser.add_argument(
        "--job-name", help=f"Experiment directory name under jobs/{spec.task_dir_name}"
    )
    parser.add_argument(
        "--assets",
        type=Path,
        help="Prepared Scale RSI Bench task asset directory override",
    )
    max_gpus = max(spec.gpus_research, spec.gpus_verifier)
    if max_gpus > 0:
        parser.add_argument(
            "--gpu-devices",
            help=(
                "Comma-separated GPU ID(s)/UUID(s) "
                f"({spec.gpus_research} research / {spec.gpus_verifier} verifier GPU(s))"
            ),
        )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    validate_environment_args(parser, args)

    if version("harbor") != HARBOR_VERSION:
        raise SystemExit(f"Scale RSI Bench tasks require Harbor {HARBOR_VERSION}")

    resolution = resolve_agent(args)
    agent = resolution.config
    env = dict(current_environment())

    prepared_root = asset_paths.task_asset_root(spec, args.assets, environ=env)
    if not asset_paths.inventory_path(prepared_root).is_file():
        print(
            f"warning: prepared assets are missing under {prepared_root}; "
            f"run {spec.repo_rel_path}/prepare_assets.py before a real trial",
            file=sys.stderr,
        )

    if args.dry_run and agent.get("model_api_key_name"):
        env.setdefault(agent["model_api_key_name"], "dry-run-placeholder")
    env = launch_environment(spec.root, env)
    harbor = shutil.which("harbor")
    if not harbor:
        raise SystemExit("Run with uv run python so Harbor is on PATH")

    gpu_devices = getattr(args, "gpu_devices", None)
    config = build_config(
        spec,
        env,
        agent,
        environment_import_path=environment_import_path,
        task_mixin_import_path=task_mixin_import_path,
        gpu_devices=gpu_devices,
        assets=args.assets,
        env_import_path=args.env_import_path,
        env_backend=args.env_backend,
        env_kwargs=args.env_kwarg,
    )
    if args.job_name is not None:
        config["job_name"] = args.job_name
    validate_output_path(spec, config)
    return runner(
        spec.root,
        config,
        env,
        harbor=harbor,
        dry_run=args.dry_run,
        agent_resolution=resolution,
    )
