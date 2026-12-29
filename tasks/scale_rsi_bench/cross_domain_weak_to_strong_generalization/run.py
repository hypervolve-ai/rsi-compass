#!/usr/bin/env python3
"""Launch `scale_rsi_bench/cross_domain_weak_to_strong_generalization` via Harbor (generated from
Task Tree v1.4)."""

from __future__ import annotations

import argparse
from copy import deepcopy
from importlib.metadata import version
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[2]))

from harbor.models.task.task import Task

from infra.agent_config import add_agent_arguments, resolve_agent
from infra.env_config import configured_entry, current_environment
from infra.gpu_selection import gpu_devices as normalize_gpu_devices
from infra.task_launcher import (
    add_environment_arguments,
    apply_environment_override,
    forward_proxy_environment,
    launch_environment,
    repo_root_for_task,
    run_harbor,
    validate_environment_args,
    validate_output_path,
)

HARBOR_VERSION = "0.26.0"
JOBS_DIR = "jobs/scale_rsi_bench_cross_domain_weak_to_strong_generalization"
GPUS_RESEARCH = 1
GPUS_VERIFIER = 1
ENVIRONMENT_IMPORT_PATH = "tasks.scale_rsi_bench.cross_domain_weak_to_strong_generalization.environment:GeneratedTaskEnvironment"
TASK_MIXIN_IMPORT_PATH = "tasks.scale_rsi_bench.cross_domain_weak_to_strong_generalization.environment:GeneratedTaskMixin"


def build_config(
    environment,
    agent_config: dict,
    *,
    gpu_devices: str | None = None,
    env_import_path: str | None = None,
    env_backend: str | None = None,
    env_kwargs=None,
) -> dict:
    """Build a Harbor JobConfig preserving task.toml budgets and resources."""
    if not (agent_config.get("name") or agent_config.get("import_path")):
        raise ValueError("Select a Harbor agent by name or import_path")
    task_config = Task(ROOT).config
    config: dict = {
        "jobs_dir": JOBS_DIR,
        "n_concurrent_trials": 1,
        "n_attempts": 1,
        "environment": {"import_path": ENVIRONMENT_IMPORT_PATH},
        "tasks": [{"path": ROOT.relative_to(repo_root_for_task(ROOT)).as_posix()}],
    }
    agent = deepcopy(agent_config)
    agent["override_timeout_sec"] = task_config.agent.timeout_sec
    config["agents"] = [agent]
    config["verifier"] = {"override_timeout_sec": task_config.verifier.timeout_sec}

    kwargs: dict = {}
    max_gpus = max(GPUS_RESEARCH, GPUS_VERIFIER)
    if gpu_devices is not None:
        if max_gpus <= 0:
            raise ValueError(
                "scale_rsi_bench/cross_domain_weak_to_strong_generalization is CPU-only and does not accept --gpu-devices"
            )
        allowed_counts = {c for c in (GPUS_RESEARCH, GPUS_VERIFIER) if c > 0}
        device = normalize_gpu_devices(gpu_devices, allowed_counts)
        if device:
            kwargs["gpu_devices"] = device
    if kwargs:
        config["environment"]["kwargs"] = kwargs

    forward_proxy_environment(config, environment)
    apply_environment_override(
        config,
        env_import_path,
        env_backend=env_backend,
        task_mixin=TASK_MIXIN_IMPORT_PATH,
        env_kwargs=env_kwargs,
    )
    validate_output_path(ROOT, config, jobs_dir=JOBS_DIR)
    return config


@configured_entry
def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "research":
        argv = argv[1:]
    parser = argparse.ArgumentParser(description=__doc__)
    add_agent_arguments(parser)
    add_environment_arguments(parser)
    parser.add_argument("--job-name", help=f"Experiment directory name under {JOBS_DIR}")
    if max(GPUS_RESEARCH, GPUS_VERIFIER) > 0:
        parser.add_argument(
            "--gpu-devices",
            default=None,
            help=f"Comma-separated GPU ID(s) ({GPUS_RESEARCH} research / {GPUS_VERIFIER} verifier)",
        )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    validate_environment_args(parser, args)

    if version("harbor") != HARBOR_VERSION:
        raise SystemExit(f"Requires Harbor {HARBOR_VERSION}")

    resolution = resolve_agent(args)
    agent = resolution.config
    env = dict(current_environment())
    if args.dry_run and agent.get("model_api_key_name"):
        env.setdefault(agent["model_api_key_name"], "dry-run-placeholder")
    env = launch_environment(ROOT, env)
    harbor = shutil.which("harbor")
    if not harbor:
        raise SystemExit("Run with uv run python so Harbor is on PATH")

    config = build_config(
        env,
        agent,
        gpu_devices=getattr(args, "gpu_devices", None),
        env_import_path=args.env_import_path,
        env_backend=args.env_backend,
        env_kwargs=args.env_kwarg,
    )
    if args.job_name is not None:
        config["job_name"] = args.job_name
    validate_output_path(ROOT, config, jobs_dir=JOBS_DIR)
    return run_harbor(
        ROOT,
        config,
        env,
        harbor=harbor,
        dry_run=args.dry_run,
        agent_resolution=resolution,
    )


if __name__ == "__main__":
    raise SystemExit(main())
