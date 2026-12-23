"""Shared launcher for the JEV RSI task family."""

import argparse
from copy import deepcopy
import importlib
from importlib.metadata import version
import sys

from harbor.models.job.config import JobConfig
from infra.agent_config import add_agent_arguments, resolve_agent
from infra.env_config import current_environment
from infra.gpu_selection import gpu_devices as normalize_gpu_devices
from infra.task_launcher import (
    add_environment_arguments,
    apply_environment_override,
    forward_proxy_environment,
    launch_environment,
    run_harbor,
    validate_environment_args,
    validate_output_path,
)

from .environment import cell, runtime_config


def build_config(
    root,
    hours,
    agent,
    *,
    jobs_dir,
    task_path,
    environment_import_path,
    task_mixin_import_path=None,
    job_name=None,
    gpu_devices=None,
    gpus=None,
    env_import_path=None,
    env_backend=None,
    env_kwargs=None,
):
    chosen = cell(hours, gpus, task=root)
    gpu_devices = normalize_gpu_devices(gpu_devices, {chosen["research_gpus"]})
    if not (agent.get("name") or agent.get("import_path")):
        raise ValueError("Select an agent")
    if job_name is not None and (
        not job_name or job_name in (".", "..") or "/" in job_name or "\\" in job_name
    ):
        raise ValueError("--job-name must be a single directory name")
    agent = deepcopy(agent)
    agent["override_timeout_sec"] = chosen["research_seconds"]
    config = {
        "jobs_dir": jobs_dir,
        "n_concurrent_trials": 1,
        "n_attempts": 1,
        "tasks": [{"path": task_path}],
        "agents": [agent],
        "environment": {
            "import_path": environment_import_path,
            "kwargs": {"hours": hours, "gpus": gpus, "gpu_devices": gpu_devices},
        },
        "verifier": {"override_timeout_sec": chosen["evaluation_seconds"]},
        "extra_instructions": [
            f"Research budget for this run: {chosen['research_seconds'] / 3600:g} hours, {chosen['research_gpus']} NVIDIA GPU(s). "
            "Read JEV_HOURS, JEV_RESEARCH_SECONDS, and NUM_GPUS for active run parameters."
        ],
    }
    if job_name:
        config["job_name"] = job_name
    apply_environment_override(
        config,
        env_import_path,
        env_backend=env_backend,
        task_mixin=task_mixin_import_path,
        env_kwargs=env_kwargs,
    )
    validate_output_path(root, config)
    return config


def main(
    root,
    argv=None,
    *,
    jobs_dir,
    task_path,
    environment_import_path,
    task_mixin_import_path=None,
    regrade_module,
    runner=run_harbor,
    build_config_fn=None,
    description=None,
):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "regrade":
        regrade_main = importlib.import_module(regrade_module).main
        return regrade_main(argv[1:])
    if argv and argv[0] == "research":
        argv = argv[1:]
    parser = argparse.ArgumentParser(
        description=description or __doc__,
        epilog="Research is the default. For new evaluations or failed-scoring retries: run.py regrade --help",
    )
    add_agent_arguments(parser)
    add_environment_arguments(parser)
    metadata = runtime_config(root)["metadata"]
    parser.add_argument(
        "--hours",
        type=int,
        choices=tuple(int(h) for h in metadata["cells"]),
        default=metadata["default_cell"],
    )
    parser.add_argument(
        "--gpus",
        type=int,
        choices=range(1, 9),
        help="Explicit GPU count for research and scoring; default uses the native task cell",
    )
    parser.add_argument("--gpu-devices", help="Comma-separated GPU IDs/UUIDs, one per research GPU")
    parser.add_argument("--job-name")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    validate_environment_args(parser, args)
    if version("harbor") != "0.26.0":
        parser.error("Requires Harbor 0.26.0")
    resolution = resolve_agent(args)
    agent = resolution.config
    if build_config_fn is not None:
        config = build_config_fn(args.hours, agent, args.job_name, args.gpu_devices, args.gpus)
        apply_environment_override(
            config,
            args.env_import_path,
            env_backend=args.env_backend,
            task_mixin=task_mixin_import_path,
            env_kwargs=args.env_kwarg,
        )
    else:
        config = build_config(
            root,
            args.hours,
            agent,
            jobs_dir=jobs_dir,
            task_path=task_path,
            environment_import_path=environment_import_path,
            task_mixin_import_path=task_mixin_import_path,
            job_name=args.job_name,
            gpu_devices=args.gpu_devices,
            gpus=args.gpus,
            env_import_path=args.env_import_path,
            env_backend=args.env_backend,
            env_kwargs=args.env_kwarg,
        )
    # Agent installation may need the caller's download proxy. Persist references,
    # never proxy credentials, just as the other task launchers do.
    forward_proxy_environment(config, current_environment())
    JobConfig.model_validate(config)
    env = dict(current_environment())
    # Harbor resolves explicitly named credential variables even in dry-run.
    # Supply a placeholder only for that selected variable without altering real credentials.
    if args.dry_run and agent.get("model_api_key_name"):
        env.setdefault(agent["model_api_key_name"], "dry-run-placeholder")
    env = launch_environment(root, env)
    return runner(root, config, env, dry_run=args.dry_run, agent_resolution=resolution)
