"""Shared launch mechanics for the two ProteinGym Sets.

Both Sets have the same budgets, resources and submission contract; only the assay manifest and the
mounted splits differ. Keeping the launcher here means a budget or CLI change cannot drift between
the two tasks.
"""

import argparse
from copy import deepcopy
from importlib.metadata import version
from pathlib import Path
import shutil
import sys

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
    validate_output_path as validate_task_output_path,
)

from . import paths as asset_paths

BUDGET_VARIABLE = "PROTEINGYM_EVAL_TIMEOUT_SECONDS"

RESEARCH_SECONDS = {1: 3_600, 2: 7_200, 5: 18_000}
DEFAULT_HOURS = 2
VERIFIER_SECONDS = 2_700
HARBOR_VERSION = "0.26.0"
ENVIRONMENT_VARIANTS = {
    "gpu": "tasks.proteingym_common.environment:ProteinGymEnvironment",
    "cpu-probe": "tasks.proteingym_common.environment:ProteinGymCPUEnvironment",
}
TASK_MIXIN_VARIANTS = {
    "gpu": "tasks.proteingym_common.environment:ProteinGymTaskMixin",
    "cpu-probe": "tasks.proteingym_common.environment:ProteinGymCPUTaskMixin",
}


def jobs_dir(root: Path) -> str:
    return f"jobs/{root.name}"


def validate_output_path(root: Path, config: dict) -> None:
    validate_task_output_path(root, config, jobs_dir=jobs_dir(root))


def run_context(hours: int) -> str:
    seconds = RESEARCH_SECONDS[hours]
    return (
        "## Selected research budget\n\n"
        f"This run has **{hours} hours ({seconds} seconds)** of research time. "
        "Final scoring runs afterwards in a separate, disconnected container with its own budget. "
        "Finish every write under /app/output before your final response: inference code or model "
        "files that are still being written when research ends are not part of the submission."
    )


def build_config(
    root: Path,
    hours,
    environment,
    agent_config,
    gpu_devices=None,
    variant="gpu",
    *,
    env_import_path=None,
    env_backend=None,
    env_kwargs=None,
):
    """Assemble the Harbor job configuration for one research run."""
    if hours not in RESEARCH_SECONDS:
        raise ValueError(f"Research budget must be one of {sorted(RESEARCH_SECONDS)} hours")
    if not (agent_config.get("name") or agent_config.get("import_path")):
        raise ValueError("Select a Harbor agent by name or import_path")
    if variant not in ENVIRONMENT_VARIANTS:
        raise ValueError(f"Unknown environment variant: {variant!r}")
    config = {
        "jobs_dir": jobs_dir(root),
        "n_concurrent_trials": 1,
        "n_attempts": 1,
        "environment": {"import_path": ENVIRONMENT_VARIANTS[variant]},
        "tasks": [{"path": root.relative_to(root.parents[1]).as_posix()}],
    }
    agent = deepcopy(agent_config)
    agent["override_timeout_sec"] = RESEARCH_SECONDS[hours]
    config["agents"] = [agent]
    config["extra_instructions"] = [run_context(hours)]
    config["verifier"] = {
        "override_timeout_sec": VERIFIER_SECONDS,
        "env": {BUDGET_VARIABLE: str(VERIFIER_SECONDS)},
    }
    device = normalize_gpu_devices(gpu_devices, {1})
    if device:
        config["environment"]["kwargs"] = {"gpu_device": device}
    # The research phase reaches its model endpoint through Harbor's allowlist sidecar, so no host
    # proxy credentials are copied into the container; only the variable names are referenced.
    forward_proxy_environment(config, environment)
    apply_environment_override(
        config,
        env_import_path,
        env_backend=env_backend,
        task_mixin=TASK_MIXIN_VARIANTS[variant],
        env_kwargs=env_kwargs,
    )
    validate_output_path(root, config)
    return config


def add_research_arguments(parser: argparse.ArgumentParser) -> None:
    add_agent_arguments(parser)
    add_environment_arguments(parser)
    parser.add_argument(
        "--hours", type=int, choices=sorted(RESEARCH_SECONDS), default=DEFAULT_HOURS
    )
    parser.add_argument("--job-name", help="Experiment directory name under jobs/<task>")
    parser.add_argument("--gpu-devices", help="One GPU ID/UUID")
    parser.add_argument(
        "--environment",
        choices=sorted(ENVIRONMENT_VARIANTS),
        default="gpu",
        help="gpu: the declared single-GPU task; cpu-probe: contract checks on a host with no "
        "NVIDIA runtime, which cannot produce a reportable score",
    )
    parser.add_argument("--dry-run", action="store_true")


def research(root: Path, argv, runner=run_harbor) -> int:
    parser = argparse.ArgumentParser(
        description=f"Run {root.name} with a caller-selected Harbor research agent.",
        epilog="Research is the default. For new evaluations or failed-scoring retries: "
        "run.py regrade --help",
    )
    add_research_arguments(parser)
    args = parser.parse_args(argv)
    raw_argv = sys.argv[1:] if argv is None else argv
    if args.env_import_path is not None:
        explicit_variant = any(
            token == "--environment" or token.startswith("--environment=") for token in raw_argv
        )
        if explicit_variant:
            parser.error("--env-import-path cannot be combined with --environment")
    validate_environment_args(parser, args)
    if version("harbor") != HARBOR_VERSION:
        raise SystemExit(f"This task requires Harbor {HARBOR_VERSION}")
    resolution = resolve_agent(args)
    agent = resolution.config
    env = dict(current_environment())
    set_assets = asset_paths.set_root(root.name, environ=env)
    if not asset_paths.research_dir(set_assets).is_dir():
        # The environment adapter rejects a missing or changed asset tree when it starts; say so
        # here too, because the hint is more useful before Harbor begins building images.
        print(
            f"warning: prepared assets are missing under {set_assets}; "
            f"run scripts/fetch_assets.py --tasks proteingym or tasks/{root.name}/prepare_assets.py "
            "before a real trial",
            file=sys.stderr,
        )
    if args.dry_run and agent.get("model_api_key_name"):
        env.setdefault(agent["model_api_key_name"], "dry-run-placeholder")
    env = launch_environment(root, env)
    harbor = shutil.which("harbor")
    if not harbor:
        raise SystemExit("Run with uv run python so Harbor is on PATH")
    config = build_config(
        root,
        args.hours,
        env,
        agent,
        args.gpu_devices,
        args.environment,
        env_import_path=args.env_import_path,
        env_backend=args.env_backend,
        env_kwargs=args.env_kwarg,
    )
    if args.job_name is not None:
        config["job_name"] = args.job_name
    validate_output_path(root, config)
    return runner(
        root, config, env, harbor=harbor, dry_run=args.dry_run, agent_resolution=resolution
    )


def main(root: Path, argv=None, runner=run_harbor) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "regrade":
        from .regrading import main as regrade_main

        return regrade_main(root, argv[1:])
    if argv and argv[0] == "research":
        argv = argv[1:]
    return research(root, argv, runner=runner)
