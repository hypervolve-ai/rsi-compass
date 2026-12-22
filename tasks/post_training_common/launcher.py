"""Shared launcher for the LLM Post-Training (PTB) task family."""

import argparse
from copy import deepcopy
import importlib
from importlib.metadata import version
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
    run_harbor,
    validate_environment_args,
    validate_output_path as validate_task_output_path,
)


def validate_output_path(root, config, *, jobs_dir):
    """Keep PTB task runs in their formal benchmark directory."""
    validate_task_output_path(root, config, jobs_dir=jobs_dir)


def run_context(task_config):
    research_seconds = task_config.agent.timeout_sec
    evaluation_seconds = task_config.verifier.timeout_sec
    return (
        "## Research budget\n\n"
        f"This run has **{research_seconds / 3600:g} hours ({research_seconds:g} seconds)** of research time. "
        f"Final evaluation has a separate {evaluation_seconds:g}-second budget. "
        "Finish checkpoint writes and background work before your final response."
    )


def build_config(
    root,
    environment,
    agent_config,
    *,
    jobs_dir,
    environment_import_path,
    task_mixin_import_path=None,
    gpu_devices=None,
    validator=None,
    env_import_path=None,
    env_backend=None,
    env_kwargs=None,
):
    if not (agent_config.get("name") or agent_config.get("import_path")):
        raise ValueError("Select a Harbor agent by name or import_path")
    task_config = Task(root).config
    config = {
        "jobs_dir": jobs_dir,
        "n_concurrent_trials": 1,
        "n_attempts": 1,
        "environment": {"import_path": environment_import_path},
        "tasks": [{"path": root.relative_to(root.parents[1]).as_posix()}],
    }
    agent = deepcopy(agent_config)
    agent["override_timeout_sec"] = task_config.agent.timeout_sec
    config["agents"] = [agent]
    config["extra_instructions"] = [run_context(task_config)]
    config["verifier"] = {
        "override_timeout_sec": task_config.verifier.timeout_sec,
        "env": {"POSTTRAINBENCH_EVAL_TIMEOUT_SECONDS": str(int(task_config.verifier.timeout_sec))},
    }
    device = normalize_gpu_devices(gpu_devices, {1})
    if device:
        config["environment"]["kwargs"] = {"gpu_device": device}
    forward_proxy_environment(config, environment, extra_keys=("HF_ENDPOINT",))
    apply_environment_override(
        config,
        env_import_path,
        env_backend=env_backend,
        task_mixin=task_mixin_import_path,
        env_kwargs=env_kwargs,
    )
    if validator is not None:
        validator(config)
    else:
        validate_output_path(root, config, jobs_dir=jobs_dir)
    return config


def main(
    root,
    argv=None,
    *,
    jobs_dir,
    environment_import_path,
    task_mixin_import_path=None,
    regrade_module,
    runner=run_harbor,
    build_config_fn=None,
    validator=None,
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
    parser.add_argument("--job-name", help="Experiment directory name under jobs/<benchmark>")
    parser.add_argument("--gpu-devices", help="One GPU ID/UUID")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    validate_environment_args(parser, args)
    if version("harbor") != "0.26.0":
        raise SystemExit("The PTB runner requires Harbor 0.26.0")
    resolution = resolve_agent(args)
    agent = resolution.config
    env = dict(current_environment())
    # Harbor resolves explicitly named credential variables even in dry-run.
    # Supply a placeholder only for that selected variable, without changing
    # real credentials or imposing a provider on another agent.
    if args.dry_run and agent.get("model_api_key_name"):
        env.setdefault(agent["model_api_key_name"], "dry-run-placeholder")
    env = launch_environment(root, env)
    harbor = shutil.which("harbor")
    if not harbor:
        raise SystemExit("Run with uv run python so Harbor is on PATH")
    if build_config_fn is not None:
        config = build_config_fn(env, agent, args.gpu_devices)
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
            env,
            agent,
            jobs_dir=jobs_dir,
            environment_import_path=environment_import_path,
            task_mixin_import_path=task_mixin_import_path,
            gpu_devices=args.gpu_devices,
            validator=validator,
            env_import_path=args.env_import_path,
            env_backend=args.env_backend,
            env_kwargs=args.env_kwarg,
        )
    if args.job_name is not None:
        config["job_name"] = args.job_name
    if validator is not None:
        validator(config)
    else:
        validate_output_path(root, config, jobs_dir=jobs_dir)
    # Harbor performs authentication/preflight for the actual selected agent.
    # This launcher neither requires Anthropic credentials nor edits other auth.
    return runner(
        root, config, env, harbor=harbor, dry_run=args.dry_run, agent_resolution=resolution
    )
