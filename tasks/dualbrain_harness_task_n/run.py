"""Launch the 4h dual-brain Web harness task with a caller-selected research agent."""

import argparse
from copy import deepcopy
from importlib.metadata import version
import json
from pathlib import Path
from harbor.models.task.task import Task
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))
from infra.job_audit import audit_job as run_job_audits
from tasks.dualbrain_harness_task_n.environment import SERVICE_FIELDS
from infra.env_config import require_values
from infra.env_config import configured_entry, current_environment, audit_environment
from infra.agent_config import add_agent_arguments, resolve_agent
from infra.task_launcher import (
    add_environment_arguments,
    apply_environment_override,
    forward_proxy_environment,
    launch_environment,
    run_harbor,
    validate_environment_args,
    validate_output_path,
)

TASK_MIXIN_IMPORT_PATH = "tasks.dualbrain_harness_task_n.environment:CUATaskMixin"


def build_config(
    agent,
    job_name=None,
    *,
    env_import_path=None,
    env_backend=None,
    env_kwargs=None,
):
    if not (agent.get("name") or agent.get("import_path")):
        raise ValueError("Select a Harbor research agent")
    agent = deepcopy(agent)
    task = Task(ROOT).config
    agent["override_timeout_sec"] = task.agent.timeout_sec
    config = {
        "jobs_dir": "jobs/dualbrain_web",
        "n_concurrent_trials": 1,
        "n_attempts": 1,
        "tasks": [{"path": "tasks/dualbrain_harness_task_n"}],
        "agents": [agent],
        "environment": {
            "import_path": "tasks.dualbrain_harness_task_n.environment:CUAEnvironment",
            "env": {},
        },
        "verifier": {"override_timeout_sec": task.verifier.timeout_sec},
    }
    if job_name is not None:
        config["job_name"] = job_name
    apply_environment_override(
        config,
        env_import_path,
        env_backend=env_backend,
        task_mixin=TASK_MIXIN_IMPORT_PATH,
        env_kwargs=env_kwargs,
    )
    validate_output_path(ROOT, config, jobs_dir="jobs/dualbrain_web")
    return config


@configured_entry
def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["regrade"]:
        from tasks.dualbrain_harness_task_n.regrade import main as regrade

        return regrade(argv[1:])
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="After objective evaluation, run audit.py. Raw verifier reward is provisional until the gate passes.",
    )
    add_agent_arguments(parser)
    add_environment_arguments(parser)
    parser.add_argument("--job-name")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--audit-model",
        nargs="?",
        const="",
        help="Run all required policy judges after Harbor exits",
    )
    parser.add_argument("--audit-harness", choices=("claude-code",), default="claude-code")
    parser.add_argument(
        "--site-storage-root",
        type=Path,
        help="Existing local filesystem for fresh website data copies in both phases",
    )
    parser.add_argument(
        "--disk-reserve-gib",
        type=float,
        default=12,
        help="Minimum Docker free space for website resets (1.5–12 GiB; default 12)",
    )
    parser.add_argument(
        "--agent-mounts",
        type=Path,
        help="JSON list of Harbor mounts for the research environment only",
    )
    args = parser.parse_args(argv)
    validate_environment_args(parser, args)
    if args.audit_model == "":
        args.audit_model = current_environment().get("AUDIT_MODEL")
        if not args.audit_model:
            parser.error("--audit-model requires a value or AUDIT_MODEL")
    if args.audit_model and not args.job_name:
        parser.error("--audit-model requires --job-name so audits bind to this job")
    if version("harbor") != "0.26.0":
        parser.error("Requires Harbor 0.26.0")
    resolution = resolve_agent(args)
    agent = resolution.config
    config = build_config(
        agent,
        args.job_name,
        env_import_path=args.env_import_path,
        env_backend=args.env_backend,
        env_kwargs=args.env_kwarg,
    )
    from tasks.dualbrain_harness_task_n.environment import CUAOptions

    options = CUAOptions(
        disk_reserve_gib=args.disk_reserve_gib,
        site_storage_root=str(args.site_storage_root.resolve()) if args.site_storage_root else None,
    )
    if args.site_storage_root and not args.site_storage_root.is_dir():
        parser.error("--site-storage-root must be an existing host directory")
    if args.site_storage_root or args.disk_reserve_gib != 12:
        config["environment"].setdefault("kwargs", {}).update(
            options.model_dump(include={"disk_reserve_gib", "site_storage_root"})
        )
    if args.agent_mounts:
        config["environment"]["mounts"] = json.loads(args.agent_mounts.read_text())
    forward_proxy_environment(config, current_environment())
    from harbor.models.job.config import JobConfig

    JobConfig.model_validate(config)
    if args.dry_run:
        # No environment-variable resolution or service contact is needed for a plan.
        print(json.dumps(config, indent=2))
        return 0
    env = launch_environment(ROOT, current_environment())
    if args.audit_model:
        audit_environment("claude-code")
    require_values(env, SERVICE_FIELDS)
    result = run_harbor(ROOT, config, env, agent_resolution=resolution)
    if args.audit_model:
        audit_result = audit_job(
            ROOT.parents[1] / config["jobs_dir"] / args.job_name,
            args.audit_model,
            args.audit_harness,
            agent,
            env,
        )
        return result or audit_result
    return result


def audit_job(job, model, harness, agent, env):
    """Execute the declared post-run gate without replacing the raw verifier reward."""
    return run_job_audits(ROOT, job, model, harness, agent, env)


if __name__ == "__main__":
    raise SystemExit(main())
