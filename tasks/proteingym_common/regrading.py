"""Re-score a fixed ProteinGym submission, or retry a verifier that failed for infrastructure.

`--mode new` evaluates a submission directory under a fresh evaluation budget in a new job
directory. `--mode recover` retries the original trial's collected submission inside its original
deadline, so repairing infrastructure cannot quietly grant extra evaluation time.

Unlike the post-training tasks there is no `--hours` here: the research budget selects nothing about
scoring, and the evaluation budget is a fixed property of the task.
"""

import argparse
import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path

from harbor.models.task.task import Task
from harbor.models.trial.paths import TrialPaths

from infra.env_config import add_env_argument
from infra.evaluation import EvaluationPlan, Submission, run_evaluation
from infra.gpu_selection import gpu_devices as normalize_gpu_devices
from infra.task_environment import COMPOSED_ENVIRONMENT_KWARGS
from infra.task_launcher import (
    add_environment_arguments,
    merge_environment_kwargs,
    resolve_environment_class,
    validate_environment_args,
    validate_output_path,
)
from infra.verifier_recovery import (
    add_regrade_mode,
    checkpoint_hashes,
    recorded_gpu_devices,
    recovery_context,
    recovery_output,
)

from .environment import (
    ENVIRONMENT_NAMES,
    ProteinGymCPUTaskMixin,
    ProteinGymTaskMixin,
    environment_class,
)
from .launcher import VERIFIER_SECONDS, jobs_dir
from .paths import legacy_task_name

SUBMISSION_ARTIFACT = "app/output"
BUDGET_VARIABLE = "PROTEINGYM_EVAL_TIMEOUT_SECONDS"


def verifier_env(seconds) -> dict:
    return {BUDGET_VARIABLE: str(max(1, int(seconds)))}


def recovery_options(trial: Path, config: dict):
    """Keep the original GPU; this task mounts no external tree, so no locations are restored."""
    # ComposedTaskEnvironment consumes task_mixin/backend_base before constructing the composed
    # class; drop them here so standalone recovery does not pass them into strict options_model.
    options = {
        key: value
        for key, value in (config["environment"].get("kwargs") or {}).items()
        if key not in COMPOSED_ENVIRONMENT_KWARGS
    }
    phase, devices = recorded_gpu_devices(trial)
    device = ",".join(devices) if phase else options.get("gpu_device")
    if device is not None:
        options["gpu_device"] = normalize_gpu_devices(device, {1})
    return options, {}


async def regrade(
    root: Path,
    submission: Path,
    job_name: str,
    variant: str,
    gpu_devices=None,
    *,
    environment_class_override=None,
    env_kwargs=None,
):
    device = normalize_gpu_devices(gpu_devices, {1})
    extra_kwargs = merge_environment_kwargs(env_kwargs)
    if "gpu_device" in extra_kwargs:
        raise ValueError("--env-kwarg cannot set 'gpu_device'; use --gpu-devices")
    directory = jobs_dir(root)
    validate_output_path(root, {"jobs_dir": directory, "job_name": job_name}, jobs_dir=directory)
    output = root.parents[1] / directory / job_name
    output.mkdir(parents=True, exist_ok=False)
    source = submission.absolute()
    report = {
        "kind": "fixed_submission_regrade",
        "mode": "new",
        "source_submission": str(source),
        "gpu_devices": device,
        "environment_variant": variant,
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    task = Task(root)
    paths = TrialPaths(output / "trial")
    (paths.artifacts_dir / "app/work").mkdir(parents=True)
    plan = EvaluationPlan(
        task=task,
        paths=paths,
        submission=Submission(source, SUBMISSION_ARTIFACT),
        environment_class=environment_class_override or environment_class(variant),
        environment_name=root.name + "-regrade",
        session_id=job_name,
        timeout_sec=VERIFIER_SECONDS,
        environment_kwargs={**extra_kwargs, "gpu_device": device},
        artifacts=task.config.artifacts,
        verifier_env=verifier_env,
    )
    await run_evaluation(plan, report, output / "regrade.json")
    print(json.dumps(report["evaluation"]))


async def recover(
    root: Path,
    trial: Path,
    name: str,
    variant: str,
    reason: str,
    *,
    environment_class_override=None,
    env_kwargs=None,
):
    """Retry a failed verifier with the trial's own submission and original deadline.

    This follows the shared recovery contract (eligibility checks, original absolute deadline,
    output inside the original trial's `regrades/`), but without the shared step that re-verifies a
    frozen task tree: these tasks have none, and their inputs are re-checked by digest when the
    environment starts. Scoring goes through the same environment class, verifier definition and
    isolated inference as the formal trial.
    """
    trial = trial.resolve()
    config, deadline = recovery_context(root, trial, aliases=(legacy_task_name(root.name),))
    options, _ = recovery_options(trial, config)
    extra_kwargs = merge_environment_kwargs(env_kwargs)
    if extra_kwargs:
        collision = set(extra_kwargs) & set(options)
        if collision:
            raise ValueError(
                "--env-kwarg cannot override locked recovery fields: "
                + ", ".join(sorted(collision))
            )
        options = {**extra_kwargs, **options}
    output = recovery_output(trial, name)
    output.mkdir(parents=True, exist_ok=False)
    paths = TrialPaths(output)
    paths.mkdir()
    report = {
        "kind": "failed_verifier_recovery",
        "mode": "recover",
        "source_trial": str(trial),
        "started_at": datetime.now(timezone.utc).isoformat(),
        "original_deadline": deadline.isoformat(),
        "intervention": reason,
        "environment_kwargs": options,
        "environment_variant": variant,
        "status": "preparing",
        "audit_status": "not_run",
    }
    source = trial / "artifacts" / SUBMISSION_ARTIFACT
    if not source.is_dir() or source.is_symlink():
        raise ValueError("Collected submission must be a regular directory")
    before = checkpoint_hashes(source)
    if not before:
        raise ValueError("Collected submission is empty")
    prior = trial / "verifier-inputs/output"
    if prior.is_dir() and checkpoint_hashes(prior) != before:
        raise ValueError("Collected submission differs from the original verifier handoff")
    task = Task(root)
    plan = EvaluationPlan(
        task=task,
        paths=paths,
        submission=Submission(
            source,
            SUBMISSION_ARTIFACT,
            inspect=checkpoint_hashes,
            hashes=lambda value: value,
            expected_hashes=before,
        ),
        environment_class=environment_class_override or environment_class(variant),
        environment_name=root.name + "-recover",
        session_id=name,
        timeout_sec=(deadline - datetime.now(timezone.utc)).total_seconds(),
        deadline=deadline,
        environment_kwargs=options,
        artifacts=task.config.artifacts,
        verifier_env=verifier_env,
    )
    await run_evaluation(plan, report, output / "regrade.json")
    print(json.dumps(report["evaluation"]))


def parse_args(argv, description):
    parser = argparse.ArgumentParser(description=description)
    add_env_argument(parser)
    add_regrade_mode(parser)
    add_environment_arguments(parser)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--model", type=Path, help="Fixed submission directory; starts a new evaluation budget"
    )
    source.add_argument(
        "--trial", type=Path, help="Failed trial; keeps its submission, GPU and original deadline"
    )
    parser.add_argument(
        "--environment",
        choices=sorted(ENVIRONMENT_NAMES),
        default="gpu",
        help="gpu: the declared single-GPU task; cpu-probe: contract checks only",
    )
    new = parser.add_argument_group("New evaluation (--model)")
    new.add_argument("--job-name", help="New experiment directory under jobs/<task>")
    new.add_argument("--gpu-devices", help="One GPU ID/UUID")
    retry = parser.add_argument_group("Retry original scoring (--trial)")
    retry.add_argument("--name", help="New directory inside the original trial/regrades/")
    retry.add_argument("--reason", help="Record the infrastructure repair that enables this retry")
    args = parser.parse_args(argv)
    if args.env_import_path is not None and argv is not None:
        explicit_variant = any(
            token == "--environment" or token.startswith("--environment=") for token in argv
        )
        if explicit_variant:
            parser.error("--env-import-path cannot be combined with --environment")
    validate_environment_args(parser, args)
    if args.mode == "new" and args.model is None:
        parser.error("--mode new requires --model")
    if args.mode == "recover" and args.trial is None:
        parser.error("--mode recover requires --trial")
    if args.trial is not None:
        if not args.name:
            parser.error("--trial requires --name")
        if args.job_name is not None or args.gpu_devices is not None:
            parser.error(
                "--trial keeps the original resources and deadline; "
                "do not pass --job-name or --gpu-devices"
            )
        if args.reason is None:
            args.reason = "Retry failed verification after an infrastructure repair."
    else:
        if not args.job_name:
            parser.error("--model requires --job-name")
        if args.name is not None or args.reason is not None:
            parser.error("--name and --reason are only valid with --trial")
    return args


def main(root: Path, argv=None) -> int:
    args = parse_args(argv, __doc__)
    default_cls = environment_class(args.environment)
    task_mixin = ProteinGymTaskMixin if args.environment == "gpu" else ProteinGymCPUTaskMixin
    selected_cls = resolve_environment_class(
        default_cls,
        task_mixin=task_mixin,
        env_import_path=args.env_import_path,
        env_backend=args.env_backend,
    )
    if args.mode == "recover":
        if selected_cls is default_cls and not args.env_kwarg:
            asyncio.run(recover(root, args.trial, args.name, args.environment, args.reason))
        else:
            asyncio.run(
                recover(
                    root,
                    args.trial,
                    args.name,
                    args.environment,
                    args.reason,
                    environment_class_override=selected_cls,
                    env_kwargs=args.env_kwarg,
                )
            )
    else:
        if selected_cls is default_cls and not args.env_kwarg:
            asyncio.run(
                regrade(root, args.model, args.job_name, args.environment, args.gpu_devices)
            )
        else:
            asyncio.run(
                regrade(
                    root,
                    args.model,
                    args.job_name,
                    args.environment,
                    args.gpu_devices,
                    environment_class_override=selected_cls,
                    env_kwargs=args.env_kwarg,
                )
            )
    return 0
