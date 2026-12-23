"""Shared fixed-checkpoint regrading and failed-scoring recovery for JEV tasks."""

import asyncio
from datetime import datetime, timezone
import json

from harbor.models.task.task import Task
from harbor.models.trial.paths import TrialPaths
from infra.evaluation import EvaluationPlan, Submission, run_evaluation
from infra.gpu_selection import gpu_devices as normalize_gpu_devices
from infra.task_launcher import (
    merge_environment_kwargs,
    resolve_environment_class,
    validate_output_path,
)
from infra.verifier_recovery import (
    mount_target_candidates,
    original_mount_sources,
    recorded_gpu_devices,
    recorded_runtime_resources,
    recover,
    regrade_args,
)

from .environment import RecoveryResources, cell, runtime_config


def recovery_gpu_devices(trial, count, configured=None):
    phase, devices = recorded_gpu_devices(trial)
    if phase:
        if len(devices) < count:
            raise ValueError("Original GPU record is incomplete")
        if len(devices) == count:
            return ",".join(devices)
        # The 6h cell trains on eight GPUs and evaluates on four. Use the
        # recorded Compose order, never nvidia-smi ordering, for that subset.
        if phase == "research" and configured:
            return ",".join(configured.split(",")[:count])
        raise ValueError("Original verifier GPU subset is unknown")
    if configured:
        return ",".join(configured.split(",")[:count])
    raise ValueError("Original GPU selection is unknown; refusing to choose new devices")


def recovery_options(root, trial, config, *, mount_sources_fn=original_mount_sources):
    original = config["environment"]["kwargs"]
    hours, gpus = original["hours"], original.get("gpus")
    phase, observed = recorded_gpu_devices(trial)
    if not phase or not observed:
        raise ValueError("Original GPU record is missing")
    # A recorded verifier wins. Before it starts, restore the cell's evaluation
    # allocation: this task's 3h cell trains on one card and scores on four, so the
    # research record alone would under-provision the verifier. An explicit --gpus
    # override in the original run applies to both phases.
    verifier_gpus = runtime_config(root)["metadata"]["cells"][str(hours)]["evaluation_gpus"]
    # Never invent cards: before the verifier starts, its count is the cell's evaluation
    # allocation capped by what the original run actually held and recorded.
    count = len(observed) if phase == "test" else min(gpus or verifier_gpus, len(observed))
    recorded_resources = recorded_runtime_resources(trial, phase)
    if (
        not recorded_resources
        or "cpus" not in recorded_resources
        or "memory_mb" not in recorded_resources
    ):
        raise ValueError("Original runtime resource record is missing or incomplete")
    ratio = count / len(observed)
    resources = RecoveryResources(
        research_seconds=config.get("agent", {}).get("override_timeout_sec") or hours * 3600,
        gpus=count,
        cpus=recorded_resources["cpus"] * ratio,
        memory_mb=int(recorded_resources["memory_mb"] * ratio),
    )
    devices = normalize_gpu_devices(
        recovery_gpu_devices(trial, count, original.get("gpu_devices")), {count}
    )
    runtime = runtime_config(root)["metadata"]["train_runtime"]
    locations = mount_sources_fn(trial, {runtime["env"]: mount_target_candidates(runtime)})
    return {
        "hours": hours,
        "gpus": count,
        "gpu_devices": devices,
        "recovery_resources": resources.model_dump(),
    }, locations


async def regrade(
    root,
    model,
    job_name,
    hours,
    *,
    jobs_dir,
    environment_class,
    gpus=None,
    gpu_devices=None,
    env_kwargs=None,
    evaluator=run_evaluation,
):
    chosen = cell(hours, gpus, task=root)
    devices = normalize_gpu_devices(gpu_devices, {chosen["evaluation_gpus"]})
    extra_kwargs = merge_environment_kwargs(env_kwargs)
    reserved = set(extra_kwargs) & {"hours", "gpus", "gpu_devices", "recovery_resources"}
    if reserved:
        raise ValueError(
            "--env-kwarg cannot override JEV cell options: " + ", ".join(sorted(reserved))
        )
    validate_output_path(root, {"jobs_dir": jobs_dir, "job_name": job_name})
    output = root.parents[1] / jobs_dir / job_name
    output.mkdir(parents=True, exist_ok=False)
    paths = TrialPaths(output / "trial")
    paths.mkdir()
    source = model.absolute()
    report = {
        "kind": "fixed_checkpoint_regrade",
        "mode": "new",
        "source_model": str(source),
        "hours": hours,
        "gpus": chosen["evaluation_gpus"],
        "gpu_devices": devices,
        "evaluation_seconds": chosen["evaluation_seconds"],
        "started_at": datetime.now(timezone.utc).isoformat(),
        "status": "preparing",
        "audit_status": "not_run",
    }
    task = Task(root)
    plan = EvaluationPlan(
        task=task,
        paths=paths,
        submission=Submission(source, "app/output/checkpoints/final"),
        environment_class=environment_class,
        environment_name="jev-rsi-regrade",
        session_id=job_name,
        timeout_sec=chosen["evaluation_seconds"],
        environment_kwargs={
            **extra_kwargs,
            "hours": hours,
            "gpus": gpus,
            "gpu_devices": devices,
        },
    )
    await evaluator(plan, report, output / "regrade.json")
    print(json.dumps(report["evaluation"]))


def main(
    root,
    argv=None,
    *,
    environment_class,
    task_mixin=None,
    hashes_fn,
    recovery_options_fn,
    regrade_fn,
    recover_fn=recover,
    description=None,
):
    metadata = runtime_config(root)["metadata"]
    args = regrade_args(
        argv,
        description=description or __doc__,
        hours=tuple(int(h) for h in metadata["cells"]),
        default_hours=metadata["default_cell"],
        max_gpus=8,
        gpu_help="One ID/UUID per evaluation GPU (6h defaults to four)",
    )
    selected_environment_class = resolve_environment_class(
        environment_class,
        task_mixin=task_mixin,
        env_import_path=args.env_import_path,
        env_backend=args.env_backend,
    )
    if args.mode == "recover":
        recover_kwargs = {
            "hashes": hashes_fn,
            "report_fields": lambda options: {"hours": options["hours"]},
            "reason": args.reason,
        }
        if args.env_kwarg:
            recover_kwargs["extra_environment_kwargs"] = args.env_kwarg
        asyncio.run(
            recover_fn(
                root,
                args.trial,
                args.name,
                selected_environment_class,
                "checkpoints/final",
                recovery_options_fn,
                **recover_kwargs,
            )
        )
    else:
        if selected_environment_class is environment_class and not args.env_kwarg:
            asyncio.run(
                regrade_fn(args.model, args.job_name, args.hours, args.gpus, args.gpu_devices)
            )
        else:
            asyncio.run(
                regrade_fn(
                    args.model,
                    args.job_name,
                    args.hours,
                    args.gpus,
                    args.gpu_devices,
                    environment_class=selected_environment_class,
                    env_kwargs=args.env_kwarg,
                )
            )
    return 0
