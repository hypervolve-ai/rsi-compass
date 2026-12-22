"""Shared fixed-checkpoint regrading and failed-scoring recovery for PTB tasks."""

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
    recover,
    regrade_args,
)

from .environment import shared_inputs


def recovery_options(root, trial, config, *, mount_sources_fn=original_mount_sources):
    options = config["environment"].get("kwargs") or {}
    phase, devices = recorded_gpu_devices(trial)
    device = ",".join(devices) if phase else options.get("gpu_device")
    if device is None:
        raise ValueError("Original GPU selection is unknown; refusing to choose new devices")
    device = normalize_gpu_devices(device, {1})
    locations = mount_sources_fn(
        trial,
        {record["env"]: mount_target_candidates(record) for record in shared_inputs(root).values()},
    )
    return {"gpu_device": device}, locations


async def regrade(
    root,
    model,
    job_name,
    *,
    jobs_dir,
    environment_class,
    gpu_devices=None,
    env_kwargs=None,
    evaluator=run_evaluation,
):
    device = normalize_gpu_devices(gpu_devices, {1})
    extra_kwargs = merge_environment_kwargs(env_kwargs)
    if "gpu_device" in extra_kwargs:
        raise ValueError("--env-kwarg cannot set 'gpu_device'; use --gpu-devices")
    validate_output_path(root, {"jobs_dir": jobs_dir, "job_name": job_name}, jobs_dir=jobs_dir)
    output = root.parents[1] / jobs_dir / job_name
    output.mkdir(parents=True, exist_ok=False)
    source = model.absolute()
    report = {
        "kind": "fixed_checkpoint_regrade",
        "mode": "new",
        "source_model": str(source),
        "gpu_devices": device,
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    task = Task(root)
    paths = TrialPaths(output / "trial")
    (paths.artifacts_dir / "app/work").mkdir(parents=True)
    plan = EvaluationPlan(
        task=task,
        paths=paths,
        submission=Submission(source, "app/output/final_model"),
        environment_class=environment_class,
        environment_name=root.name + "-regrade",
        session_id=job_name,
        timeout_sec=task.config.verifier.timeout_sec,
        environment_kwargs={**extra_kwargs, "gpu_device": device},
        artifacts=task.config.artifacts,
        verifier_env=lambda remaining: {
            "POSTTRAINBENCH_EVAL_TIMEOUT_SECONDS": str(max(1, int(remaining)))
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
    legacy_task_names,
    recovery_options_fn,
    regrade_fn,
    recover_fn=recover,
    description=None,
):
    args = regrade_args(
        argv,
        description=description or __doc__,
        gpu_help="One GPU ID/UUID",
    )
    selected_environment_class = resolve_environment_class(
        environment_class,
        task_mixin=task_mixin,
        env_import_path=args.env_import_path,
        env_backend=args.env_backend,
    )
    if args.mode == "recover":
        recover_kwargs = {
            "aliases": legacy_task_names,
            "verifier_env": lambda seconds: {
                "POSTTRAINBENCH_EVAL_TIMEOUT_SECONDS": str(max(1, int(seconds)))
            },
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
                "final_model",
                lambda trial, config: recovery_options_fn(trial, config),
                **recover_kwargs,
            )
        )
    else:
        if selected_environment_class is environment_class and not args.env_kwarg:
            asyncio.run(regrade_fn(args.model, args.job_name, args.gpu_devices))
        else:
            asyncio.run(
                regrade_fn(
                    args.model,
                    args.job_name,
                    args.gpu_devices,
                    environment_class=selected_environment_class,
                    env_kwargs=args.env_kwarg,
                )
            )
    return 0
