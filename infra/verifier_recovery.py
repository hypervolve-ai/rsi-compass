"""Recover a failed verifier with its collected submission and original deadline."""

import argparse
from infra.env_config import add_env_argument
import asyncio
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import json
import math
import os
from pathlib import Path

from harbor.models.task.task import Task
from harbor.models.trial.paths import TrialPaths
from infra.task_environment import read_runtime_receipt
from infra.task_launcher import (
    add_environment_arguments,
    merge_environment_kwargs,
    validate_environment_args,
)
from infra.task_sources import inventory
from infra.evaluation import EvaluationPlan, Submission, run_evaluation


def checkpoint_hashes(path):
    return {name: item["sha256"] for name, item in inventory(path)["files"].items()}


def recovery_deadline(result, config, default_seconds):
    started = (result.get("verifier") or {}).get("started_at")
    if not started:
        raise ValueError(
            "Original verifier start time is required; do not silently grant a new budget"
        )
    # Harbor 0.26 Trial._compute_verifier_timeout_sec / _resolve_timeout_sec.
    verifier = config.get("verifier", {})
    base = verifier.get("override_timeout_sec") or default_seconds
    multiplier = config.get("verifier_timeout_multiplier")
    if multiplier is None:
        multiplier = config.get("timeout_multiplier", 1.0)
    seconds = min(base, verifier.get("max_timeout_sec") or float("inf")) * multiplier
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Original evaluation budget must be finite and positive")
    timestamp = datetime.fromisoformat(started.replace("Z", "+00:00"))
    if timestamp.tzinfo is None:
        raise ValueError("Original verifier start time must include a timezone")
    return timestamp + timedelta(seconds=seconds)


def recovery_output(trial, name):
    if not name or name in (".", "..") or "/" in name or "\\" in name:
        raise ValueError("--name must be one directory name")
    output = trial / "regrades" / name
    if output.resolve().parent != (trial / "regrades").absolute():
        raise ValueError("Recovery output escapes the original trial")
    return output


def recorded_gpu_devices(trial):
    """Read the most recent phase's device identities; selection belongs to the task."""
    for phase in ("test", "research"):
        path = trial / "environment" / phase / "gpu.txt"
        if path.is_file():
            devices = [
                line.rsplit(",", 1)[-1].strip()
                for line in path.read_text().splitlines()
                if line.strip()
            ]
            if any(not device.startswith("GPU-") for device in devices):
                raise ValueError("Original GPU record is incomplete")
            return phase, devices
    return None, []


def mount_target_candidates(record):
    """Return ordered container mount targets: current target followed by any legacy aliases."""
    legacy = record.get("legacy_targets") or ()
    return (record["target"], *legacy) if legacy else record["target"]


def _resolve_mount_source(mounts, target):
    # Support historical trials whose recorded container.json uses pre-migration mount targets.
    candidates = (target,) if isinstance(target, str) else tuple(target)
    for destination in candidates:
        if destination in mounts:
            return mounts[destination]
    return None


def recorded_runtime_resources(trial, phase):
    """Read normalized CPU and memory limits from `runtime-environment.json` or `container.json`."""
    receipt = read_runtime_receipt(trial, phase)
    if receipt is None:
        return None
    resources = {}
    if receipt.get("cpus") is not None:
        resources["cpus"] = receipt["cpus"]
    if receipt.get("memory_mb") is not None:
        resources["memory_mb"] = receipt["memory_mb"]
    return resources


def original_mount_sources(trial, targets):
    """Restore large-input/runtime locations not included in frozen code snapshots."""
    for phase in ("test", "research"):
        receipt = read_runtime_receipt(trial, phase)
        if receipt is not None:
            mounts = {m["target"]: m["source"] for m in receipt["mounts"]}
            matched = {
                key: _resolve_mount_source(mounts, target) for key, target in targets.items()
            }
            if all(source is not None for source in matched.values()):
                # A containerized daemon may report a different filesystem root.
                # Derive its prefix from our known artifact bind paths, never from
                # a hardcoded host prefix or today's source-location variables.
                storage = "verifier-inputs" if phase == "test" else "live-storage"
                prefixes = set()
                for name in ("work", "output"):
                    expected = str(trial.resolve() / storage / name)
                    observed = mounts.get("/app/" + name)
                    if observed:
                        if not observed.endswith(expected):
                            raise ValueError(
                                "Original artifact mount does not match the trial location"
                            )
                        prefixes.add(observed[: -len(expected)])
                if len(prefixes) > 1:
                    raise ValueError("Original mount namespace mapping is inconsistent")
                prefix = next(iter(prefixes), "")
                locations = {}
                for key, source in matched.items():
                    if prefix and not source.startswith(prefix + "/"):
                        raise ValueError("Original input is outside the recorded mount namespace")
                    locations[key] = source[len(prefix) :]
                return locations
    raise ValueError("Original input mount locations are missing")


@contextmanager
def input_locations(values):
    previous = {key: os.environ.get(key) for key in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def recovery_context(root, trial, *, aliases=()):
    """Validate a failed Harbor trial and return its config and original deadline."""
    trial = trial.resolve()
    config = json.loads((trial / "config.json").read_text())
    if Path(config["task"]["path"]).name not in {root.name, *aliases}:
        raise ValueError(f"Expected a {root.name} trial")
    result = json.loads((trial / "result.json").read_text())
    if not result.get("finished_at"):
        raise ValueError("Original trial has not finished; do not recover an active run")
    if any(
        (trial / "verifier" / name).exists() or any((trial / "regrades").glob("*/verifier/" + name))
        for name in ("reward.json", "reward.txt")
    ):
        raise ValueError("This recovery entry is only for an unscored failed verifier")
    receipt = trial / "environment/research/collection.json"
    if not receipt.is_file() or json.loads(receipt.read_text()).get("completed") is not True:
        raise ValueError("Original research cleanup did not complete")
    task = Task(root)
    deadline = recovery_deadline(result, config, task.config.verifier.timeout_sec)
    if datetime.now(timezone.utc) >= deadline:
        raise ValueError(
            "Original evaluation deadline has expired; use regrade --mode new for a new evaluation"
        )
    return config, deadline


async def recover(
    root,
    trial,
    name,
    environment_class,
    model_path,
    prepare_options,
    *,
    aliases=(),
    hashes=checkpoint_hashes,
    verifier_env=None,
    report_fields=None,
    reason="Retry failed verification after an infrastructure repair.",
    extra_environment_kwargs=None,
):
    trial = trial.resolve()
    config, deadline = recovery_context(root, trial, aliases=aliases)
    task = Task(root)
    options, locations = prepare_options(trial, config)
    extra_kwargs = merge_environment_kwargs(extra_environment_kwargs)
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
        "status": "preparing",
        "audit_status": "not_run",
    }
    if report_fields:
        report.update(report_fields(options))

    def save():
        (output / "regrade.json").write_text(json.dumps(report, indent=2) + "\n")

    save()
    source = trial / "artifacts/app/output" / model_path
    try:
        if not source.is_dir() or source.is_symlink():
            raise ValueError("Collected checkpoint must be a regular directory")
        before = await asyncio.to_thread(hashes, source)
        if not before:
            raise ValueError("Collected checkpoint is empty")
        prior = trial / "verifier-inputs/output" / model_path
        if prior.is_dir() and await asyncio.to_thread(hashes, prior) != before:
            raise ValueError("Collected checkpoint differs from the original verifier handoff")
        plan = EvaluationPlan(
            task=task,
            paths=paths,
            submission=Submission(
                trial / "artifacts/app/output",
                "app/output",
                identity_subdir=model_path,
                inspect=hashes,
                hashes=lambda value: value,
                expected_hashes=before,
            ),
            environment_class=environment_class,
            environment_name=root.name + "-recover",
            session_id=name,
            timeout_sec=(deadline - datetime.now(timezone.utc)).total_seconds(),
            deadline=deadline,
            environment_kwargs=options,
            source_snapshot=trial / "task-sources",
            startup_context=lambda: input_locations(locations),
            verifier_env=verifier_env,
        )
        await run_evaluation(plan, report, output / "regrade.json")
    except BaseException as exc:
        # Preflight errors also get a receipt; execution errors are already recorded.
        if report["status"] != "error":
            report.update(
                status="error",
                error=type(exc).__name__ + ": " + str(exc),
                finished_at=datetime.now(timezone.utc).isoformat(),
            )
            save()
        raise
    print(json.dumps(report["evaluation"]))


def add_regrade_mode(parser):
    parser.add_argument(
        "--mode",
        choices=("new", "recover"),
        required=True,
        help="new: full new evaluation budget; recover: original failed trial deadline",
    )


def regrade_args(argv, *, description, gpu_help, hours=None, default_hours=None, max_gpus=None):
    """One scoring command, with mutually exclusive new-run and original-trial modes."""
    parser = argparse.ArgumentParser(description=description)
    add_env_argument(parser)
    add_regrade_mode(parser)
    add_environment_arguments(parser)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--model", type=Path, help="Fixed checkpoint; starts a new evaluation budget"
    )
    source.add_argument(
        "--trial", type=Path, help="Failed trial; keeps its checkpoint, GPUs and original deadline"
    )
    new = parser.add_argument_group("New evaluation (--model)")
    new.add_argument("--job-name", help="New experiment directory under jobs/<benchmark>")
    if hours is not None:
        new.add_argument(
            "--hours",
            type=int,
            choices=hours,
            help=f"Research budget cell (default: {default_hours}); evaluation budget follows task policy",
        )
    else:
        parser.set_defaults(hours=None)
    new.add_argument("--gpu-devices", help=gpu_help)
    if max_gpus:
        new.add_argument("--gpus", type=int, choices=range(1, max_gpus + 1))
    else:
        parser.set_defaults(gpus=None)
    retry = parser.add_argument_group("Retry original scoring (--trial)")
    retry.add_argument("--name", help="New directory inside the original trial/regrades/")
    retry.add_argument("--reason", help="Record the infrastructure repair that enables this retry")
    args = parser.parse_args(argv)
    validate_environment_args(parser, args)
    if args.mode == "new" and args.model is None:
        parser.error("--mode new requires --model")
    if args.mode == "recover" and args.trial is None:
        parser.error("--mode recover requires --trial")
    if args.trial is not None:
        if not args.name:
            parser.error("--trial requires --name")
        if any(
            value is not None for value in (args.job_name, args.hours, args.gpus, args.gpu_devices)
        ):
            parser.error(
                "--trial keeps original resources and deadline; do not pass --job-name, --hours, --gpus or --gpu-devices"
            )
        if args.reason is None:
            args.reason = "Retry failed verification after an infrastructure repair."
    else:
        if not args.job_name:
            parser.error("--model requires --job-name")
        if args.name is not None or args.reason is not None:
            parser.error("--name and --reason are only valid with --trial")
        if args.hours is None:
            args.hours = default_hours
    return args
