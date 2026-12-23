"""Regrade a fixed CUA harness with a new budget or the original failed trial deadline."""

import argparse
import asyncio
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

from harbor.models.task.task import Task
from harbor.models.trial.paths import TrialPaths

from infra.env_config import recorded_service_models
from infra.env_config import configured_entry, add_env_argument, current_environment
from infra.task_launcher import (
    add_environment_arguments,
    merge_environment_kwargs,
    resolve_environment_class,
    validate_environment_args,
)
from infra.task_sources import inventory, snapshot_paths, verify, verify_sources
from infra.evaluation import EvaluationPlan, Submission, run_evaluation, write_report as write
from infra.verifier_recovery import (
    add_regrade_mode,
    recorded_runtime_resources,
    recovery_context,
    recovery_output,
)
from tasks.dualbrain_harness_task_n.environment import (
    CUAEnvironment,
    CUAOptions,
    CUATaskMixin,
    checked_instances,
    guarded,
)
from tasks.dualbrain_harness_task_n.tests.grade import METRIC, hashes, validate_complete

ROOT = Path(__file__).resolve().parent
LEGACY_TASK_NAMES = ("dualbrain_web", "dualbrain_web_glm")


PROXY_KEYS = ("HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "no_proxy")


def recorded_services(trial):
    """Use test identity when available; startup failures retain research identity."""
    for phase in ("test", "research"):
        path = trial / "environment" / phase / "runtime.json"
        if path.is_file():
            services = json.loads(path.read_text()).get("services")
            if not services:
                raise ValueError("Original model service identity is missing")
            return services, str(path.relative_to(trial))
    raise ValueError("Original model service identity is missing")


def submission_identity(trial, *, require_nonempty=False):
    """Bind collected artifacts to every available original scoring/handoff record."""
    original = trial / "artifacts/app/output"
    if not original.is_dir() or original.is_symlink():
        raise ValueError("Collected harness must be a regular directory")
    identity = hashes(original)
    if require_nonempty and not identity:
        raise ValueError("Collected harness is empty")
    evidence = ["artifacts/app/output"]
    recorded = trial / "verifier/submission.json"
    if recorded.exists() or recorded.is_symlink():
        if identity != json.loads(recorded.read_text())["sha256"]:
            raise ValueError("Submission differs from the original scored artifact")
        evidence.append("verifier/submission.json")
    prior = trial / "verifier-inputs/output"
    if prior.is_symlink():
        raise ValueError("Original verifier handoff must be a regular directory")
    if prior.is_dir() and any(prior.iterdir()):
        if hashes(prior) != identity:
            raise ValueError("Collected harness differs from the original verifier handoff")
        evidence.append("verifier-inputs/output")
    return identity, evidence


def recovery_settings(trial, config):
    """Restore recorded inputs and website resources without consulting today's shell."""
    runtime = json.loads((trial / "runtime-inputs.json").read_text())
    if runtime.get("site_backend") != "docker":
        raise ValueError("Recovery requires an original Docker trial")
    if any(
        not isinstance(runtime.get(key), str) or not Path(runtime[key]).is_absolute()
        for key in ("runtime", "images", "credentials")
    ):
        raise ValueError("Original runtime input paths are incomplete")
    # Filter to CUA's own option fields so composed-backend metadata (task_mixin/backend_base)
    # and pluggable backend kwargs from the original trial do not fail CUAOptions(extra="forbid").
    raw_kwargs = config["environment"].get("kwargs") or {}
    cua_kwargs = {key: value for key, value in raw_kwargs.items() if key in CUAOptions.model_fields}
    options = CUAOptions.model_validate(cua_kwargs)
    instances = options.instances if options.instances is not None else (30, 31, 32, 33)
    reserve = options.disk_reserve_gib
    storage_root = options.site_storage_root
    events = trial / "environment/test/docker-sites.jsonl"
    if events.is_file():
        configured = [
            row
            for line in events.read_text().splitlines()
            if line.strip()
            if (row := json.loads(line)).get("action") == "configured"
        ]
        if configured:
            observed = configured[-1]
            instances = observed["allowed"]
            reserve = observed["minimum_free_bytes"] / 1024**3
            storage_root = (
                str(Path(observed["storage_root"]).parent) if observed["storage_root"] else None
            )
            catalog = json.loads((trial / "site-adapter/site-images.json").read_text())
            if (
                observed["image_ids"]
                != {name: row["image_id"] for name, row in catalog["sites"].items()}
                or observed["cpus"] != catalog["cpus_per_container"]
                or observed["memory_mb"] != catalog["memory_mb_per_container"]
            ):
                raise ValueError("Original website resources differ from the frozen catalog")
    restored = CUAOptions(
        instances=checked_instances(instances),
        disk_reserve_gib=reserve,
        site_storage_root=storage_root,
        preloaded_images_only=True,
    )
    settings = {
        key: getattr(restored, key)
        for key in ("instances", "disk_reserve_gib", "site_storage_root", "preloaded_images_only")
    }
    settings["persistent_env"] = {
        key: value
        for key, value in (config["environment"].get("env") or {}).items()
        if key in PROXY_KEYS
    }
    observed = recorded_runtime_resources(trial, "test")
    if observed:
        if "cpus" in observed:
            settings["override_cpus"] = observed["cpus"]
        if "memory_mb" in observed:
            settings["override_memory_mb"] = observed["memory_mb"]
    return runtime, settings


def restore_adapters(trial, output, runtime):
    """Keep the original local scorer/site adapters, including their identity receipts."""
    for name in ("site-adapter", "scoring-adapter"):
        source = trial / name
        if source.is_symlink():
            raise ValueError("Original adapter must be a regular directory")
        identity = inventory(source)
        receipt = json.loads((source / "identity.json").read_text())
        expected = {"score.py": receipt["sha256"]} if name == "scoring-adapter" else receipt
        for relative, digest in expected.items():
            if identity["files"].get(relative, {}).get("sha256") != digest:
                raise ValueError("Original frozen adapter changed")
        shutil.copytree(source, output / name)
        verify(output / name, identity)
    # Paths only; credential contents are never copied or serialized.
    write(output / "runtime-inputs.json", runtime)


async def regrade(args):
    trial = args.trial.resolve()
    deadline = None
    runtime = None
    if args.mode == "recover":
        if any(
            getattr(args, key) is not None
            for key in ("instances", "disk_reserve_gib", "site_storage_root")
        ):
            raise ValueError("Recovery keeps original website resources; overrides are not allowed")
        config, deadline = recovery_context(ROOT, trial, aliases=LEGACY_TASK_NAMES)
        runtime, settings = recovery_settings(trial, config)
    elif args.mode == "new":
        if not json.loads((trial / "result.json").read_text()).get("finished_at"):
            raise ValueError("Source research must be finished")
        if (
            json.loads((trial / "environment/research/collection.json").read_text()).get(
                "completed"
            )
            is not True
        ):
            raise ValueError("Source research cleanup did not complete")
        settings = {
            "instances": checked_instances(
                args.instances if args.instances is not None else [30, 31, 32, 33]
            ),
            "disk_reserve_gib": args.disk_reserve_gib if args.disk_reserve_gib is not None else 12,
            "site_storage_root": str(args.site_storage_root.resolve())
            if args.site_storage_root
            else None,
            "preloaded_images_only": True,
            "persistent_env": {
                key: current_environment()[key]
                for key in PROXY_KEYS
                if current_environment().get(key)
            },
        }
    else:
        raise ValueError("Choose new or recover explicitly")
    instances = settings["instances"]
    original = trial / "artifacts/app/output"
    identity, identity_sources = submission_identity(trial, require_nonempty=args.mode == "recover")
    services, service_record = recorded_services(trial)
    original_models = recorded_service_models(trial)
    if original_models is not None:
        if runtime is None:
            settings["service_models"] = original_models
        else:
            runtime["service_models"] = original_models
    verify_sources(ROOT, snapshot_paths(ROOT, trial / "task-sources"))
    output = recovery_output(trial, args.name)
    output.mkdir(parents=True, exist_ok=False)
    paths = TrialPaths(output)
    paths.mkdir()
    report = {
        "kind": "failed_verifier_recovery" if deadline else "fixed_harness_docker_evaluation",
        "mode": args.mode,
        "original_trial": str(trial),
        "started_at": datetime.now(timezone.utc).isoformat(),
        "status": "preparing",
        "submission_sha256": identity,
        "instances": instances,
        "maximum_website_containers": 4 * len(instances),
        "submission_identity_sources": identity_sources,
        "model_service_identity_source": service_record,
        "disk_reserve_gib": settings["disk_reserve_gib"],
        "critical_disk_abort_gib": 1,
        "new_research": False,
        "new_harness_execution": True,
        "site_storage_root": settings["site_storage_root"],
        "original_results_preserved": True,
        "audit_status": "not_run",
        "errors": [],
    }
    if deadline:
        report.update(
            original_deadline=deadline.isoformat(),
            intervention=args.reason,
            resource_overrides={
                key: settings[key]
                for key in ("override_cpus", "override_memory_mb")
                if key in settings
            },
        )

    def save():
        return write(output / "regrade.json", report)

    save()
    try:
        if runtime is not None:
            restore_adapters(trial, output, runtime)
        # Freeze the task/adapter/helper code as well as the external task sources.
        code = output / "code"
        package = code / "tasks/dualbrain_harness_task_n"
        ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
        shutil.copytree(ROOT, package, ignore=ignore)
        shutil.copytree(ROOT.parents[1] / "infra", code / "infra", ignore=ignore)
        report["code_sha256"] = {
            str(p.relative_to(code)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in code.rglob("*")
            if p.is_file()
        }
        task = Task(package)

        async def prepare(environment):
            current_services = json.loads(
                (output / "environment/test/runtime.json").read_text()
            ).get("services")
            if current_services != services:
                raise ValueError(
                    "Fixed model aliases/endpoints differ from the original evaluation"
                )
            report.update(model_service_identity_matches_original=True, status="starting_websites")
            save()
            await environment.prepare_evaluation_sites()

        def validate(directory, status, rewards):
            measured = json.loads((directory / "metrics.json").read_text())
            divisor = status.get("reward_divisor", 1.0)
            source_reward = measured["reward"]
            expected_reward = (
                round(source_reward["value"] / divisor, 6)
                if isinstance(source_reward, dict)
                and isinstance(source_reward.get("value"), (int, float))
                else None
            )
            if (
                set(rewards) != {METRIC}
                or not isinstance(source_reward, dict)
                or source_reward.get("metric") != METRIC
                or rewards[METRIC] != expected_reward
            ):
                raise ValueError("Source reward disagrees with verifier reward")
            if status["evaluation_status"] == "completed":
                expected = json.loads(
                    (output / "task-sources/scorer/hidden/test_45.json").read_text()
                )["task_ids"]
                validate_complete(
                    directory,
                    measured["metrics"],
                    expected,
                    slow_model=services.get("slow_model", "glm-5.3-flash"),
                )
            elif measured["status"] != "invalid" or any(rewards.values()):
                raise ValueError("Invalid submission must be classified and scored zero")
            return {"metrics": measured.get("metrics", {})}

        selected_environment_class = resolve_environment_class(
            CUAEnvironment,
            task_mixin=CUATaskMixin,
            env_import_path=getattr(args, "env_import_path", None),
            env_backend=getattr(args, "env_backend", None),
        )
        extra_kwargs = merge_environment_kwargs(getattr(args, "env_kwarg", None))
        if extra_kwargs:
            collision = set(extra_kwargs) & set(settings)
            if collision:
                raise ValueError(
                    "--env-kwarg cannot override locked evaluation settings: "
                    + ", ".join(sorted(collision))
                )
            settings = {**extra_kwargs, **settings}

        plan = EvaluationPlan(
            task=task,
            paths=paths,
            submission=Submission(
                original,
                "app/output",
                inspect=hashes,
                hashes=lambda value: value,
                expected_hashes=identity,
            ),
            environment_class=selected_environment_class,
            environment_name="dualbrain-web-live-evaluation",
            session_id=args.name,
            timeout_sec=task.config.verifier.timeout_sec,
            source_snapshot=trial / "task-sources",
            deadline=deadline,
            environment_kwargs=settings,
            before_verify=prepare,
            validate_result=validate,
            guard=guarded,
        )
        await run_evaluation(plan, report, output / "regrade.json")
        report["status"] = "objective_completed"
    except BaseException as exc:
        if report["status"] != "error":
            report["errors"].append(f"{type(exc).__name__}: {exc}")
        report["status"] = "error"
        if isinstance(exc, (KeyboardInterrupt, SystemExit, asyncio.CancelledError)):
            raise
    finally:
        report["objective_phase_finished_at"] = datetime.now(timezone.utc).isoformat()
        save()
    if report["status"] != "objective_completed":
        print(
            json.dumps(
                {
                    "status": report["status"],
                    "report": str(output / "regrade.json"),
                    "errors": report["errors"],
                }
            )
        )
        return 1
    if args.audit_model:
        command = [
            sys.executable,
            str(package / "audit.py"),
            "--trial",
            str(trial),
            "--evaluation-dir",
            str(paths.verifier_dir),
            "--output",
            str(output / "audits"),
            "--judge-model",
            args.audit_model,
            "--agent-identity",
            args.agent_identity,
        ]
        audit_env = {
            **current_environment(),
            "PYTHONPATH": str(code),
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        report["status"] = "auditing"
        save()
        try:
            with (output / "audit-launch.log").open("w") as log:
                result = await asyncio.to_thread(
                    subprocess.run, command, env=audit_env, stdout=log, stderr=subprocess.STDOUT
                )
            audit = json.loads((output / "audits/audits.json").read_text())
            report.update(
                status="completed" if result.returncode == 0 else "audit_incomplete",
                audit_status=audit["audit_status"],
                eligible_for_aggregation=audit["eligible_for_aggregation"],
            )
        except (OSError, ValueError, KeyError) as exc:
            report.update(
                status="audit_incomplete", audit_status="incomplete", eligible_for_aggregation=False
            )
            report["errors"].append(f"Audit: {type(exc).__name__}: {exc}")
        finally:
            report["finished_at"] = datetime.now(timezone.utc).isoformat()
            save()
    print(
        json.dumps(
            {
                "status": report["status"],
                "metrics": report["metrics"],
                "report": str(output / "regrade.json"),
            }
        )
    )
    return 1 if report["status"] == "audit_incomplete" else 0


@configured_entry
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_regrade_mode(parser)
    parser.add_argument("--trial", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument(
        "--instances", type=int, nargs="+", help="New mode only; defaults to 30 31 32 33"
    )
    parser.add_argument("--disk-reserve-gib", type=float, help="New mode only; default 12")
    parser.add_argument(
        "--site-storage-root",
        type=Path,
        help="Existing host filesystem for fresh per-reset website state copies (64 GiB free required)",
    )
    parser.add_argument("--reason", help="Record the infrastructure repair for recover mode")
    parser.add_argument("--audit-model", nargs="?", const="")
    parser.add_argument("--agent-identity", default="Claude Code / glm-5.3-flash")
    add_env_argument(parser)
    add_environment_arguments(parser)
    args = parser.parse_args(argv)
    validate_environment_args(parser, args)
    if args.audit_model == "":
        args.audit_model = current_environment().get("AUDIT_MODEL")
        if not args.audit_model:
            parser.error("--audit-model requires a value or AUDIT_MODEL")
    if args.mode == "recover":
        if any(
            value is not None
            for value in (args.instances, args.disk_reserve_gib, args.site_storage_root)
        ):
            parser.error(
                "--mode recover keeps original resources; omit --instances, --disk-reserve-gib and --site-storage-root"
            )
        args.reason = args.reason or "Retry failed verification after an infrastructure repair."
    elif args.reason is not None:
        parser.error("--reason is only valid with --mode recover")
    return asyncio.run(regrade(args))
