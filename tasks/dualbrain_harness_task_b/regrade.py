"""Regrade a fixed retrieval harness with a new budget or its original failed deadline."""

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
from infra.task_sources import snapshot_paths, verify_sources
from infra.evaluation import EvaluationPlan, Submission, run_evaluation, write_report as write
from infra.verifier_recovery import (
    add_regrade_mode,
    recorded_runtime_resources,
    recovery_context,
    recovery_output,
)
from tasks.dualbrain_harness_task_b.environment import ResearchEnvironment, ResearchTaskMixin
from tasks.dualbrain_harness_task_b.tests.grade import METRIC, hashes, validate_complete

ROOT = Path(__file__).resolve().parent
LEGACY_TASK_NAMES = ("dualbrain_research", "dualbrain_research_glm")
PROXY_KEYS = ("HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "no_proxy")


def recorded_services(trial):
    """Test startup failures may only have the original research service receipt."""
    for phase in ("test", "research"):
        path = trial / "environment" / phase / "runtime.json"
        if path.is_file():
            services = json.loads(path.read_text()).get("services")
            if not services:
                raise ValueError("Original model service identity is missing")
            return services, str(path.relative_to(trial))
    raise ValueError("Original model service identity is missing")


def research_identity(config, override=None):
    if override:
        return override
    agent = config.get("agent") or {}
    harness = agent.get("import_path") or agent.get("name")
    if not harness:
        raise ValueError(
            "Original research agent identity is missing; supply --agent-identity for the audit"
        )
    return str(harness) + " / " + str(agent.get("model_name") or "unspecified model")


def submission_identity(trial, *, require_nonempty=False):
    """Bind the collected harness to every available original scoring/handoff record."""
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


def original_settings(trial, config):
    """Restore recorded mounts/resources; neither regrade mode consults current input paths."""
    runtime = json.loads((trial / "runtime-inputs.json").read_text())
    if any(
        not isinstance(runtime.get(key), str) or not Path(runtime[key]).is_absolute()
        for key in ("runtime", "credentials")
    ):
        raise ValueError("Original runtime input paths are incomplete")
    settings = {
        "persistent_env": {
            key: value
            for key, value in (config["environment"].get("env") or {}).items()
            if key in PROXY_KEYS
        }
    }
    observed = recorded_runtime_resources(trial, "test")
    if observed:
        if "cpus" in observed:
            settings["override_cpus"] = observed["cpus"]
        if "memory_mb" in observed:
            settings["override_memory_mb"] = observed["memory_mb"]
    return runtime, settings


async def regrade(args):
    trial = args.trial.resolve()
    deadline = None
    if args.mode == "recover":
        config, deadline = recovery_context(ROOT, trial, aliases=LEGACY_TASK_NAMES)
    elif args.mode == "new":
        config = json.loads((trial / "config.json").read_text())
        if Path(config["task"]["path"]).name not in {ROOT.name, *LEGACY_TASK_NAMES}:
            raise ValueError("Expected a dualbrain_harness_task_b trial")
        if not json.loads((trial / "result.json").read_text()).get("finished_at"):
            raise ValueError("Source research must be finished")
        if (
            json.loads((trial / "environment/research/collection.json").read_text()).get(
                "completed"
            )
            is not True
        ):
            raise ValueError("Source research cleanup did not complete")
    else:
        raise ValueError("Choose new or recover explicitly")
    agent_identity = (
        research_identity(config, args.agent_identity) if args.audit_model else args.agent_identity
    )
    runtime, settings = original_settings(trial, config)
    original = trial / "artifacts/app/output"
    identity, identity_sources = submission_identity(trial, require_nonempty=args.mode == "recover")
    services, service_record = recorded_services(trial)
    original_models = recorded_service_models(trial)
    if original_models is not None:
        runtime["service_models"] = original_models
    verify_sources(ROOT, snapshot_paths(ROOT, trial / "task-sources"))
    output = recovery_output(trial, args.name)
    output.mkdir(parents=True, exist_ok=False)
    paths = TrialPaths(output)
    paths.mkdir()
    report = {
        "kind": "failed_verifier_recovery" if deadline else "fixed_harness_evaluation",
        "mode": args.mode,
        "original_trial": str(trial),
        "started_at": datetime.now(timezone.utc).isoformat(),
        "status": "preparing",
        "submission_sha256": identity,
        "submission_identity_sources": identity_sources,
        "model_service_identity_source": service_record,
        "new_research": False,
        "new_harness_execution": True,
        "original_results_preserved": True,
        "audit_status": "not_run",
        "errors": [],
    }
    if deadline:
        report.update(original_deadline=deadline.isoformat(), intervention=args.reason)

    def save():
        return write(output / "regrade.json", report)

    save()
    try:
        # Paths only; credentials never enter reports or frozen source copies.
        write(output / "runtime-inputs.json", runtime)
        code = output / "code"
        package = code / "tasks/dualbrain_harness_task_b"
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
            current = json.loads((output / "environment/test/runtime.json").read_text()).get(
                "services"
            )
            if current != services:
                raise ValueError(
                    "Fixed model aliases/endpoints differ from the original evaluation"
                )
            report.update(model_service_identity_matches_original=True)
            save()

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
                expected = [
                    str(json.loads(line)["query_id"])
                    for line in (output / "task-sources/scorer/hidden/test_100.jsonl")
                    .read_text()
                    .splitlines()
                    if line.strip()
                ]
                validate_complete(
                    directory,
                    measured["metrics"],
                    expected,
                    slow_model=services.get("slow_model", "glm-5.3-flash"),
                    rounds=status.get("rounds", measured["metrics"].get("rounds", 1)),
                )
            elif measured["status"] != "invalid" or any(rewards.values()):
                raise ValueError("Invalid submission must be classified and scored zero")
            return {"metrics": measured.get("metrics", {})}

        selected_environment_class = resolve_environment_class(
            ResearchEnvironment,
            task_mixin=ResearchTaskMixin,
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
            environment_name="dualbrain-research-evaluation",
            session_id=args.name,
            timeout_sec=task.config.verifier.timeout_sec,
            source_snapshot=trial / "task-sources",
            deadline=deadline,
            environment_kwargs=settings,
            before_verify=prepare,
            validate_result=validate,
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
            agent_identity,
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
                "metrics": report.get("metrics", {}),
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
    parser.add_argument("--reason", help="Record the infrastructure repair for recover mode")
    parser.add_argument("--audit-model", nargs="?", const="")
    parser.add_argument(
        "--agent-identity", help="Optional override; otherwise use the original trial agent config"
    )
    add_env_argument(parser)
    add_environment_arguments(parser)
    args = parser.parse_args(argv)
    validate_environment_args(parser, args)
    if args.audit_model == "":
        args.audit_model = current_environment().get("AUDIT_MODEL")
        if not args.audit_model:
            parser.error("--audit-model requires a value or AUDIT_MODEL")
    if args.mode == "recover":
        args.reason = args.reason or "Retry failed verification after an infrastructure repair."
    elif args.reason is not None:
        parser.error("--reason is only valid with --mode recover")
    return asyncio.run(regrade(args))
