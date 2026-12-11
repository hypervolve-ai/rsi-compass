"""Shared fixed-submission verification lifecycle for Harbor 0.26 tasks."""

import asyncio
from contextlib import nullcontext
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import logging
import math
from pathlib import Path
import shlex
import shutil
import time
from typing import Callable

from harbor.models.task.config import NetworkPolicy
from harbor.models.task.task import Task
from harbor.models.task.verifier_mode import resolve_verifier_environment_definition
from harbor.models.trial.paths import TrialPaths
from harbor.trial.artifact_handler import ArtifactHandler
from harbor.verifier.verifier import Verifier

from infra.task_sources import inventory, snapshot_paths, verify_sources


def inventory_hashes(identity):
    return {name: item["sha256"] for name, item in identity["files"].items()}


def write_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def timestamp():
    return datetime.now(timezone.utc).isoformat()


@dataclass
class Submission:
    """Artifact layout and task-owned identity rules; no model-path assumptions."""

    source: Path
    artifact_path: str
    identity_subdir: str = "."
    inspect: Callable = inventory
    hashes: Callable = inventory_hashes
    expected_hashes: dict | None = None

    def identity(self, root=None):
        return self.inspect((root if root is not None else self.source) / self.identity_subdir)

    def stage(self, paths):
        for value in (self.artifact_path, self.identity_subdir):
            if Path(value).is_absolute() or ".." in Path(value).parts:
                raise ValueError("Submission paths must stay inside artifact storage")
        if not self.source.is_dir() or self.source.is_symlink():
            raise ValueError("Submission source must be a regular directory")
        identity = self.identity()
        if self.expected_hashes is not None and self.hashes(identity) != self.expected_hashes:
            raise ValueError("Submission differs from the recorded original")
        destination = paths.artifacts_dir / self.artifact_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(self.source, destination, symlinks=True)
        if self.identity(destination) != identity:
            raise ValueError("Copied submission changed")
        return identity


@dataclass
class EvaluationPlan:
    task: Task
    paths: TrialPaths
    submission: Submission
    environment_class: type
    environment_name: str
    session_id: str
    timeout_sec: float
    environment_kwargs: dict = field(default_factory=dict)
    artifacts: list = field(default_factory=lambda: ["/app/output"])
    # Recovery uses the original absolute deadline, including preparation.
    deadline: datetime | None = None
    source_snapshot: Path | None = None
    startup_context: Callable = nullcontext
    verifier_env: Callable | None = None
    before_verify: Callable | None = None
    validate_result: Callable | None = None
    guard: Callable | None = None


class CheckedVerifierEnvironment:
    """Harbor parses rewards but does not reject a nonzero test command itself."""

    def __init__(self, environment, paths, *, bundled_tests=False):
        self.environment, self.paths = environment, paths
        self.bundled_tests = bundled_tests

    def __getattr__(self, name):
        return getattr(self.environment, name)

    async def exec(self, command, **kwargs):
        parts = shlex.split(command)
        if (
            self.bundled_tests
            and len(parts) == 3
            and parts[:2] == ["chmod", "+x"]
            and parts[2].startswith("/tests/")
        ):
            # Task-owned bundled tests may be read-only. They must already be
            # executable; do not mutate them or ignore arbitrary chmod failures.
            command = "test -x " + shlex.quote(parts[2])
        result = await self.environment.exec(command=command, **kwargs)
        if result.return_code != 0:
            write_report(
                self.paths.verifier_dir / "exec-error.json", {"return_code": result.return_code}
            )
            # Keep command output even if the script failed before creating logs.
            (self.paths.verifier_dir / "exec-error-stdout.txt").write_text(result.stdout or "")
            (self.paths.verifier_dir / "exec-error-stderr.txt").write_text(result.stderr or "")
            raise RuntimeError(f"Verifier command exited with code {result.return_code}")
        return result


async def run_evaluation(plan, report, report_path):
    """Stage, verify, bind and clean up; task callbacks never decide lifecycle success.

    Raises after saving evidence and cleanup. A returned report means objective execution completed
    (possibly an invalid submission), not an audit pass.
    """
    if not math.isfinite(plan.timeout_sec) or plan.timeout_sec <= 0:
        raise ValueError("Evaluation timeout must be finite and positive")
    if plan.deadline is not None and plan.deadline.tzinfo is None:
        raise ValueError("Recovery deadline must include a timezone")
    started = time.monotonic()
    plan.paths.mkdir()
    report.update(
        status="preparing",
        task_version=plan.task.config.task.version,
        evaluation_budget_sec=plan.timeout_sec,
    )
    report.setdefault("started_at", timestamp())
    report.setdefault("audit_status", "not_run")
    report.setdefault("errors", [])
    report["budget_mode"] = "original_deadline" if plan.deadline else "new_evaluation"
    if plan.deadline:
        report["original_deadline"] = plan.deadline.isoformat()

    def save():
        return write_report(report_path, report)

    save()
    environment = None
    failure = None

    def remaining():
        seconds = (
            (plan.deadline - datetime.now(timezone.utc)).total_seconds()
            if plan.deadline
            else plan.timeout_sec
        )
        if seconds <= 0:
            raise TimeoutError("Original evaluation deadline expired during preparation")
        return seconds

    async def execute():
        nonlocal environment
        identity = await asyncio.to_thread(plan.submission.stage, plan.paths)
        expected = plan.submission.hashes(identity)
        report.update(source_identity=identity, submission_sha256=expected)
        save()
        if plan.source_snapshot is not None:
            root = plan.task.paths.task_dir
            await asyncio.to_thread(
                verify_sources, root, snapshot_paths(root, plan.source_snapshot)
            )
            await asyncio.to_thread(
                shutil.copytree, plan.source_snapshot, plan.paths.trial_dir / "task-sources"
            )
        definition = resolve_verifier_environment_definition(plan.task.config, plan.task.paths)
        if definition is None:
            raise ValueError("Fixed-submission evaluation requires a separate verifier environment")
        environment = plan.environment_class(
            environment_dir=definition.directory,
            environment_name=plan.environment_name,
            session_id=plan.session_id,
            trial_paths=plan.paths,
            task_env_config=definition.config,
            network_policy=NetworkPolicy(network_mode=plan.task.config.verifier.network_mode),
            **plan.environment_kwargs,
        )
        with plan.startup_context():
            async with asyncio.timeout(definition.config.build_timeout_sec):
                await environment.start()
        with environment.with_default_user(plan.task.config.verifier.user):
            await environment.empty_dirs(["/logs/verifier"], chmod=True)
            handler = ArtifactHandler(
                artifacts=plan.artifacts, logger=logging.getLogger("evaluation")
            )
            await handler.upload_artifacts(
                environment,
                plan.paths.artifacts_dir,
                source_artifacts_dir="/logs/artifacts",
                target_artifacts_dir="/logs/artifacts",
            )

            async def verify():
                if plan.before_verify:
                    await plan.before_verify(environment)
                seconds = remaining()
                report.update(
                    status="evaluating",
                    remaining_seconds=seconds,
                    evaluation_started_at=timestamp(),
                )
                save()
                verifier = Verifier(
                    task=plan.task,
                    trial_paths=plan.paths,
                    environment=CheckedVerifierEnvironment(
                        environment, plan.paths, bundled_tests=definition.bundled_tests
                    ),
                    skip_tests_upload=definition.bundled_tests,
                    verifier_env=plan.verifier_env(seconds) if plan.verifier_env else None,
                )
                async with asyncio.timeout(seconds):
                    return await verifier.verify()

            if plan.guard:
                outcome = await plan.guard(environment, verify(), plan.paths.verifier_dir)
            else:
                outcome = await verify()
        status = json.loads((plan.paths.verifier_dir / "status.json").read_text())
        observed = json.loads((plan.paths.verifier_dir / "submission.json").read_text())["sha256"]
        if observed != expected or await asyncio.to_thread(plan.submission.identity) != identity:
            raise ValueError("Scored submission identity differs from the source")
        if status["evaluation_status"] not in ("completed", "invalid_submission"):
            raise ValueError("Evaluation did not finish")
        if not outcome.rewards or any(
            type(v) not in (int, float) or not math.isfinite(v) for v in outcome.rewards.values()
        ):
            raise ValueError("Evaluation must produce a nonempty finite numeric reward mapping")
        if plan.validate_result:
            extra = plan.validate_result(plan.paths.verifier_dir, status, outcome.rewards)
            report.update(extra or {})
        report.update(
            evaluation=status,
            rewards=outcome.rewards,
            submission_binding=True,
            evaluation_finished_at=timestamp(),
        )

    try:
        # Preparation and scoring consume a single remaining budget on recovery.
        async with asyncio.timeout(remaining() if plan.deadline else None):
            await execute()
    except BaseException as exc:
        failure = exc
        report["errors"].append(f"{type(exc).__name__}: {exc}")
    finally:

        async def finalize():
            nonlocal failure
            if environment is None:
                return
            if failure is not None:
                try:
                    await asyncio.wait_for(
                        environment.download_dir("/logs/verifier", plan.paths.verifier_dir), 120
                    )
                except Exception as exc:
                    report["evidence_collection_error"] = f"{type(exc).__name__}: {exc}"
            try:
                await environment.stop()
                report["cleanup_status"] = "completed"
            except BaseException as exc:
                report["cleanup_status"] = "error"
                report["errors"].append(f"Cleanup: {type(exc).__name__}: {exc}")
                if failure is None:
                    failure = exc

        cleanup = asyncio.create_task(finalize())
        try:
            await asyncio.shield(cleanup)
        except asyncio.CancelledError as exc:
            if failure is None:
                failure = exc
                report["errors"].append("CancelledError: cancelled during cleanup")
            await cleanup
        report.update(
            status="error" if failure else "completed",
            finished_at=timestamp(),
            duration_seconds=time.monotonic() - started,
        )
        if failure:
            report["error"] = f"{type(failure).__name__}: {failure}"
        save()
    if failure:
        raise failure
    return report
