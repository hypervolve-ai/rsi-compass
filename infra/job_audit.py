"""Dispatch task-owned post-run audits and retain their per-trial exit status."""

import json
import subprocess
import sys

from infra.task_launcher import repo_root_for_task


def audit_job(root, job, model, harness, agent, env, *, extra_args=()):
    """Run a task's audit entry point for finished trials without changing rewards."""
    trials = sorted(path.parent for path in job.glob("*/config.json"))
    report = {"judge_model": model, "judge_harness": harness, "trials": {}, "completed": False}
    status = 0
    for trial in trials:
        if not (trial / "result.json").is_file():
            report["trials"][trial.name] = {"error": "Harbor trial has not finished"}
            status = 1
            continue
        identity = (
            (agent.get("import_path") or agent["name"])
            + " / "
            + str(agent.get("model_name", "unspecified"))
        )
        command = [
            sys.executable,
            str(root / "audit.py"),
            "--trial",
            str(trial),
            "--judge-model",
            model,
            "--judge-harness",
            harness,
            "--agent-identity",
            identity,
            *extra_args,
        ]
        result = subprocess.run(command, cwd=repo_root_for_task(root), env=env)
        report["trials"][trial.name] = {"returncode": result.returncode}
        status = status or result.returncode
    if not trials:
        report["error"] = "No completed Harbor trial was available for auditing"
        status = 1
    report["completed"] = status == 0
    (job / "diagnostics").mkdir(parents=True, exist_ok=True)
    (job / "diagnostics/audit-launch.json").write_text(json.dumps(report, indent=2) + "\n")
    return status
