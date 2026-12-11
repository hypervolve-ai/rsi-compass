"""Shared host-side launch mechanics; task budgets and policies stay with callers."""

import json
from copy import deepcopy
import os
from pathlib import Path
import subprocess
import tempfile
from uuid import uuid4

from harbor.models.job.config import JobConfig
from infra.agent_config import resolution_report


PROXY_VARIABLES = ("HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "no_proxy")


def validate_output_path(root, config, *, jobs_dir=None):
    """Keep formal jobs inside the task's declared repository output directory."""
    jobs_dir = jobs_dir if jobs_dir is not None else "jobs/" + root.name
    repo = root.parents[1]
    expected = (repo / jobs_dir).resolve()
    actual = Path(config["jobs_dir"])
    if not actual.is_absolute():
        actual = repo / actual
    if actual.resolve() != expected:
        raise ValueError(f"jobs_dir must be {jobs_dir}; use --job-name to name the experiment")
    name = config.get("job_name")
    if name is not None:
        if not name or name in (".", "..") or "/" in name or "\\" in name:
            raise ValueError("job_name must be a single directory name, not a path")
        if (expected / name).resolve().parent != expected:
            raise ValueError(f"job_name must stay inside {jobs_dir}")


def forward_proxy_environment(config, environment, *, extra_keys=()):
    """Persist environment references without copying host proxy credentials."""
    for key in (*PROXY_VARIABLES, *extra_keys):
        if environment.get(key):
            config["environment"].setdefault("env", {})[key] = "${" + key + "}"


def launch_environment(root, environment):
    """Prepare an isolated child environment with repository imports available."""
    env = {**environment, "PYTHONDONTWRITEBYTECODE": "1"}
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(root.parents[1]), env.get("PYTHONPATH"))))
    return env


def run_harbor(root, config, env, *, harbor="harbor", dry_run=False, agent_resolution=None):
    """Launch Harbor from the repository root and remove the temporary config."""
    config = deepcopy(config)
    if agent_resolution is not None and not dry_run and not config.get("job_name"):
        config["job_name"] = JobConfig.model_fields["job_name"].get_default(
            call_default_factory=True
        )
    with tempfile.TemporaryDirectory(prefix=root.name + "-run-") as folder:
        path = Path(folder) / "run.json"
        path.write_text(json.dumps(config, indent=2) + "\n")
        command = [harbor, "run", "-c", str(path)]
        if dry_run:
            command.append("--dry-run")
        try:
            return subprocess.run(command, cwd=root.parents[1], env=env).returncode
        finally:
            if agent_resolution is not None and not dry_run:
                job = root.parents[1] / config["jobs_dir"] / config["job_name"]
                # Harbor owns job creation and its canonical config. A root-level
                # file survives Harbor's treatment of child directories as trials.
                if (job / "config.json").is_file():
                    report = resolution_report(agent_resolution, config["agents"][0])
                    receipt = job / "agent-config.json"
                    content = json.dumps(report, indent=2, allow_nan=False) + "\n"
                    if not receipt.exists() or receipt.read_text() != content:
                        if receipt.exists():
                            receipt = job / f"agent-config-{uuid4().hex}.json"
                        with receipt.open("x") as output:
                            output.write(content)
