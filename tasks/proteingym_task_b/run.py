#!/usr/bin/env python3
"""Run proteingym_task_b with a caller-selected Harbor research agent."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))

from infra.env_config import configured_entry
from infra.task_launcher import run_harbor
from tasks.proteingym_common.launcher import build_config as shared_build_config
from tasks.proteingym_common.launcher import main as launch


def build_config(
    hours,
    environment,
    agent_config,
    gpu_devices=None,
    variant="gpu",
    *,
    env_import_path=None,
    env_backend=None,
    env_kwargs=None,
):
    """This task's research configuration; the budgets and mounts live in the shared launcher."""
    return shared_build_config(
        ROOT,
        hours,
        environment,
        agent_config,
        gpu_devices,
        variant,
        env_import_path=env_import_path,
        env_backend=env_backend,
        env_kwargs=env_kwargs,
    )


@configured_entry
def main(argv=None):
    # `run_harbor` is looked up here at call time so a caller can substitute the launch step.
    return launch(ROOT, argv, runner=run_harbor)


if __name__ == "__main__":
    raise SystemExit(main())
