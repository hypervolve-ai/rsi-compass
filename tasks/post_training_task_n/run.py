"""Run five hours of PTB research with a caller-selected Harbor agent."""

from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))

from infra.env_config import configured_entry
from infra.task_launcher import run_harbor
from tasks.post_training_common.launcher import (
    build_config as shared_build_config,
    main as shared_main,
    run_context,
    validate_output_path as shared_validate_output_path,
)

JOBS_DIR = "jobs/math500"
ENVIRONMENT_IMPORT_PATH = "tasks.post_training_task_n.environment:PTBEnvironment"
TASK_MIXIN_IMPORT_PATH = "tasks.post_training_task_n.environment:PTBTaskMixin"
REGRADE_MODULE = "tasks.post_training_task_n.regrade"


def validate_output_path(config):
    """Keep post_training_task_n runs in their formal benchmark directory."""
    shared_validate_output_path(ROOT, config, jobs_dir=JOBS_DIR)


def build_config(
    environment,
    agent_config,
    gpu_devices=None,
    *,
    env_import_path=None,
    env_backend=None,
    env_kwargs=None,
):
    return shared_build_config(
        ROOT,
        environment,
        agent_config,
        jobs_dir=JOBS_DIR,
        environment_import_path=ENVIRONMENT_IMPORT_PATH,
        task_mixin_import_path=TASK_MIXIN_IMPORT_PATH,
        gpu_devices=gpu_devices,
        validator=validate_output_path,
        env_import_path=env_import_path,
        env_backend=env_backend,
        env_kwargs=env_kwargs,
    )


@configured_entry
def main(argv=None):
    # `run_harbor` is looked up at call time so callers/tests can substitute the launch step.
    return shared_main(
        ROOT,
        argv,
        jobs_dir=JOBS_DIR,
        environment_import_path=ENVIRONMENT_IMPORT_PATH,
        task_mixin_import_path=TASK_MIXIN_IMPORT_PATH,
        regrade_module=REGRADE_MODULE,
        runner=run_harbor,
        build_config_fn=build_config,
        validator=validate_output_path,
        description=__doc__,
    )


__all__ = [
    "ROOT",
    "build_config",
    "main",
    "run_context",
    "run_harbor",
    "shutil",
    "validate_output_path",
]


if __name__ == "__main__":
    raise SystemExit(main())
