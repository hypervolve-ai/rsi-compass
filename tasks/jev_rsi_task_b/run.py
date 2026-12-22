"""Launch a native JEV cell with a caller-selected research agent."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))

from infra.env_config import configured_entry
from infra.task_launcher import run_harbor
from tasks.jev_rsi_common.launcher import (
    build_config as shared_build_config,
    main as shared_main,
)

JOBS_DIR = "jobs/jev_rsi_task_b"
TASK_PATH = "tasks/jev_rsi_task_b"
ENVIRONMENT_IMPORT_PATH = "tasks.jev_rsi_task_b.environment:JEVEnvironment"
TASK_MIXIN_IMPORT_PATH = "tasks.jev_rsi_task_b.environment:JEVTaskMixin"
REGRADE_MODULE = "tasks.jev_rsi_task_b.regrade"


def build_config(
    hours,
    agent,
    job_name=None,
    gpu_devices=None,
    gpus=None,
    *,
    env_import_path=None,
    env_backend=None,
    env_kwargs=None,
):
    return shared_build_config(
        ROOT,
        hours,
        agent,
        jobs_dir=JOBS_DIR,
        task_path=TASK_PATH,
        environment_import_path=ENVIRONMENT_IMPORT_PATH,
        task_mixin_import_path=TASK_MIXIN_IMPORT_PATH,
        job_name=job_name,
        gpu_devices=gpu_devices,
        gpus=gpus,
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
        task_path=TASK_PATH,
        environment_import_path=ENVIRONMENT_IMPORT_PATH,
        task_mixin_import_path=TASK_MIXIN_IMPORT_PATH,
        regrade_module=REGRADE_MODULE,
        runner=run_harbor,
        build_config_fn=build_config,
        description=__doc__,
    )


if __name__ == "__main__":
    raise SystemExit(main())
