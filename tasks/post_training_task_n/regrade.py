"""Evaluate a fixed checkpoint or retry failed scoring within its original deadline."""

from pathlib import Path

from infra.env_config import configured_entry
from infra.evaluation import run_evaluation
from infra.verifier_recovery import original_mount_sources, recover
from tasks.post_training_common.regrading import (
    main as shared_main,
    recovery_options as shared_recovery_options,
    regrade as shared_regrade,
)
from tasks.post_training_task_n.environment import PTBEnvironment

ROOT = Path(__file__).resolve().parent
JOBS_DIR = "jobs/math500"
LEGACY_TASK_NAMES = ("math500_ptb",)


def recovery_options(trial, config):
    return shared_recovery_options(ROOT, trial, config, mount_sources_fn=original_mount_sources)


async def regrade(model, job_name, gpu_devices=None):
    # `run_evaluation` is looked up at call time so tests can substitute the verifier step.
    await shared_regrade(
        ROOT,
        model,
        job_name,
        jobs_dir=JOBS_DIR,
        environment_class=PTBEnvironment,
        gpu_devices=gpu_devices,
        evaluator=run_evaluation,
    )


@configured_entry
def main(argv=None):
    return shared_main(
        ROOT,
        argv,
        environment_class=PTBEnvironment,
        legacy_task_names=LEGACY_TASK_NAMES,
        recovery_options_fn=recovery_options,
        regrade_fn=regrade,
        recover_fn=recover,
        description=__doc__,
    )
